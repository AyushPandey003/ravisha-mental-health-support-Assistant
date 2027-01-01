/// <reference lib="webworker" />

import { env } from '@huggingface/transformers';
import { KokoroTTS } from 'kokoro-js';
import { KOKORO_MODEL_ID } from '../config/catalog';
import type { KokoroVoiceId, TtsBackend } from '../types';

type WorkerCommand =
  | { type: 'load'; preferredBackend?: TtsBackend }
  | {
      type: 'speak';
      generationId: number;
      chunkIndex: number;
      text: string;
      voice: KokoroVoiceId;
      speed: number;
    }
  | {
      type: 'preview';
      text: string;
      voice: KokoroVoiceId;
      speed: number;
    }
  | { type: 'cancel'; generationId: number };

interface QueueItem {
  generationId: number;
  chunkIndex: number;
  text: string;
  voice: KokoroVoiceId;
  speed: number;
  isPreview?: boolean;
}

const ctx = self as unknown as DedicatedWorkerGlobalScope;

// Configure ONNX Runtime Web safely for static hosts like GitHub Pages (no COOP/COEP).
env.allowLocalModels = false;
env.useBrowserCache = true;
if (!self.crossOriginIsolated && env.backends?.onnx?.wasm) {
  env.backends.onnx.wasm.numThreads = 1;
}

let tts: KokoroTTS | null = null;
let loadPromise: Promise<void> | null = null;
let currentDevice: TtsBackend | null = null;
let preferredBackend: TtsBackend = 'wasm';
let activeGenerationId = 0;
let processingQueue = false;
const queue: QueueItem[] = [];

async function hasWebGpuAdapter(): Promise<boolean> {
  try {
    const nav = self.navigator as Navigator & {
      gpu?: { requestAdapter: () => Promise<unknown | null> };
    };
    if (!nav?.gpu) return false;
    const adapter = await nav.gpu.requestAdapter();
    return Boolean(adapter);
  } catch {
    return false;
  }
}

/**
 * Sanity check for WebGPU ISTFTNet vocoder corruption (NaN/Inf, clipping spikes,
 * or static/white-noise haze characterized by extreme zero-crossing rate).
 */
function isAudioCorrupted(pcm: Float32Array): boolean {
  if (pcm.length === 0) return true;
  let maxAbs = 0;
  let zeroCrossings = 0;
  let prev = pcm[0];
  for (let i = 0; i < pcm.length; i++) {
    const v = pcm[i];
    if (!Number.isFinite(v)) return true;
    const abs = Math.abs(v);
    if (abs > maxAbs) maxAbs = abs;
    if (i > 0 && ((prev >= 0 && v < 0) || (prev < 0 && v >= 0))) {
      zeroCrossings++;
    }
    prev = v;
  }
  if (maxAbs > 4.0) return true;
  if (pcm.length > 4800 && zeroCrossings / pcm.length > 0.45) return true;
  return false;
}

interface ProgressEvent {
  status?: string;
  progress?: number;
  file?: string;
}

async function ensureLoaded(targetBackend?: TtsBackend): Promise<void> {
  const desired = targetBackend ?? preferredBackend;
  if (tts && currentDevice === desired) return;
  if (loadPromise && (!targetBackend || desired === currentDevice)) {
    return loadPromise;
  }

  if (tts && currentDevice !== desired) {
    tts = null;
    loadPromise = null;
  }

  loadPromise = (async () => {
    const progressCallback = (info: ProgressEvent) => {
      if (info.status === 'progress' && typeof info.progress === 'number') {
        const pct = Math.min(99, Math.round(info.progress));
        const shortFile = info.file ? info.file.split('/').pop() : 'voice model';
        ctx.postMessage({
          type: 'progress',
          stage: 'downloading',
          progress: pct,
          label: `Downloading Kokoro-82M (${shortFile})...`,
        });
      } else if (info.status === 'initiate') {
        ctx.postMessage({
          type: 'progress',
          stage: 'downloading',
          progress: 5,
          label: 'Preparing Kokoro-82M neural voice...',
        });
      }
    };

    const tryWebGpu = desired === 'webgpu' && (await hasWebGpuAdapter());
    let device: TtsBackend = 'wasm';

    if (tryWebGpu) {
      try {
        ctx.postMessage({
          type: 'progress',
          stage: 'loading',
          progress: 10,
          label: 'Initializing Kokoro-82M on WebGPU (fp32)...',
        });
        tts = await KokoroTTS.from_pretrained(KOKORO_MODEL_ID, {
          dtype: 'fp32',
          device: 'webgpu',
          progress_callback: progressCallback,
        });
        device = 'webgpu';
      } catch {
        // Gracefully fall back to crystal-clear quantized WASM.
        tts = null;
      }
    }

    if (!tts) {
      ctx.postMessage({
        type: 'progress',
        stage: 'loading',
        progress: 12,
        label: 'Initializing Kokoro-82M on WASM Studio (q8)...',
      });
      tts = await KokoroTTS.from_pretrained(KOKORO_MODEL_ID, {
        dtype: 'q8',
        device: 'wasm',
        progress_callback: progressCallback,
      });
      device = 'wasm';
    }

    currentDevice = device;
    ctx.postMessage({
      type: 'ready',
      device,
    });
  })();

  try {
    await loadPromise;
  } catch (error) {
    loadPromise = null;
    throw error;
  }
}

async function synthesizeItem(
  item: QueueItem,
): Promise<{ pcm: Float32Array; samplingRate: number }> {
  if (!tts) {
    throw new Error('Kokoro-82M model is not loaded.');
  }

  let result = await tts.generate(item.text, {
    voice: item.voice,
    speed: item.speed,
  });
  let pcm =
    result.audio instanceof Float32Array
      ? result.audio.slice()
      : new Float32Array(result.audio);

  // If WebGPU outputs corrupted/hazy static, automatically switch to WASM q8 and re-synthesize.
  if (currentDevice === 'webgpu' && isAudioCorrupted(pcm)) {
    preferredBackend = 'wasm';
    await ensureLoaded('wasm');
    if (!tts) {
      throw new Error('Kokoro-82M WASM fallback failed to initialize.');
    }
    result = await tts.generate(item.text, {
      voice: item.voice,
      speed: item.speed,
    });
    pcm =
      result.audio instanceof Float32Array
        ? result.audio.slice()
        : new Float32Array(result.audio);
  }

  return { pcm, samplingRate: result.sampling_rate };
}

async function drainQueue(): Promise<void> {
  if (processingQueue) return;
  processingQueue = true;

  try {
    while (queue.length > 0) {
      const item = queue.shift()!;
      if (!item.isPreview && item.generationId !== activeGenerationId) {
        continue;
      }

      await ensureLoaded();
      if (!tts) continue;

      if (!item.isPreview && item.generationId !== activeGenerationId) {
        continue;
      }

      const start = performance.now();
      let synth: { pcm: Float32Array; samplingRate: number };
      try {
        synth = await synthesizeItem(item);
      } catch (genErr) {
        if (currentDevice === 'webgpu') {
          preferredBackend = 'wasm';
          await ensureLoaded('wasm');
          if (!tts) throw genErr;
          synth = await synthesizeItem(item);
        } else {
          throw genErr;
        }
      }

      if (!item.isPreview && item.generationId !== activeGenerationId) {
        continue;
      }

      const latencyMs = Math.round(performance.now() - start);
      ctx.postMessage(
        {
          type: 'audio',
          generationId: item.generationId,
          chunkIndex: item.chunkIndex,
          text: item.text,
          audio: synth.pcm,
          samplingRate: synth.samplingRate,
          latencyMs,
          isPreview: Boolean(item.isPreview),
        },
        [synth.pcm.buffer],
      );
    }
  } catch (error) {
    const message = error instanceof Error ? error.message : String(error);
    ctx.postMessage({ type: 'error', message });
  } finally {
    processingQueue = false;
  }
}

ctx.onmessage = async (event: MessageEvent<WorkerCommand>) => {
  const msg = event.data;

  try {
    if (msg.type === 'load') {
      if (msg.preferredBackend) {
        preferredBackend = msg.preferredBackend;
      }
      await ensureLoaded(preferredBackend);
      return;
    }

    if (msg.type === 'cancel') {
      activeGenerationId = Math.max(activeGenerationId, msg.generationId);
      for (let i = queue.length - 1; i >= 0; i--) {
        if (!queue[i].isPreview && queue[i].generationId < activeGenerationId) {
          queue.splice(i, 1);
        }
      }
      return;
    }

    if (msg.type === 'speak') {
      if (msg.generationId < activeGenerationId) return;
      activeGenerationId = msg.generationId;
      queue.push({
        generationId: msg.generationId,
        chunkIndex: msg.chunkIndex,
        text: msg.text,
        voice: msg.voice,
        speed: msg.speed,
      });
      void drainQueue();
      return;
    }

    if (msg.type === 'preview') {
      queue.push({
        generationId: activeGenerationId,
        chunkIndex: -1,
        text: msg.text,
        voice: msg.voice,
        speed: msg.speed,
        isPreview: true,
      });
      void drainQueue();
      return;
    }
  } catch (error) {
    const message = error instanceof Error ? error.message : String(error);
    ctx.postMessage({ type: 'error', message });
  }
};
