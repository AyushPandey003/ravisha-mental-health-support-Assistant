/// <reference lib="webworker" />

import { env } from '@huggingface/transformers';
import { KokoroTTS } from 'kokoro-js';
import { KOKORO_MODEL_ID } from '../config/catalog';
import type { KokoroVoiceId } from '../types';

type WorkerCommand =
  | { type: 'load' }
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
let currentDevice: 'webgpu' | 'wasm' | null = null;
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

interface ProgressEvent {
  status?: string;
  progress?: number;
  file?: string;
}

async function ensureLoaded(forceWasm = false): Promise<void> {
  if (tts && (!forceWasm || currentDevice === 'wasm')) return;
  if (loadPromise && !forceWasm) return loadPromise;

  if (forceWasm) {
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

    const webgpuAvailable = !forceWasm && (await hasWebGpuAdapter());
    let device: 'webgpu' | 'wasm' = 'wasm';

    if (webgpuAvailable) {
      try {
        ctx.postMessage({
          type: 'progress',
          stage: 'loading',
          progress: 10,
          label: 'Initializing Kokoro-82M on WebGPU...',
        });
        tts = await KokoroTTS.from_pretrained(KOKORO_MODEL_ID, {
          dtype: 'fp32',
          device: 'webgpu',
          progress_callback: progressCallback,
        });
        device = 'webgpu';
      } catch {
        // Gracefully fall back to quantized WASM if WebGPU compilation fails.
        tts = null;
      }
    }

    if (!tts) {
      ctx.postMessage({
        type: 'progress',
        stage: 'loading',
        progress: 12,
        label: 'Initializing Kokoro-82M on WebAssembly (q8)...',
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
      let result: Awaited<ReturnType<KokoroTTS['generate']>>;
      try {
        result = await tts.generate(item.text, {
          voice: item.voice,
          speed: item.speed,
        });
      } catch (genErr) {
        if (currentDevice === 'webgpu') {
          // Runtime WebGPU failure on first inference: retry once on WASM (q8).
          await ensureLoaded(true);
          if (!tts) throw genErr;
          result = await tts.generate(item.text, {
            voice: item.voice,
            speed: item.speed,
          });
        } else {
          throw genErr;
        }
      }

      if (!item.isPreview && item.generationId !== activeGenerationId) {
        continue;
      }

      const raw = result.audio;
      const pcm =
        raw instanceof Float32Array ? raw.slice() : new Float32Array(raw);
      const latencyMs = Math.round(performance.now() - start);

      ctx.postMessage(
        {
          type: 'audio',
          generationId: item.generationId,
          chunkIndex: item.chunkIndex,
          text: item.text,
          audio: pcm,
          samplingRate: result.sampling_rate,
          latencyMs,
          isPreview: Boolean(item.isPreview),
        },
        [pcm.buffer],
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
      await ensureLoaded();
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
