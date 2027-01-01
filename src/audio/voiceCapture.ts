import type { InteractionMode } from '../types';
import { detectPitchHz } from './pitchDetector';

export interface VoiceCaptureOptions {
  mode: InteractionMode;
  deviceId?: string;
  bargeInEnabled: boolean;
  isAiActive: () => boolean;
  onLevel: (level: number) => void;
  onPitch?: (pitchHz: number | null) => void;
  onChunk: (pcm16k: Float32Array) => void;
  onBargeIn: () => void;
  onUtteranceEnd: () => void;
}

const MIN_BARGE_IN_CHUNKS = 12; // ~480 ms sustained voiced speech to barge in

// Inline Blob AudioWorklet (mirrors TinyASR's official 3-tap anti-alias resampler to 16 kHz / 40 ms).
const WORKLET_SOURCE = `
class TinyAsrCaptureProcessor extends AudioWorkletProcessor {
  constructor() {
    super();
    this.ratio = sampleRate / 16000;
    this.t = 0;
    this.prevRaw = 0;
    this.prevFiltered = 0;
    this.out = [];
  }
  process(inputs) {
    const input = inputs[0]?.[0];
    if (!input || input.length === 0) return true;
    const n = input.length;
    const ratio = this.ratio;
    const filtered = new Float32Array(n);
    for (let j = 0; j < n; j++) {
      const a = j > 0 ? input[j - 1] : this.prevRaw;
      const b = input[j];
      const d = j + 1 < n ? input[j + 1] : input[j];
      filtered[j] = ratio >= 2 ? (a + b + d) / 3 : b;
    }
    let t = this.t;
    while (t < n - 1) {
      const k = Math.floor(t);
      const frac = t - k;
      const a = k < 0 ? this.prevFiltered : filtered[k];
      this.out.push(a + (filtered[k + 1] - a) * frac);
      t += ratio;
    }
    this.t = t - n;
    this.prevRaw = input[n - 1];
    this.prevFiltered = filtered[n - 1];
    while (this.out.length >= 640) {
      const chunk = Float32Array.from(this.out.slice(0, 640));
      this.out = this.out.slice(640);
      this.port.postMessage(chunk, [chunk.buffer]);
    }
    return true;
  }
}
registerProcessor('tinyasr-capture', TinyAsrCaptureProcessor);
`;

function computeRms(chunk: Float32Array): number {
  let sum = 0;
  for (let i = 0; i < chunk.length; i++) {
    sum += chunk[i] * chunk[i];
  }
  return Math.sqrt(sum / Math.max(1, chunk.length));
}

function downsampleLinear(
  input: Float32Array,
  fromRate: number,
  toRate: number,
): Float32Array {
  if (fromRate === toRate) return input.slice();
  const ratio = fromRate / toRate;
  const outLength = Math.floor(input.length / ratio);
  const out = new Float32Array(outLength);
  for (let i = 0; i < outLength; i++) {
    const pos = i * ratio;
    const idx = Math.floor(pos);
    const frac = pos - idx;
    const a = input[idx] ?? 0;
    const b = input[idx + 1] ?? a;
    out[i] = a + (b - a) * frac;
  }
  return out;
}

export class VoiceCapture {
  private opts: VoiceCaptureOptions;
  private stream: MediaStream | null = null;
  private audioCtx: AudioContext | null = null;
  private sourceNode: MediaStreamAudioSourceNode | null = null;
  private analyser: AnalyserNode | null = null;
  private freqData: Uint8Array<ArrayBuffer> = new Uint8Array(new ArrayBuffer(64));
  private workletNode: AudioWorkletNode | null = null;
  private silentGain: GainNode | null = null;
  private scriptNode: ScriptProcessorNode | null = null;
  private workletUrl: string | null = null;

  private active = false;
  private startPromise: Promise<void> | null = null;
  private noiseFloor = 0.008;
  private consecutiveBargeInChunks = 0;
  private pttRecording = false;
  private scriptAccumulator: number[] = [];

  constructor(opts: VoiceCaptureOptions) {
    this.opts = opts;
  }

  updateOptions(partial: Partial<VoiceCaptureOptions>): void {
    this.opts = { ...this.opts, ...partial };
  }

  isRunning(): boolean {
    return this.active;
  }

  private async acquireStream(): Promise<MediaStream> {
    const requestedId = this.opts.deviceId?.trim();
    const isBusyOrConstraintError = (err: unknown): boolean => {
      const name = err instanceof Error ? err.name : '';
      return (
        name === 'NotReadableError' ||
        name === 'OverconstrainedError' ||
        name === 'AbortError'
      );
    };
    const isNotReadable = (err: unknown): boolean =>
      err instanceof Error && err.name === 'NotReadableError';

    const attempts: MediaStreamConstraints[] = requestedId
      ? [
          {
            audio: {
              deviceId: { exact: requestedId },
              echoCancellation: true,
              noiseSuppression: true,
              autoGainControl: true,
            },
          },
          { audio: { deviceId: { exact: requestedId } } },
        ]
      : [
          {
            audio: {
              echoCancellation: true,
              noiseSuppression: true,
              autoGainControl: true,
            },
          },
          { audio: true },
        ];

    let lastError: unknown = null;
    for (const constraints of attempts) {
      try {
        return await navigator.mediaDevices.getUserMedia(constraints);
      } catch (err) {
        lastError = err;
        if (!isBusyOrConstraintError(err)) {
          throw err;
        }
      }
    }

    // If the default mic is busy, try alternate physical microphones before giving up.
    if (!requestedId && isNotReadable(lastError) && navigator.mediaDevices.enumerateDevices) {
      try {
        const devices = await navigator.mediaDevices.enumerateDevices();
        const alternates = devices.filter(
          (d) =>
            d.kind === 'audioinput' &&
            d.deviceId &&
            d.deviceId !== 'default' &&
            d.deviceId !== 'communications',
        );
        for (const alt of alternates) {
          try {
            return await navigator.mediaDevices.getUserMedia({
              audio: { deviceId: { exact: alt.deviceId } },
            });
          } catch (altErr) {
            lastError = altErr;
          }
        }
      } catch {
        // Ignore enumerateDevices errors and surface original message below.
      }
    }

    if (isNotReadable(lastError)) {
      throw new Error(
        'Microphone is in use by another app or browser tab. Close other voice/call apps, pick a different mic in Settings, or type in the Conversation panel (Ravisha will still speak replies aloud).',
      );
    }

    throw lastError instanceof Error
      ? lastError
      : new Error('Unable to access microphone.');
  }

  async start(): Promise<void> {
    if (this.active) return;
    if (this.startPromise) return this.startPromise;

    this.startPromise = (async () => {
      if (!navigator.mediaDevices?.getUserMedia) {
        throw new Error(
          'Microphone access requires HTTPS or localhost in a modern browser.',
        );
      }

      try {
        this.stream = await this.acquireStream();
        this.audioCtx = new AudioContext();
        if (this.audioCtx.state === 'suspended') {
          await this.audioCtx.resume();
        }

        this.sourceNode = this.audioCtx.createMediaStreamSource(this.stream);
        this.analyser = this.audioCtx.createAnalyser();
        this.analyser.fftSize = 128;
        this.analyser.smoothingTimeConstant = 0.72;
        this.freqData = new Uint8Array(
          new ArrayBuffer(this.analyser.frequencyBinCount),
        );
        this.sourceNode.connect(this.analyser);

        this.silentGain = this.audioCtx.createGain();
        this.silentGain.gain.value = 0;
        this.silentGain.connect(this.audioCtx.destination);

        if (this.audioCtx.audioWorklet) {
          try {
            this.workletUrl = URL.createObjectURL(
              new Blob([WORKLET_SOURCE], { type: 'text/javascript' }),
            );
            await this.audioCtx.audioWorklet.addModule(this.workletUrl);
            this.workletNode = new AudioWorkletNode(
              this.audioCtx,
              'tinyasr-capture',
            );
            this.workletNode.port.onmessage = (
              ev: MessageEvent<Float32Array>,
            ) => {
              this.handleChunk(ev.data);
            };
            // Route through a silent gain node so Chromium/Edge never suspend the worklet.
            this.sourceNode.connect(this.workletNode);
            this.workletNode.connect(this.silentGain);
          } catch {
            this.attachScriptProcessorFallback();
          }
        } else {
          this.attachScriptProcessorFallback();
        }

        this.active = true;
        this.consecutiveBargeInChunks = 0;
        this.scriptAccumulator = [];
      } catch (err) {
        this.stop();
        throw err;
      } finally {
        this.startPromise = null;
      }
    })();

    return this.startPromise;
  }

  private attachScriptProcessorFallback(): void {
    if (!this.audioCtx || !this.sourceNode || !this.silentGain) return;
    const processor = this.audioCtx.createScriptProcessor(2048, 1, 1);
    const nativeRate = this.audioCtx.sampleRate;
    processor.onaudioprocess = (ev) => {
      const input = ev.inputBuffer.getChannelData(0);
      const down = downsampleLinear(input, nativeRate, 16000);
      for (let i = 0; i < down.length; i++) {
        this.scriptAccumulator.push(down[i]);
      }
      while (this.scriptAccumulator.length >= 640) {
        const chunk = Float32Array.from(this.scriptAccumulator.slice(0, 640));
        this.scriptAccumulator = this.scriptAccumulator.slice(640);
        this.handleChunk(chunk);
      }
    };
    this.sourceNode.connect(processor);
    processor.connect(this.silentGain);
    this.scriptNode = processor;
  }

  startPushToTalk(): void {
    this.pttRecording = true;
    if (this.opts.isAiActive()) {
      this.opts.onBargeIn();
    }
  }

  stopPushToTalk(): void {
    if (!this.pttRecording) return;
    this.pttRecording = false;
    this.opts.onUtteranceEnd();
  }

  getFrequencyBins(barCount: number): number[] {
    if (!this.active || !this.analyser || barCount <= 0) {
      return [];
    }
    this.analyser.getByteFrequencyData(this.freqData);
    // Focus on lower/mid vocal bins (~80 Hz–4 kHz).
    const usableBins = Math.min(this.freqData.length, Math.max(barCount, 42));
    const step = usableBins / barCount;
    const out: number[] = [];
    for (let i = 0; i < barCount; i++) {
      const start = Math.floor(i * step);
      const end = Math.min(usableBins, Math.max(start + 1, Math.floor((i + 1) * step)));
      let sum = 0;
      for (let j = start; j < end; j++) {
        sum += this.freqData[j];
      }
      out.push(Math.min(1, sum / ((end - start) * 200)));
    }
    return out;
  }

  stop(): void {
    this.active = false;
    this.pttRecording = false;
    this.consecutiveBargeInChunks = 0;
    this.scriptAccumulator = [];

    this.workletNode?.disconnect();
    this.workletNode = null;
    this.scriptNode?.disconnect();
    this.scriptNode = null;
    this.analyser?.disconnect();
    this.analyser = null;
    this.silentGain?.disconnect();
    this.silentGain = null;
    this.sourceNode?.disconnect();
    this.sourceNode = null;
    this.opts.onPitch?.(null);

    if (this.workletUrl) {
      URL.revokeObjectURL(this.workletUrl);
      this.workletUrl = null;
    }

    this.stream?.getTracks().forEach((t) => t.stop());
    this.stream = null;

    if (this.audioCtx) {
      void this.audioCtx.close().catch(() => {});
      this.audioCtx = null;
    }
  }

  private handleChunk(chunk: Float32Array): void {
    if (!this.active) return;

    const rms = computeRms(chunk);
    const normalizedLevel = Math.min(1, rms * 10);
    const pitchHz = this.opts.onPitch ? detectPitchHz(chunk, 16000) : null;
    this.opts.onLevel(normalizedLevel);
    if (this.opts.onPitch) {
      this.opts.onPitch(pitchHz);
    }

    // Push-to-talk mode streams directly while held.
    if (this.opts.mode === 'push-to-talk') {
      if (this.pttRecording) {
        this.opts.onChunk(chunk);
      }
      return;
    }

    const aiActive = this.opts.isAiActive();
    if (aiActive) {
      // Do not feed Ravisha's own speaker output into TinyASR.
      // Only trigger opt-in barge-in on sustained, clearly voiced speech.
      if (!this.opts.bargeInEnabled) {
        this.consecutiveBargeInChunks = 0;
        return;
      }
      const bargeThreshold = Math.max(0.11, this.noiseFloor * 7);
      const isStrongVoice =
        rms >= bargeThreshold &&
        (this.opts.onPitch ? pitchHz !== null : true);
      if (isStrongVoice) {
        this.consecutiveBargeInChunks++;
        if (this.consecutiveBargeInChunks >= MIN_BARGE_IN_CHUNKS) {
          this.consecutiveBargeInChunks = 0;
          this.opts.onBargeIn();
        }
      } else {
        this.consecutiveBargeInChunks = 0;
      }
      return;
    }

    this.consecutiveBargeInChunks = 0;
    if (rms < Math.max(0.02, this.noiseFloor * 2.2)) {
      this.noiseFloor = this.noiseFloor * 0.97 + rms * 0.03;
    }

    // Stream continuously to TinyASR so its built-in neural Silero VAD handles
    // soft speech and noisy rooms without dropping words.
    this.opts.onChunk(chunk);
  }
}
