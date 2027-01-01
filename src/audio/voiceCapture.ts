import type { InteractionMode } from '../types';

export interface VoiceCaptureOptions {
  mode: InteractionMode;
  pauseToleranceMs: number;
  bargeInEnabled: boolean;
  isAiActive: () => boolean;
  onLevel: (level: number) => void;
  onChunk: (pcm16k: Float32Array) => void;
  onSpeechStart: (isBargeIn: boolean) => void;
  onUtteranceEnd: () => void;
}

const PRE_BUFFER_CHUNKS = 9; // ~360 ms pre-speech context so opening syllables aren't clipped
const MIN_SPEECH_CHUNKS = 4; // ~160 ms sustained speech before confirming utterance start
const MAX_UTTERANCE_MS = 30000;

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
  private workletNode: AudioWorkletNode | null = null;
  private scriptNode: ScriptProcessorNode | null = null;
  private workletUrl: string | null = null;

  private active = false;
  private inSpeech = false;
  private noiseFloor = 0.008;
  private consecutiveSpeechChunks = 0;
  private silenceStartedAt = 0;
  private utteranceStartedAt = 0;
  private preBuffer: Float32Array[] = [];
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

  async start(): Promise<void> {
    if (this.active) return;

    if (!navigator.mediaDevices?.getUserMedia) {
      throw new Error(
        'Microphone access requires HTTPS or localhost in a modern browser.',
      );
    }

    this.stream = await navigator.mediaDevices.getUserMedia({
      audio: {
        channelCount: 1,
        echoCancellation: true,
        noiseSuppression: true,
        autoGainControl: true,
      },
    });

    this.audioCtx = new AudioContext();
    if (this.audioCtx.state === 'suspended') {
      await this.audioCtx.resume();
    }

    this.sourceNode = this.audioCtx.createMediaStreamSource(this.stream);

    if (this.audioCtx.audioWorklet) {
      try {
        this.workletUrl = URL.createObjectURL(
          new Blob([WORKLET_SOURCE], { type: 'text/javascript' }),
        );
        await this.audioCtx.audioWorklet.addModule(this.workletUrl);
        this.workletNode = new AudioWorkletNode(this.audioCtx, 'tinyasr-capture');
        this.workletNode.port.onmessage = (ev: MessageEvent<Float32Array>) => {
          this.handleChunk(ev.data);
        };
        this.sourceNode.connect(this.workletNode);
      } catch {
        this.attachScriptProcessorFallback();
      }
    } else {
      this.attachScriptProcessorFallback();
    }

    this.active = true;
    this.resetVadState();
  }

  private attachScriptProcessorFallback(): void {
    if (!this.audioCtx || !this.sourceNode) return;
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
    processor.connect(this.audioCtx.destination);
    this.scriptNode = processor;
  }

  startPushToTalk(): void {
    this.pttRecording = true;
    this.inSpeech = true;
    this.utteranceStartedAt = performance.now();
    this.opts.onSpeechStart(this.opts.isAiActive());
  }

  stopPushToTalk(): void {
    if (!this.pttRecording) return;
    this.pttRecording = false;
    this.inSpeech = false;
    this.opts.onUtteranceEnd();
  }

  stop(): void {
    this.active = false;
    this.pttRecording = false;
    this.resetVadState();

    this.workletNode?.disconnect();
    this.workletNode = null;
    this.scriptNode?.disconnect();
    this.scriptNode = null;
    this.sourceNode?.disconnect();
    this.sourceNode = null;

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

  private resetVadState(): void {
    this.inSpeech = false;
    this.consecutiveSpeechChunks = 0;
    this.silenceStartedAt = 0;
    this.utteranceStartedAt = 0;
    this.preBuffer = [];
    this.scriptAccumulator = [];
  }

  private handleChunk(chunk: Float32Array): void {
    if (!this.active) return;

    const rms = computeRms(chunk);
    // Normalize energy for smooth Orb visuals (0..1).
    const normalizedLevel = Math.min(1, rms * 10);
    this.opts.onLevel(normalizedLevel);

    // Push-to-talk mode streams directly while held/toggled.
    if (this.opts.mode === 'push-to-talk') {
      if (this.pttRecording) {
        this.opts.onChunk(chunk);
      }
      return;
    }

    const aiActive = this.opts.isAiActive();
    // Elevated threshold when Ravisha is speaking reduces speaker-echo false barge-ins.
    const speechThreshold = aiActive
      ? Math.max(0.055, this.noiseFloor * 4.5)
      : Math.max(0.018, this.noiseFloor * 2.7);
    const silenceThreshold = Math.max(0.012, this.noiseFloor * 1.9);

    const now = performance.now();

    if (!this.inSpeech) {
      if (rms < speechThreshold * 0.85) {
        this.noiseFloor = this.noiseFloor * 0.96 + rms * 0.04;
      }

      this.preBuffer.push(chunk);
      if (this.preBuffer.length > PRE_BUFFER_CHUNKS) {
        this.preBuffer.shift();
      }

      if (rms >= speechThreshold) {
        if (aiActive && !this.opts.bargeInEnabled) {
          this.consecutiveSpeechChunks = 0;
          return;
        }
        this.consecutiveSpeechChunks++;
        const requiredChunks = aiActive
          ? MIN_SPEECH_CHUNKS + 2
          : MIN_SPEECH_CHUNKS;

        if (this.consecutiveSpeechChunks >= requiredChunks) {
          this.inSpeech = true;
          this.utteranceStartedAt = now;
          this.silenceStartedAt = 0;
          this.consecutiveSpeechChunks = 0;

          this.opts.onSpeechStart(aiActive);
          for (const buffered of this.preBuffer) {
            this.opts.onChunk(buffered.slice());
          }
          this.preBuffer = [];
        }
      } else {
        this.consecutiveSpeechChunks = 0;
      }
      return;
    }

    // Active utterance: stream 40 ms chunks live to TinyASR!
    this.opts.onChunk(chunk);

    if (now - this.utteranceStartedAt >= MAX_UTTERANCE_MS) {
      this.inSpeech = false;
      this.silenceStartedAt = 0;
      this.opts.onUtteranceEnd();
      return;
    }

    if (rms < silenceThreshold) {
      if (!this.silenceStartedAt) {
        this.silenceStartedAt = now;
      } else if (now - this.silenceStartedAt >= this.opts.pauseToleranceMs) {
        this.inSpeech = false;
        this.silenceStartedAt = 0;
        this.opts.onUtteranceEnd();
      }
    } else {
      this.silenceStartedAt = 0;
    }
  }
}
