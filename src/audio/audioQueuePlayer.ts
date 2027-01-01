export class AudioQueuePlayer {
  private ctx: AudioContext | null = null;
  private gainNode: GainNode | null = null;
  private analyser: AnalyserNode | null = null;
  private freqData: Uint8Array<ArrayBuffer> = new Uint8Array(new ArrayBuffer(64));
  private activeSources = new Set<AudioBufferSourceNode>();
  private nextStartTime = 0;
  private playing = false;
  private onStateChange?: (playing: boolean) => void;
  private speechFallbackActive = false;

  constructor(onStateChange?: (playing: boolean) => void) {
    this.onStateChange = onStateChange;
  }

  private ensureContext(): AudioContext {
    if (!this.ctx) {
      this.ctx = new AudioContext();
      this.gainNode = this.ctx.createGain();
      this.analyser = this.ctx.createAnalyser();
      this.analyser.fftSize = 128;
      this.analyser.smoothingTimeConstant = 0.72;
      this.freqData = new Uint8Array(
        new ArrayBuffer(this.analyser.frequencyBinCount),
      );
      this.gainNode.connect(this.analyser);
      this.analyser.connect(this.ctx.destination);
    }
    return this.ctx;
  }

  async unlock(): Promise<void> {
    const ctx = this.ensureContext();
    if (ctx.state === 'suspended') {
      await ctx.resume();
    }
  }

  enqueue(pcm: Float32Array, samplingRate: number): void {
    const ctx = this.ensureContext();
    if (ctx.state === 'suspended') {
      void ctx.resume();
    }

    // Condition waveform: scrub non-finite values, remove DC offset, limit peaks,
    // and apply smooth 12 ms raised-cosine (Hann) edge fades for click-free audio.
    const cleaned = new Float32Array(pcm.length);
    let mean = 0;
    for (let i = 0; i < pcm.length; i++) {
      const v = Number.isFinite(pcm[i]) ? pcm[i] : 0;
      cleaned[i] = v;
      mean += v;
    }
    mean /= Math.max(1, cleaned.length);

    let maxAbs = 0;
    for (let i = 0; i < cleaned.length; i++) {
      cleaned[i] -= mean;
      const abs = Math.abs(cleaned[i]);
      if (abs > maxAbs) maxAbs = abs;
    }

    if (maxAbs > 0.94) {
      const scale = 0.94 / maxAbs;
      for (let i = 0; i < cleaned.length; i++) {
        cleaned[i] *= scale;
      }
    }

    const fadeSamples = Math.min(
      Math.floor(samplingRate * 0.012),
      Math.floor(cleaned.length / 4),
    );
    for (let i = 0; i < fadeSamples; i++) {
      const ramp = 0.5 * (1 - Math.cos((Math.PI * i) / Math.max(1, fadeSamples)));
      cleaned[i] *= ramp;
      cleaned[cleaned.length - 1 - i] *= ramp;
    }

    const buffer = ctx.createBuffer(1, cleaned.length, samplingRate);
    buffer.copyToChannel(cleaned, 0);

    const source = ctx.createBufferSource();
    source.buffer = buffer;

    if (this.gainNode) {
      this.gainNode.gain.cancelScheduledValues(ctx.currentTime);
      this.gainNode.gain.setValueAtTime(1, ctx.currentTime);
      source.connect(this.gainNode);
    } else {
      source.connect(ctx.destination);
    }

    const startAt = Math.max(ctx.currentTime + 0.015, this.nextStartTime);
    this.nextStartTime = startAt + buffer.duration;

    this.activeSources.add(source);
    this.setPlaying(true);

    source.onended = () => {
      this.activeSources.delete(source);
      if (this.activeSources.size === 0 && !this.speechFallbackActive) {
        this.setPlaying(false);
      }
    };

    source.start(startAt);
  }

  speakFallbackWebSpeech(
    text: string,
    langTag: string,
    rate = 0.96,
    onDone?: () => void,
  ): void {
    if (typeof window === 'undefined' || !('speechSynthesis' in window)) {
      onDone?.();
      return;
    }

    const utterance = new SpeechSynthesisUtterance(text);
    utterance.lang = langTag;
    utterance.rate = rate;

    const voices = window.speechSynthesis.getVoices();
    const prefix = langTag.split('-')[0].toLowerCase();
    const matched = voices.find((v) =>
      v.lang.toLowerCase().startsWith(prefix),
    );
    if (matched) {
      utterance.voice = matched;
    }

    this.speechFallbackActive = true;
    this.setPlaying(true);

    utterance.onend = () => {
      if (!window.speechSynthesis.speaking) {
        this.speechFallbackActive = false;
        if (this.activeSources.size === 0) {
          this.setPlaying(false);
        }
      }
      onDone?.();
    };
    utterance.onerror = () => {
      this.speechFallbackActive = false;
      if (this.activeSources.size === 0) {
        this.setPlaying(false);
      }
      onDone?.();
    };

    window.speechSynthesis.speak(utterance);
  }

  interrupt(): void {
    if (typeof window !== 'undefined' && 'speechSynthesis' in window) {
      window.speechSynthesis.cancel();
    }
    this.speechFallbackActive = false;

    const ctx = this.ctx;
    const gain = this.gainNode;
    const sourcesToStop = Array.from(this.activeSources);
    this.activeSources.clear();
    this.nextStartTime = 0;

    if (ctx && gain && sourcesToStop.length > 0) {
      const now = ctx.currentTime;
      gain.gain.cancelScheduledValues(now);
      gain.gain.setValueAtTime(Math.max(0.001, gain.gain.value), now);
      gain.gain.exponentialRampToValueAtTime(0.0001, now + 0.06);
      window.setTimeout(() => {
        for (const s of sourcesToStop) {
          try {
            s.stop();
            s.disconnect();
          } catch {
            // Source already stopped.
          }
        }
      }, 65);
    }

    this.setPlaying(false);
  }

  isPlaying(): boolean {
    return this.playing;
  }

  getLevel(): number {
    if (this.speechFallbackActive && this.activeSources.size === 0) {
      return 0.35 + Math.sin(performance.now() * 0.015) * 0.2;
    }
    if (!this.analyser || !this.playing) return 0;
    this.analyser.getByteFrequencyData(this.freqData);
    let sum = 0;
    const bins = Math.min(24, this.freqData.length);
    for (let i = 0; i < bins; i++) {
      sum += this.freqData[i];
    }
    return Math.min(1, sum / (bins * 180));
  }

  dispose(): void {
    this.interrupt();
    if (this.ctx) {
      void this.ctx.close().catch(() => {});
      this.ctx = null;
      this.gainNode = null;
      this.analyser = null;
    }
  }

  private setPlaying(next: boolean): void {
    if (this.playing !== next) {
      this.playing = next;
      this.onStateChange?.(next);
    }
  }
}
