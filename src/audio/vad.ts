export interface VadStepInput {
  rms: number;
  pitchHz: number | null;
  aiActive: boolean;
  bargeInEnabled: boolean;
}

export interface VadStepResult {
  /** Whether audio frames should be forwarded to TinyASR right now. */
  shouldForward: boolean;
  /** Pre-speech frames to flush before the current frame (only on speech onset). */
  preBufferToFlush: Float32Array[];
  /** True when the user is actively speaking (gate open). */
  isSpeaking: boolean;
  /** True on the single chunk where sustained speech began. */
  speechStarted: boolean;
  /** True on the single chunk where sustained silence closed the gate. */
  speechEnded: boolean;
  /** True only when sustained loud voiced speech should interrupt AI playback. */
  bargeInTriggered: boolean;
}

const PRE_BUFFER_CHUNKS = 9; // ~360 ms @ 40 ms/chunk
const SPEECH_ONSET_CHUNKS = 2; // ~80 ms sustained speech to reject single clicks/pops
const HANGOVER_CHUNKS = 18; // ~720 ms grace window across word pauses + trailing silence for TinyASR
const BARGE_IN_CHUNKS = 15; // ~600 ms sustained loud voiced speech

/**
 * Pure, testable adaptive Voice Activity Detector (VAD) tuned for
 * hands-free voice companions. Rejects transient taps, steady room hum,
 * and small disturbances during AI playback while staying sensitive to
 * quiet laptop microphones and preserving opening syllables.
 */
export class AdaptiveVad {
  private noiseFloor = 0.004;
  private isSpeaking = false;
  private onsetChunks = 0;
  private hangoverRemaining = 0;
  private bargeInChunks = 0;
  private preBuffer: Float32Array[] = [];

  getNoiseFloor(): number {
    return this.noiseFloor;
  }

  getIsSpeaking(): boolean {
    return this.isSpeaking;
  }

  reset(): void {
    this.isSpeaking = false;
    this.onsetChunks = 0;
    this.hangoverRemaining = 0;
    this.bargeInChunks = 0;
    this.preBuffer = [];
  }

  process(chunk: Float32Array, input: VadStepInput): VadStepResult {
    const { rms, pitchHz, aiActive, bargeInEnabled } = input;

    // While AI is thinking/speaking, never forward room/speaker audio to TinyASR.
    if (aiActive) {
      this.isSpeaking = false;
      this.onsetChunks = 0;
      this.hangoverRemaining = 0;
      this.preBuffer = [];

      if (!bargeInEnabled) {
        this.bargeInChunks = 0;
        return {
          shouldForward: false,
          preBufferToFlush: [],
          isSpeaking: false,
          speechStarted: false,
          speechEnded: false,
          bargeInTriggered: false,
        };
      }

      const bargeThreshold = Math.max(0.14, this.noiseFloor * 8.5);
      const isStrongVoicedSpeech = rms >= bargeThreshold && pitchHz !== null;
      if (isStrongVoicedSpeech) {
        this.bargeInChunks += 1;
        if (this.bargeInChunks >= BARGE_IN_CHUNKS) {
          this.bargeInChunks = 0;
          return {
            shouldForward: false,
            preBufferToFlush: [],
            isSpeaking: false,
            speechStarted: false,
            speechEnded: false,
            bargeInTriggered: true,
          };
        }
      } else {
        this.bargeInChunks = 0;
      }

      return {
        shouldForward: false,
        preBufferToFlush: [],
        isSpeaking: false,
        speechStarted: false,
        speechEnded: false,
        bargeInTriggered: false,
      };
    }

    // Normal listening mode.
    this.bargeInChunks = 0;
    const speechThreshold = Math.max(0.010, this.noiseFloor * 2.2);
    const silenceThreshold = Math.max(0.007, this.noiseFloor * 1.5);

    // Slowly adapt noise floor only when below the speech threshold.
    if (!this.isSpeaking && rms < speechThreshold * 0.85) {
      this.noiseFloor = this.noiseFloor * 0.96 + rms * 0.04;
    }

    if (!this.isSpeaking) {
      this.preBuffer.push(chunk.slice());
      if (this.preBuffer.length > PRE_BUFFER_CHUNKS) {
        this.preBuffer.shift();
      }

      if (rms >= speechThreshold) {
        this.onsetChunks += 1;
        if (this.onsetChunks >= SPEECH_ONSET_CHUNKS) {
          this.isSpeaking = true;
          this.onsetChunks = 0;
          this.hangoverRemaining = HANGOVER_CHUNKS;
          // Current chunk is already at the tail of preBuffer; return prior frames.
          const flush = this.preBuffer.slice(0, -1);
          this.preBuffer = [];
          return {
            shouldForward: true,
            preBufferToFlush: flush,
            isSpeaking: true,
            speechStarted: true,
            speechEnded: false,
            bargeInTriggered: false,
          };
        }
      } else {
        this.onsetChunks = 0;
      }

      return {
        shouldForward: false,
        preBufferToFlush: [],
        isSpeaking: false,
        speechStarted: false,
        speechEnded: false,
        bargeInTriggered: false,
      };
    }

    // Speech gate is open: forward audio and manage natural hangover.
    if (rms >= silenceThreshold) {
      this.hangoverRemaining = HANGOVER_CHUNKS;
      return {
        shouldForward: true,
        preBufferToFlush: [],
        isSpeaking: true,
        speechStarted: false,
        speechEnded: false,
        bargeInTriggered: false,
      };
    }

    this.hangoverRemaining -= 1;
    if (this.hangoverRemaining <= 0) {
      this.isSpeaking = false;
      this.hangoverRemaining = 0;
      return {
        shouldForward: true,
        preBufferToFlush: [],
        isSpeaking: false,
        speechStarted: false,
        speechEnded: true,
        bargeInTriggered: false,
      };
    }

    return {
      shouldForward: true,
      preBufferToFlush: [],
      isSpeaking: true,
      speechStarted: false,
      speechEnded: false,
      bargeInTriggered: false,
    };
  }
}
