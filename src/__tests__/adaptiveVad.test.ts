import { describe, expect, it } from 'vitest';
import { AdaptiveVad } from '../audio/vad';

function frameWithRms(rms: number, length = 640): Float32Array {
  const out = new Float32Array(length);
  out.fill(rms);
  return out;
}

describe('AdaptiveVad', () => {
  it('ignores quiet room hum and transient single-frame clicks', () => {
    const vad = new AdaptiveVad();

    // Steady low ambient hum stays gated closed.
    for (let i = 0; i < 15; i++) {
      const res = vad.process(frameWithRms(0.005), {
        rms: 0.005,
        pitchHz: null,
        aiActive: false,
        bargeInEnabled: false,
      });
      expect(res.shouldForward).toBe(false);
      expect(res.isSpeaking).toBe(false);
    }

    // Single brief click/tap does not open the speech gate.
    const clickRes = vad.process(frameWithRms(0.08), {
      rms: 0.08,
      pitchHz: null,
      aiActive: false,
      bargeInEnabled: false,
    });
    expect(clickRes.shouldForward).toBe(false);
    expect(clickRes.speechStarted).toBe(false);

    // Returns to silence immediately -> stays closed.
    const backSilent = vad.process(frameWithRms(0.004), {
      rms: 0.004,
      pitchHz: null,
      aiActive: false,
      bargeInEnabled: false,
    });
    expect(backSilent.shouldForward).toBe(false);
  });

  it('opens on sustained speech with pre-speech frames and closes after hangover', () => {
    const vad = new AdaptiveVad();

    // Two quiet frames buffered before speech onset.
    vad.process(frameWithRms(0.006), {
      rms: 0.006,
      pitchHz: null,
      aiActive: false,
      bargeInEnabled: false,
    });
    vad.process(frameWithRms(0.006), {
      rms: 0.006,
      pitchHz: null,
      aiActive: false,
      bargeInEnabled: false,
    });

    // 3 consecutive speech frames trigger onset and flush pre-buffer.
    let onsetRes = vad.process(frameWithRms(0.06), {
      rms: 0.06,
      pitchHz: 180,
      aiActive: false,
      bargeInEnabled: false,
    });
    expect(onsetRes.speechStarted).toBe(false);

    onsetRes = vad.process(frameWithRms(0.06), {
      rms: 0.06,
      pitchHz: 180,
      aiActive: false,
      bargeInEnabled: false,
    });
    expect(onsetRes.speechStarted).toBe(false);

    onsetRes = vad.process(frameWithRms(0.06), {
      rms: 0.06,
      pitchHz: 180,
      aiActive: false,
      bargeInEnabled: false,
    });
    expect(onsetRes.speechStarted).toBe(true);
    expect(onsetRes.shouldForward).toBe(true);
    expect(onsetRes.preBufferToFlush.length).toBeGreaterThanOrEqual(2);

    // Brief 4-frame pause stays open inside hangover window.
    for (let i = 0; i < 4; i++) {
      const pauseRes = vad.process(frameWithRms(0.004), {
        rms: 0.004,
        pitchHz: null,
        aiActive: false,
        bargeInEnabled: false,
      });
      expect(pauseRes.isSpeaking).toBe(true);
      expect(pauseRes.speechEnded).toBe(false);
    }

    // Prolonged silence eventually closes the gate cleanly.
    let closed = false;
    for (let i = 0; i < 20; i++) {
      const endRes = vad.process(frameWithRms(0.004), {
        rms: 0.004,
        pitchHz: null,
        aiActive: false,
        bargeInEnabled: false,
      });
      if (endRes.speechEnded) {
        closed = true;
        break;
      }
    }
    expect(closed).toBe(true);
    expect(vad.getIsSpeaking()).toBe(false);
  });

  it('never interrupts AI playback on small disturbances or when barge-in is disabled', () => {
    const vad = new AdaptiveVad();

    // Barge-in disabled: even loud voiced speech does nothing.
    for (let i = 0; i < 25; i++) {
      const res = vad.process(frameWithRms(0.25), {
        rms: 0.25,
        pitchHz: 200,
        aiActive: true,
        bargeInEnabled: false,
      });
      expect(res.shouldForward).toBe(false);
      expect(res.bargeInTriggered).toBe(false);
    }

    // Barge-in enabled: unvoiced loud noise (desk bump/cough) does not trigger.
    for (let i = 0; i < 25; i++) {
      const res = vad.process(frameWithRms(0.2), {
        rms: 0.2,
        pitchHz: null,
        aiActive: true,
        bargeInEnabled: true,
      });
      expect(res.bargeInTriggered).toBe(false);
    }

    // Barge-in enabled: small voiced sound below threshold does not trigger.
    for (let i = 0; i < 25; i++) {
      const res = vad.process(frameWithRms(0.06), {
        rms: 0.06,
        pitchHz: 190,
        aiActive: true,
        bargeInEnabled: true,
      });
      expect(res.bargeInTriggered).toBe(false);
    }

    // Barge-in enabled: sustained loud voiced speech (~600 ms) triggers exactly once.
    let triggeredAt = -1;
    for (let i = 0; i < 20; i++) {
      const res = vad.process(frameWithRms(0.22), {
        rms: 0.22,
        pitchHz: 190,
        aiActive: true,
        bargeInEnabled: true,
      });
      if (res.bargeInTriggered) {
        triggeredAt = i;
        break;
      }
    }
    expect(triggeredAt).toBe(14);
  });
});
