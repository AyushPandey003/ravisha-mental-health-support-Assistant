import { describe, expect, it } from 'vitest';
import { detectPitchHz, normalizePitchRatio } from '../audio/pitchDetector';

function makeSine(freqHz: number, length = 640, sampleRate = 16000, amp = 0.5): Float32Array {
  const out = new Float32Array(length);
  for (let i = 0; i < length; i++) {
    out[i] = Math.sin((2 * Math.PI * freqHz * i) / sampleRate) * amp;
  }
  return out;
}

describe('pitchDetector', () => {
  it('estimates vocal pitch accurately for 120 Hz, 220 Hz, and 330 Hz sine waves', () => {
    const p120 = detectPitchHz(makeSine(120), 16000);
    const p220 = detectPitchHz(makeSine(220), 16000);
    const p330 = detectPitchHz(makeSine(330), 16000);

    expect(p120).not.toBeNull();
    expect(p220).not.toBeNull();
    expect(p330).not.toBeNull();
    expect(Math.abs((p120 ?? 0) - 120)).toBeLessThanOrEqual(6);
    expect(Math.abs((p220 ?? 0) - 220)).toBeLessThanOrEqual(6);
    expect(Math.abs((p330 ?? 0) - 330)).toBeLessThanOrEqual(6);
  });

  it('returns null for silence and very quiet background hum', () => {
    expect(detectPitchHz(new Float32Array(640), 16000)).toBeNull();
    expect(detectPitchHz(makeSine(180, 640, 16000, 0.002), 16000)).toBeNull();
  });

  it('maps pitch ratios monotonically on a log scale', () => {
    expect(normalizePitchRatio(null)).toBe(0);
    const rLow = normalizePitchRatio(120);
    const rMid = normalizePitchRatio(220);
    const rHigh = normalizePitchRatio(330);
    expect(rLow).toBeGreaterThan(0);
    expect(rLow).toBeLessThan(rMid);
    expect(rMid).toBeLessThan(rHigh);
    expect(rHigh).toBeLessThanOrEqual(1);
  });
});
