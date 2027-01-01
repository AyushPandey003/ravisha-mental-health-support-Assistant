const MIN_PITCH_HZ = 75;
const MAX_PITCH_HZ = 420;
const MIN_RMS_FOR_PITCH = 0.008;
const MIN_CORRELATION = 0.42;

/**
 * Estimates the fundamental vocal pitch (Hz) from a mono PCM frame using
 * normalized autocorrelation over the human speech range (75–420 Hz).
 * Returns null for silence or unvoiced noise.
 */
export function detectPitchHz(
  samples: Float32Array,
  sampleRate = 16000,
): number | null {
  const n = samples.length;
  if (n < 256) return null;

  let mean = 0;
  for (let i = 0; i < n; i++) {
    mean += samples[i];
  }
  mean /= n;

  let energy = 0;
  const centered = new Float32Array(n);
  for (let i = 0; i < n; i++) {
    const v = samples[i] - mean;
    centered[i] = v;
    energy += v * v;
  }

  const rms = Math.sqrt(energy / n);
  if (rms < MIN_RMS_FOR_PITCH || energy === 0) {
    return null;
  }

  const minLag = Math.max(1, Math.floor(sampleRate / MAX_PITCH_HZ));
  const maxLag = Math.min(Math.floor(sampleRate / MIN_PITCH_HZ), Math.floor(n / 2));
  if (minLag >= maxLag) return null;

  // Normalized autocorrelation per candidate lag.
  const corr = new Float32Array(maxLag + 2);
  let globalMax = 0;

  for (let lag = minLag; lag <= maxLag; lag++) {
    let sum = 0;
    let normA = 0;
    let normB = 0;
    const limit = n - lag;
    for (let i = 0; i < limit; i++) {
      const a = centered[i];
      const b = centered[i + lag];
      sum += a * b;
      normA += a * a;
      normB += b * b;
    }
    const denom = Math.sqrt(normA * normB);
    const value = denom > 0 ? sum / denom : 0;
    corr[lag] = value;
    if (value > globalMax) {
      globalMax = value;
    }
  }

  if (globalMax < MIN_CORRELATION) {
    return null;
  }

  // Pick the shortest-lag local peak within 92% of globalMax to avoid sub-harmonic octave errors.
  const peakThreshold = Math.max(MIN_CORRELATION, globalMax * 0.92);
  let bestLag = -1;
  let passedDip = false;

  for (let lag = minLag; lag <= maxLag; lag++) {
    const value = corr[lag];
    if (!passedDip) {
      if (value < 0.25) {
        passedDip = true;
      }
      continue;
    }
    if (value >= peakThreshold && value >= corr[lag - 1] && value >= corr[lag + 1]) {
      bestLag = lag;
      break;
    }
  }

  if (bestLag === -1) {
    // Fallback for high frequencies where lag <= minLag stayed above the dip threshold.
    for (let lag = minLag; lag <= maxLag; lag++) {
      const value = corr[lag];
      if (value >= peakThreshold && value >= corr[lag - 1] && value >= corr[lag + 1]) {
        bestLag = lag;
        break;
      }
    }
  }

  if (bestLag === -1) {
    return null;
  }

  // Parabolic interpolation around bestLag for smoother Hz readout.
  let refinedLag = bestLag;
  if (bestLag > minLag && bestLag < maxLag) {
    const prev = corr[bestLag - 1];
    const cur = corr[bestLag];
    const next = corr[bestLag + 1];
    const denom = prev - 2 * cur + next;
    if (Math.abs(denom) > 1e-6) {
      const delta = (0.5 * (prev - next)) / denom;
      refinedLag = bestLag + Math.max(-0.5, Math.min(0.5, delta));
    }
  }

  const hz = sampleRate / refinedLag;
  if (!Number.isFinite(hz)) return null;
  return Math.round(Math.max(MIN_PITCH_HZ, Math.min(MAX_PITCH_HZ, hz)));
}

/**
 * Maps vocal pitch (75–400 Hz) logarithmically to a 0..1 ratio for smooth
 * vertical pitch indicator animation. Returns 0 when pitchHz is null.
 */
export function normalizePitchRatio(pitchHz: number | null): number {
  if (pitchHz === null || !Number.isFinite(pitchHz)) return 0;
  const clamped = Math.max(75, Math.min(400, pitchHz));
  const minLog = Math.log2(75);
  const maxLog = Math.log2(400);
  return Math.max(0, Math.min(1, (Math.log2(clamped) - minLog) / (maxLog - minLog)));
}
