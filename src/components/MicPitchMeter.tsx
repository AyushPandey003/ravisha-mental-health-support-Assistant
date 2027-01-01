import { useEffect, useRef, useState } from 'react';
import { normalizePitchRatio } from '../audio/pitchDetector';
import type { ThemeMode } from '../types';

interface MicPitchMeterProps {
  active: boolean;
  theme: ThemeMode;
  micLevelRef: React.MutableRefObject<number>;
  micPitchRef: React.MutableRefObject<number | null>;
  getMicBars: (count: number) => number[];
}

const BAR_COUNT = 21;
const CANVAS_W = 228;
const CANVAS_H = 38;
const HISTORY_LEN = 36;

export function MicPitchMeter({
  active,
  theme,
  micLevelRef,
  micPitchRef,
  getMicBars,
}: MicPitchMeterProps) {
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const [pitchLabel, setPitchLabel] = useState<string>('Mic off');
  const [isVoiced, setIsVoiced] = useState(false);

  const activeRef = useRef(active);
  const themeRef = useRef(theme);
  useEffect(() => {
    activeRef.current = active;
    if (!active) {
      setPitchLabel('Mic off');
      setIsVoiced(false);
    }
  }, [active]);
  useEffect(() => {
    themeRef.current = theme;
  }, [theme]);

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const ctx = canvas.getContext('2d');
    if (!ctx) return;

    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    canvas.width = CANVAS_W * dpr;
    canvas.height = CANVAS_H * dpr;
    ctx.scale(dpr, dpr);

    const bars = new Float32Array(BAR_COUNT);
    const pitchHistory = new Float32Array(HISTORY_LEN);
    let smoothedPitch = 0;
    let smoothedLevel = 0;
    let lastLabelUpdate = 0;
    let rafId = 0;

    const render = (now: number) => {
      const isLive = activeRef.current;
      const isEvening = themeRef.current === 'evening';
      const level = isLive ? micLevelRef.current : 0;
      const pitchHz = isLive ? micPitchRef.current : null;
      const pitchRatio = normalizePitchRatio(pitchHz);

      smoothedLevel += (level - smoothedLevel) * 0.25;
      if (pitchHz !== null) {
        smoothedPitch += (pitchRatio - smoothedPitch) * 0.28;
      } else {
        smoothedPitch *= 0.9;
      }

      // Shift pitch contour history left and append newest normalized pitch.
      pitchHistory.copyWithin(0, 1);
      pitchHistory[HISTORY_LEN - 1] = pitchHz !== null ? smoothedPitch : -1;

      const rawBars = isLive ? getMicBars(BAR_COUNT) : [];
      const centerIdx = (BAR_COUNT - 1) / 2;

      for (let i = 0; i < BAR_COUNT; i++) {
        // Mirror around center slightly so speech reads like a balanced voice wave.
        const distFromCenter = Math.abs(i - centerIdx) / centerIdx;
        const binIdx = Math.min(
          rawBars.length - 1,
          Math.floor(distFromCenter * rawBars.length),
        );
        const freqEnergy = rawBars.length > 0 ? rawBars[binIdx] : 0;
        const pitchLift =
          pitchHz !== null ? (0.28 + smoothedPitch * 0.55) * (1 - distFromCenter * 0.55) : 0;
        const target = isLive
          ? Math.min(1, Math.max(freqEnergy * 1.15, smoothedLevel * (1 - distFromCenter * 0.55), pitchLift * smoothedLevel * 2.2))
          : 0.04;
        const smoothing = target > bars[i] ? 0.36 : 0.18;
        bars[i] += (target - bars[i]) * smoothing;
      }

      ctx.clearRect(0, 0, CANVAS_W, CANVAS_H);

      // Subtle center baseline.
      const cy = CANVAS_H / 2;
      ctx.beginPath();
      ctx.moveTo(4, cy);
      ctx.lineTo(CANVAS_W - 4, cy);
      ctx.strokeStyle = isEvening
        ? 'rgba(148, 163, 184, 0.18)'
        : 'rgba(15, 23, 42, 0.12)';
      ctx.lineWidth = 1;
      ctx.stroke();

      // Up/down symmetric voice bars.
      const gap = 3;
      const totalWidth = CANVAS_W - 12;
      const barW = (totalWidth - gap * (BAR_COUNT - 1)) / BAR_COUNT;

      const barGrad = ctx.createLinearGradient(0, 4, 0, CANVAS_H - 4);
      barGrad.addColorStop(0, isEvening ? '#a7f3d0' : '#0f766e');
      barGrad.addColorStop(0.5, isEvening ? '#5eead4' : '#0d9488');
      barGrad.addColorStop(1, isEvening ? '#60a5fa' : '#0284c7');

      for (let i = 0; i < BAR_COUNT; i++) {
        const amp = Math.max(0.08, bars[i]);
        const h = Math.min(CANVAS_H - 6, amp * (CANVAS_H - 6));
        const x = 6 + i * (barW + gap);
        const y = cy - h / 2;
        ctx.fillStyle = isLive
          ? barGrad
          : isEvening
            ? 'rgba(148, 163, 184, 0.25)'
            : 'rgba(15, 23, 42, 0.16)';
        ctx.beginPath();
        ctx.roundRect(x, y, barW, h, barW / 2);
        ctx.fill();
      }

      // Live pitch contour line rising/falling with vocal fundamental frequency.
      if (isLive) {
        ctx.beginPath();
        let drawing = false;
        for (let i = 0; i < HISTORY_LEN; i++) {
          const val = pitchHistory[i];
          if (val < 0) {
            drawing = false;
            continue;
          }
          const x = 6 + (i / (HISTORY_LEN - 1)) * (CANVAS_W - 12);
          const y = CANVAS_H - 5 - val * (CANVAS_H - 10);
          if (!drawing) {
            ctx.moveTo(x, y);
            drawing = true;
          } else {
            ctx.lineTo(x, y);
          }
        }
        ctx.strokeStyle = isEvening
          ? 'rgba(255, 255, 255, 0.72)'
          : 'rgba(15, 118, 110, 0.8)';
        ctx.lineWidth = 1.6;
        ctx.lineCap = 'round';
        ctx.lineJoin = 'round';
        ctx.stroke();

        // Moving dot showing current pitch height.
        if (pitchHz !== null) {
          const dotY = CANVAS_H - 5 - smoothedPitch * (CANVAS_H - 10);
          ctx.beginPath();
          ctx.arc(CANVAS_W - 6, dotY, 3, 0, Math.PI * 2);
          ctx.fillStyle = isEvening ? '#e6fffb' : '#0f766e';
          ctx.fill();
        }
      }

      // Throttle React text update to ~6 Hz to avoid unnecessary re-renders.
      if (now - lastLabelUpdate > 160) {
        lastLabelUpdate = now;
        if (!isLive) {
          setPitchLabel('Mic off');
          setIsVoiced(false);
        } else if (pitchHz !== null) {
          setPitchLabel(`${pitchHz} Hz`);
          setIsVoiced(true);
        } else if (level > 0.14) {
          setPitchLabel('Hearing…');
          setIsVoiced(true);
        } else {
          setPitchLabel('Listening');
          setIsVoiced(false);
        }
      }

      rafId = requestAnimationFrame(render);
    };

    rafId = requestAnimationFrame(render);
    return () => cancelAnimationFrame(rafId);
  }, [getMicBars, micLevelRef, micPitchRef]);

  return (
    <div
      className={`mt-1 inline-flex items-center gap-3 rounded-full border px-3.5 py-1.5 transition-colors ${
        active
          ? isVoiced
            ? 'border-[var(--border-strong)] bg-[var(--accent-soft)]'
            : 'border-[var(--border-subtle)] bg-[var(--bg-elevated)]'
          : 'border-[var(--border-subtle)] bg-[var(--bg-elevated)] opacity-60'
      }`}
      aria-label="Microphone pitch and volume meter"
    >
      <canvas
        ref={canvasRef}
        className="h-[38px] w-[228px] shrink-0"
      />
      <div className="flex min-w-[66px] items-center justify-end gap-1.5 text-[11px] font-medium">
        <span
          className={`h-1.5 w-1.5 rounded-full transition-colors ${
            active
              ? isVoiced
                ? 'bg-[var(--accent)]'
                : 'bg-emerald-400/60'
              : 'bg-slate-400/50'
          }`}
        />
        <span
          className={`font-mono ${
            active && isVoiced
              ? 'text-[var(--text-primary)]'
              : 'text-[var(--text-muted)]'
          }`}
        >
          {pitchLabel}
        </span>
      </div>
    </div>
  );
}
