import { useEffect, useRef } from 'react';
import type { PipelineState, ThemeMode } from '../types';

interface VoiceOrbProps {
  state: PipelineState;
  theme: ThemeMode;
  micLevelRef: React.MutableRefObject<number>;
  getAiLevel: () => number;
  loadProgress: number;
  onClick: () => void;
  ariaLabel: string;
}

export function VoiceOrb({
  state,
  theme,
  micLevelRef,
  getAiLevel,
  loadProgress,
  onClick,
  ariaLabel,
}: VoiceOrbProps) {
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const stateRef = useRef(state);
  const themeRef = useRef(theme);
  const progressRef = useRef(loadProgress);

  useEffect(() => {
    stateRef.current = state;
  }, [state]);
  useEffect(() => {
    themeRef.current = theme;
  }, [theme]);
  useEffect(() => {
    progressRef.current = loadProgress;
  }, [loadProgress]);

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const ctx = canvas.getContext('2d');
    if (!ctx) return;

    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    const size = 280;
    canvas.width = size * dpr;
    canvas.height = size * dpr;
    ctx.scale(dpr, dpr);

    let rafId = 0;
    let smoothedLevel = 0;

    const render = (timeMs: number) => {
      const t = timeMs * 0.001;
      const curState = stateRef.current;
      const isEvening = themeRef.current === 'evening';

      let targetLevel = 0;
      if (curState === 'listening') targetLevel = micLevelRef.current;
      else if (curState === 'speaking') targetLevel = getAiLevel();
      else if (curState === 'thinking' || curState === 'transcribing') {
        targetLevel = 0.28 + Math.sin(t * 3.2) * 0.12;
      }
      smoothedLevel += (targetLevel - smoothedLevel) * 0.16;

      ctx.clearRect(0, 0, size, size);
      const cx = size / 2;
      const cy = size / 2;

      // Calm breathing cycle
      const breath = Math.sin(t * (curState === 'thinking' ? 2.6 : 1.15)) * 4;
      const baseRadius = 74 + breath + smoothedLevel * 22;

      // Outer color palette based on pipeline state
      let c1 = '#5eead4';
      let c2 = '#60a5fa';
      let c3 = '#a78bfa';

      if (curState === 'speaking') {
        c1 = '#6ee7b7';
        c2 = '#34d399';
        c3 = '#38bdf8';
      } else if (curState === 'listening') {
        c1 = '#5eead4';
        c2 = '#2dd4bf';
        c3 = '#818cf8';
      } else if (curState === 'thinking' || curState === 'transcribing') {
        c1 = '#c4b5fd';
        c2 = '#60a5fa';
        c3 = '#5eead4';
      } else if (curState === 'error') {
        c1 = '#fda4af';
        c2 = '#fb7185';
        c3 = '#f43f5e';
      } else if (curState === 'loading') {
        c1 = '#99f6e4';
        c2 = '#93c5fd';
        c3 = '#5eead4';
      }

      // Soft ambient halo
      const halo = ctx.createRadialGradient(
        cx,
        cy,
        baseRadius * 0.35,
        cx,
        cy,
        baseRadius + 56,
      );
      halo.addColorStop(0, `${c1}${isEvening ? '38' : '40'}`);
      halo.addColorStop(0.55, `${c2}${isEvening ? '1a' : '22'}`);
      halo.addColorStop(1, 'transparent');
      ctx.beginPath();
      ctx.arc(cx, cy, baseRadius + 56, 0, Math.PI * 2);
      ctx.fillStyle = halo;
      ctx.fill();

      // Subtle concentric echo rings when active
      if (curState === 'listening' || curState === 'speaking') {
        for (let r = 0; r < 2; r++) {
          const phase = ((t * 0.55 + r * 0.5) % 1);
          const ringRadius = baseRadius + 8 + phase * (38 + smoothedLevel * 20);
          ctx.beginPath();
          ctx.arc(cx, cy, ringRadius, 0, Math.PI * 2);
          ctx.strokeStyle = `${c1}${Math.round((1 - phase) * 90)
            .toString(16)
            .padStart(2, '0')}`;
          ctx.lineWidth = 1.5;
          ctx.stroke();
        }
      }

      // Organic liquid-breathing orb silhouette
      ctx.save();
      ctx.beginPath();
      const segments = 96;
      const wobbleAmp =
        curState === 'idle'
          ? 2.2
          : curState === 'thinking' || curState === 'transcribing'
            ? 5.2
            : 3.5 + smoothedLevel * 12;

      for (let i = 0; i <= segments; i++) {
        const angle = (i / segments) * Math.PI * 2;
        const w1 = Math.sin(angle * 3 + t * 1.8) * wobbleAmp;
        const w2 = Math.cos(angle * 5 - t * 1.3) * (wobbleAmp * 0.45);
        const rad = baseRadius + w1 + w2;
        const x = cx + Math.cos(angle) * rad;
        const y = cy + Math.sin(angle) * rad;
        if (i === 0) ctx.moveTo(x, y);
        else ctx.lineTo(x, y);
      }
      ctx.closePath();

      const grad = ctx.createRadialGradient(
        cx - baseRadius * 0.28 + Math.sin(t * 0.9) * 10,
        cy - baseRadius * 0.32 + Math.cos(t * 0.7) * 10,
        10,
        cx,
        cy,
        baseRadius + 16,
      );
      grad.addColorStop(0, isEvening ? '#e6fffb' : '#ffffff');
      grad.addColorStop(0.28, c1);
      grad.addColorStop(0.68, c2);
      grad.addColorStop(1, c3);
      ctx.fillStyle = grad;
      ctx.fill();

      // Inner translucent glass sheen
      ctx.strokeStyle = isEvening
        ? 'rgba(255, 255, 255, 0.24)'
        : 'rgba(255, 255, 255, 0.55)';
      ctx.lineWidth = 1.5;
      ctx.stroke();
      ctx.restore();

      // Circular download progress ring while fetching TinyASR / Kokoro models
      if (curState === 'loading') {
        const pct = Math.max(0.05, Math.min(1, progressRef.current / 100));
        ctx.beginPath();
        ctx.arc(cx, cy, baseRadius + 16, 0, Math.PI * 2);
        ctx.strokeStyle = isEvening
          ? 'rgba(255, 255, 255, 0.12)'
          : 'rgba(15, 23, 42, 0.12)';
        ctx.lineWidth = 3;
        ctx.stroke();

        ctx.beginPath();
        ctx.arc(
          cx,
          cy,
          baseRadius + 16,
          -Math.PI / 2,
          -Math.PI / 2 + pct * Math.PI * 2,
        );
        ctx.strokeStyle = c1;
        ctx.lineCap = 'round';
        ctx.lineWidth = 3.5;
        ctx.stroke();
      }

      rafId = requestAnimationFrame(render);
    };

    rafId = requestAnimationFrame(render);
    return () => cancelAnimationFrame(rafId);
  }, [getAiLevel, micLevelRef]);

  return (
    <button
      type="button"
      onClick={onClick}
      aria-label={ariaLabel}
      className="group relative flex h-[280px] w-[280px] cursor-pointer items-center justify-center rounded-full outline-none transition-transform duration-300 hover:scale-[1.02] focus-visible:ring-2 focus-visible:ring-[var(--accent)] focus-visible:ring-offset-4 focus-visible:ring-offset-[var(--bg-deep)] active:scale-[0.98]"
    >
      <canvas
        ref={canvasRef}
        className="h-[280px] w-[280px] pointer-events-none"
      />
      <span className="pointer-events-none sr-only">{ariaLabel}</span>
    </button>
  );
}
