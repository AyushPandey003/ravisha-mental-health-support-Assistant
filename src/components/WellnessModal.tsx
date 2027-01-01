import { CheckCircle2, Pause, Play, RotateCcw, Wind, X } from 'lucide-react';
import { useEffect, useState } from 'react';

interface WellnessModalProps {
  open: boolean;
  onClose: () => void;
}

type PatternId = '478' | 'box';

interface BreathPhase {
  label: string;
  seconds: number;
  scale: number;
}

const PATTERNS: Record<PatternId, { title: string; subtitle: string; phases: BreathPhase[] }> = {
  '478': {
    title: '4-7-8 Relaxing Breath',
    subtitle: 'Calms your nervous system for anxiety relief or sleep.',
    phases: [
      { label: 'Breathe in gently', seconds: 4, scale: 1.25 },
      { label: 'Hold softly', seconds: 7, scale: 1.25 },
      { label: 'Exhale slowly', seconds: 8, scale: 0.78 },
    ],
  },
  box: {
    title: '4-4-4-4 Box Breathing',
    subtitle: 'Steadies racing thoughts and restores quiet focus.',
    phases: [
      { label: 'Inhale', seconds: 4, scale: 1.22 },
      { label: 'Hold', seconds: 4, scale: 1.22 },
      { label: 'Exhale', seconds: 4, scale: 0.8 },
      { label: 'Rest empty', seconds: 4, scale: 0.8 },
    ],
  },
};

const GROUNDING_STEPS = [
  { count: 5, sense: 'See', prompt: 'Notice 5 quiet things you can see around you.' },
  { count: 4, sense: 'Touch', prompt: 'Feel 4 textures against your hands or feet.' },
  { count: 3, sense: 'Hear', prompt: 'Listen for 3 gentle sounds nearby or far away.' },
  { count: 2, sense: 'Smell', prompt: 'Notice 2 subtle scents in the air right now.' },
  { count: 1, sense: 'Taste', prompt: 'Notice 1 taste, or take a slow sip of water.' },
];

export function WellnessModal({ open, onClose }: WellnessModalProps) {
  const [tab, setTab] = useState<'breath' | 'ground'>('breath');
  const [pattern, setPattern] = useState<PatternId>('478');
  const [running, setRunning] = useState(false);
  const [phaseIdx, setPhaseIdx] = useState(0);
  const [secondsLeft, setSecondsLeft] = useState(PATTERNS['478'].phases[0].seconds);
  const [checkedSteps, setCheckedSteps] = useState<number[]>([]);

  useEffect(() => {
    if (!open) {
      setRunning(false);
    }
  }, [open]);

  useEffect(() => {
    if (!running) return;
    const phases = PATTERNS[pattern].phases;
    const timer = window.setInterval(() => {
      setSecondsLeft((prev) => {
        if (prev > 1) return prev - 1;
        const nextIdx = (phaseIdx + 1) % phases.length;
        setPhaseIdx(nextIdx);
        return phases[nextIdx].seconds;
      });
    }, 1000);
    return () => window.clearInterval(timer);
  }, [running, phaseIdx, pattern]);

  if (!open) return null;

  const currentPhase = PATTERNS[pattern].phases[phaseIdx];

  const selectPattern = (next: PatternId) => {
    setPattern(next);
    setRunning(false);
    setPhaseIdx(0);
    setSecondsLeft(PATTERNS[next].phases[0].seconds);
  };

  const toggleStep = (count: number) => {
    setCheckedSteps((prev) =>
      prev.includes(count) ? prev.filter((c) => c !== count) : [...prev, count],
    );
  };

  return (
    <div
      className="fixed inset-0 z-50 flex items-center justify-center bg-black/60 p-4 backdrop-blur-sm"
      onClick={onClose}
    >
      <div
        className="glass-strong soft-scroll max-h-[88vh] w-full max-w-lg overflow-y-auto rounded-3xl p-6"
        onClick={(e) => e.stopPropagation()}
        role="dialog"
        aria-modal="true"
        aria-labelledby="wellness-title"
      >
        <div className="flex items-start justify-between gap-4">
          <div className="flex items-center gap-3">
            <div className="flex h-10 w-10 items-center justify-center rounded-2xl border border-[var(--border-strong)] bg-[var(--accent-soft)] text-[var(--accent)]">
              <Wind className="h-5 w-5" />
            </div>
            <div>
              <h2
                id="wellness-title"
                className="font-display text-xl font-medium text-[var(--text-primary)]"
              >
                Grounding Toolkit
              </h2>
              <p className="text-xs text-[var(--text-muted)]">
                Take two quiet minutes whenever things feel heavy.
              </p>
            </div>
          </div>
          <button
            type="button"
            onClick={onClose}
            className="cursor-pointer rounded-full p-1.5 text-[var(--text-muted)] transition hover:bg-[var(--bg-elevated)] hover:text-[var(--text-primary)]"
            aria-label="Close"
          >
            <X className="h-4 w-4" />
          </button>
        </div>

        <div className="mt-5 grid grid-cols-2 gap-1.5 rounded-2xl bg-[var(--bg-elevated)] p-1">
          <button
            type="button"
            onClick={() => setTab('breath')}
            className={`cursor-pointer rounded-xl py-2 text-xs font-semibold transition ${
              tab === 'breath'
                ? 'bg-[var(--accent)] text-slate-950'
                : 'text-[var(--text-secondary)] hover:text-[var(--text-primary)]'
            }`}
          >
            Guided Breathing
          </button>
          <button
            type="button"
            onClick={() => setTab('ground')}
            className={`cursor-pointer rounded-xl py-2 text-xs font-semibold transition ${
              tab === 'ground'
                ? 'bg-[var(--accent)] text-slate-950'
                : 'text-[var(--text-secondary)] hover:text-[var(--text-primary)]'
            }`}
          >
            5-4-3-2-1 Grounding
          </button>
        </div>

        {tab === 'breath' ? (
          <div className="mt-5 flex flex-col items-center">
            <div className="flex gap-2">
              {(['478', 'box'] as const).map((id) => (
                <button
                  key={id}
                  type="button"
                  onClick={() => selectPattern(id)}
                  className={`cursor-pointer rounded-full border px-3 py-1 text-xs font-medium transition ${
                    pattern === id
                      ? 'border-[var(--border-strong)] bg-[var(--accent-soft)] text-[var(--accent)]'
                      : 'border-[var(--border-subtle)] text-[var(--text-secondary)]'
                  }`}
                >
                  {PATTERNS[id].title}
                </button>
              ))}
            </div>
            <p className="mt-2 text-center text-xs text-[var(--text-muted)]">
              {PATTERNS[pattern].subtitle}
            </p>

            <div className="relative my-8 flex h-44 w-44 items-center justify-center">
              <div
                className="h-32 w-32 rounded-full bg-gradient-to-br from-teal-300/75 via-emerald-300/60 to-sky-400/75 shadow-[0_0_50px_rgba(94,234,212,0.28)] transition-transform ease-in-out"
                style={{
                  transform: `scale(${running ? currentPhase.scale : 1})`,
                  transitionDuration: `${running ? currentPhase.seconds : 0.6}s`,
                }}
              />
              <div className="pointer-events-none absolute inset-0 flex flex-col items-center justify-center text-center">
                <span className="font-display text-3xl font-medium text-slate-950">
                  {secondsLeft}
                </span>
                <span className="mt-0.5 text-[11px] font-semibold tracking-wide text-slate-900/85">
                  {running ? currentPhase.label : 'Ready'}
                </span>
              </div>
            </div>

            <div className="flex items-center gap-2.5">
              <button
                type="button"
                onClick={() => setRunning((r) => !r)}
                className="inline-flex cursor-pointer items-center gap-1.5 rounded-full bg-[var(--accent)] px-5 py-2 text-xs font-semibold text-slate-950 transition hover:opacity-90"
              >
                {running ? <Pause className="h-3.5 w-3.5" /> : <Play className="h-3.5 w-3.5" />}
                {running ? 'Pause' : 'Begin Breathing'}
              </button>
              <button
                type="button"
                onClick={() => selectPattern(pattern)}
                className="inline-flex cursor-pointer items-center gap-1 rounded-full border border-[var(--border-subtle)] bg-[var(--bg-elevated)] px-3.5 py-2 text-xs font-medium text-[var(--text-secondary)] hover:text-[var(--text-primary)]"
              >
                <RotateCcw className="h-3.5 w-3.5" />
                Reset
              </button>
            </div>
          </div>
        ) : (
          <div className="mt-5 space-y-2.5">
            {GROUNDING_STEPS.map((step) => {
              const done = checkedSteps.includes(step.count);
              return (
                <button
                  key={step.count}
                  type="button"
                  onClick={() => toggleStep(step.count)}
                  className={`flex w-full cursor-pointer items-center gap-3 rounded-2xl border p-3.5 text-left transition ${
                    done
                      ? 'border-[var(--border-strong)] bg-[var(--accent-soft)]'
                      : 'border-[var(--border-subtle)] bg-[var(--bg-elevated)] hover:border-[var(--border-strong)]/50'
                  }`}
                >
                  <div
                    className={`flex h-8 w-8 shrink-0 items-center justify-center rounded-full text-sm font-semibold ${
                      done
                        ? 'bg-[var(--accent)] text-slate-950'
                        : 'bg-white/10 text-[var(--text-primary)]'
                    }`}
                  >
                    {done ? <CheckCircle2 className="h-4 w-4" /> : step.count}
                  </div>
                  <div>
                    <div className="text-xs font-semibold text-[var(--text-primary)]">
                      {step.count} things to {step.sense}
                    </div>
                    <p className="text-[11px] text-[var(--text-secondary)]">
                      {step.prompt}
                    </p>
                  </div>
                </button>
              );
            })}
            {checkedSteps.length === GROUNDING_STEPS.length && (
              <p className="pt-2 text-center text-xs font-medium text-[var(--accent)]">
                Well done. Notice how your body feels a little steadier now.
              </p>
            )}
          </div>
        )}
      </div>
    </div>
  );
}
