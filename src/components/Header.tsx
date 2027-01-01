import {
  Activity,
  HeartHandshake,
  KeyRound,
  Moon,
  SlidersHorizontal,
  Sun,
  Wind,
} from 'lucide-react';
import type { ModelLoadProgress, ThemeMode } from '../types';

interface HeaderProps {
  theme: ThemeMode;
  hasApiKey: boolean;
  providerLabel: string;
  asrProgress: ModelLoadProgress;
  ttsProgress: ModelLoadProgress;
  showTelemetry: boolean;
  onToggleTheme: () => void;
  onToggleTelemetry: () => void;
  onOpenApiKey: () => void;
  onOpenWellness: () => void;
  onOpenCrisis: () => void;
  onOpenSettings: () => void;
}

export function Header({
  theme,
  hasApiKey,
  providerLabel,
  asrProgress,
  ttsProgress,
  showTelemetry,
  onToggleTheme,
  onToggleTelemetry,
  onOpenApiKey,
  onOpenWellness,
  onOpenCrisis,
  onOpenSettings,
}: HeaderProps) {
  const statusDot = (stage: ModelLoadProgress['stage']) => {
    if (stage === 'ready') return 'bg-emerald-400';
    if (stage === 'downloading' || stage === 'loading')
      return 'bg-amber-300 animate-pulse';
    if (stage === 'error') return 'bg-rose-400';
    return 'bg-slate-400/60';
  };

  return (
    <header className="glass-panel sticky top-0 z-20 flex flex-wrap items-center justify-between gap-3 border-x-0 border-t-0 px-4 py-3 sm:px-6">
      <div className="flex items-center gap-3">
        <div className="relative flex h-9 w-9 items-center justify-center rounded-xl bg-gradient-to-br from-teal-300 via-emerald-300 to-sky-400 shadow-sm">
          <div className="h-4 w-4 rounded-full bg-white/80 blur-[1px]" />
        </div>
        <div>
          <h1 className="font-display text-xl leading-none font-medium tracking-tight text-[var(--text-primary)]">
            Ravisha
          </h1>
          <p className="mt-0.5 text-[11px] font-medium tracking-wide text-[var(--text-muted)]">
            Local Voice Sanctuary
          </p>
        </div>

        <div className="ml-2 hidden items-center gap-1.5 lg:flex">
          <span
            className="inline-flex items-center gap-1.5 rounded-full border border-[var(--border-subtle)] bg-[var(--bg-elevated)] px-2.5 py-1 text-[11px] font-medium text-[var(--text-secondary)]"
            title={asrProgress.label}
          >
            <span className={`h-1.5 w-1.5 rounded-full ${statusDot(asrProgress.stage)}`} />
            TinyASR
          </span>
          <span
            className="inline-flex items-center gap-1.5 rounded-full border border-[var(--border-subtle)] bg-[var(--bg-elevated)] px-2.5 py-1 text-[11px] font-medium text-[var(--text-secondary)]"
            title={ttsProgress.label}
          >
            <span className={`h-1.5 w-1.5 rounded-full ${statusDot(ttsProgress.stage)}`} />
            Kokoro-82M{ttsProgress.backend ? ` · ${ttsProgress.backend.toUpperCase()}` : ''}
          </span>
        </div>
      </div>

      <div className="flex items-center gap-1.5 sm:gap-2">
        <button
          type="button"
          onClick={onOpenApiKey}
          className={`inline-flex cursor-pointer items-center gap-1.5 rounded-full border px-3 py-1.5 text-xs font-medium transition ${
            hasApiKey
              ? 'border-[var(--border-strong)] bg-[var(--accent-soft)] text-[var(--accent)] hover:opacity-90'
              : 'border-amber-400/40 bg-amber-400/12 text-amber-300 hover:bg-amber-400/20'
          }`}
          title="Configure BYOK AI Brain API key"
        >
          <KeyRound className="h-3.5 w-3.5" />
          <span className="hidden sm:inline">
            {hasApiKey ? providerLabel : 'Add AI Key'}
          </span>
        </button>

        <button
          type="button"
          onClick={onOpenWellness}
          className="inline-flex cursor-pointer items-center gap-1.5 rounded-full border border-[var(--border-subtle)] bg-[var(--bg-elevated)] px-3 py-1.5 text-xs font-medium text-[var(--text-secondary)] transition hover:border-[var(--border-strong)] hover:text-[var(--text-primary)]"
          title="Breathing & Grounding Toolkit"
        >
          <Wind className="h-3.5 w-3.5" />
          <span className="hidden md:inline">Breathe</span>
        </button>

        <button
          type="button"
          onClick={onOpenCrisis}
          className="inline-flex cursor-pointer items-center gap-1.5 rounded-full border border-[var(--danger-border)] bg-[var(--danger-bg)] px-3 py-1.5 text-xs font-medium text-[var(--danger-text)] transition hover:opacity-90"
          title="Immediate Crisis Helplines"
        >
          <HeartHandshake className="h-3.5 w-3.5" />
          <span className="hidden sm:inline">Help Now</span>
        </button>

        <button
          type="button"
          onClick={onToggleTelemetry}
          className={`inline-flex h-8 w-8 cursor-pointer items-center justify-center rounded-full border transition ${
            showTelemetry
              ? 'border-[var(--border-strong)] bg-[var(--accent-soft)] text-[var(--accent)]'
              : 'border-[var(--border-subtle)] bg-[var(--bg-elevated)] text-[var(--text-secondary)] hover:text-[var(--text-primary)]'
          }`}
          title="Toggle pipeline telemetry"
          aria-label="Toggle pipeline telemetry"
        >
          <Activity className="h-3.5 w-3.5" />
        </button>

        <button
          type="button"
          onClick={onToggleTheme}
          className="inline-flex h-8 w-8 cursor-pointer items-center justify-center rounded-full border border-[var(--border-subtle)] bg-[var(--bg-elevated)] text-[var(--text-secondary)] transition hover:border-[var(--border-strong)] hover:text-[var(--text-primary)]"
          title={theme === 'evening' ? 'Switch to Morning theme' : 'Switch to Evening theme'}
          aria-label="Toggle color theme"
        >
          {theme === 'evening' ? (
            <Sun className="h-3.5 w-3.5" />
          ) : (
            <Moon className="h-3.5 w-3.5" />
          )}
        </button>

        <button
          type="button"
          onClick={onOpenSettings}
          className="inline-flex h-8 w-8 cursor-pointer items-center justify-center rounded-full border border-[var(--border-subtle)] bg-[var(--bg-elevated)] text-[var(--text-secondary)] transition hover:border-[var(--border-strong)] hover:text-[var(--text-primary)]"
          title="Voice & Pipeline Settings"
          aria-label="Open settings"
        >
          <SlidersHorizontal className="h-3.5 w-3.5" />
        </button>
      </div>
    </header>
  );
}
