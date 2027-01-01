import { Cpu, Gauge, Mic, Volume2 } from 'lucide-react';
import type { ModelLoadProgress, PipelineMetrics } from '../types';

interface TelemetryBarProps {
  metrics: PipelineMetrics;
  asrProgress: ModelLoadProgress;
  ttsProgress: ModelLoadProgress;
}

function fmtMs(value: number | null): string {
  if (value === null) return '—';
  return `${value} ms`;
}

export function TelemetryBar({
  metrics,
  asrProgress,
  ttsProgress,
}: TelemetryBarProps) {
  return (
    <div className="glass-panel flex flex-wrap items-center justify-center gap-x-5 gap-y-2 rounded-2xl px-4 py-2 text-[11px] text-[var(--text-secondary)]">
      <div className="inline-flex items-center gap-1.5">
        <Mic className="h-3.5 w-3.5 text-[var(--accent)]" />
        <span className="text-[var(--text-muted)]">ASR:</span>
        <span className="font-medium text-[var(--text-primary)]">
          {metrics.asrEngine ??
            (asrProgress.stage === 'downloading'
              ? `${asrProgress.progress}%`
              : 'TinyASR WASM')}
        </span>
      </div>

      <div className="inline-flex items-center gap-1.5">
        <Volume2 className="h-3.5 w-3.5 text-[var(--accent)]" />
        <span className="text-[var(--text-muted)]">TTS:</span>
        <span className="font-medium text-[var(--text-primary)]">
          {metrics.ttsDevice
            ? `Kokoro-82M (${metrics.ttsDevice.toUpperCase()})`
            : ttsProgress.stage === 'downloading'
              ? `${ttsProgress.progress}%`
              : 'Kokoro-82M'}
        </span>
      </div>

      <div className="inline-flex items-center gap-1.5">
        <Cpu className="h-3.5 w-3.5 text-sky-400" />
        <span className="text-[var(--text-muted)]">Finalize:</span>
        <span className="font-mono text-[var(--text-primary)]">
          {fmtMs(metrics.asrFinalizeMs)}
        </span>
      </div>

      <div className="inline-flex items-center gap-1.5">
        <Gauge className="h-3.5 w-3.5 text-violet-300" />
        <span className="text-[var(--text-muted)]">LLM TTFT:</span>
        <span className="font-mono text-[var(--text-primary)]">
          {fmtMs(metrics.llmTtftMs)}
        </span>
      </div>

      <div className="inline-flex items-center gap-1.5">
        <span className="text-[var(--text-muted)]">TTS TTFA:</span>
        <span className="font-mono text-[var(--text-primary)]">
          {fmtMs(metrics.ttsTtfaMs)}
        </span>
      </div>

      <div className="inline-flex items-center gap-1.5">
        <span className="text-[var(--text-muted)]">Total→Voice:</span>
        <span className="font-mono font-semibold text-[var(--accent)]">
          {fmtMs(metrics.totalToVoiceMs)}
        </span>
      </div>
    </div>
  );
}
