import {
  Check,
  Download,
  Loader2,
  Mic,
  Play,
  RefreshCw,
  Sparkles,
  Volume2,
  X,
} from 'lucide-react';
import { useCallback, useEffect, useState } from 'react';
import {
  KOKORO_VOICES,
  SUPPORT_MODES,
  TINYASR_LANGUAGES,
} from '../config/catalog';
import type {
  KokoroVoiceId,
  ModelLoadProgress,
  PipelineMetrics,
  TinyAsrLangCode,
  UserSettings,
} from '../types';

interface SettingsDrawerProps {
  open: boolean;
  settings: UserSettings;
  asrProgress: ModelLoadProgress;
  ttsProgress: ModelLoadProgress;
  metrics: PipelineMetrics;
  previewingVoice: boolean;
  onUpdate: (partial: Partial<UserSettings>) => void;
  onPreviewVoice: (voiceId: KokoroVoiceId) => void;
  onPreloadModels: () => void;
  onClose: () => void;
}

export function SettingsDrawer({
  open,
  settings,
  asrProgress,
  ttsProgress,
  metrics,
  previewingVoice,
  onUpdate,
  onPreviewVoice,
  onPreloadModels,
  onClose,
}: SettingsDrawerProps) {
  const [micDevices, setMicDevices] = useState<MediaDeviceInfo[]>([]);

  const refreshMicDevices = useCallback(async () => {
    try {
      if (!navigator.mediaDevices?.enumerateDevices) return;
      const list = await navigator.mediaDevices.enumerateDevices();
      setMicDevices(list.filter((d) => d.kind === 'audioinput'));
    } catch {
      // Ignore device enumeration errors.
    }
  }, []);

  useEffect(() => {
    if (open) {
      void refreshMicDevices();
    }
  }, [open, refreshMicDevices]);

  if (!open) return null;

  const isLoadingModels =
    asrProgress.stage === 'downloading' ||
    asrProgress.stage === 'loading' ||
    ttsProgress.stage === 'downloading' ||
    ttsProgress.stage === 'loading';

  const activeLangOption = TINYASR_LANGUAGES.find(
    (l) => l.code === settings.asrLang,
  );

  return (
    <div
      className="fixed inset-0 z-50 flex justify-end bg-black/55 backdrop-blur-sm"
      onClick={onClose}
    >
      <aside
        className="glass-strong soft-scroll flex h-full w-full max-w-md flex-col overflow-y-auto border-y-0 border-r-0 p-6"
        onClick={(e) => e.stopPropagation()}
        role="dialog"
        aria-modal="true"
        aria-labelledby="settings-title"
      >
        <div className="flex items-center justify-between">
          <div>
            <h2
              id="settings-title"
              className="font-display text-2xl font-medium text-[var(--text-primary)]"
            >
              Voice & Sanctuary
            </h2>
            <p className="text-xs text-[var(--text-muted)]">
              Telegram TinyASR (WASM) + Kokoro-82M Neural Voice
            </p>
          </div>
          <button
            type="button"
            onClick={onClose}
            className="cursor-pointer rounded-full p-2 text-[var(--text-muted)] transition hover:bg-[var(--bg-elevated)] hover:text-[var(--text-primary)]"
            aria-label="Close settings"
          >
            <X className="h-4 w-4" />
          </button>
        </div>

        {/* Local Model Preload */}
        <section className="mt-5 rounded-2xl border border-[var(--border-subtle)] bg-[var(--bg-elevated)] p-4">
          <div className="flex items-center justify-between gap-2">
            <span className="text-xs font-semibold text-[var(--text-primary)]">
              Local Voice Engines
            </span>
            <button
              type="button"
              onClick={onPreloadModels}
              disabled={isLoadingModels}
              className="inline-flex cursor-pointer items-center gap-1.5 rounded-full bg-[var(--accent)] px-3 py-1 text-[11px] font-semibold text-slate-950 transition hover:opacity-90 disabled:opacity-60"
            >
              {isLoadingModels ? (
                <Loader2 className="h-3 w-3 animate-spin" />
              ) : (
                <Download className="h-3 w-3" />
              )}
              {asrProgress.stage === 'ready' && ttsProgress.stage === 'ready'
                ? 'Ready Locally'
                : 'Warm Up Engines'}
            </button>
          </div>

          <div className="mt-3 space-y-2.5 text-[11px]">
            <div>
              <div className="mb-1 flex justify-between text-[var(--text-secondary)]">
                <span>{asrProgress.label}</span>
                <span>{asrProgress.progress}%</span>
              </div>
              <div className="h-1.5 overflow-hidden rounded-full bg-white/10">
                <div
                  className="h-full rounded-full bg-[var(--accent)] transition-all duration-300"
                  style={{ width: `${asrProgress.progress}%` }}
                />
              </div>
            </div>
            <div>
              <div className="mb-1 flex justify-between text-[var(--text-secondary)]">
                <span>{ttsProgress.label}</span>
                <span>{ttsProgress.progress}%</span>
              </div>
              <div className="h-1.5 overflow-hidden rounded-full bg-white/10">
                <div
                  className="h-full rounded-full bg-emerald-400 transition-all duration-300"
                  style={{ width: `${ttsProgress.progress}%` }}
                />
              </div>
            </div>
          </div>
        </section>

        {/* TinyASR Language Selection */}
        <section className="mt-6">
          <div className="mb-2 flex items-center gap-2 text-xs font-semibold text-[var(--text-primary)]">
            <Mic className="h-3.5 w-3.5 text-[var(--accent)]" />
            TinyASR Spoken Language
          </div>
          <select
            value={settings.asrLang}
            onChange={(e) =>
              onUpdate({ asrLang: e.target.value as TinyAsrLangCode })
            }
            className="w-full rounded-xl border border-[var(--border-subtle)] bg-[var(--bg-elevated)] px-3.5 py-2.5 text-sm text-[var(--text-primary)] focus:border-[var(--border-strong)] focus:outline-none"
          >
            {TINYASR_LANGUAGES.map((lang) => {
              const isCached = metrics.cachedAsrFiles.includes(lang.file);
              return (
                <option
                  key={lang.code}
                  value={lang.code}
                  className="bg-slate-900 text-slate-100"
                >
                  {lang.label} ({lang.nativeName}) — {lang.mb} MB
                  {isCached ? ' ✓ Loaded' : ''}
                </option>
              );
            })}
          </select>
          {activeLangOption && !activeLangOption.usesKokoro && (
            <p className="mt-1.5 text-[11px] leading-snug text-amber-300/90">
              Kokoro-82M voices speak English natively. Replies in{' '}
              {activeLangOption.label} automatically use your browser’s local{' '}
              {activeLangOption.speechLangTag} speech voice for natural pronunciation.
            </p>
          )}
        </section>

        {/* Microphone Input Selection */}
        <section className="mt-5">
          <div className="mb-2 flex items-center justify-between">
            <div className="flex items-center gap-2 text-xs font-semibold text-[var(--text-primary)]">
              <Mic className="h-3.5 w-3.5 text-[var(--accent)]" />
              Microphone Input
            </div>
            <button
              type="button"
              onClick={() => void refreshMicDevices()}
              className="inline-flex cursor-pointer items-center gap-1 rounded-full border border-[var(--border-subtle)] bg-[var(--bg-elevated)] px-2 py-0.5 text-[10px] font-medium text-[var(--text-secondary)] transition hover:border-[var(--border-strong)] hover:text-[var(--text-primary)]"
              title="Refresh microphones"
            >
              <RefreshCw className="h-2.5 w-2.5" />
              Refresh
            </button>
          </div>
          <select
            value={settings.micDeviceId}
            onChange={(e) => onUpdate({ micDeviceId: e.target.value })}
            className="w-full rounded-xl border border-[var(--border-subtle)] bg-[var(--bg-elevated)] px-3.5 py-2.5 text-sm text-[var(--text-primary)] focus:border-[var(--border-strong)] focus:outline-none"
          >
            <option value="" className="bg-slate-900 text-slate-100">
              System Default Microphone
            </option>
            {micDevices.map((device, idx) => (
              <option
                key={device.deviceId || `mic-${idx}`}
                value={device.deviceId}
                className="bg-slate-900 text-slate-100"
              >
                {device.label || `Microphone ${idx + 1}`}
              </option>
            ))}
          </select>
        </section>

        {/* Kokoro-82M Voices */}
        <section className="mt-6">
          <div className="mb-2 flex items-center justify-between">
            <div className="flex items-center gap-2 text-xs font-semibold text-[var(--text-primary)]">
              <Volume2 className="h-3.5 w-3.5 text-[var(--accent)]" />
              Kokoro-82M Neural Voice
            </div>
            <button
              type="button"
              onClick={() => onPreviewVoice(settings.kokoroVoice)}
              disabled={previewingVoice}
              className="inline-flex cursor-pointer items-center gap-1 rounded-full border border-[var(--border-strong)] bg-[var(--accent-soft)] px-2.5 py-1 text-[11px] font-medium text-[var(--accent)] transition hover:opacity-90 disabled:opacity-60"
            >
              {previewingVoice ? (
                <Loader2 className="h-3 w-3 animate-spin" />
              ) : (
                <Play className="h-3 w-3" />
              )}
              Preview
            </button>
          </div>

          <div className="space-y-1.5">
            {KOKORO_VOICES.map((voice) => {
              const selected = settings.kokoroVoice === voice.id;
              return (
                <button
                  key={voice.id}
                  type="button"
                  onClick={() => onUpdate({ kokoroVoice: voice.id })}
                  className={`flex w-full cursor-pointer items-start justify-between gap-3 rounded-xl border p-3 text-left transition ${
                    selected
                      ? 'border-[var(--border-strong)] bg-[var(--accent-soft)]'
                      : 'border-[var(--border-subtle)] bg-[var(--bg-elevated)] hover:border-[var(--border-strong)]/50'
                  }`}
                >
                  <div>
                    <div className="flex items-center gap-2">
                      <span className="text-xs font-semibold text-[var(--text-primary)]">
                        {voice.name}
                      </span>
                      <span className="text-[10px] text-[var(--text-muted)]">
                        {voice.accent} · {voice.gender} · Grade {voice.grade}
                      </span>
                    </div>
                    <p className="mt-0.5 text-[11px] text-[var(--text-secondary)]">
                      {voice.description}
                    </p>
                  </div>
                  {selected && (
                    <Check className="mt-0.5 h-4 w-4 shrink-0 text-[var(--accent)]" />
                  )}
                </button>
              );
            })}
          </div>

          <div className="mt-4">
            <span className="mb-1.5 block text-xs font-medium text-[var(--text-secondary)]">
              Voice Engine
            </span>
            <div className="grid grid-cols-2 gap-2">
              {(
                [
                  {
                    id: 'wasm',
                    label: 'WASM Studio',
                    hint: 'Crisp & artifact-free (recommended)',
                  },
                  {
                    id: 'webgpu',
                    label: 'WebGPU',
                    hint: 'Experimental · faster on dGPU',
                  },
                ] as const
              ).map((engine) => {
                const selected = settings.ttsBackend === engine.id;
                return (
                  <button
                    key={engine.id}
                    type="button"
                    onClick={() => onUpdate({ ttsBackend: engine.id })}
                    className={`cursor-pointer rounded-xl border p-2.5 text-left transition ${
                      selected
                        ? 'border-[var(--border-strong)] bg-[var(--accent-soft)]'
                        : 'border-[var(--border-subtle)] bg-[var(--bg-elevated)] hover:border-[var(--border-strong)]/50'
                    }`}
                  >
                    <div className="text-xs font-semibold text-[var(--text-primary)]">
                      {engine.label}
                    </div>
                    <p className="mt-0.5 text-[10px] leading-snug text-[var(--text-muted)]">
                      {engine.hint}
                    </p>
                  </button>
                );
              })}
            </div>
          </div>

          <div className="mt-4">
            <div className="mb-1 flex justify-between text-xs text-[var(--text-secondary)]">
              <span>Speaking Speed</span>
              <span className="font-mono text-[var(--text-primary)]">
                {settings.speakingSpeed.toFixed(2)}×
              </span>
            </div>
            <input
              type="range"
              min={0.82}
              max={1.15}
              step={0.02}
              value={settings.speakingSpeed}
              onChange={(e) =>
                onUpdate({ speakingSpeed: Number(e.target.value) })
              }
              className="w-full accent-[var(--accent)]"
            />
          </div>
        </section>

        {/* Therapeutic Support Style */}
        <section className="mt-6">
          <div className="mb-2 flex items-center gap-2 text-xs font-semibold text-[var(--text-primary)]">
            <Sparkles className="h-3.5 w-3.5 text-[var(--accent)]" />
            Support Style
          </div>
          <div className="grid grid-cols-2 gap-2">
            {SUPPORT_MODES.map((mode) => {
              const selected = settings.supportMode === mode.id;
              return (
                <button
                  key={mode.id}
                  type="button"
                  onClick={() => onUpdate({ supportMode: mode.id })}
                  className={`cursor-pointer rounded-xl border p-2.5 text-left transition ${
                    selected
                      ? 'border-[var(--border-strong)] bg-[var(--accent-soft)]'
                      : 'border-[var(--border-subtle)] bg-[var(--bg-elevated)] hover:border-[var(--border-strong)]/50'
                  }`}
                >
                  <div className="text-xs font-semibold text-[var(--text-primary)]">
                    {mode.label}
                  </div>
                  <p className="mt-0.5 text-[10px] leading-snug text-[var(--text-secondary)]">
                    {mode.description}
                  </p>
                </button>
              );
            })}
          </div>
        </section>

        {/* Voice Interaction Controls */}
        <section className="mt-6 space-y-4">
          <div>
            <span className="mb-2 block text-xs font-semibold text-[var(--text-primary)]">
              Interaction Mode
            </span>
            <div className="grid grid-cols-2 gap-2">
              {(['hands-free', 'push-to-talk'] as const).map((mode) => (
                <button
                  key={mode}
                  type="button"
                  onClick={() => onUpdate({ interactionMode: mode })}
                  className={`cursor-pointer rounded-xl border px-3 py-2 text-xs font-medium transition ${
                    settings.interactionMode === mode
                      ? 'border-[var(--border-strong)] bg-[var(--accent-soft)] text-[var(--accent)]'
                      : 'border-[var(--border-subtle)] bg-[var(--bg-elevated)] text-[var(--text-secondary)]'
                  }`}
                >
                  {mode === 'hands-free' ? 'Hands-Free VAD' : 'Push-to-Talk'}
                </button>
              ))}
            </div>
          </div>

          {settings.interactionMode === 'hands-free' && (
            <div>
              <div className="mb-1 flex justify-between text-xs text-[var(--text-secondary)]">
                <span>Natural Pause Tolerance</span>
                <span className="font-mono text-[var(--text-primary)]">
                  {(settings.pauseToleranceMs / 1000).toFixed(2)} s
                </span>
              </div>
              <input
                type="range"
                min={700}
                max={1900}
                step={50}
                value={settings.pauseToleranceMs}
                onChange={(e) =>
                  onUpdate({ pauseToleranceMs: Number(e.target.value) })
                }
                className="w-full accent-[var(--accent)]"
              />
            </div>
          )}

          <label className="flex cursor-pointer items-center justify-between rounded-xl border border-[var(--border-subtle)] bg-[var(--bg-elevated)] px-3.5 py-2.5">
            <div>
              <span className="block text-xs font-medium text-[var(--text-primary)]">
                Barge-In Interruption
              </span>
              <span className="text-[10px] text-[var(--text-muted)]">
                Speak to interrupt Ravisha (best with headphones)
              </span>
            </div>
            <input
              type="checkbox"
              checked={settings.bargeInEnabled}
              onChange={(e) => onUpdate({ bargeInEnabled: e.target.checked })}
              className="h-4 w-4 accent-[var(--accent)]"
            />
          </label>

          <label className="flex cursor-pointer items-center justify-between rounded-xl border border-[var(--border-subtle)] bg-[var(--bg-elevated)] px-3.5 py-2.5">
            <div>
              <span className="block text-xs font-medium text-[var(--text-primary)]">
                Auto-Speak Replies
              </span>
              <span className="text-[10px] text-[var(--text-muted)]">
                Stream every response aloud with Kokoro-82M
              </span>
            </div>
            <input
              type="checkbox"
              checked={settings.autoSpeak}
              onChange={(e) => onUpdate({ autoSpeak: e.target.checked })}
              className="h-4 w-4 accent-[var(--accent)]"
            />
          </label>
        </section>
      </aside>
    </div>
  );
}
