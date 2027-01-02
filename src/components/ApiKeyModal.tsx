import {
  CheckCircle2,
  ExternalLink,
  Eye,
  EyeOff,
  KeyRound,
  Loader2,
  RefreshCw,
  ShieldCheck,
  Trash2,
  X,
  XCircle,
} from 'lucide-react';
import { useCallback, useEffect, useRef, useState } from 'react';
import { getProviderPreset, PROVIDER_PRESETS } from '../config/catalog';
import {
  fetchAvailableModels,
  verifyApiKey,
  type AvailableModel,
} from '../services/llmService';
import type { ApiConfig, ProviderId } from '../types';

interface ApiKeyModalProps {
  open: boolean;
  config: ApiConfig;
  onSave: (next: ApiConfig) => void;
  onClear: () => void;
  onClose: () => void;
}

export function ApiKeyModal({
  open,
  config,
  onSave,
  onClear,
  onClose,
}: ApiKeyModalProps) {
  const [draft, setDraft] = useState<ApiConfig>(config);
  const [showKey, setShowKey] = useState(false);
  const [checking, setChecking] = useState(false);
  const [liveModels, setLiveModels] = useState<AvailableModel[]>([]);
  const [loadingModels, setLoadingModels] = useState(false);
  const [modelsError, setModelsError] = useState<string | null>(null);
  const [verifyResult, setVerifyResult] = useState<{
    ok: boolean;
    message: string;
    latencyMs?: number;
  } | null>(null);
  const fetchSeqRef = useRef(0);

  const loadModels = useCallback(async (targetConfig: ApiConfig) => {
    const key = targetConfig.apiKey.trim();
    if (!key) {
      setLiveModels([]);
      setModelsError(null);
      return;
    }

    const seq = ++fetchSeqRef.current;
    setLoadingModels(true);
    setModelsError(null);
    try {
      const models = await fetchAvailableModels(targetConfig);
      if (seq !== fetchSeqRef.current) return;
      setLiveModels(models);
      if (models.length === 0) {
        setModelsError('No compatible generation models returned for this key.');
      }
    } catch (error) {
      if (seq !== fetchSeqRef.current) return;
      setLiveModels([]);
      setModelsError(
        error instanceof Error
          ? error.message
          : 'Unable to fetch available models.',
      );
    } finally {
      if (seq === fetchSeqRef.current) {
        setLoadingModels(false);
      }
    }
  }, []);

  useEffect(() => {
    if (open) {
      setDraft(config);
      setVerifyResult(null);
      setLiveModels([]);
      setModelsError(null);
      if (config.apiKey.trim().length >= 16) {
        void loadModels(config);
      }
    } else {
      fetchSeqRef.current += 1;
    }
  }, [open, config, loadModels]);

  // Gently auto-fetch models when the user pastes or finishes typing an API key.
  useEffect(() => {
    if (!open) return;
    const key = draft.apiKey.trim();
    if (key.length < 16) {
      setLiveModels([]);
      setModelsError(null);
      return;
    }
    const timer = window.setTimeout(() => {
      void loadModels(draft);
    }, 650);
    return () => window.clearTimeout(timer);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [open, draft.apiKey, draft.provider, draft.customBaseUrl, loadModels]);

  if (!open) return null;

  const preset = getProviderPreset(draft.provider);
  const baseOptions: AvailableModel[] =
    liveModels.length > 0 ? liveModels : preset.models;
  const hasCurrentInOptions = baseOptions.some((m) => m.id === draft.model);
  const modelOptions: AvailableModel[] =
    draft.model.trim() && !hasCurrentInOptions
      ? [
          { id: draft.model.trim(), label: `${draft.model.trim()} (Custom)` },
          ...baseOptions,
        ]
      : baseOptions;

  const selectProvider = (provider: ProviderId) => {
    const nextPreset = getProviderPreset(provider);
    setVerifyResult(null);
    setLiveModels([]);
    setModelsError(null);
    setDraft((prev) => ({
      ...prev,
      provider,
      model: nextPreset.defaultModel,
      customBaseUrl: '',
    }));
  };

  const handleVerify = async () => {
    setChecking(true);
    setVerifyResult(null);
    const result = await verifyApiKey(draft);
    setVerifyResult(result);
    setChecking(false);
    if (result.ok) {
      void loadModels(draft);
    }
  };

  const handleSubmit = (e: React.FormEvent) => {
    e.preventDefault();
    onSave({
      ...draft,
      apiKey: draft.apiKey.trim(),
      model: draft.model.trim() || preset.defaultModel,
      customBaseUrl: draft.customBaseUrl.trim(),
    });
    onClose();
  };

  return (
    <div
      className="fixed inset-0 z-50 flex items-center justify-center bg-black/60 p-4 backdrop-blur-sm"
      onClick={onClose}
    >
      <form
        onSubmit={handleSubmit}
        className="glass-strong soft-scroll max-h-[90vh] w-full max-w-xl overflow-y-auto rounded-3xl p-6"
        onClick={(e) => e.stopPropagation()}
        role="dialog"
        aria-modal="true"
        aria-labelledby="api-key-modal-title"
      >
        <div className="flex items-start justify-between gap-4">
          <div className="flex items-center gap-3">
            <div className="flex h-10 w-10 items-center justify-center rounded-2xl border border-[var(--border-strong)] bg-[var(--accent-soft)] text-[var(--accent)]">
              <KeyRound className="h-5 w-5" />
            </div>
            <div>
              <h2
                id="api-key-modal-title"
                className="font-display text-xl font-medium text-[var(--text-primary)]"
              >
                Connect AI Brain (BYOK)
              </h2>
              <p className="text-xs text-[var(--text-muted)]">
                Voice stays 100% local in your browser. Only text goes to your chosen AI.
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

        <div className="mt-5 grid grid-cols-1 gap-2 sm:grid-cols-2">
          {PROVIDER_PRESETS.map((p) => {
            const active = draft.provider === p.id;
            return (
              <button
                key={p.id}
                type="button"
                onClick={() => selectProvider(p.id)}
                className={`cursor-pointer rounded-2xl border p-3 text-left transition ${
                  active
                    ? 'border-[var(--border-strong)] bg-[var(--accent-soft)]'
                    : 'border-[var(--border-subtle)] bg-[var(--bg-elevated)] hover:border-[var(--border-strong)]/60'
                }`}
              >
                <div className="flex items-center justify-between gap-2">
                  <span className="text-sm font-semibold text-[var(--text-primary)]">
                    {p.name}
                  </span>
                  <span className="rounded-full bg-white/10 px-2 py-0.5 text-[10px] font-medium text-[var(--accent)]">
                    {p.badge}
                  </span>
                </div>
                <p className="mt-1 text-[11px] leading-snug text-[var(--text-secondary)]">
                  {p.description}
                </p>
              </button>
            );
          })}
        </div>

        <div className="mt-5 space-y-4">
          <div>
            <div className="mb-1.5 flex items-center justify-between">
              <label
                htmlFor="byok-key"
                className="text-xs font-medium text-[var(--text-secondary)]"
              >
                {preset.name} API Key
              </label>
              <a
                href={preset.docsUrl}
                target="_blank"
                rel="noreferrer"
                className="inline-flex items-center gap-1 text-[11px] font-medium text-[var(--accent)] hover:underline"
              >
                Get a key
                <ExternalLink className="h-3 w-3" />
              </a>
            </div>
            <div className="relative">
              <input
                id="byok-key"
                type={showKey ? 'text' : 'password'}
                value={draft.apiKey}
                onChange={(e) => {
                  setVerifyResult(null);
                  setDraft((prev) => ({ ...prev, apiKey: e.target.value }));
                }}
                placeholder={preset.keyPlaceholder}
                autoComplete="off"
                spellCheck={false}
                className="w-full rounded-xl border border-[var(--border-subtle)] bg-[var(--bg-elevated)] px-3.5 py-2.5 pr-10 text-sm text-[var(--text-primary)] placeholder:text-[var(--text-muted)] focus:border-[var(--border-strong)] focus:outline-none"
              />
              <button
                type="button"
                onClick={() => setShowKey((s) => !s)}
                className="absolute top-1/2 right-2.5 -translate-y-1/2 cursor-pointer rounded-lg p-1 text-[var(--text-muted)] hover:text-[var(--text-primary)]"
                aria-label={showKey ? 'Hide API key' : 'Show API key'}
              >
                {showKey ? (
                  <EyeOff className="h-4 w-4" />
                ) : (
                  <Eye className="h-4 w-4" />
                )}
              </button>
            </div>
          </div>

          <div className="grid grid-cols-1 gap-3 sm:grid-cols-2">
            <div>
              <div className="mb-1.5 flex items-center justify-between gap-2">
                <label
                  htmlFor="byok-model"
                  className="text-xs font-medium text-[var(--text-secondary)]"
                >
                  Model
                </label>
                <div className="flex items-center gap-1.5">
                  {liveModels.length > 0 && !loadingModels && (
                    <span className="rounded-full bg-emerald-400/12 px-2 py-0.5 text-[10px] font-medium text-emerald-300">
                      {liveModels.length} live
                    </span>
                  )}
                  <button
                    type="button"
                    onClick={() => void loadModels(draft)}
                    disabled={loadingModels || !draft.apiKey.trim()}
                    className="inline-flex cursor-pointer items-center gap-1 rounded-full border border-[var(--border-subtle)] bg-[var(--bg-elevated)] px-2 py-0.5 text-[10px] font-medium text-[var(--text-secondary)] transition hover:border-[var(--border-strong)] hover:text-[var(--text-primary)] disabled:cursor-not-allowed disabled:opacity-45"
                    title="Fetch real-time available models for this API key"
                  >
                    {loadingModels ? (
                      <Loader2 className="h-2.5 w-2.5 animate-spin" />
                    ) : (
                      <RefreshCw className="h-2.5 w-2.5" />
                    )}
                    {loadingModels ? 'Fetching…' : 'Refresh'}
                  </button>
                </div>
              </div>
              <select
                id="byok-model"
                value={draft.model.trim() || modelOptions[0]?.id || preset.defaultModel}
                onChange={(e) =>
                  setDraft((prev) => ({ ...prev, model: e.target.value }))
                }
                className="w-full rounded-xl border border-[var(--border-subtle)] bg-[var(--bg-elevated)] px-3 py-2.5 text-sm text-[var(--text-primary)] focus:border-[var(--border-strong)] focus:outline-none"
              >
                {modelOptions.map((m) => (
                  <option key={m.id} value={m.id} className="bg-slate-900 text-slate-100">
                    {m.label}
                  </option>
                ))}
              </select>
              {modelsError && (
                <p className="mt-1 text-[10px] leading-snug text-amber-300/90">
                  {modelsError}
                </p>
              )}
            </div>

            <div>
              <label
                htmlFor="byok-custom-model"
                className="mb-1.5 block text-xs font-medium text-[var(--text-secondary)]"
              >
                Or custom model ID
              </label>
              <input
                id="byok-custom-model"
                type="text"
                value={draft.model}
                onChange={(e) =>
                  setDraft((prev) => ({ ...prev, model: e.target.value }))
                }
                placeholder={preset.defaultModel}
                className="w-full rounded-xl border border-[var(--border-subtle)] bg-[var(--bg-elevated)] px-3 py-2.5 text-sm text-[var(--text-primary)] placeholder:text-[var(--text-muted)] focus:border-[var(--border-strong)] focus:outline-none"
              />
            </div>
          </div>

          {draft.provider === 'openrouter' && (
            <div>
              <label
                htmlFor="byok-baseurl"
                className="mb-1.5 block text-xs font-medium text-[var(--text-secondary)]"
              >
                Custom OpenAI-Compatible Base URL (optional)
              </label>
              <input
                id="byok-baseurl"
                type="url"
                value={draft.customBaseUrl}
                onChange={(e) =>
                  setDraft((prev) => ({ ...prev, customBaseUrl: e.target.value }))
                }
                placeholder={preset.baseUrl}
                className="w-full rounded-xl border border-[var(--border-subtle)] bg-[var(--bg-elevated)] px-3 py-2.5 text-sm text-[var(--text-primary)] placeholder:text-[var(--text-muted)] focus:border-[var(--border-strong)] focus:outline-none"
              />
            </div>
          )}

          <div className="flex flex-wrap items-center justify-between gap-2 rounded-2xl border border-[var(--border-subtle)] bg-[var(--bg-elevated)] p-3">
            <span className="text-xs font-medium text-[var(--text-secondary)]">
              Storage preference
            </span>
            <div className="flex gap-1.5">
              {(['local', 'session'] as const).map((mode) => (
                <button
                  key={mode}
                  type="button"
                  onClick={() => setDraft((prev) => ({ ...prev, storageMode: mode }))}
                  className={`cursor-pointer rounded-full px-3 py-1 text-[11px] font-medium transition ${
                    draft.storageMode === mode
                      ? 'bg-[var(--accent)] text-slate-950'
                      : 'bg-white/5 text-[var(--text-secondary)] hover:text-[var(--text-primary)]'
                  }`}
                >
                  {mode === 'local' ? 'Remember in browser' : 'This session only'}
                </button>
              ))}
            </div>
          </div>

          <div className="flex items-start gap-2.5 rounded-2xl border border-[var(--border-subtle)] bg-[var(--accent-soft)] p-3 text-[11px] leading-relaxed text-[var(--text-secondary)]">
            <ShieldCheck className="mt-0.5 h-4 w-4 shrink-0 text-[var(--accent)]" />
            <span>
              Your API key is stored strictly in your browser and sent directly to{' '}
              <strong className="text-[var(--text-primary)]">{preset.name}</strong>.
              Ravisha has no backend server and never collects or logs your key or voice.
            </span>
          </div>

          {verifyResult && (
            <div
              className={`flex items-center gap-2 rounded-xl border px-3 py-2 text-xs ${
                verifyResult.ok
                  ? 'border-emerald-400/35 bg-emerald-400/10 text-emerald-300'
                  : 'border-[var(--danger-border)] bg-[var(--danger-bg)] text-[var(--danger-text)]'
              }`}
            >
              {verifyResult.ok ? (
                <CheckCircle2 className="h-4 w-4 shrink-0" />
              ) : (
                <XCircle className="h-4 w-4 shrink-0" />
              )}
              <span>
                {verifyResult.message}
                {verifyResult.latencyMs ? ` (${verifyResult.latencyMs} ms)` : ''}
              </span>
            </div>
          )}
        </div>

        <div className="mt-6 flex flex-wrap items-center justify-between gap-2">
          <div className="flex items-center gap-2">
            <button
              type="button"
              onClick={() => void handleVerify()}
              disabled={checking || !draft.apiKey.trim()}
              className="inline-flex cursor-pointer items-center gap-1.5 rounded-full border border-[var(--border-subtle)] bg-[var(--bg-elevated)] px-4 py-2 text-xs font-medium text-[var(--text-primary)] transition hover:border-[var(--border-strong)] disabled:cursor-not-allowed disabled:opacity-50"
            >
              {checking && <Loader2 className="h-3.5 w-3.5 animate-spin" />}
              Verify Key
            </button>

            {config.apiKey && (
              <button
                type="button"
                onClick={() => {
                  onClear();
                  setDraft((prev) => ({ ...prev, apiKey: '' }));
                }}
                className="inline-flex cursor-pointer items-center gap-1 rounded-full px-3 py-2 text-xs font-medium text-[var(--danger-text)] transition hover:bg-[var(--danger-bg)]"
              >
                <Trash2 className="h-3.5 w-3.5" />
                Remove
              </button>
            )}
          </div>

          <button
            type="submit"
            className="cursor-pointer rounded-full bg-[var(--accent)] px-5 py-2 text-xs font-semibold text-slate-950 transition hover:opacity-90"
          >
            Save Connection
          </button>
        </div>
      </form>
    </div>
  );
}
