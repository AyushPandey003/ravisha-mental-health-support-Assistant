import {
  KeyRound,
  Mic,
  MicOff,
  Shield,
  Sparkles,
  Square,
  Volume2,
} from 'lucide-react';
import { useEffect, useState } from 'react';
import { ApiKeyModal } from './components/ApiKeyModal';
import { CrisisBanner } from './components/CrisisBanner';
import { CrisisModal } from './components/CrisisModal';
import { Header } from './components/Header';
import { MicPitchMeter } from './components/MicPitchMeter';
import { SettingsDrawer } from './components/SettingsDrawer';
import { TelemetryBar } from './components/TelemetryBar';
import { TranscriptPanel } from './components/TranscriptPanel';
import { VoiceOrb } from './components/VoiceOrb';
import { WellnessModal } from './components/WellnessModal';
import {
  getAsrLanguageOption,
  getProviderPreset,
  KOKORO_VOICES,
  MOOD_OPTIONS,
} from './config/catalog';
import { useVoicePipeline } from './hooks/useVoicePipeline';

export function App() {
  const pipeline = useVoicePipeline();
  const [apiModalOpen, setApiModalOpen] = useState(false);
  const [settingsOpen, setSettingsOpen] = useState(false);
  const [wellnessOpen, setWellnessOpen] = useState(false);
  const [crisisOpen, setCrisisOpen] = useState(false);

  const hasApiKey = Boolean(pipeline.apiConfig.apiKey.trim());
  const providerPreset = getProviderPreset(pipeline.apiConfig.provider);
  const activeVoice =
    KOKORO_VOICES.find((v) => v.id === pipeline.settings.kokoroVoice) ??
    KOKORO_VOICES[0];
  const activeLang = getAsrLanguageOption(pipeline.settings.asrLang);

  // Space bar toggles hands-free mic when not typing inside an input.
  useEffect(() => {
    const onKeyDown = (ev: KeyboardEvent) => {
      const target = ev.target as HTMLElement | null;
      const inInput =
        target &&
        (target.tagName === 'INPUT' ||
          target.tagName === 'TEXTAREA' ||
          target.tagName === 'SELECT' ||
          target.isContentEditable);
      if (inInput || ev.code !== 'Space' || ev.repeat) return;
      if (apiModalOpen || settingsOpen || wellnessOpen || crisisOpen) return;

      ev.preventDefault();
      if (pipeline.settings.interactionMode === 'push-to-talk') {
        void pipeline.startPtt();
      } else {
        void pipeline.toggleListening();
      }
    };

    const onKeyUp = (ev: KeyboardEvent) => {
      if (ev.code !== 'Space') return;
      if (pipeline.settings.interactionMode === 'push-to-talk') {
        pipeline.stopPtt();
      }
    };

    window.addEventListener('keydown', onKeyDown);
    window.addEventListener('keyup', onKeyUp);
    return () => {
      window.removeEventListener('keydown', onKeyDown);
      window.removeEventListener('keyup', onKeyUp);
    };
  }, [
    apiModalOpen,
    crisisOpen,
    pipeline,
    settingsOpen,
    wellnessOpen,
  ]);

  const loadProgress = Math.round(
    (pipeline.asrProgress.progress + pipeline.ttsProgress.progress) / 2,
  );

  const statusHeadline = (() => {
    switch (pipeline.pipelineState) {
      case 'loading':
        return pipeline.asrProgress.stage !== 'ready'
          ? pipeline.asrProgress.label
          : pipeline.ttsProgress.label;
      case 'listening':
        return pipeline.liveUserCaption
          ? 'Hearing you…'
          : pipeline.settings.interactionMode === 'push-to-talk'
            ? 'Hold the orb or Space to speak'
            : 'Listening quietly — speak whenever you’re ready';
      case 'transcribing':
        return 'Finalizing your words…';
      case 'thinking':
        return 'Ravisha is reflecting…';
      case 'speaking':
        return `Speaking with ${activeVoice.name} · Speak anytime to pause`;
      case 'error':
        return 'Something paused the connection';
      default:
        return 'Take a breath. Tap the orb to talk.';
    }
  })();

  const handleOrbClick = () => {
    if (pipeline.pipelineState === 'speaking') {
      pipeline.stopSpeaking();
      return;
    }
    void pipeline.toggleListening();
  };

  return (
    <div className="flex min-h-screen flex-col">
      <Header
        theme={pipeline.settings.theme}
        hasApiKey={hasApiKey}
        providerLabel={providerPreset.name}
        asrProgress={pipeline.asrProgress}
        ttsProgress={pipeline.ttsProgress}
        showTelemetry={pipeline.settings.showTelemetry}
        onToggleTheme={() =>
          pipeline.updateSettings({
            theme: pipeline.settings.theme === 'evening' ? 'morning' : 'evening',
          })
        }
        onToggleTelemetry={() =>
          pipeline.updateSettings({
            showTelemetry: !pipeline.settings.showTelemetry,
          })
        }
        onOpenApiKey={() => setApiModalOpen(true)}
        onOpenWellness={() => setWellnessOpen(true)}
        onOpenCrisis={() => setCrisisOpen(true)}
        onOpenSettings={() => setSettingsOpen(true)}
      />

      <main className="mx-auto flex w-full max-w-7xl flex-1 flex-col gap-4 px-4 py-5 sm:px-6">
        {pipeline.crisisAlert?.triggered && (
          <CrisisBanner
            onOpenDetails={() => setCrisisOpen(true)}
            onDismiss={pipeline.dismissCrisisAlert}
          />
        )}

        {pipeline.errorMessage && (
          <div
            role="alert"
            className="flex items-center justify-between gap-3 rounded-2xl border border-amber-400/35 bg-amber-400/10 px-4 py-2.5 text-xs text-amber-200"
          >
            <span>{pipeline.errorMessage}</span>
            <button
              type="button"
              onClick={pipeline.clearError}
              className="cursor-pointer font-semibold underline underline-offset-2"
            >
              Dismiss
            </button>
          </div>
        )}

        <div className="grid flex-1 grid-cols-1 gap-5 lg:grid-cols-[1.15fr_0.85fr]">
          {/* Sanctuary Stage */}
          <section className="glass-panel relative flex flex-col items-center justify-between overflow-hidden rounded-3xl px-5 py-6 sm:px-8 sm:py-8">
            {/* Subtle top row: Mood check-in */}
            <div className="w-full text-center">
              <p className="text-[11px] font-medium tracking-widest text-[var(--text-muted)] uppercase">
                How are you arriving right now?
              </p>
              <div className="mt-2.5 flex flex-wrap items-center justify-center gap-1.5">
                {MOOD_OPTIONS.map((mood) => {
                  const selected = pipeline.selectedMood === mood.id;
                  return (
                    <button
                      key={mood.id}
                      type="button"
                      onClick={() =>
                        pipeline.setSelectedMood(selected ? null : mood.id)
                      }
                      className={`inline-flex cursor-pointer items-center gap-1.5 rounded-full border px-3 py-1 text-xs font-medium transition ${
                        selected
                          ? 'border-[var(--border-strong)] bg-[var(--accent-soft)] text-[var(--text-primary)]'
                          : 'border-[var(--border-subtle)] bg-[var(--bg-elevated)] text-[var(--text-secondary)] hover:border-[var(--border-strong)]/60'
                      }`}
                    >
                      <span
                        className="h-2 w-2 rounded-full"
                        style={{ backgroundColor: mood.dot }}
                      />
                      {mood.label}
                    </button>
                  );
                })}
              </div>
            </div>

            {/* Centerpiece Voice Orb & Live Caption */}
            <div className="my-5 flex flex-col items-center">
              <VoiceOrb
                state={pipeline.pipelineState}
                theme={pipeline.settings.theme}
                micLevelRef={pipeline.micLevelRef}
                getAiLevel={pipeline.getAiLevel}
                loadProgress={loadProgress}
                onClick={handleOrbClick}
                ariaLabel={
                  pipeline.micActive
                    ? 'Stop listening'
                    : 'Start talking with Ravisha'
                }
              />

              <MicPitchMeter
                active={pipeline.micActive}
                theme={pipeline.settings.theme}
                micLevelRef={pipeline.micLevelRef}
                micPitchRef={pipeline.micPitchRef}
                getMicBars={pipeline.getMicBars}
              />

              <p className="font-display mt-2 max-w-md text-center text-xl font-medium text-[var(--text-primary)] sm:text-2xl">
                {statusHeadline}
              </p>

              <p className="mt-2 min-h-[2.6rem] max-w-lg text-center text-sm leading-relaxed text-[var(--text-secondary)]">
                {pipeline.liveUserCaption
                  ? `“${pipeline.liveUserCaption}”`
                  : pipeline.liveAssistantCaption
                    ? pipeline.liveAssistantCaption
                    : `${activeLang.label} via Telegram TinyASR · ${activeVoice.name} via Kokoro-82M`}
              </p>

              {(pipeline.ttsProgress.stage === 'downloading' ||
                pipeline.ttsProgress.stage === 'loading') && (
                <div className="mt-2 inline-flex items-center gap-2 rounded-full border border-[var(--border-subtle)] bg-[var(--bg-elevated)] px-3 py-1 text-[11px] font-medium text-[var(--accent)]">
                  <span className="h-1.5 w-1.5 animate-pulse rounded-full bg-[var(--accent)]" />
                  <span>
                    {pipeline.ttsProgress.label} · {pipeline.ttsProgress.progress}%
                  </span>
                </div>
              )}

              {/* Primary action controls */}
              <div className="mt-4 flex flex-wrap items-center justify-center gap-2.5">
                {pipeline.settings.interactionMode === 'push-to-talk' &&
                pipeline.micActive ? (
                  <button
                    type="button"
                    onPointerDown={() => void pipeline.startPtt()}
                    onPointerUp={pipeline.stopPtt}
                    onPointerLeave={pipeline.stopPtt}
                    className={`inline-flex cursor-pointer items-center gap-2 rounded-full px-6 py-3 text-sm font-semibold transition ${
                      pipeline.isHoldingPtt
                        ? 'scale-95 bg-emerald-300 text-slate-950 shadow-lg'
                        : 'bg-[var(--accent)] text-slate-950 hover:opacity-90'
                    }`}
                  >
                    <Mic className="h-4 w-4" />
                    {pipeline.isHoldingPtt ? 'Listening… Release to send' : 'Hold to Speak'}
                  </button>
                ) : (
                  <button
                    type="button"
                    onClick={() => void pipeline.toggleListening()}
                    className={`inline-flex cursor-pointer items-center gap-2 rounded-full px-6 py-3 text-sm font-semibold transition ${
                      pipeline.micActive
                        ? 'border border-[var(--border-strong)] bg-[var(--accent-soft)] text-[var(--accent)] hover:opacity-90'
                        : 'bg-[var(--accent)] text-slate-950 shadow-lg hover:opacity-90'
                    }`}
                  >
                    {pipeline.micActive ? (
                      <>
                        <MicOff className="h-4 w-4" />
                        Mute Mic
                      </>
                    ) : (
                      <>
                        <Mic className="h-4 w-4" />
                        Start Voice Session
                      </>
                    )}
                  </button>
                )}

                {pipeline.pipelineState === 'speaking' && (
                  <button
                    type="button"
                    onClick={pipeline.stopSpeaking}
                    className="inline-flex cursor-pointer items-center gap-1.5 rounded-full border border-[var(--border-subtle)] bg-[var(--bg-elevated)] px-4 py-3 text-xs font-medium text-[var(--text-primary)] transition hover:border-[var(--border-strong)]"
                  >
                    <Square className="h-3.5 w-3.5 fill-current" />
                    Interrupt
                  </button>
                )}

                {!hasApiKey && (
                  <button
                    type="button"
                    onClick={() => setApiModalOpen(true)}
                    className="inline-flex cursor-pointer items-center gap-1.5 rounded-full border border-amber-400/40 bg-amber-400/12 px-4 py-3 text-xs font-semibold text-amber-300 transition hover:bg-amber-400/20"
                  >
                    <KeyRound className="h-3.5 w-3.5" />
                    Connect AI Brain
                  </button>
                )}

                {hasApiKey && pipeline.ttsProgress.stage === 'idle' && (
                  <button
                    type="button"
                    onClick={() => pipeline.previewVoice()}
                    className="inline-flex cursor-pointer items-center gap-1.5 rounded-full border border-[var(--border-subtle)] bg-[var(--bg-elevated)] px-4 py-3 text-xs font-medium text-[var(--text-secondary)] transition hover:border-[var(--border-strong)] hover:text-[var(--text-primary)]"
                  >
                    <Volume2 className="h-3.5 w-3.5" />
                    Try Voice
                  </button>
                )}
              </div>
            </div>

            {/* Bottom trust strip */}
            <div className="flex flex-wrap items-center justify-center gap-x-4 gap-y-1.5 text-[11px] text-[var(--text-muted)]">
              <span className="inline-flex items-center gap-1.5">
                <Shield className="h-3.5 w-3.5 text-[var(--accent)]" />
                Audio never leaves your browser
              </span>
              <span className="inline-flex items-center gap-1.5">
                <Sparkles className="h-3.5 w-3.5 text-[var(--accent)]" />
                Press Space to toggle mic · Not a substitute for clinical care
              </span>
            </div>
          </section>

          {/* Conversational Transcript & Text Input */}
          <TranscriptPanel
            messages={pipeline.messages}
            liveUserCaption={pipeline.liveUserCaption}
            liveAssistantCaption={pipeline.liveAssistantCaption}
            isBusy={pipeline.pipelineState === 'thinking'}
            onSendText={(text) => void pipeline.sendTextMessage(text)}
            onReplay={pipeline.replayMessage}
            onClear={pipeline.clearConversation}
            onExport={pipeline.exportConversation}
          />
        </div>

        {pipeline.settings.showTelemetry && (
          <TelemetryBar
            metrics={pipeline.metrics}
            asrProgress={pipeline.asrProgress}
            ttsProgress={pipeline.ttsProgress}
          />
        )}
      </main>

      <ApiKeyModal
        open={apiModalOpen}
        config={pipeline.apiConfig}
        onSave={pipeline.saveApiConfig}
        onClear={pipeline.clearApiKey}
        onClose={() => setApiModalOpen(false)}
      />

      <SettingsDrawer
        open={settingsOpen}
        settings={pipeline.settings}
        asrProgress={pipeline.asrProgress}
        ttsProgress={pipeline.ttsProgress}
        metrics={pipeline.metrics}
        previewingVoice={pipeline.previewingVoice}
        onUpdate={pipeline.updateSettings}
        onPreviewVoice={pipeline.previewVoice}
        onPreloadModels={() => void pipeline.preloadModels()}
        onClose={() => setSettingsOpen(false)}
      />

      <WellnessModal
        open={wellnessOpen}
        onClose={() => setWellnessOpen(false)}
      />

      <CrisisModal open={crisisOpen} onClose={() => setCrisisOpen(false)} />
    </div>
  );
}
