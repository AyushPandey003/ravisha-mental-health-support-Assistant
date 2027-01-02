import { useCallback, useEffect, useRef, useState } from 'react';
import { AudioQueuePlayer } from '../audio/audioQueuePlayer';
import { VoiceCapture } from '../audio/voiceCapture';
import {
  DEFAULT_SETTINGS,
  getAsrLanguageOption,
  getProviderPreset,
} from '../config/catalog';
import { detectCrisis } from '../services/crisisDetector';
import { buildSystemPrompt, streamChatCompletion } from '../services/llmService';
import {
  isNonLatinScript,
  sanitizeForSpeech,
  SentenceChunker,
} from '../services/sentenceChunker';
import {
  applyTinyAsrEvents,
  createEmptyTranscriptState,
  getTranscriptText,
  type TinyAsrTranscriptState,
} from '../services/tinyAsrFormat';
import type {
  ApiConfig,
  ChatMessage,
  CrisisMatch,
  KokoroVoiceId,
  ModelLoadProgress,
  MoodId,
  PipelineMetrics,
  PipelineState,
  TinyAsrEvent,
  UserSettings,
} from '../types';

const STORAGE_SETTINGS_KEY = 'ravisha.settings.v3';
const LEGACY_SETTINGS_KEY = 'ravisha.settings.v2';
const STORAGE_MESSAGES_KEY = 'ravisha.messages.v2';
const STORAGE_API_LOCAL_KEY = 'ravisha.api.local.v2';
const STORAGE_API_SESSION_KEY = 'ravisha.api.session.v2';

function loadSettings(): UserSettings {
  try {
    const rawV3 = localStorage.getItem(STORAGE_SETTINGS_KEY);
    if (rawV3) {
      return { ...DEFAULT_SETTINGS, ...(JSON.parse(rawV3) as Partial<UserSettings>) };
    }
    const rawV2 = localStorage.getItem(LEGACY_SETTINGS_KEY);
    if (rawV2) {
      const legacy = JSON.parse(rawV2) as Partial<UserSettings>;
      return {
        ...DEFAULT_SETTINGS,
        ...legacy,
        // Apply safer audio defaults on upgrade so stale flags don't cause interruptions or haze.
        bargeInEnabled: false,
        ttsBackend: 'wasm',
        speakingSpeed: 1.0,
      };
    }
    return DEFAULT_SETTINGS;
  } catch {
    return DEFAULT_SETTINGS;
  }
}

function loadMessages(): ChatMessage[] {
  try {
    const raw = localStorage.getItem(STORAGE_MESSAGES_KEY);
    if (!raw) return [];
    const parsed = JSON.parse(raw) as ChatMessage[];
    return Array.isArray(parsed) ? parsed : [];
  } catch {
    return [];
  }
}

function loadApiConfig(): ApiConfig {
  const fallback: ApiConfig = {
    provider: 'gemini',
    apiKey: '',
    model: getProviderPreset('gemini').defaultModel,
    customBaseUrl: '',
    storageMode: 'local',
  };
  try {
    const sessionRaw = sessionStorage.getItem(STORAGE_API_SESSION_KEY);
    if (sessionRaw) {
      return { ...fallback, ...(JSON.parse(sessionRaw) as Partial<ApiConfig>), storageMode: 'session' };
    }
    const localRaw = localStorage.getItem(STORAGE_API_LOCAL_KEY);
    if (localRaw) {
      return { ...fallback, ...(JSON.parse(localRaw) as Partial<ApiConfig>), storageMode: 'local' };
    }
  } catch {
    // Ignore storage read errors.
  }
  return fallback;
}

function createId(): string {
  return typeof crypto !== 'undefined' && crypto.randomUUID
    ? crypto.randomUUID()
    : `${Date.now()}-${Math.random().toString(36).slice(2, 9)}`;
}

export interface UseVoicePipelineResult {
  pipelineState: PipelineState;
  errorMessage: string | null;
  micActive: boolean;
  isHoldingPtt: boolean;
  settings: UserSettings;
  apiConfig: ApiConfig;
  messages: ChatMessage[];
  liveUserCaption: string;
  liveAssistantCaption: string;
  selectedMood: MoodId | null;
  crisisAlert: CrisisMatch | null;
  asrProgress: ModelLoadProgress;
  ttsProgress: ModelLoadProgress;
  metrics: PipelineMetrics;
  previewingVoice: boolean;
  micLevelRef: React.MutableRefObject<number>;
  micPitchRef: React.MutableRefObject<number | null>;
  getMicBars: (count: number) => number[];
  getAiLevel: () => number;
  updateSettings: (partial: Partial<UserSettings>) => void;
  saveApiConfig: (next: ApiConfig) => void;
  clearApiKey: () => void;
  setSelectedMood: (mood: MoodId | null) => void;
  dismissCrisisAlert: () => void;
  clearError: () => void;
  toggleListening: () => Promise<void>;
  startPtt: () => Promise<void>;
  stopPtt: () => void;
  stopSpeaking: () => void;
  sendTextMessage: (text: string) => Promise<void>;
  preloadModels: () => Promise<void>;
  previewVoice: (voiceId?: KokoroVoiceId) => void;
  replayMessage: (message: ChatMessage) => void;
  clearConversation: () => void;
  exportConversation: (format: 'md' | 'json') => void;
}

export function useVoicePipeline(): UseVoicePipelineResult {
  const [settings, setSettings] = useState<UserSettings>(loadSettings);
  const [apiConfig, setApiConfig] = useState<ApiConfig>(loadApiConfig);
  const [messages, setMessages] = useState<ChatMessage[]>(loadMessages);
  const [selectedMood, setSelectedMood] = useState<MoodId | null>(null);
  const [pipelineState, setPipelineState] = useState<PipelineState>('idle');
  const [errorMessage, setErrorMessage] = useState<string | null>(null);
  const [micActive, setMicActive] = useState(false);
  const [isHoldingPtt, setIsHoldingPtt] = useState(false);
  const [liveUserCaption, setLiveUserCaption] = useState('');
  const [liveAssistantCaption, setLiveAssistantCaption] = useState('');
  const [crisisAlert, setCrisisAlert] = useState<CrisisMatch | null>(null);
  const [previewingVoice, setPreviewingVoice] = useState(false);

  const [asrProgress, setAsrProgress] = useState<ModelLoadProgress>({
    stage: 'idle',
    progress: 0,
    label: 'TinyASR not loaded yet',
  });
  const [ttsProgress, setTtsProgress] = useState<ModelLoadProgress>({
    stage: 'idle',
    progress: 0,
    label: 'Kokoro-82M not loaded yet',
  });
  const [metrics, setMetrics] = useState<PipelineMetrics>({
    asrFinalizeMs: null,
    llmTtftMs: null,
    ttsTtfaMs: null,
    totalToVoiceMs: null,
    asrEngine: null,
    ttsDevice: null,
    cachedAsrFiles: [],
  });

  // Mutable refs for real-time audio callbacks (zero stale closures).
  const settingsRef = useRef(settings);
  const apiConfigRef = useRef(apiConfig);
  const messagesRef = useRef(messages);
  const moodRef = useRef(selectedMood);
  const pipelineStateRef = useRef(pipelineState);
  const micActiveRef = useRef(micActive);

  useEffect(() => {
    settingsRef.current = settings;
  }, [settings]);
  useEffect(() => {
    apiConfigRef.current = apiConfig;
  }, [apiConfig]);
  useEffect(() => {
    messagesRef.current = messages;
  }, [messages]);
  useEffect(() => {
    moodRef.current = selectedMood;
  }, [selectedMood]);
  useEffect(() => {
    pipelineStateRef.current = pipelineState;
  }, [pipelineState]);
  useEffect(() => {
    micActiveRef.current = micActive;
  }, [micActive]);

  // Persist locally.
  useEffect(() => {
    try {
      localStorage.setItem(STORAGE_SETTINGS_KEY, JSON.stringify(settings));
    } catch {
      // Ignore storage write errors.
    }
    document.documentElement.dataset.theme = settings.theme;
  }, [settings]);

  useEffect(() => {
    try {
      localStorage.setItem(STORAGE_MESSAGES_KEY, JSON.stringify(messages.slice(-80)));
    } catch {
      // Ignore storage write errors.
    }
  }, [messages]);

  const micLevelRef = useRef(0);
  const micPitchRef = useRef<number | null>(null);
  const asrWorkerRef = useRef<Worker | null>(null);
  const ttsWorkerRef = useRef<Worker | null>(null);
  const captureRef = useRef<VoiceCapture | null>(null);
  const playerRef = useRef<AudioQueuePlayer | null>(null);

  const asrInitPromiseRef = useRef<Promise<void> | null>(null);
  const asrReadyRef = useRef(false);
  const loadedAsrFilesRef = useRef<Set<string>>(new Set());
  const pendingModelLoadersRef = useRef<
    Map<string, { resolve: () => void; reject: (err: Error) => void }>
  >(new Map());
  const pendingFinishRef = useRef<
    Map<string, (payload: { events: TinyAsrEvent[]; latencyMs: number }) => void>
  >(new Map());

  const ttsInitPromiseRef = useRef<Promise<void> | null>(null);
  const ttsReadyRef = useRef(false);

  const transcriptStateRef = useRef<TinyAsrTranscriptState>(
    createEmptyTranscriptState(),
  );
  const activeSessionStartedRef = useRef(false);
  const togglingMicRef = useRef(false);
  const finalizingTurnRef = useRef(false);
  const hasSpeechTextRef = useRef(false);
  const isUserSpeakingRef = useRef(false);
  const endOfTurnTimerRef = useRef<number | null>(null);
  const reopenSessionTimerRef = useRef<number | null>(null);
  const generationIdRef = useRef(0);
  const pendingTtsChunksRef = useRef(0);
  const pendingTtsGenRef = useRef(0);
  const llmAbortRef = useRef<AbortController | null>(null);
  const llmStreamingRef = useRef(false);
  const turnStartTimeRef = useRef<number | null>(null);
  const ttsFirstChunkQueuedAtRef = useRef<number | null>(null);
  const recordedTtfaForGenRef = useRef<number>(-1);
  const handleUserTurnRef = useRef<(text: string, asrMs: number | null) => Promise<void>>(
    async () => {},
  );
  const finishAsrSessionRef = useRef<() => Promise<void>>(async () => {});
  const startNewAsrSessionRef = useRef<() => void>(() => {});

  const clearTurnTimers = useCallback(() => {
    if (endOfTurnTimerRef.current !== null) {
      window.clearTimeout(endOfTurnTimerRef.current);
      endOfTurnTimerRef.current = null;
    }
    if (reopenSessionTimerRef.current !== null) {
      window.clearTimeout(reopenSessionTimerRef.current);
      reopenSessionTimerRef.current = null;
    }
  }, []);

  const scheduleEndOfTurnTimer = useCallback((waitMs: number) => {
    if (endOfTurnTimerRef.current !== null) {
      window.clearTimeout(endOfTurnTimerRef.current);
    }
    endOfTurnTimerRef.current = window.setTimeout(() => {
      endOfTurnTimerRef.current = null;
      if (
        llmStreamingRef.current ||
        pendingTtsChunksRef.current > 0 ||
        playerRef.current?.isPlaying()
      ) {
        return;
      }
      // If the user is still actively speaking right now, wait instead of cutting them off.
      if (isUserSpeakingRef.current) {
        scheduleEndOfTurnTimer(300);
        return;
      }
      if (hasSpeechTextRef.current && activeSessionStartedRef.current) {
        void finishAsrSessionRef.current();
      }
    }, waitMs);
  }, []);

  const scheduleReopenAsrSession = useCallback(
    (delayMs = 600) => {
      if (reopenSessionTimerRef.current !== null) {
        window.clearTimeout(reopenSessionTimerRef.current);
      }
      reopenSessionTimerRef.current = window.setTimeout(() => {
        reopenSessionTimerRef.current = null;
        if (
          micActiveRef.current &&
          settingsRef.current.interactionMode === 'hands-free' &&
          !llmStreamingRef.current &&
          pendingTtsChunksRef.current === 0 &&
          !playerRef.current?.isPlaying() &&
          !finalizingTurnRef.current
        ) {
          startNewAsrSessionRef.current();
        }
      }, delayMs);
    },
    [],
  );

  // Sync VoiceCapture options dynamically when settings change.
  useEffect(() => {
    captureRef.current?.updateOptions({
      mode: settings.interactionMode,
      deviceId: settings.micDeviceId || undefined,
      bargeInEnabled: settings.bargeInEnabled,
    });
  }, [settings.interactionMode, settings.micDeviceId, settings.bargeInEnabled]);

  const ensurePlayer = useCallback((): AudioQueuePlayer => {
    if (!playerRef.current) {
      playerRef.current = new AudioQueuePlayer((playing) => {
        if (!playing) {
          setPreviewingVoice(false);
          if (!llmStreamingRef.current && pendingTtsChunksRef.current === 0) {
            setPipelineState(micActiveRef.current ? 'listening' : 'idle');
            scheduleReopenAsrSession(600);
          }
        } else {
          if (endOfTurnTimerRef.current !== null) {
            window.clearTimeout(endOfTurnTimerRef.current);
            endOfTurnTimerRef.current = null;
          }
          setPipelineState('speaking');
        }
      });
    }
    return playerRef.current;
  }, [scheduleReopenAsrSession]);

  const abortCurrentTurn = useCallback(
    (keepListeningState = false) => {
      clearTurnTimers();
      generationIdRef.current += 1;
      pendingTtsChunksRef.current = 0;
      pendingTtsGenRef.current = generationIdRef.current;
      llmStreamingRef.current = false;
      if (llmAbortRef.current) {
        llmAbortRef.current.abort();
        llmAbortRef.current = null;
      }
      ttsWorkerRef.current?.postMessage({
        type: 'cancel',
        generationId: generationIdRef.current,
      });
      playerRef.current?.interrupt();
      setLiveAssistantCaption('');
      setPreviewingVoice(false);

      if (keepListeningState) {
        setPipelineState('listening');
      } else if (micActiveRef.current) {
        setPipelineState('listening');
      } else {
        setPipelineState('idle');
      }
    },
    [clearTurnTimers],
  );

  const ensureAsrWorker = useCallback(async (): Promise<Worker> => {
    if (!asrWorkerRef.current) {
      const worker = new Worker(
        new URL('../workers/tinyasr.worker.ts', import.meta.url),
        { type: 'module' },
      );

      worker.onmessage = (event: MessageEvent) => {
        const msg = event.data as Record<string, unknown>;
        if (msg.type === 'progress') {
          setAsrProgress({
            stage: (msg.stage as ModelLoadProgress['stage']) || 'downloading',
            progress: Number(msg.progress ?? 0),
            label: String(msg.label ?? 'Loading TinyASR...'),
            cached: Boolean(msg.cached),
          });
        } else if (msg.type === 'ready') {
          asrReadyRef.current = true;
          const engine = String(msg.engine ?? 'TinyASR WASM');
          setMetrics((prev) => ({ ...prev, asrEngine: engine }));
          setAsrProgress({
            stage: 'ready',
            progress: 100,
            label: `${engine} ready`,
            backend: engine,
          });
        } else if (msg.type === 'modelLoaded') {
          const file = String(msg.file);
          loadedAsrFilesRef.current.add(file);
          setMetrics((prev) => ({
            ...prev,
            cachedAsrFiles: Array.from(loadedAsrFilesRef.current),
          }));
          setAsrProgress((prev) => ({
            stage: 'ready',
            progress: 100,
            label: `${file} ready`,
            cached: Boolean(msg.cached),
            backend: prev.backend,
          }));
          pendingModelLoadersRef.current.get(file)?.resolve();
          pendingModelLoadersRef.current.delete(file);
        } else if (msg.type === 'events') {
          if (
            !activeSessionStartedRef.current ||
            llmStreamingRef.current ||
            pendingTtsChunksRef.current > 0 ||
            playerRef.current?.isPlaying()
          ) {
            return;
          }
          const events = msg.events as TinyAsrEvent[];
          const prevText = getTranscriptText(transcriptStateRef.current, true);
          transcriptStateRef.current = applyTinyAsrEvents(
            transcriptStateRef.current,
            events,
          );
          const nextText = getTranscriptText(transcriptStateRef.current, true);
          const hasCommitOrReplace = events.some(
            (e) => e.type === 'commit' || e.type === 'replace',
          );
          const hasRealSpeechChars = /[\p{L}\p{N}]/u.test(nextText);

          if (nextText && hasRealSpeechChars) {
            setLiveUserCaption(nextText);
            hasSpeechTextRef.current = true;
            if (
              settingsRef.current.interactionMode === 'hands-free' &&
              (nextText !== prevText || hasCommitOrReplace)
            ) {
              const waitMs = hasCommitOrReplace
                ? Math.min(650, settingsRef.current.pauseToleranceMs)
                : settingsRef.current.pauseToleranceMs;
              scheduleEndOfTurnTimer(waitMs);
            }
          }
        } else if (msg.type === 'finished') {
          const requestId = String(msg.requestId);
          const resolver = pendingFinishRef.current.get(requestId);
          pendingFinishRef.current.delete(requestId);
          resolver?.({
            events: (msg.events as TinyAsrEvent[]) ?? [],
            latencyMs: Number(msg.latencyMs ?? 0),
          });
        } else if (msg.type === 'error') {
          const errMsg = String(msg.message ?? 'TinyASR error');
          setAsrProgress({
            stage: 'error',
            progress: 0,
            label: 'TinyASR error',
            error: errMsg,
          });
          setErrorMessage(errMsg);
          for (const [, pending] of pendingModelLoadersRef.current) {
            pending.reject(new Error(errMsg));
          }
          pendingModelLoadersRef.current.clear();
        }
      };

      worker.onerror = (err) => {
        const msg = err.message || 'TinyASR worker failed to start.';
        setAsrProgress({ stage: 'error', progress: 0, label: msg, error: msg });
        setErrorMessage(msg);
      };

      asrWorkerRef.current = worker;
    }

    if (!asrInitPromiseRef.current) {
      asrInitPromiseRef.current = new Promise<void>((resolve, reject) => {
        const worker = asrWorkerRef.current!;
        const onReady = (ev: MessageEvent) => {
          const d = ev.data as { type?: string; message?: string };
          if (d.type === 'ready') {
            worker.removeEventListener('message', onReady);
            resolve();
          } else if (d.type === 'error') {
            worker.removeEventListener('message', onReady);
            asrInitPromiseRef.current = null;
            reject(new Error(d.message || 'TinyASR initialization failed'));
          }
        };
        worker.addEventListener('message', onReady);
        worker.postMessage({
          type: 'init',
          baseUrl: import.meta.env.BASE_URL || '/',
        });
      });
    }

    await asrInitPromiseRef.current;
    return asrWorkerRef.current!;
  }, [scheduleEndOfTurnTimer]);

  const ensureAsrLanguageLoaded = useCallback(
    async (langCode: string): Promise<void> => {
      const option = getAsrLanguageOption(langCode);
      const worker = await ensureAsrWorker();
      if (loadedAsrFilesRef.current.has(option.file)) return;

      await new Promise<void>((resolve, reject) => {
        pendingModelLoadersRef.current.set(option.file, { resolve, reject });
        worker.postMessage({
          type: 'loadModel',
          file: option.file,
          url: option.url,
          mb: option.mb,
        });
      });
    },
    [ensureAsrWorker],
  );

  const ensureTtsWorker = useCallback(async (): Promise<Worker> => {
    if (!ttsWorkerRef.current) {
      const worker = new Worker(
        new URL('../workers/tts.worker.ts', import.meta.url),
        { type: 'module' },
      );

      worker.onmessage = (event: MessageEvent) => {
        const msg = event.data as Record<string, unknown>;
        if (msg.type === 'progress') {
          setTtsProgress({
            stage: (msg.stage as ModelLoadProgress['stage']) || 'downloading',
            progress: Number(msg.progress ?? 0),
            label: String(msg.label ?? 'Loading Kokoro-82M...'),
          });
        } else if (msg.type === 'ready') {
          ttsReadyRef.current = true;
          const device = msg.device === 'webgpu' ? 'webgpu' : 'wasm';
          setMetrics((prev) => ({ ...prev, ttsDevice: device }));
          setTtsProgress({
            stage: 'ready',
            progress: 100,
            label: `Kokoro-82M ready (${device.toUpperCase()})`,
            backend: device,
          });
        } else if (msg.type === 'audio') {
          const genId = Number(msg.generationId);
          const isPreview = Boolean(msg.isPreview);
          if (!isPreview && genId !== generationIdRef.current) {
            return;
          }

          if (!isPreview && recordedTtfaForGenRef.current !== genId) {
            recordedTtfaForGenRef.current = genId;
            const ttsTtfa = ttsFirstChunkQueuedAtRef.current
              ? Math.round(performance.now() - ttsFirstChunkQueuedAtRef.current)
              : Number(msg.latencyMs ?? 0);
            const totalToVoice = turnStartTimeRef.current
              ? Math.round(performance.now() - turnStartTimeRef.current)
              : null;
            setMetrics((prev) => ({
              ...prev,
              ttsTtfaMs: ttsTtfa,
              totalToVoiceMs: totalToVoice,
            }));
          }

          const pcm = msg.audio as Float32Array;
          const sr = Number(msg.samplingRate ?? 24000);
          ensurePlayer().enqueue(pcm, sr);
          if (!isPreview && pendingTtsGenRef.current === genId) {
            pendingTtsChunksRef.current = Math.max(
              0,
              pendingTtsChunksRef.current - 1,
            );
          }
        } else if (msg.type === 'error') {
          const errMsg = String(msg.message ?? 'Kokoro-82M TTS error');
          pendingTtsChunksRef.current = 0;
          setTtsProgress({
            stage: 'error',
            progress: 0,
            label: 'Kokoro-82M error',
            error: errMsg,
          });
          setPreviewingVoice(false);
          setErrorMessage(errMsg);
          if (
            !llmStreamingRef.current &&
            (pipelineStateRef.current === 'thinking' ||
              pipelineStateRef.current === 'speaking')
          ) {
            setPipelineState(micActiveRef.current ? 'listening' : 'idle');
            scheduleReopenAsrSession(500);
          }
        }
      };

      worker.onerror = (err) => {
        const msg = err.message || 'Kokoro-82M worker failed to start.';
        pendingTtsChunksRef.current = 0;
        setTtsProgress({ stage: 'error', progress: 0, label: msg, error: msg });
        setErrorMessage(msg);
        if (
          !llmStreamingRef.current &&
          (pipelineStateRef.current === 'thinking' ||
            pipelineStateRef.current === 'speaking')
        ) {
          setPipelineState(micActiveRef.current ? 'listening' : 'idle');
          scheduleReopenAsrSession(500);
        }
      };

      ttsWorkerRef.current = worker;
    }

    if (!ttsInitPromiseRef.current) {
      ttsInitPromiseRef.current = new Promise<void>((resolve, reject) => {
        const worker = ttsWorkerRef.current!;
        const onReady = (ev: MessageEvent) => {
          const d = ev.data as { type?: string; message?: string };
          if (d.type === 'ready') {
            worker.removeEventListener('message', onReady);
            resolve();
          } else if (d.type === 'error') {
            worker.removeEventListener('message', onReady);
            ttsInitPromiseRef.current = null;
            reject(new Error(d.message || 'Kokoro-82M initialization failed'));
          }
        };
        worker.addEventListener('message', onReady);
        worker.postMessage({
          type: 'load',
          preferredBackend: settingsRef.current.ttsBackend,
        });
      });
    }

    await ttsInitPromiseRef.current;
    return ttsWorkerRef.current!;
  }, [ensurePlayer, scheduleReopenAsrSession]);

  const speakChunk = useCallback(
    (
      text: string,
      generationId: number,
      chunkIndex: number,
      langCode: string,
    ) => {
      const clean = sanitizeForSpeech(text);
      if (!clean) return;

      const langOpt = getAsrLanguageOption(langCode);
      const useFallbackSpeech = isNonLatinScript(clean) || !langOpt.usesKokoro;

      if (chunkIndex === 0 && ttsFirstChunkQueuedAtRef.current === null) {
        ttsFirstChunkQueuedAtRef.current = performance.now();
      }

      if (useFallbackSpeech) {
        ensurePlayer().speakFallbackWebSpeech(
          clean,
          langOpt.speechLangTag,
          settingsRef.current.speakingSpeed,
        );
        return;
      }

      if (pendingTtsGenRef.current !== generationId) {
        pendingTtsGenRef.current = generationId;
        pendingTtsChunksRef.current = 0;
      }
      pendingTtsChunksRef.current += 1;

      void ensureTtsWorker()
        .then((worker) => {
          if (generationId !== generationIdRef.current) {
            if (pendingTtsGenRef.current === generationId) {
              pendingTtsChunksRef.current = Math.max(
                0,
                pendingTtsChunksRef.current - 1,
              );
            }
            return;
          }
          worker.postMessage({
            type: 'speak',
            generationId,
            chunkIndex,
            text: clean,
            voice: settingsRef.current.kokoroVoice,
            speed: settingsRef.current.speakingSpeed,
          });
        })
        .catch((err) => {
          if (pendingTtsGenRef.current === generationId) {
            pendingTtsChunksRef.current = Math.max(
              0,
              pendingTtsChunksRef.current - 1,
            );
          }
          console.warn('Kokoro synthesis fallback triggered:', err);
          ensurePlayer().speakFallbackWebSpeech(
            clean,
            'en-US',
            settingsRef.current.speakingSpeed,
          );
        });
    },
    [ensurePlayer, ensureTtsWorker],
  );

  const handleUserTurn = useCallback(
    async (rawText: string, asrMs: number | null) => {
      const text = rawText.trim();
      if (!text) {
        setPipelineState(micActiveRef.current ? 'listening' : 'idle');
        return;
      }

      setErrorMessage(null);
      setLiveUserCaption('');

      const crisis = detectCrisis(text);
      if (crisis.triggered) {
        setCrisisAlert(crisis);
      }

      const userMsg: ChatMessage = {
        id: createId(),
        role: 'user',
        content: text,
        timestamp: Date.now(),
        language: crisis.language,
        mood: moodRef.current,
        crisisFlag: crisis.triggered,
      };

      const nextHistory = [...messagesRef.current, userMsg];
      messagesRef.current = nextHistory;
      setMessages(nextHistory);

      if (!apiConfigRef.current.apiKey.trim()) {
        const missingMsg: ChatMessage = {
          id: createId(),
          role: 'assistant',
          content:
            'I heard you clearly. Add your AI Brain API key using the key button above so I can reply thoughtfully.',
          timestamp: Date.now(),
        };
        setMessages((prev) => [...prev, missingMsg]);
        setPipelineState(micActiveRef.current ? 'listening' : 'idle');
        if (settingsRef.current.autoSpeak && ttsReadyRef.current) {
          speakChunk(missingMsg.content, ++generationIdRef.current, 0, 'en');
        }
        return;
      }

      // Cancel any previous generation before starting the new turn.
      abortCurrentTurn(true);
      const genId = generationIdRef.current;
      const controller = new AbortController();
      llmAbortRef.current = controller;
      llmStreamingRef.current = true;
      turnStartTimeRef.current = performance.now();
      ttsFirstChunkQueuedAtRef.current = null;
      recordedTtfaForGenRef.current = -1;

      setPipelineState('thinking');
      setLiveAssistantCaption('');
      setMetrics((prev) => ({
        ...prev,
        asrFinalizeMs: asrMs,
        llmTtftMs: null,
        ttsTtfaMs: null,
        totalToVoiceMs: null,
      }));

      const chunker = new SentenceChunker();
      let chunkIndex = 0;
      let fullReply = '';
      let llmTtftMs: number | null = null;
      const activeLang = settingsRef.current.asrLang;

      try {
        const systemPrompt = buildSystemPrompt({
          supportMode: settingsRef.current.supportMode,
          mood: moodRef.current,
          languageCode: activeLang,
          crisisFlag: crisis.triggered,
        });

        fullReply = await streamChatCompletion({
          config: apiConfigRef.current,
          messages: nextHistory,
          systemPrompt,
          signal: controller.signal,
          onFirstToken: () => {
            llmTtftMs = turnStartTimeRef.current
              ? Math.round(performance.now() - turnStartTimeRef.current)
              : null;
            setMetrics((prev) => ({ ...prev, llmTtftMs }));
          },
          onDelta: (delta) => {
            if (genId !== generationIdRef.current) return;
            setLiveAssistantCaption((prev) => prev + delta);
            if (settingsRef.current.autoSpeak) {
              const readyChunks = chunker.push(delta);
              for (const chunk of readyChunks) {
                speakChunk(chunk, genId, chunkIndex++, activeLang);
              }
            }
          },
        });

        if (genId !== generationIdRef.current) {
          return;
        }

        if (settingsRef.current.autoSpeak) {
          const tailChunks = chunker.flush();
          for (const chunk of tailChunks) {
            speakChunk(chunk, genId, chunkIndex++, activeLang);
          }
        }

        llmStreamingRef.current = false;
        const cleanReply = sanitizeForSpeech(fullReply) || fullReply.trim();
        setLiveAssistantCaption('');

        if (cleanReply) {
          const assistantMsg: ChatMessage = {
            id: createId(),
            role: 'assistant',
            content: cleanReply,
            timestamp: Date.now(),
            language: crisis.language,
          };
          setMessages((prev) => [...prev, assistantMsg]);
        }

        if (
          !playerRef.current?.isPlaying() &&
          pendingTtsChunksRef.current === 0 &&
          (!settingsRef.current.autoSpeak || chunkIndex === 0)
        ) {
          setPipelineState(micActiveRef.current ? 'listening' : 'idle');
          scheduleReopenAsrSession(500);
        }
      } catch (error) {
        llmStreamingRef.current = false;
        if (controller.signal.aborted || genId !== generationIdRef.current) {
          return;
        }
        const message =
          error instanceof Error ? error.message : 'Unable to reach AI Brain.';
        setErrorMessage(message);
        setLiveAssistantCaption('');
        setPipelineState(micActiveRef.current ? 'listening' : 'idle');
        scheduleReopenAsrSession(250);
      } finally {
        if (llmAbortRef.current === controller) {
          llmAbortRef.current = null;
        }
      }
    },
    [abortCurrentTurn, scheduleReopenAsrSession, speakChunk],
  );

  useEffect(() => {
    handleUserTurnRef.current = handleUserTurn;
  }, [handleUserTurn]);

  const startNewAsrSession = useCallback(() => {
    const worker = asrWorkerRef.current;
    if (!worker || !asrReadyRef.current) return;
    const langOpt = getAsrLanguageOption(settingsRef.current.asrLang);
    if (!loadedAsrFilesRef.current.has(langOpt.file)) return;
    if (endOfTurnTimerRef.current !== null) {
      window.clearTimeout(endOfTurnTimerRef.current);
      endOfTurnTimerRef.current = null;
    }
    transcriptStateRef.current = createEmptyTranscriptState();
    hasSpeechTextRef.current = false;
    setLiveUserCaption('');
    worker.postMessage({
      type: 'startSession',
      file: langOpt.file,
      lang: langOpt.code,
    });
    activeSessionStartedRef.current = true;
  }, []);

  useEffect(() => {
    startNewAsrSessionRef.current = startNewAsrSession;
  }, [startNewAsrSession]);

  const finishAsrSessionAndRespond = useCallback(async () => {
    if (
      finalizingTurnRef.current ||
      !activeSessionStartedRef.current ||
      !asrWorkerRef.current ||
      llmStreamingRef.current ||
      pendingTtsChunksRef.current > 0 ||
      playerRef.current?.isPlaying()
    ) {
      return;
    }
    if (endOfTurnTimerRef.current !== null) {
      window.clearTimeout(endOfTurnTimerRef.current);
      endOfTurnTimerRef.current = null;
    }

    finalizingTurnRef.current = true;
    activeSessionStartedRef.current = false;
    const cachedText = getTranscriptText(transcriptStateRef.current, true);
    setPipelineState('transcribing');

    try {
      const requestId = createId();
      const { events, latencyMs } = await new Promise<{
        events: TinyAsrEvent[];
        latencyMs: number;
      }>((resolve) => {
        pendingFinishRef.current.set(requestId, resolve);
        asrWorkerRef.current!.postMessage({ type: 'finishSession', requestId });
      });

      transcriptStateRef.current = applyTinyAsrEvents(
        transcriptStateRef.current,
        events,
      );
      const finalText =
        getTranscriptText(transcriptStateRef.current, true) || cachedText;
      transcriptStateRef.current = createEmptyTranscriptState();
      hasSpeechTextRef.current = false;

      if (!finalText.trim()) {
        setPipelineState(micActiveRef.current ? 'listening' : 'idle');
        if (
          micActiveRef.current &&
          settingsRef.current.interactionMode === 'hands-free'
        ) {
          startNewAsrSessionRef.current();
        }
        return;
      }

      await handleUserTurnRef.current(finalText, latencyMs);
    } finally {
      finalizingTurnRef.current = false;
    }
  }, []);

  useEffect(() => {
    finishAsrSessionRef.current = finishAsrSessionAndRespond;
  }, [finishAsrSessionAndRespond]);

  const ensureCapture = useCallback((): VoiceCapture => {
    if (!captureRef.current) {
      captureRef.current = new VoiceCapture({
        mode: settingsRef.current.interactionMode,
        deviceId: settingsRef.current.micDeviceId || undefined,
        bargeInEnabled: settingsRef.current.bargeInEnabled,
        isAiActive: () =>
          finalizingTurnRef.current ||
          llmStreamingRef.current ||
          pendingTtsChunksRef.current > 0 ||
          pipelineStateRef.current === 'transcribing' ||
          pipelineStateRef.current === 'thinking' ||
          pipelineStateRef.current === 'speaking' ||
          Boolean(playerRef.current?.isPlaying()),
        onLevel: (level) => {
          micLevelRef.current = level;
        },
        onPitch: (pitchHz) => {
          micPitchRef.current = pitchHz;
        },
        onSpeechActivity: (isSpeaking) => {
          const wasSpeaking = isUserSpeakingRef.current;
          isUserSpeakingRef.current = isSpeaking;
          // When the user finishes speaking and we already have partial words,
          // finalize promptly after a short grace window so replies never hang.
          if (
            wasSpeaking &&
            !isSpeaking &&
            hasSpeechTextRef.current &&
            activeSessionStartedRef.current &&
            settingsRef.current.interactionMode === 'hands-free' &&
            !llmStreamingRef.current &&
            pendingTtsChunksRef.current === 0 &&
            !playerRef.current?.isPlaying()
          ) {
            scheduleEndOfTurnTimer(
              Math.min(550, settingsRef.current.pauseToleranceMs),
            );
          }
        },
        onBargeIn: () => {
          abortCurrentTurn(true);
          startNewAsrSessionRef.current();
          setPipelineState('listening');
        },
        onChunk: (pcm) => {
          if (!activeSessionStartedRef.current || !asrWorkerRef.current) return;
          asrWorkerRef.current.postMessage({ type: 'pushAudio', pcm }, [
            pcm.buffer,
          ]);
        },
        onUtteranceEnd: () => {
          void finishAsrSessionRef.current();
        },
      });
    }
    return captureRef.current;
  }, [abortCurrentTurn, scheduleEndOfTurnTimer]);

  const preloadModels = useCallback(async () => {
    setErrorMessage(null);
    setPipelineState('loading');
    try {
      await Promise.all([
        ensureAsrLanguageLoaded(settingsRef.current.asrLang),
        ensureTtsWorker(),
      ]);
      setPipelineState(micActiveRef.current ? 'listening' : 'idle');
    } catch (error) {
      const msg =
        error instanceof Error ? error.message : 'Failed to load local models.';
      setErrorMessage(msg);
      setPipelineState('error');
    }
  }, [ensureAsrLanguageLoaded, ensureTtsWorker]);

  const toggleListening = useCallback(async () => {
    if (togglingMicRef.current) return;
    togglingMicRef.current = true;
    setErrorMessage(null);

    try {
      await ensurePlayer().unlock();

      if (micActiveRef.current) {
        clearTurnTimers();
        captureRef.current?.stop();
        asrWorkerRef.current?.postMessage({ type: 'abortSession' });
        activeSessionStartedRef.current = false;
        finalizingTurnRef.current = false;
        hasSpeechTextRef.current = false;
        micLevelRef.current = 0;
        micPitchRef.current = null;
        setMicActive(false);
        micActiveRef.current = false;
        setIsHoldingPtt(false);
        setLiveUserCaption('');
        if (pipelineStateRef.current === 'listening' || pipelineStateRef.current === 'transcribing') {
          setPipelineState('idle');
        }
        return;
      }

      setPipelineState('loading');
      await ensureAsrLanguageLoaded(settingsRef.current.asrLang);
      // Warm Kokoro-82M in the background so English voice replies start immediately.
      if (settingsRef.current.autoSpeak && getAsrLanguageOption(settingsRef.current.asrLang).usesKokoro) {
        void ensureTtsWorker().catch(() => {});
      }
      await ensureCapture().start();
      setMicActive(true);
      micActiveRef.current = true;
      setPipelineState('listening');
      if (settingsRef.current.interactionMode === 'hands-free') {
        startNewAsrSession();
      }
    } catch (error) {
      const msg =
        error instanceof Error
          ? error.message
          : 'Could not start voice pipeline.';
      setErrorMessage(msg);
      setMicActive(false);
      micActiveRef.current = false;
      setPipelineState('error');
    } finally {
      togglingMicRef.current = false;
    }
  }, [
    clearTurnTimers,
    ensureAsrLanguageLoaded,
    ensureCapture,
    ensurePlayer,
    ensureTtsWorker,
    startNewAsrSession,
  ]);

  const startPtt = useCallback(async () => {
    await ensurePlayer().unlock();
    if (!micActiveRef.current) {
      await toggleListening();
    }
    if (!micActiveRef.current) return;
    setIsHoldingPtt(true);
    startNewAsrSession();
    captureRef.current?.startPushToTalk();
  }, [ensurePlayer, startNewAsrSession, toggleListening]);

  const stopPtt = useCallback(() => {
    if (!isHoldingPtt) return;
    setIsHoldingPtt(false);
    captureRef.current?.stopPushToTalk();
  }, [isHoldingPtt]);

  const stopSpeaking = useCallback(() => {
    abortCurrentTurn(micActiveRef.current);
    scheduleReopenAsrSession(500);
  }, [abortCurrentTurn, scheduleReopenAsrSession]);

  const sendTextMessage = useCallback(
    async (text: string) => {
      await ensurePlayer().unlock();
      if (settingsRef.current.autoSpeak && getAsrLanguageOption(settingsRef.current.asrLang).usesKokoro) {
        void ensureTtsWorker().catch(() => {});
      }
      await handleUserTurn(text, null);
    },
    [ensurePlayer, ensureTtsWorker, handleUserTurn],
  );

  const previewVoice = useCallback(
    (voiceId?: KokoroVoiceId) => {
      const targetVoice = voiceId ?? settingsRef.current.kokoroVoice;
      setPreviewingVoice(true);
      setErrorMessage(null);
      void ensurePlayer()
        .unlock()
        .then(() => ensureTtsWorker())
        .then((worker) => {
          worker.postMessage({
            type: 'preview',
            voice: targetVoice,
            speed: settingsRef.current.speakingSpeed,
            text: "Hi, I'm Ravisha. Take a slow, gentle breath — I'm right here to listen.",
          });
        })
        .catch((err) => {
          setPreviewingVoice(false);
          setErrorMessage(
            err instanceof Error ? err.message : 'Unable to preview voice.',
          );
        });
    },
    [ensurePlayer, ensureTtsWorker],
  );

  const replayMessage = useCallback(
    (message: ChatMessage) => {
      void ensurePlayer().unlock();
      abortCurrentTurn(micActiveRef.current);
      const genId = generationIdRef.current;
      ttsFirstChunkQueuedAtRef.current = performance.now();
      const lang = message.language === 'en' || !message.language ? 'en' : settingsRef.current.asrLang;
      speakChunk(message.content, genId, 0, lang);
    },
    [abortCurrentTurn, ensurePlayer, speakChunk],
  );

  const updateSettings = useCallback(
    (partial: Partial<UserSettings>) => {
      setSettings((prev) => {
        const next = { ...prev, ...partial };
        // Pre-fetch new TinyASR pack immediately when user switches language while mic is live.
        if (partial.asrLang && partial.asrLang !== prev.asrLang && micActiveRef.current) {
          void ensureAsrLanguageLoaded(partial.asrLang).catch((err) => {
            setErrorMessage(
              err instanceof Error ? err.message : 'Failed to load language pack.',
            );
          });
        }
        // Restart capture cleanly if the user switches microphones while active.
        if (
          partial.micDeviceId !== undefined &&
          partial.micDeviceId !== prev.micDeviceId &&
          micActiveRef.current &&
          captureRef.current
        ) {
          captureRef.current.stop();
          captureRef.current.updateOptions({
            deviceId: partial.micDeviceId || undefined,
          });
          void captureRef.current.start().catch((err) => {
            setErrorMessage(
              err instanceof Error ? err.message : 'Failed to switch microphone.',
            );
            setMicActive(false);
            micActiveRef.current = false;
            setPipelineState('error');
          });
        }
        // Reload Kokoro-82M worker cleanly when user switches WASM Studio vs WebGPU.
        if (
          partial.ttsBackend &&
          partial.ttsBackend !== prev.ttsBackend &&
          ttsWorkerRef.current
        ) {
          ttsReadyRef.current = false;
          ttsInitPromiseRef.current = null;
          setTtsProgress({
            stage: 'loading',
            progress: 10,
            label:
              partial.ttsBackend === 'webgpu'
                ? 'Switching Kokoro-82M to WebGPU (fp32)...'
                : 'Switching Kokoro-82M to WASM Studio (q8)...',
          });
          ttsWorkerRef.current.postMessage({
            type: 'load',
            preferredBackend: partial.ttsBackend,
          });
        }
        return next;
      });
    },
    [ensureAsrLanguageLoaded],
  );

  const saveApiConfig = useCallback((next: ApiConfig) => {
    setApiConfig(next);
    try {
      localStorage.removeItem(STORAGE_API_LOCAL_KEY);
      sessionStorage.removeItem(STORAGE_API_SESSION_KEY);
      const payload = JSON.stringify(next);
      if (next.storageMode === 'session') {
        sessionStorage.setItem(STORAGE_API_SESSION_KEY, payload);
      } else {
        localStorage.setItem(STORAGE_API_LOCAL_KEY, payload);
      }
    } catch {
      // Ignore storage write errors.
    }
  }, []);

  const clearApiKey = useCallback(() => {
    setApiConfig((prev) => ({ ...prev, apiKey: '' }));
    try {
      localStorage.removeItem(STORAGE_API_LOCAL_KEY);
      sessionStorage.removeItem(STORAGE_API_SESSION_KEY);
    } catch {
      // Ignore storage errors.
    }
  }, []);

  const clearConversation = useCallback(() => {
    abortCurrentTurn(micActiveRef.current);
    setMessages([]);
    messagesRef.current = [];
    setCrisisAlert(null);
    setLiveUserCaption('');
    setLiveAssistantCaption('');
    try {
      localStorage.removeItem(STORAGE_MESSAGES_KEY);
    } catch {
      // Ignore storage errors.
    }
  }, [abortCurrentTurn]);

  const exportConversation = useCallback((format: 'md' | 'json') => {
    const items = messagesRef.current;
    if (items.length === 0) return;

    const stamp = new Date().toISOString().slice(0, 19).replace(/[T:]/g, '-');
    let content = '';
    let mime = 'text/plain';
    let ext = 'md';

    if (format === 'json') {
      content = JSON.stringify(items, null, 2);
      mime = 'application/json';
      ext = 'json';
    } else {
      content = `# Ravisha Conversation (${new Date().toLocaleDateString()})\n\n${items
        .map(
          (m) =>
            `**${m.role === 'assistant' ? 'Ravisha' : 'You'}** _(${new Date(m.timestamp).toLocaleTimeString()})_\n${m.content}`,
        )
        .join('\n\n---\n\n')}\n`;
      mime = 'text/markdown';
      ext = 'md';
    }

    const blob = new Blob([content], { type: mime });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = `ravisha-session-${stamp}.${ext}`;
    a.click();
    window.setTimeout(() => URL.revokeObjectURL(url), 1000);
  }, []);

  const getAiLevel = useCallback(() => playerRef.current?.getLevel() ?? 0, []);
  const getMicBars = useCallback(
    (count: number) => captureRef.current?.getFrequencyBins(count) ?? [],
    [],
  );

  // Cleanup on unmount.
  useEffect(() => {
    return () => {
      clearTurnTimers();
      captureRef.current?.stop();
      playerRef.current?.dispose();
      llmAbortRef.current?.abort();
      asrWorkerRef.current?.terminate();
      ttsWorkerRef.current?.terminate();
    };
  }, [clearTurnTimers]);

  return {
    pipelineState,
    errorMessage,
    micActive,
    isHoldingPtt,
    settings,
    apiConfig,
    messages,
    liveUserCaption,
    liveAssistantCaption,
    selectedMood,
    crisisAlert,
    asrProgress,
    ttsProgress,
    metrics,
    previewingVoice,
    micLevelRef,
    micPitchRef,
    getMicBars,
    getAiLevel,
    updateSettings,
    saveApiConfig,
    clearApiKey,
    setSelectedMood,
    dismissCrisisAlert: () => setCrisisAlert(null),
    clearError: () => setErrorMessage(null),
    toggleListening,
    startPtt,
    stopPtt,
    stopSpeaking,
    sendTextMessage,
    preloadModels,
    previewVoice,
    replayMessage,
    clearConversation,
    exportConversation,
  };
}
