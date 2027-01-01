export type ProviderId = 'gemini' | 'groq' | 'openai' | 'openrouter';

export type KeyStorageMode = 'local' | 'session';

export interface ApiConfig {
  provider: ProviderId;
  apiKey: string;
  model: string;
  customBaseUrl: string;
  storageMode: KeyStorageMode;
}

export type TinyAsrLangCode =
  | 'en'
  | 'hi-Deva'
  | 'hi'
  | 'bn'
  | 'mr-Deva'
  | 'ta'
  | 'te'
  | 'kn'
  | 'ml'
  | 'gu'
  | 'pa'
  | 'es'
  | 'it'
  | 'pt'
  | 'fr'
  | 'de';

export interface TinyAsrLanguageOption {
  code: TinyAsrLangCode;
  label: string;
  nativeName: string;
  file: string;
  url: string;
  mb: number;
  baseLang: string;
  speechLangTag: string;
  usesKokoro: boolean;
}

export type KokoroVoiceId =
  | 'af_heart'
  | 'af_nicole'
  | 'af_bella'
  | 'af_sky'
  | 'bf_emma'
  | 'am_michael'
  | 'bm_george';

export interface KokoroVoiceOption {
  id: KokoroVoiceId;
  name: string;
  accent: string;
  gender: 'Female' | 'Male';
  grade: string;
  description: string;
}

export type SupportMode = 'empathetic' | 'cbt' | 'grounding' | 'sleep';

export type MoodId =
  | 'calm'
  | 'anxious'
  | 'sad'
  | 'overwhelmed'
  | 'tired'
  | 'hopeful';

export type InteractionMode = 'hands-free' | 'push-to-talk';

export type TtsBackend = 'wasm' | 'webgpu';

export type ThemeMode = 'evening' | 'morning';

export type PipelineState =
  | 'idle'
  | 'loading'
  | 'listening'
  | 'transcribing'
  | 'thinking'
  | 'speaking'
  | 'error';

export interface ChatMessage {
  id: string;
  role: 'user' | 'assistant';
  content: string;
  timestamp: number;
  language?: string;
  mood?: MoodId | null;
  interrupted?: boolean;
  crisisFlag?: boolean;
}

export interface ModelLoadProgress {
  stage: 'idle' | 'downloading' | 'loading' | 'ready' | 'error';
  progress: number; // 0 to 100
  label: string;
  cached?: boolean;
  backend?: string;
  error?: string;
}

export interface PipelineMetrics {
  asrFinalizeMs: number | null;
  llmTtftMs: number | null;
  ttsTtfaMs: number | null;
  totalToVoiceMs: number | null;
  asrEngine: string | null;
  ttsDevice: 'webgpu' | 'wasm' | null;
  cachedAsrFiles: string[];
}

export interface CrisisMatch {
  triggered: boolean;
  language: string;
  matchedKeyword: string | null;
}

export interface TinyAsrWord {
  text: string;
  join?: boolean;
  start?: number;
  end?: number;
}

export type TinyAsrEvent =
  | { type: 'commit'; words: TinyAsrWord[] }
  | { type: 'replace'; words: TinyAsrWord[] }
  | { type: 'partial'; open: TinyAsrWord[]; tail: TinyAsrWord[] };

export interface UserSettings {
  asrLang: TinyAsrLangCode;
  micDeviceId: string;
  kokoroVoice: KokoroVoiceId;
  ttsBackend: TtsBackend;
  speakingSpeed: number;
  interactionMode: InteractionMode;
  pauseToleranceMs: number;
  supportMode: SupportMode;
  autoSpeak: boolean;
  theme: ThemeMode;
  showTelemetry: boolean;
  bargeInEnabled: boolean;
}

export interface ProviderPreset {
  id: ProviderId;
  name: string;
  badge: string;
  description: string;
  defaultModel: string;
  models: { id: string; label: string }[];
  baseUrl: string;
  keyPlaceholder: string;
  docsUrl: string;
}
