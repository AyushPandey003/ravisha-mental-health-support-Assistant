import type {
  KokoroVoiceOption,
  MoodId,
  ProviderPreset,
  SupportMode,
  TinyAsrLanguageOption,
  UserSettings,
} from '../types';

const TINYASR_HF_BASE =
  'https://huggingface.co/TelegramMessenger/TinyASR/resolve/main/models/';

export const SILERO_VAD_URL = `${TINYASR_HF_BASE}silero_vad.onnx.gz`;
export const TINYASR_CACHE_NAME = 'ravisha-tinyasr-v10';
export const KOKORO_MODEL_ID = 'onnx-community/Kokoro-82M-v1.0-ONNX';

export const TINYASR_LANGUAGES: TinyAsrLanguageOption[] = [
  {
    code: 'en',
    label: 'English',
    nativeName: 'English',
    file: 'en-ru-uk.tzf',
    url: `${TINYASR_HF_BASE}en-ru-uk.tzf.gz`,
    mb: 33.4,
    baseLang: 'en',
    speechLangTag: 'en-US',
    usesKokoro: true,
  },
  {
    code: 'hi-Deva',
    label: 'Hindi (Devanagari)',
    nativeName: 'हिन्दी',
    file: 'hi-mr-ur.tzf',
    url: `${TINYASR_HF_BASE}hi-mr-ur.tzf.gz`,
    mb: 31.8,
    baseLang: 'hi',
    speechLangTag: 'hi-IN',
    usesKokoro: false,
  },
  {
    code: 'hi',
    label: 'Hindi / Hinglish',
    nativeName: 'हिन्दी + English',
    file: 'hi-mr-ur.tzf',
    url: `${TINYASR_HF_BASE}hi-mr-ur.tzf.gz`,
    mb: 31.8,
    baseLang: 'hi',
    speechLangTag: 'hi-IN',
    usesKokoro: false,
  },
  {
    code: 'bn',
    label: 'Bengali',
    nativeName: 'বাংলা',
    file: 'bn.tzf',
    url: `${TINYASR_HF_BASE}bn.tzf.gz`,
    mb: 34.2,
    baseLang: 'bn',
    speechLangTag: 'bn-IN',
    usesKokoro: false,
  },
  {
    code: 'mr-Deva',
    label: 'Marathi',
    nativeName: 'मराठी',
    file: 'hi-mr-ur.tzf',
    url: `${TINYASR_HF_BASE}hi-mr-ur.tzf.gz`,
    mb: 31.8,
    baseLang: 'mr',
    speechLangTag: 'mr-IN',
    usesKokoro: false,
  },
  {
    code: 'ta',
    label: 'Tamil',
    nativeName: 'தமிழ்',
    file: 'ta-te-kn-ml.tzf',
    url: `${TINYASR_HF_BASE}ta-te-kn-ml.tzf.gz`,
    mb: 37.0,
    baseLang: 'ta',
    speechLangTag: 'ta-IN',
    usesKokoro: false,
  },
  {
    code: 'te',
    label: 'Telugu',
    nativeName: 'తెలుగు',
    file: 'ta-te-kn-ml.tzf',
    url: `${TINYASR_HF_BASE}ta-te-kn-ml.tzf.gz`,
    mb: 37.0,
    baseLang: 'te',
    speechLangTag: 'te-IN',
    usesKokoro: false,
  },
  {
    code: 'kn',
    label: 'Kannada',
    nativeName: 'ಕನ್ನಡ',
    file: 'ta-te-kn-ml.tzf',
    url: `${TINYASR_HF_BASE}ta-te-kn-ml.tzf.gz`,
    mb: 37.0,
    baseLang: 'kn',
    speechLangTag: 'kn-IN',
    usesKokoro: false,
  },
  {
    code: 'ml',
    label: 'Malayalam',
    nativeName: 'മലയാളം',
    file: 'ta-te-kn-ml.tzf',
    url: `${TINYASR_HF_BASE}ta-te-kn-ml.tzf.gz`,
    mb: 37.0,
    baseLang: 'ml',
    speechLangTag: 'ml-IN',
    usesKokoro: false,
  },
  {
    code: 'gu',
    label: 'Gujarati',
    nativeName: 'ગુજરાતી',
    file: 'gu-bn-pa-si-or-as.tzf',
    url: `${TINYASR_HF_BASE}gu-bn-pa-si-or-as.tzf.gz`,
    mb: 36.5,
    baseLang: 'gu',
    speechLangTag: 'gu-IN',
    usesKokoro: false,
  },
  {
    code: 'pa',
    label: 'Punjabi',
    nativeName: 'ਪੰਜਾਬੀ',
    file: 'gu-bn-pa-si-or-as.tzf',
    url: `${TINYASR_HF_BASE}gu-bn-pa-si-or-as.tzf.gz`,
    mb: 36.5,
    baseLang: 'pa',
    speechLangTag: 'pa-IN',
    usesKokoro: false,
  },
  {
    code: 'es',
    label: 'Spanish',
    nativeName: 'Español',
    file: 'en-es-it-pt.tzf',
    url: `${TINYASR_HF_BASE}en-es-it-pt.tzf.gz`,
    mb: 32.2,
    baseLang: 'es',
    speechLangTag: 'es-ES',
    usesKokoro: false,
  },
  {
    code: 'fr',
    label: 'French',
    nativeName: 'Français',
    file: 'fr-de.tzf',
    url: `${TINYASR_HF_BASE}fr-de.tzf.gz`,
    mb: 32.3,
    baseLang: 'fr',
    speechLangTag: 'fr-FR',
    usesKokoro: false,
  },
  {
    code: 'de',
    label: 'German',
    nativeName: 'Deutsch',
    file: 'fr-de.tzf',
    url: `${TINYASR_HF_BASE}fr-de.tzf.gz`,
    mb: 32.3,
    baseLang: 'de',
    speechLangTag: 'de-DE',
    usesKokoro: false,
  },
  {
    code: 'it',
    label: 'Italian',
    nativeName: 'Italiano',
    file: 'en-es-it-pt.tzf',
    url: `${TINYASR_HF_BASE}en-es-it-pt.tzf.gz`,
    mb: 32.2,
    baseLang: 'it',
    speechLangTag: 'it-IT',
    usesKokoro: false,
  },
  {
    code: 'pt',
    label: 'Portuguese',
    nativeName: 'Português',
    file: 'en-es-it-pt.tzf',
    url: `${TINYASR_HF_BASE}en-es-it-pt.tzf.gz`,
    mb: 32.2,
    baseLang: 'pt',
    speechLangTag: 'pt-BR',
    usesKokoro: false,
  },
];

export const KOKORO_VOICES: KokoroVoiceOption[] = [
  {
    id: 'af_heart',
    name: 'Heart',
    accent: 'American',
    gender: 'Female',
    grade: 'A',
    description: 'Warm, deeply human, and compassionate. Best default voice for Ravisha.',
  },
  {
    id: 'af_nicole',
    name: 'Nicole',
    accent: 'American',
    gender: 'Female',
    grade: 'B-',
    description: 'Soft, calm, close-mic warmth suited for quiet late-night check-ins.',
  },
  {
    id: 'af_bella',
    name: 'Bella',
    accent: 'American',
    gender: 'Female',
    grade: 'A-',
    description: 'Kind, gentle, and naturally expressive with clear pacing.',
  },
  {
    id: 'af_sky',
    name: 'Sky',
    accent: 'American',
    gender: 'Female',
    grade: 'C+',
    description: 'Light, airy, and reassuring conversational tone.',
  },
  {
    id: 'bf_emma',
    name: 'Emma',
    accent: 'British',
    gender: 'Female',
    grade: 'B-',
    description: 'Composed, poised, and soothing British voice.',
  },
  {
    id: 'am_michael',
    name: 'Michael',
    accent: 'American',
    gender: 'Male',
    grade: 'C+',
    description: 'Grounded, steady, and calm baritone presence.',
  },
  {
    id: 'bm_george',
    name: 'George',
    accent: 'British',
    gender: 'Male',
    grade: 'C',
    description: 'Gentle, reassuring British voice with measured cadence.',
  },
];

export const PROVIDER_PRESETS: ProviderPreset[] = [
  {
    id: 'gemini',
    name: 'Google Gemini',
    badge: 'Recommended',
    description: 'Fast streaming, generous free tier, strong multilingual empathy.',
    defaultModel: 'gemini-2.5-flash',
    models: [
      { id: 'gemini-2.5-flash', label: 'Gemini 2.5 Flash (Balanced)' },
      { id: 'gemini-2.5-flash-lite', label: 'Gemini 2.5 Flash Lite (Fastest)' },
      { id: 'gemini-2.0-flash', label: 'Gemini 2.0 Flash' },
    ],
    baseUrl: 'https://generativelanguage.googleapis.com/v1beta',
    keyPlaceholder: 'AIza...',
    docsUrl: 'https://aistudio.google.com/apikey',
  },
  {
    id: 'groq',
    name: 'Groq',
    badge: 'Ultra-Low Latency',
    description: 'Blazing-fast LPU streaming for near-instant voice turn-taking.',
    defaultModel: 'llama-3.3-70b-versatile',
    models: [
      { id: 'llama-3.3-70b-versatile', label: 'Llama 3.3 70B Versatile' },
      { id: 'llama-3.1-8b-instant', label: 'Llama 3.1 8B Instant' },
    ],
    baseUrl: 'https://api.groq.com/openai/v1',
    keyPlaceholder: 'gsk_...',
    docsUrl: 'https://console.groq.com/keys',
  },
  {
    id: 'openai',
    name: 'OpenAI',
    badge: 'Versatile',
    description: 'Warm conversational nuance with GPT-4.1 Mini and GPT-4o Mini.',
    defaultModel: 'gpt-4o-mini',
    models: [
      { id: 'gpt-4o-mini', label: 'GPT-4o Mini (Fast & Warm)' },
      { id: 'gpt-4.1-mini', label: 'GPT-4.1 Mini' },
      { id: 'gpt-4o', label: 'GPT-4o' },
    ],
    baseUrl: 'https://api.openai.com/v1',
    keyPlaceholder: 'sk-...',
    docsUrl: 'https://platform.openai.com/api-keys',
  },
  {
    id: 'openrouter',
    name: 'OpenRouter / Custom',
    badge: 'Flexible',
    description: 'Use any OpenAI-compatible provider, model, or local proxy URL.',
    defaultModel: 'google/gemini-2.5-flash',
    models: [
      { id: 'google/gemini-2.5-flash', label: 'Gemini 2.5 Flash (via OpenRouter)' },
      { id: 'anthropic/claude-3.5-haiku', label: 'Claude 3.5 Haiku' },
      { id: 'meta-llama/llama-3.3-70b-instruct', label: 'Llama 3.3 70B Instruct' },
    ],
    baseUrl: 'https://openrouter.ai/api/v1',
    keyPlaceholder: 'sk-or-...',
    docsUrl: 'https://openrouter.ai/keys',
  },
];

export const SUPPORT_MODES: {
  id: SupportMode;
  label: string;
  description: string;
}[] = [
  {
    id: 'empathetic',
    label: 'Empathetic Listener',
    description: 'Warm reflection, emotional validation, and gentle presence.',
  },
  {
    id: 'cbt',
    label: 'CBT Reframing',
    description: 'Kind, structured help examining unhelpful thought loops.',
  },
  {
    id: 'grounding',
    label: 'Gentle Grounding',
    description: 'Steady breathwork, somatic anchors, and present-moment calm.',
  },
  {
    id: 'sleep',
    label: 'Sleep & Wind-Down',
    description: 'Slow, soft pacing to ease racing thoughts before rest.',
  },
];

export const MOOD_OPTIONS: {
  id: MoodId;
  label: string;
  dot: string;
}[] = [
  { id: 'calm', label: 'Calm', dot: '#5eead4' },
  { id: 'anxious', label: 'Anxious', dot: '#fbbf24' },
  { id: 'sad', label: 'Low', dot: '#93c5fd' },
  { id: 'overwhelmed', label: 'Overwhelmed', dot: '#f9a8d4' },
  { id: 'tired', label: 'Drained', dot: '#c4b5fd' },
  { id: 'hopeful', label: 'Hopeful', dot: '#86efac' },
];

export const DEFAULT_SETTINGS: UserSettings = {
  asrLang: 'en',
  micDeviceId: '',
  kokoroVoice: 'af_heart',
  ttsBackend: 'wasm',
  speakingSpeed: 1.0,
  interactionMode: 'hands-free',
  pauseToleranceMs: 1050,
  supportMode: 'empathetic',
  autoSpeak: true,
  theme: 'evening',
  showTelemetry: true,
  bargeInEnabled: false,
};

export function getAsrLanguageOption(code: string): TinyAsrLanguageOption {
  return (
    TINYASR_LANGUAGES.find((lang) => lang.code === code) ?? TINYASR_LANGUAGES[0]
  );
}

export function getProviderPreset(id: string): ProviderPreset {
  return PROVIDER_PRESETS.find((p) => p.id === id) ?? PROVIDER_PRESETS[0];
}
