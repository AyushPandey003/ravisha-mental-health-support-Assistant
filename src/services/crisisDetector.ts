import type { CrisisMatch } from '../types';

export interface HelplineResource {
  region: string;
  name: string;
  number: string;
  tel?: string;
  url?: string;
  details: string;
}

export const CRISIS_HELPLINES: HelplineResource[] = [
  {
    region: 'India',
    name: 'Tele-MANAS (Govt. of India)',
    number: '14416',
    tel: 'tel:14416',
    details: '24/7 free, confidential mental health support in 20+ languages (also 1-800-891-4416).',
  },
  {
    region: 'India',
    name: 'iCall (TISS)',
    number: '9152987821',
    tel: 'tel:9152987821',
    details: 'Professional psychosocial counseling helpline (Mon–Sat, 8 AM–10 PM IST).',
  },
  {
    region: 'India',
    name: 'Vandrevala Foundation',
    number: '9999666555',
    tel: 'tel:9999666555',
    details: '24/7 multilingual crisis call & WhatsApp support across India.',
  },
  {
    region: 'US & Canada',
    name: '988 Suicide & Crisis Lifeline',
    number: '988',
    tel: 'tel:988',
    details: '24/7 free and confidential call or text support.',
  },
  {
    region: 'United Kingdom',
    name: 'Samaritans',
    number: '116 123',
    tel: 'tel:116123',
    details: '24/7 free listening support across the UK and Ireland.',
  },
  {
    region: 'International',
    name: 'Find A Helpline',
    number: 'findahelpline.com',
    url: 'https://findahelpline.com/',
    details: 'Free, verified local crisis helplines in 130+ countries.',
  },
];

const CRISIS_KEYWORDS: Record<string, string[]> = {
  en: [
    'suicide',
    'suicidal',
    'kill myself',
    'end my life',
    'want to die',
    'self harm',
    'self-harm',
    'hurt myself',
    'cutting myself',
    'no reason to live',
    'better off dead',
    'end it all',
    "can't go on",
    'cant go on',
    'give up on life',
  ],
  hi: [
    'आत्महत्या',
    'मरना चाहता',
    'मरना चाहती',
    'जान देना',
    'खुद को नुकसान',
    'मौत चाहता',
    'जीना नहीं चाहता',
    'खत्म करना चाहता',
    'कोई उम्मीद नहीं',
  ],
  bn: [
    'আত্মহত্যা',
    'মরতে চাই',
    'জীবন শেষ',
    'নিজেকে আঘাত',
    'বাঁচতে চাই না',
    'মরে যেতে চাই',
    'কোন আশা নেই',
  ],
  ta: ['தற்கொலை', 'சாக விரும்புகிறேன்', 'வாழ விரும்பவில்லை'],
  te: ['ఆత్మహత్య', 'చావాలనుకుంటున్నాను', 'బ్రతకాలని లేదు'],
  gu: ['આત્મહત્યા', 'મરવું છે', 'જીવવું નથી'],
  kn: ['ಆತ್ಮಹತ್ಯೆ', 'ಸಾಯಬೇಕು', 'ಬದುಕು ಬೇಡ'],
  ml: ['ആത്മഹത്യ', 'മരിക്കണം', 'ജീവിക്കണ്ട'],
  pa: ['ਖੁਦਕੁਸ਼ੀ', 'ਮਰਨਾ ਚਾਹੁੰਦਾ', 'ਜੀਣਾ ਨਹੀਂ ਚਾਹੁੰਦਾ'],
};

export function detectLanguageFromText(text: string): string {
  if (!text) return 'en';

  if (/[\u0900-\u097F]/.test(text)) return 'hi';
  if (/[\u0980-\u09FF]/.test(text)) return 'bn';
  if (/[\u0B80-\u0BFF]/.test(text)) return 'ta';
  if (/[\u0C00-\u0C7F]/.test(text)) return 'te';
  if (/[\u0A80-\u0AFF]/.test(text)) return 'gu';
  if (/[\u0C80-\u0CFF]/.test(text)) return 'kn';
  if (/[\u0D00-\u0D7F]/.test(text)) return 'ml';
  if (/[\u0A00-\u0A7F]/.test(text)) return 'pa';

  return 'en';
}

export function detectCrisis(text: string): CrisisMatch {
  const normalized = (text || '').toLowerCase().trim();
  if (!normalized) {
    return { triggered: false, language: 'en', matchedKeyword: null };
  }

  for (const [language, keywords] of Object.entries(CRISIS_KEYWORDS)) {
    for (const keyword of keywords) {
      if (normalized.includes(keyword.toLowerCase())) {
        return { triggered: true, language, matchedKeyword: keyword };
      }
    }
  }

  return {
    triggered: false,
    language: detectLanguageFromText(text),
    matchedKeyword: null,
  };
}
