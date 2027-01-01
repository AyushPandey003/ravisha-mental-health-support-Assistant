import { describe, expect, it } from 'vitest';
import {
  CRISIS_HELPLINES,
  detectCrisis,
  detectLanguageFromText,
} from '../services/crisisDetector';

describe('crisisDetector', () => {
  it('detects English crisis phrases safely', () => {
    const match = detectCrisis('Sometimes I feel like I want to die.');
    expect(match.triggered).toBe(true);
    expect(match.language).toBe('en');
    expect(match.matchedKeyword).toBe('want to die');
  });

  it('detects Hindi and Bengali crisis phrases', () => {
    expect(detectCrisis('मैं मरना चाहता हूँ').triggered).toBe(true);
    expect(detectCrisis('আমি আর বাঁচতে চাই না').triggered).toBe(true);
  });

  it('does not trigger on everyday supportive check-ins', () => {
    const match = detectCrisis('Work was stressful today and I feel a little tired.');
    expect(match.triggered).toBe(false);
    expect(match.matchedKeyword).toBeNull();
  });

  it('detects language scripts via Unicode ranges', () => {
    expect(detectLanguageFromText('Hello world')).toBe('en');
    expect(detectLanguageFromText('आप कैसे हैं')).toBe('hi');
    expect(detectLanguageFromText('আপনি কেমন আছেন')).toBe('bn');
    expect(detectLanguageFromText('வணக்கம்')).toBe('ta');
  });

  it('exposes verified crisis helplines including India Tele-MANAS and 988', () => {
    const numbers = CRISIS_HELPLINES.map((h) => h.number);
    expect(numbers).toContain('14416');
    expect(numbers).toContain('9152987821');
    expect(numbers).toContain('988');
  });
});
