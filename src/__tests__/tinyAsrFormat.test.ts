import { describe, expect, it } from 'vitest';
import {
  applyTinyAsrEvents,
  createEmptyTranscriptState,
  formatTinyAsrWords,
  getTranscriptText,
} from '../services/tinyAsrFormat';

describe('tinyAsrFormat', () => {
  it('joins words respecting the join flag for attached syllables or punctuation', () => {
    expect(
      formatTinyAsrWords([
        { text: 'Hello' },
        { text: ',', join: true },
        { text: 'I' },
        { text: 'feel' },
        { text: 'calmer' },
        { text: '.', join: true },
      ]),
    ).toBe('Hello, I feel calmer.');
  });

  it('applies partial, commit, and replace events in order', () => {
    let state = createEmptyTranscriptState();
    state = applyTinyAsrEvents(state, [
      {
        type: 'partial',
        open: [{ text: 'I' }, { text: 'had' }],
        tail: [{ text: 'a' }],
      },
    ]);
    expect(getTranscriptText(state, true)).toBe('I had a');
    expect(getTranscriptText(state, false)).toBe('');

    state = applyTinyAsrEvents(state, [
      {
        type: 'commit',
        words: [{ text: 'I' }, { text: 'had' }, { text: 'a' }, { text: 'long' }],
      },
    ]);
    expect(getTranscriptText(state, false)).toBe('I had a long');

    state = applyTinyAsrEvents(state, [
      {
        type: 'replace',
        words: [
          { text: 'I' },
          { text: 'had' },
          { text: 'a' },
          { text: 'long' },
          { text: 'day' },
          { text: '.', join: true },
        ],
      },
    ]);
    expect(getTranscriptText(state, true)).toBe('I had a long day.');
  });
});
