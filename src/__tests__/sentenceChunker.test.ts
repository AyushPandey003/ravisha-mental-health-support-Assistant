import { describe, expect, it } from 'vitest';
import {
  isNonLatinScript,
  sanitizeForSpeech,
  SentenceChunker,
} from '../services/sentenceChunker';

describe('SentenceChunker', () => {
  it('splits streamed sentences cleanly on punctuation boundaries', () => {
    const chunker = new SentenceChunker();
    expect(chunker.push('Take a slow breath. ')).toEqual(['Take a slow breath.']);
    expect(chunker.push('You are doing your best! ')).toEqual([
      'You are doing your best!',
    ]);
    expect(chunker.push('Would you like to talk?')).toEqual([]);
    expect(chunker.flush()).toEqual(['Would you like to talk?']);
  });

  it('does not split prematurely on common abbreviations', () => {
    const chunker = new SentenceChunker();
    const out1 = chunker.push('Talking to Dr. Patel next week might help. ');
    expect(out1).toEqual(['Talking to Dr. Patel next week might help.']);
  });

  it('keeps normal opening sentences unbroken across commas for smooth prosody', () => {
    const chunker = new SentenceChunker();
    const out = chunker.push(
      'I hear how heavy today has felt for you, and I want you to know ',
    );
    expect(out).toEqual([]);
    expect(chunker.flush()).toEqual([
      'I hear how heavy today has felt for you, and I want you to know',
    ]);
  });

  it('performs early prosodic flush only on very long (>=130 char) opening sentences', () => {
    const chunker = new SentenceChunker();
    const first = chunker.push(
      'I can truly hear how heavy, overwhelming, and deeply exhausting this entire week has felt for your mind and body, and I want to remind you gently ',
    );
    expect(first).toEqual([
      'I can truly hear how heavy, overwhelming, and deeply exhausting this entire week has felt for your mind and body,',
    ]);
    // Second chunk waits for full sentence boundary
    const second = chunker.push('that you are completely safe to slow down here, right now, ');
    expect(second).toEqual([]);
    expect(chunker.flush()).toEqual([
      'and I want to remind you gently that you are completely safe to slow down here, right now,',
    ]);
  });

  it('splits Hindi Devanagari sentences on danda (।)', () => {
    const chunker = new SentenceChunker();
    const chunks = chunker.push('मैं आपकी बात सुन रही हूँ। आप अकेले नहीं हैं। ');
    expect(chunks).toEqual(['मैं आपकी बात सुन रही हूँ।', 'आप अकेले नहीं हैं।']);
  });
});

describe('sanitizeForSpeech & isNonLatinScript', () => {
  it('strips markdown formatting and emojis for clean spoken audio', () => {
    const input = '## Hello **friend** 😊 — try `slow breathing` today!';
    expect(sanitizeForSpeech(input)).toBe('Hello friend — try slow breathing today!');
  });

  it('detects non-Latin scripts accurately', () => {
    expect(isNonLatinScript('Hello, I am Ravisha.')).toBe(false);
    expect(isNonLatinScript('नमस्ते, मैं रविशा हूँ।')).toBe(true);
    expect(isNonLatinScript('আমি আপনার কথা শুনছি')).toBe(true);
  });
});
