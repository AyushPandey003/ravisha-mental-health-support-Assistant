import { afterEach, describe, expect, it, vi } from 'vitest';
import {
  buildSystemPrompt,
  extractGeminiSseText,
  extractOpenAiSseText,
  streamChatCompletion,
} from '../services/llmService';
import type { ApiConfig } from '../types';

afterEach(() => {
  vi.restoreAllMocks();
});

function createSseResponse(lines: string[]): Response {
  const encoder = new TextEncoder();
  const stream = new ReadableStream({
    start(controller) {
      for (const line of lines) {
        controller.enqueue(encoder.encode(`${line}\n\n`));
      }
      controller.close();
    },
  });
  return new Response(stream, {
    status: 200,
    headers: { 'Content-Type': 'text/event-stream' },
  });
}

describe('llmService helpers', () => {
  it('extracts text deltas from Gemini and OpenAI-compatible SSE payloads', () => {
    const geminiPayload = JSON.stringify({
      candidates: [{ content: { parts: [{ text: 'I hear you. ' }] } }],
    });
    expect(extractGeminiSseText(geminiPayload)).toBe('I hear you. ');

    const openAiPayload = JSON.stringify({
      choices: [{ delta: { content: 'Take your time.' } }],
    });
    expect(extractOpenAiSseText(openAiPayload)).toBe('Take your time.');
    expect(extractOpenAiSseText('[DONE]')).toBe('');
  });

  it('builds empathetic system prompt incorporating mood, mode, and crisis safety', () => {
    const prompt = buildSystemPrompt({
      supportMode: 'grounding',
      mood: 'anxious',
      languageCode: 'en',
      crisisFlag: true,
    });
    expect(prompt).toContain('Ravisha');
    expect(prompt).toContain('anxious');
    expect(prompt).toContain('14416');
    expect(prompt).toContain('988');
  });

  it('streams Gemini SSE responses and fires onFirstToken once', async () => {
    vi.spyOn(globalThis, 'fetch').mockResolvedValue(
      createSseResponse([
        `data: ${JSON.stringify({ candidates: [{ content: { parts: [{ text: 'Hello ' }] } }] })}`,
        `data: ${JSON.stringify({ candidates: [{ content: { parts: [{ text: 'there.' }] } }] })}`,
      ]),
    );

    const deltas: string[] = [];
    const onFirstToken = vi.fn();
    const config: ApiConfig = {
      provider: 'gemini',
      apiKey: 'test-key',
      model: 'gemini-2.5-flash',
      customBaseUrl: '',
      storageMode: 'session',
    };

    const full = await streamChatCompletion({
      config,
      messages: [{ id: '1', role: 'user', content: 'Hi', timestamp: 1 }],
      systemPrompt: 'Be kind.',
      signal: new AbortController().signal,
      onDelta: (d) => deltas.push(d),
      onFirstToken,
    });

    expect(full).toBe('Hello there.');
    expect(deltas).toEqual(['Hello ', 'there.']);
    expect(onFirstToken).toHaveBeenCalledTimes(1);
  });

  it('streams OpenAI/Groq SSE responses cleanly', async () => {
    vi.spyOn(globalThis, 'fetch').mockResolvedValue(
      createSseResponse([
        `data: ${JSON.stringify({ choices: [{ delta: { content: 'Breathe ' } }] })}`,
        `data: ${JSON.stringify({ choices: [{ delta: { content: 'slowly.' } }] })}`,
        'data: [DONE]',
      ]),
    );

    const deltas: string[] = [];
    const config: ApiConfig = {
      provider: 'groq',
      apiKey: 'test-groq-key',
      model: 'llama-3.3-70b-versatile',
      customBaseUrl: '',
      storageMode: 'session',
    };

    const full = await streamChatCompletion({
      config,
      messages: [{ id: '1', role: 'user', content: 'I feel tense', timestamp: 1 }],
      systemPrompt: 'Be calm.',
      signal: new AbortController().signal,
      onDelta: (d) => deltas.push(d),
    });

    expect(full).toBe('Breathe slowly.');
    expect(deltas).toEqual(['Breathe ', 'slowly.']);
  });
});
