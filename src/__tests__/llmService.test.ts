import { afterEach, describe, expect, it, vi } from 'vitest';
import {
  buildSystemPrompt,
  extractGeminiSseText,
  extractOpenAiSseText,
  fetchAvailableModels,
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
  it('extracts text deltas from Gemini and OpenAI-compatible SSE payloads and ignores thought parts', () => {
    const geminiPayload = JSON.stringify({
      candidates: [
        {
          content: {
            parts: [
              { text: 'internal reasoning', thought: true },
              { text: 'I hear you. ' },
            ],
          },
        },
      ],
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

  it('streams Gemini SSE responses with thinking disabled for 2.5 models and fires onFirstToken once', async () => {
    const fetchSpy = vi.spyOn(globalThis, 'fetch').mockResolvedValue(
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

    const body = JSON.parse(String(fetchSpy.mock.calls[0]?.[1]?.body));
    expect(body.generationConfig.maxOutputTokens).toBe(512);
    expect(body.generationConfig.thinkingConfig).toEqual({ thinkingBudget: 0 });
  });

  it('throws a clear error if Gemini returns an empty stream', async () => {
    vi.spyOn(globalThis, 'fetch').mockResolvedValue(
      createSseResponse([
        `data: ${JSON.stringify({ candidates: [{ content: { parts: [{ text: 'thinking...', thought: true }] } }] })}`,
      ]),
    );

    const config: ApiConfig = {
      provider: 'gemini',
      apiKey: 'test-key',
      model: 'gemini-2.5-flash',
      customBaseUrl: '',
      storageMode: 'session',
    };

    await expect(
      streamChatCompletion({
        config,
        messages: [{ id: '1', role: 'user', content: 'Hi', timestamp: 1 }],
        systemPrompt: 'Be kind.',
        signal: new AbortController().signal,
        onDelta: () => {},
      }),
    ).rejects.toThrow(/empty reply/i);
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

  it('fetches paginated Gemini models filtered to generateContent', async () => {
    const fetchSpy = vi
      .spyOn(globalThis, 'fetch')
      .mockResolvedValueOnce(
        new Response(
          JSON.stringify({
            models: [
              {
                name: 'models/gemini-2.5-flash',
                displayName: 'Gemini 2.5 Flash',
                supportedGenerationMethods: ['generateContent'],
              },
              {
                name: 'models/text-embedding-004',
                displayName: 'Text Embedding 004',
                supportedGenerationMethods: ['embedContent'],
              },
            ],
            nextPageToken: 'page-2',
          }),
          { status: 200 },
        ),
      )
      .mockResolvedValueOnce(
        new Response(
          JSON.stringify({
            models: [
              {
                name: 'models/gemini-2.5-pro',
                displayName: 'Gemini 2.5 Pro',
                supportedGenerationMethods: ['generateContent'],
              },
              {
                name: 'models/gemma-3-12b-it',
                displayName: 'Gemma 3 12B IT',
                supportedGenerationMethods: ['generateContent'],
              },
            ],
          }),
          { status: 200 },
        ),
      );

    const models = await fetchAvailableModels({
      provider: 'gemini',
      apiKey: 'test-gemini-key',
      model: 'gemini-2.5-flash',
      customBaseUrl: '',
      storageMode: 'session',
    });

    expect(fetchSpy).toHaveBeenCalledTimes(2);
    expect(models.map((m) => m.id)).toEqual([
      'gemini-2.5-pro',
      'gemini-2.5-flash',
      'gemma-3-12b-it',
    ]);
  });

  it('fetches OpenAI-compatible models and filters non-chat entries', async () => {
    vi.spyOn(globalThis, 'fetch').mockResolvedValue(
      new Response(
        JSON.stringify({
          data: [
            { id: 'gpt-4.1' },
            { id: 'text-embedding-3-small' },
            { id: 'dall-e-3' },
            { id: 'gpt-4o-mini' },
          ],
        }),
        { status: 200 },
      ),
    );

    const models = await fetchAvailableModels({
      provider: 'openai',
      apiKey: 'test-openai-key',
      model: 'gpt-4o-mini',
      customBaseUrl: '',
      storageMode: 'session',
    });

    expect(models.map((m) => m.id)).toEqual(['gpt-4.1', 'gpt-4o-mini']);
  });
});
