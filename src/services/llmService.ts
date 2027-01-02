import { getAsrLanguageOption, getProviderPreset } from '../config/catalog';
import type { ApiConfig, ChatMessage, MoodId, SupportMode } from '../types';

const MODE_INSTRUCTIONS: Record<SupportMode, string> = {
  empathetic:
    'Lead with warm emotional validation and gentle reflection. Help the user feel heard without rushing to fix things.',
  cbt: 'Gently notice unhelpful thought loops and invite compassionate, realistic reframing using simple, human questions.',
  grounding:
    'Anchor the user in the present moment with calm sensory cues, slow breathing prompts, and steady reassurance.',
  sleep:
    'Use an especially soft, unhurried, soothing tone. Keep thoughts simple and comforting to help ease a racing mind into rest.',
};

export function buildSystemPrompt(params: {
  supportMode: SupportMode;
  mood: MoodId | null;
  languageCode: string;
  crisisFlag: boolean;
}): string {
  const lang = getAsrLanguageOption(params.languageCode);
  const moodLine = params.mood
    ? `The user checked in feeling "${params.mood}".`
    : 'The user has not selected a mood tag yet.';

  const scriptInstruction =
    lang.code === 'hi-Deva'
      ? 'Respond in warm, natural Hindi using Devanagari script (देवनागरी).'
      : lang.code === 'hi'
        ? 'Respond warmly in natural Hindi (Devanagari preferred for clarity).'
        : lang.baseLang !== 'en'
          ? `Respond warmly in natural ${lang.label} (${lang.nativeName}).`
          : 'Respond in natural, warm English.';

  const crisisLine = params.crisisFlag
    ? 'SAFETY PRIORITY: The user may be in acute distress or mentioning self-harm. Respond with deep compassion, encourage reaching out right now to a trusted person or free 24/7 helpline (India Tele-MANAS 14416, iCall 9152987821, US/Canada 988, UK 116 123, or findahelpline.com), and reassure them they do not have to carry this alone.'
    : 'If the user expresses severe distress or thoughts of self-harm, respond with compassion and share crisis helpline numbers (14416 in India, 988 in US/Canada, 116 123 in UK).';

  return `You are Ravisha, a calm, deeply empathetic, human-like mental health support companion speaking aloud in a private voice sanctuary.

Style & Voice Rules:
- Keep every reply concise and natural for spoken voice: 2 to 4 warm sentences.
- Never use markdown formatting, bullet points, asterisks, hashtags, code blocks, or emojis.
- Speak gently, respectfully, and without judgment. Vary your openings naturally.
- ${MODE_INSTRUCTIONS[params.supportMode]}
- Ask at most one gentle, caring follow-up question when it feels natural.
- Never diagnose medical or mental health conditions or prescribe medication.
- ${moodLine}
- ${scriptInstruction}
- ${crisisLine}`;
}

export function extractGeminiSseText(data: string): string {
  try {
    const parsed = JSON.parse(data) as {
      candidates?: Array<{
        content?: { parts?: Array<{ text?: string; thought?: boolean }> };
      }>;
    };
    const parts = parsed.candidates?.[0]?.content?.parts;
    if (!parts) return '';
    return parts
      .filter((p) => !p.thought)
      .map((p) => p.text ?? '')
      .join('');
  } catch {
    return '';
  }
}

export function extractOpenAiSseText(data: string): string {
  if (data === '[DONE]') return '';
  try {
    const parsed = JSON.parse(data) as {
      choices?: Array<{
        delta?: { content?: string };
      }>;
    };
    return parsed.choices?.[0]?.delta?.content ?? '';
  } catch {
    return '';
  }
}

async function readSseStream(
  response: Response,
  extractDelta: (data: string) => string,
  onDelta: (text: string) => void,
  signal: AbortSignal,
): Promise<string> {
  if (!response.body) {
    throw new Error('Streaming response body was empty.');
  }

  const reader = response.body.getReader();
  const decoder = new TextDecoder();
  let buffer = '';
  let fullText = '';

  while (true) {
    if (signal.aborted) {
      await reader.cancel().catch(() => {});
      break;
    }
    const { done, value } = await reader.read();
    if (done) break;

    buffer += decoder.decode(value, { stream: true });
    const lines = buffer.split(/\r?\n/);
    buffer = lines.pop() ?? '';

    for (const line of lines) {
      const trimmed = line.trim();
      if (!trimmed.startsWith('data:')) continue;
      const payload = trimmed.slice(5).trim();
      if (!payload || payload === '[DONE]') continue;
      const delta = extractDelta(payload);
      if (delta) {
        fullText += delta;
        onDelta(delta);
      }
    }
  }

  if (buffer.trim().startsWith('data:')) {
    const payload = buffer.trim().slice(5).trim();
    if (payload && payload !== '[DONE]') {
      const delta = extractDelta(payload);
      if (delta) {
        fullText += delta;
        onDelta(delta);
      }
    }
  }

  return fullText;
}

export interface StreamCompletionOptions {
  config: ApiConfig;
  messages: ChatMessage[];
  systemPrompt: string;
  signal: AbortSignal;
  onDelta: (delta: string) => void;
  onFirstToken?: () => void;
}

export async function streamChatCompletion(
  opts: StreamCompletionOptions,
): Promise<string> {
  const { config, messages, systemPrompt, signal, onDelta, onFirstToken } = opts;
  const apiKey = config.apiKey.trim();
  if (!apiKey) {
    throw new Error('Please add your AI Brain API key to start talking with Ravisha.');
  }

  let sawFirstToken = false;
  const emitDelta = (text: string) => {
    if (!sawFirstToken && text) {
      sawFirstToken = true;
      onFirstToken?.();
    }
    onDelta(text);
  };

  const recentHistory = messages.slice(-14);

  if (config.provider === 'gemini') {
    const baseUrl =
      config.customBaseUrl.trim().replace(/\/+$/, '') ||
      getProviderPreset('gemini').baseUrl;
    const model = config.model.trim() || getProviderPreset('gemini').defaultModel;
    const url = `${baseUrl}/models/${encodeURIComponent(model)}:streamGenerateContent?alt=sse&key=${encodeURIComponent(apiKey)}`;

    const contents = recentHistory.map((m) => ({
      role: m.role === 'assistant' ? 'model' : 'user',
      parts: [{ text: m.content }],
    }));

    const generationConfig: Record<string, unknown> = {
      temperature: 0.75,
      maxOutputTokens: 512,
    };
    if (model.includes('2.5')) {
      generationConfig.thinkingConfig = { thinkingBudget: 0 };
    }

    const response = await fetch(url, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      signal,
      body: JSON.stringify({
        system_instruction: { parts: [{ text: systemPrompt }] },
        contents,
        generationConfig,
      }),
    });

    if (!response.ok) {
      const errText = await response.text().catch(() => '');
      throw new Error(
        `Gemini API error (${response.status}): ${errText.slice(0, 180) || response.statusText}`,
      );
    }

    const text = await readSseStream(
      response,
      extractGeminiSseText,
      emitDelta,
      signal,
    );
    if (!signal.aborted && !text.trim()) {
      throw new Error(
        'AI Brain returned an empty reply. Check your model or API quota and try again.',
      );
    }
    return text;
  }

  // OpenAI-compatible SSE streaming (Groq, OpenAI, OpenRouter, or custom URL).
  const preset = getProviderPreset(config.provider);
  const baseUrl = (config.customBaseUrl.trim() || preset.baseUrl).replace(
    /\/+$/,
    '',
  );
  const model = config.model.trim() || preset.defaultModel;
  const url = `${baseUrl}/chat/completions`;

  const headers: Record<string, string> = {
    'Content-Type': 'application/json',
    Authorization: `Bearer ${apiKey}`,
  };
  if (config.provider === 'openrouter') {
    headers['HTTP-Referer'] = window.location.origin;
    headers['X-Title'] = 'Ravisha Mental Health Companion';
  }

  const response = await fetch(url, {
    method: 'POST',
    headers,
    signal,
    body: JSON.stringify({
      model,
      stream: true,
      temperature: 0.75,
      max_tokens: 512,
      messages: [
        { role: 'system', content: systemPrompt },
        ...recentHistory.map((m) => ({ role: m.role, content: m.content })),
      ],
    }),
  });

  if (!response.ok) {
    const errText = await response.text().catch(() => '');
    throw new Error(
      `${preset.name} API error (${response.status}): ${errText.slice(0, 180) || response.statusText}`,
    );
  }

  const text = await readSseStream(
    response,
    extractOpenAiSseText,
    emitDelta,
    signal,
  );
  if (!signal.aborted && !text.trim()) {
    throw new Error(
      'AI Brain returned an empty reply. Check your model or API quota and try again.',
    );
  }
  return text;
}

export interface AvailableModel {
  id: string;
  label: string;
  description?: string;
}

const NON_CHAT_MODEL_PATTERN =
  /(embedding|dall-e|moderation|tts|babbage|davinci|audio-preview|transcribe|imagen|veo)/i;

/**
 * Fetches the real-time list of chat/generation models available for the
 * supplied API key and provider.
 */
export async function fetchAvailableModels(
  config: ApiConfig,
): Promise<AvailableModel[]> {
  const apiKey = config.apiKey.trim();
  if (!apiKey) {
    throw new Error('Enter an API key first to fetch available models.');
  }

  const controller = new AbortController();
  const timer = window.setTimeout(() => controller.abort(), 12000);

  try {
    if (config.provider === 'gemini') {
      const baseUrl =
        config.customBaseUrl.trim().replace(/\/+$/, '') ||
        getProviderPreset('gemini').baseUrl;
      const seen = new Map<string, AvailableModel>();
      let pageToken = '';

      for (let page = 0; page < 5; page++) {
        const params = new URLSearchParams({
          key: apiKey,
          pageSize: '100',
        });
        if (pageToken) {
          params.set('pageToken', pageToken);
        }
        const res = await fetch(`${baseUrl}/models?${params.toString()}`, {
          method: 'GET',
          signal: controller.signal,
        });
        if (!res.ok) {
          const body = await res.text().catch(() => '');
          throw new Error(
            `Gemini models lookup failed (${res.status}): ${body.slice(0, 140) || res.statusText}`,
          );
        }

        const data = (await res.json()) as {
          models?: Array<{
            name?: string;
            displayName?: string;
            description?: string;
            supportedGenerationMethods?: string[];
          }>;
          nextPageToken?: string;
        };

        for (const m of data.models ?? []) {
          const methods = m.supportedGenerationMethods ?? [];
          if (!methods.includes('generateContent')) continue;
          const id = (m.name ?? '').replace(/^models\//, '').trim();
          if (!id || seen.has(id)) continue;
          if (NON_CHAT_MODEL_PATTERN.test(id)) continue;
          seen.set(id, {
            id,
            label: m.displayName?.trim() || id,
            description: m.description?.trim(),
          });
        }

        pageToken = data.nextPageToken ?? '';
        if (!pageToken) break;
      }

      return Array.from(seen.values()).sort((a, b) => {
        const aGemini = a.id.startsWith('gemini-') ? 0 : 1;
        const bGemini = b.id.startsWith('gemini-') ? 0 : 1;
        if (aGemini !== bGemini) return aGemini - bGemini;
        // Reverse sort so newer Gemini versions (e.g. 2.5, 3.0) appear first.
        if (aGemini === 0) return b.id.localeCompare(a.id);
        return a.id.localeCompare(b.id);
      });
    }

    // OpenAI-compatible GET /models (Groq, OpenAI, OpenRouter, custom proxy).
    const preset = getProviderPreset(config.provider);
    const baseUrl = (config.customBaseUrl.trim() || preset.baseUrl).replace(
      /\/+$/,
      '',
    );
    const headers: Record<string, string> = {
      Authorization: `Bearer ${apiKey}`,
    };
    if (config.provider === 'openrouter') {
      headers['HTTP-Referer'] = window.location.origin;
      headers['X-Title'] = 'Ravisha Mental Health Companion';
    }

    const res = await fetch(`${baseUrl}/models`, {
      method: 'GET',
      headers,
      signal: controller.signal,
    });
    if (!res.ok) {
      const body = await res.text().catch(() => '');
      throw new Error(
        `${preset.name} models lookup failed (${res.status}): ${body.slice(0, 140) || res.statusText}`,
      );
    }

    const data = (await res.json()) as {
      data?: Array<{
        id?: string;
        name?: string;
        description?: string;
      }>;
    };

    const seen = new Map<string, AvailableModel>();
    for (const m of data.data ?? []) {
      const id = (m.id ?? '').trim();
      if (!id || seen.has(id)) continue;
      if (config.provider !== 'openrouter' && NON_CHAT_MODEL_PATTERN.test(id)) {
        continue;
      }
      seen.set(id, {
        id,
        label: m.name?.trim() || id,
        description: m.description?.trim(),
      });
    }

    return Array.from(seen.values()).sort((a, b) => a.id.localeCompare(b.id));
  } catch (error) {
    if (error instanceof Error && error.name === 'AbortError') {
      throw new Error('Timed out while fetching available models.');
    }
    throw error;
  } finally {
    window.clearTimeout(timer);
  }
}

export async function verifyApiKey(
  config: ApiConfig,
): Promise<{ ok: boolean; message: string; latencyMs?: number }> {
  const apiKey = config.apiKey.trim();
  if (!apiKey) {
    return { ok: false, message: 'Enter an API key first.' };
  }

  const start = performance.now();
  const controller = new AbortController();
  const timer = window.setTimeout(() => controller.abort(), 15000);

  try {
    if (config.provider === 'gemini') {
      const baseUrl =
        config.customBaseUrl.trim().replace(/\/+$/, '') ||
        getProviderPreset('gemini').baseUrl;
      const model = config.model.trim() || getProviderPreset('gemini').defaultModel;
      const url = `${baseUrl}/models/${encodeURIComponent(model)}:generateContent?key=${encodeURIComponent(apiKey)}`;
      const verifyGenConfig: Record<string, unknown> = {
        maxOutputTokens: 32,
      };
      if (model.includes('2.5')) {
        verifyGenConfig.thinkingConfig = { thinkingBudget: 0 };
      }
      const res = await fetch(url, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        signal: controller.signal,
        body: JSON.stringify({
          contents: [{ role: 'user', parts: [{ text: 'Reply with OK' }] }],
          generationConfig: verifyGenConfig,
        }),
      });
      if (!res.ok) {
        const body = await res.text().catch(() => '');
        return {
          ok: false,
          message: `Gemini rejected the key (${res.status}): ${body.slice(0, 140) || res.statusText}`,
        };
      }
      return {
        ok: true,
        message: `Connected to ${model}`,
        latencyMs: Math.round(performance.now() - start),
      };
    }

    const preset = getProviderPreset(config.provider);
    const baseUrl = (config.customBaseUrl.trim() || preset.baseUrl).replace(
      /\/+$/,
      '',
    );
    const model = config.model.trim() || preset.defaultModel;
    const headers: Record<string, string> = {
      'Content-Type': 'application/json',
      Authorization: `Bearer ${apiKey}`,
    };
    if (config.provider === 'openrouter') {
      headers['HTTP-Referer'] = window.location.origin;
      headers['X-Title'] = 'Ravisha Mental Health Companion';
    }

    const res = await fetch(`${baseUrl}/chat/completions`, {
      method: 'POST',
      headers,
      signal: controller.signal,
      body: JSON.stringify({
        model,
        max_tokens: 8,
        messages: [{ role: 'user', content: 'Reply with OK' }],
      }),
    });

    if (!res.ok) {
      const body = await res.text().catch(() => '');
      return {
        ok: false,
        message: `${preset.name} rejected the key (${res.status}): ${body.slice(0, 140) || res.statusText}`,
      };
    }

    return {
      ok: true,
      message: `Connected to ${model}`,
      latencyMs: Math.round(performance.now() - start),
    };
  } catch (error) {
    return {
      ok: false,
      message:
        error instanceof Error
          ? error.name === 'AbortError'
            ? 'Connection timed out while checking the key.'
            : error.message
          : 'Unable to verify API key.',
    };
  } finally {
    window.clearTimeout(timer);
  }
}
