import type { TinyAsrEvent, TinyAsrWord } from '../types';

export interface TinyAsrTranscriptState {
  committed: TinyAsrWord[];
  open: TinyAsrWord[];
  tail: TinyAsrWord[];
}

export function createEmptyTranscriptState(): TinyAsrTranscriptState {
  return { committed: [], open: [], tail: [] };
}

export function applyTinyAsrEvents(
  state: TinyAsrTranscriptState,
  events: TinyAsrEvent[],
): TinyAsrTranscriptState {
  let committed = state.committed;
  let open = state.open;
  let tail = state.tail;

  for (const event of events) {
    if (event.type === 'commit') {
      committed = [...committed, ...event.words];
      open = [];
      tail = [];
    } else if (event.type === 'replace') {
      committed = [...event.words];
      open = [];
      tail = [];
    } else if (event.type === 'partial') {
      open = event.open ?? [];
      tail = event.tail ?? [];
    }
  }

  return { committed, open, tail };
}

export function formatTinyAsrWords(words: TinyAsrWord[]): string {
  let out = '';
  for (let i = 0; i < words.length; i++) {
    const w = words[i];
    if (!w?.text) continue;
    if (w.text === '\n' || w.text === '\n\n') {
      out += w.text;
      continue;
    }
    const needsSpace = out.length > 0 && !out.endsWith('\n') && !w.join;
    out += (needsSpace ? ' ' : '') + w.text;
  }
  return out.trim();
}

export function getTranscriptText(
  state: TinyAsrTranscriptState,
  includePartial = true,
): string {
  if (!includePartial) {
    return formatTinyAsrWords(state.committed);
  }
  return formatTinyAsrWords([...state.committed, ...state.open, ...state.tail]);
}
