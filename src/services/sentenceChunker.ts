const ABBREVIATIONS = new Set([
  'dr.',
  'mr.',
  'mrs.',
  'ms.',
  'prof.',
  'sr.',
  'jr.',
  'st.',
  'vs.',
  'e.g.',
  'i.e.',
  'etc.',
]);

const NON_LATIN_SCRIPT_REGEX =
  /[\u0900-\u0D7F\u0E00-\u0EFF\u0600-\u06FF\u0590-\u05FF\u0400-\u04FF\u3040-\u30FF\u4E00-\u9FFF\uAC00-\uD7AF]/;

export function isNonLatinScript(text: string): boolean {
  return NON_LATIN_SCRIPT_REGEX.test(text);
}

export function sanitizeForSpeech(text: string): string {
  return text
    .replace(/```[\s\S]*?```/g, ' ')
    .replace(/`([^`]*)`/g, '$1')
    .replace(/\*\*([^*]+)\*\*/g, '$1')
    .replace(/\*([^*]+)\*/g, '$1')
    .replace(/__([^_]+)__/g, '$1')
    .replace(/_([^_]+)_/g, '$1')
    .replace(/^#{1,6}\s+/gm, '')
    .replace(/^\s*[-*•]\s+/gm, '')
    .replace(/\[([^\]]+)\]\([^)]+\)/g, '$1')
    .replace(/\p{Extended_Pictographic}/gu, '')
    .replace(/[“”]/g, '"')
    .replace(/[‘’]/g, "'")
    .replace(/\s+/g, ' ')
    .trim();
}

function endsWithAbbreviation(text: string): boolean {
  const trimmed = text.trimEnd().toLowerCase();
  const lastToken = trimmed.split(/\s+/).pop() ?? '';
  if (ABBREVIATIONS.has(lastToken)) return true;
  if (/\b[a-z]\.$/.test(trimmed)) return true;
  return false;
}

/**
 * Stateful streaming chunker designed to minimize Time-To-First-Audio (TTFA).
 * - Flushes full sentences on `.`, `!`, `?`, `।` (Devanagari danda), or newlines.
 * - For the very first chunk of a turn, allows an early prosodic flush at `, ` / `; ` / ` — `
 *   once at least 50 characters have accumulated so neural voice starts speaking rapidly.
 */
export class SentenceChunker {
  private buffer = '';
  private emittedFirst = false;

  push(delta: string): string[] {
    if (!delta) return [];
    this.buffer += delta;
    return this.extract(false);
  }

  flush(): string[] {
    return this.extract(true);
  }

  reset(): void {
    this.buffer = '';
    this.emittedFirst = false;
  }

  private extract(forceFlush: boolean): string[] {
    const out: string[] = [];

    while (this.buffer.length > 0) {
      let splitIdx = -1;

      // 1. Check newline boundary first
      const nlIdx = this.buffer.indexOf('\n');
      if (nlIdx !== -1 && this.buffer.slice(0, nlIdx).trim().length >= 8) {
        splitIdx = nlIdx + 1;
      }

      // 2. Check strong sentence terminators
      if (splitIdx === -1) {
        const regex = /[.!?।]+(?=\s|$)/g;
        let match: RegExpExecArray | null;
        while ((match = regex.exec(this.buffer)) !== null) {
          const endPos = match.index + match[0].length;
          // If this terminator is at the very end of the buffer and we aren't forcing flush,
          // wait for the next character so abbreviations / decimals stay intact.
          if (!forceFlush && endPos === this.buffer.length) {
            break;
          }
          const candidate = this.buffer.slice(0, endPos);
          if (endsWithAbbreviation(candidate)) continue;
          if (candidate.trim().length < 4 && !forceFlush) continue;
          splitIdx = endPos;
          break;
        }
      }

      // 3. Early prosodic flush on unusually long opening sentences (>130 chars)
      // while keeping normal 1-sentence openings intact for smooth Kokoro prosody.
      if (splitIdx === -1 && !this.emittedFirst && !forceFlush && this.buffer.length >= 130) {
        const clauseRegex = /[,;:]\s+| — /g;
        let match: RegExpExecArray | null;
        while ((match = clauseRegex.exec(this.buffer)) !== null) {
          const endPos = match.index + match[0].length;
          if (endPos >= 70) {
            splitIdx = endPos;
            break;
          }
        }
      }

      if (splitIdx === -1) break;

      const raw = this.buffer.slice(0, splitIdx);
      this.buffer = this.buffer.slice(splitIdx).trimStart();
      const clean = sanitizeForSpeech(raw);
      if (clean) {
        out.push(clean);
        this.emittedFirst = true;
      }
    }

    if (forceFlush && this.buffer.trim()) {
      const clean = sanitizeForSpeech(this.buffer);
      this.buffer = '';
      if (clean) {
        out.push(clean);
        this.emittedFirst = true;
      }
    }

    return out;
  }
}
