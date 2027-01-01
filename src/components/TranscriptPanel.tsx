import {
  Download,
  Send,
  Trash2,
  Volume2,
} from 'lucide-react';
import { useEffect, useRef, useState } from 'react';
import type { ChatMessage } from '../types';

interface TranscriptPanelProps {
  messages: ChatMessage[];
  liveUserCaption: string;
  liveAssistantCaption: string;
  isBusy: boolean;
  onSendText: (text: string) => void;
  onReplay: (message: ChatMessage) => void;
  onClear: () => void;
  onExport: (format: 'md' | 'json') => void;
}

export function TranscriptPanel({
  messages,
  liveUserCaption,
  liveAssistantCaption,
  isBusy,
  onSendText,
  onReplay,
  onClear,
  onExport,
}: TranscriptPanelProps) {
  const [draft, setDraft] = useState('');
  const endRef = useRef<HTMLDivElement | null>(null);

  useEffect(() => {
    endRef.current?.scrollIntoView({ behavior: 'smooth', block: 'end' });
  }, [messages.length, liveUserCaption, liveAssistantCaption]);

  const handleSubmit = (e: React.FormEvent) => {
    e.preventDefault();
    const trimmed = draft.trim();
    if (!trimmed) return;
    setDraft('');
    onSendText(trimmed);
  };

  return (
    <section className="glass-panel flex h-[540px] flex-col overflow-hidden rounded-3xl lg:h-[calc(100vh-148px)]">
      <div className="flex items-center justify-between border-b border-[var(--border-subtle)] px-5 py-3.5">
        <div>
          <h2 className="font-display text-lg font-medium text-[var(--text-primary)]">
            Conversation
          </h2>
          <p className="text-[11px] text-[var(--text-muted)]">
            Saved privately on this device only
          </p>
        </div>

        <div className="flex items-center gap-1.5">
          <button
            type="button"
            onClick={() => onExport('md')}
            disabled={messages.length === 0}
            className="inline-flex cursor-pointer items-center gap-1 rounded-full border border-[var(--border-subtle)] bg-[var(--bg-elevated)] px-2.5 py-1 text-[11px] font-medium text-[var(--text-secondary)] transition hover:border-[var(--border-strong)] hover:text-[var(--text-primary)] disabled:cursor-not-allowed disabled:opacity-40"
            title="Export conversation as Markdown"
          >
            <Download className="h-3 w-3" />
            Export
          </button>
          <button
            type="button"
            onClick={onClear}
            disabled={messages.length === 0}
            className="inline-flex h-7 w-7 cursor-pointer items-center justify-center rounded-full border border-[var(--border-subtle)] bg-[var(--bg-elevated)] text-[var(--text-secondary)] transition hover:border-[var(--danger-border)] hover:text-[var(--danger-text)] disabled:cursor-not-allowed disabled:opacity-40"
            title="Clear local conversation"
            aria-label="Clear conversation"
          >
            <Trash2 className="h-3.5 w-3.5" />
          </button>
        </div>
      </div>

      <div className="soft-scroll flex-1 space-y-3.5 overflow-y-auto px-4 py-4">
        {messages.length === 0 && !liveUserCaption && !liveAssistantCaption && (
          <div className="flex h-full flex-col items-center justify-center px-6 text-center">
            <p className="font-display text-lg text-[var(--text-primary)]">
              Whenever you’re ready.
            </p>
            <p className="mt-1.5 max-w-xs text-xs leading-relaxed text-[var(--text-muted)]">
              Tap the breathing orb to speak naturally using local TinyASR, or write a
              quiet thought below.
            </p>
          </div>
        )}

        {messages.map((msg) => {
          const isUser = msg.role === 'user';
          return (
            <div
              key={msg.id}
              className={`flex flex-col ${isUser ? 'items-end' : 'items-start'}`}
            >
              <div
                className={`group max-w-[88%] rounded-2xl px-4 py-2.5 text-[13px] leading-relaxed ${
                  isUser
                    ? 'border border-[var(--border-strong)]/40 bg-[var(--user-bubble)] text-[var(--text-primary)]'
                    : 'border border-[var(--border-subtle)] bg-[var(--ai-bubble)] text-[var(--text-primary)]'
                }`}
              >
                <p className="whitespace-pre-wrap">{msg.content}</p>
              </div>
              <div className="mt-1 flex items-center gap-2 px-1 text-[10px] text-[var(--text-muted)]">
                <span>{isUser ? 'You' : 'Ravisha'}</span>
                <span>·</span>
                <span>
                  {new Date(msg.timestamp).toLocaleTimeString([], {
                    hour: '2-digit',
                    minute: '2-digit',
                  })}
                </span>
                {msg.mood && (
                  <>
                    <span>·</span>
                    <span className="capitalize text-[var(--accent)]">{msg.mood}</span>
                  </>
                )}
                {!isUser && (
                  <button
                    type="button"
                    onClick={() => onReplay(msg)}
                    className="ml-1 inline-flex cursor-pointer items-center gap-1 rounded-full px-1.5 py-0.5 text-[var(--text-secondary)] transition hover:bg-[var(--accent-soft)] hover:text-[var(--accent)]"
                    title="Replay aloud"
                  >
                    <Volume2 className="h-3 w-3" />
                    Replay
                  </button>
                )}
              </div>
            </div>
          );
        })}

        {liveUserCaption && (
          <div className="flex flex-col items-end">
            <div className="max-w-[88%] rounded-2xl border border-dashed border-[var(--border-strong)] bg-[var(--user-bubble)] px-4 py-2.5 text-[13px] text-[var(--text-primary)] opacity-90">
              {liveUserCaption}
              <span className="ml-1 inline-block h-3 w-0.5 animate-pulse bg-[var(--accent)] align-middle" />
            </div>
            <span className="mt-1 px-1 text-[10px] text-[var(--accent)]">
              TinyASR live…
            </span>
          </div>
        )}

        {liveAssistantCaption && (
          <div className="flex flex-col items-start">
            <div className="max-w-[88%] rounded-2xl border border-[var(--border-strong)]/35 bg-[var(--ai-bubble)] px-4 py-2.5 text-[13px] leading-relaxed text-[var(--text-primary)]">
              {liveAssistantCaption}
              <span className="ml-1 inline-block h-3 w-0.5 animate-pulse bg-[var(--accent)] align-middle" />
            </div>
            <span className="mt-1 px-1 text-[10px] text-[var(--accent)]">
              Ravisha is speaking…
            </span>
          </div>
        )}

        <div ref={endRef} />
      </div>

      <form
        onSubmit={handleSubmit}
        className="flex items-center gap-2 border-t border-[var(--border-subtle)] p-3"
      >
        <input
          type="text"
          value={draft}
          onChange={(e) => setDraft(e.target.value)}
          placeholder="Or type what’s on your mind…"
          className="flex-1 rounded-full border border-[var(--border-subtle)] bg-[var(--bg-elevated)] px-4 py-2.5 text-sm text-[var(--text-primary)] placeholder:text-[var(--text-muted)] focus:border-[var(--border-strong)] focus:outline-none"
        />
        <button
          type="submit"
          disabled={!draft.trim() || isBusy}
          className="inline-flex h-10 w-10 cursor-pointer items-center justify-center rounded-full bg-[var(--accent)] text-slate-950 transition hover:opacity-90 disabled:cursor-not-allowed disabled:opacity-40"
          aria-label="Send message"
        >
          <Send className="h-4 w-4" />
        </button>
      </form>
    </section>
  );
}
