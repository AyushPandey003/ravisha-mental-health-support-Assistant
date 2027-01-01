import { ExternalLink, HeartHandshake, Phone, X } from 'lucide-react';
import { CRISIS_HELPLINES } from '../services/crisisDetector';

interface CrisisModalProps {
  open: boolean;
  onClose: () => void;
}

export function CrisisModal({ open, onClose }: CrisisModalProps) {
  if (!open) return null;

  return (
    <div
      className="fixed inset-0 z-50 flex items-center justify-center bg-black/60 p-4 backdrop-blur-sm"
      onClick={onClose}
    >
      <div
        className="glass-strong soft-scroll max-h-[86vh] w-full max-w-xl overflow-y-auto rounded-3xl p-6"
        onClick={(e) => e.stopPropagation()}
        role="dialog"
        aria-modal="true"
        aria-labelledby="crisis-modal-title"
      >
        <div className="flex items-start justify-between gap-4">
          <div className="flex items-center gap-3">
            <div className="flex h-10 w-10 items-center justify-center rounded-2xl border border-[var(--danger-border)] bg-[var(--danger-bg)] text-[var(--danger-text)]">
              <HeartHandshake className="h-5 w-5" />
            </div>
            <div>
              <h2
                id="crisis-modal-title"
                className="font-display text-xl font-medium text-[var(--text-primary)]"
              >
                Immediate Support & Helplines
              </h2>
              <p className="text-xs text-[var(--text-muted)]">
                Free, confidential human support — available anytime you need it.
              </p>
            </div>
          </div>
          <button
            type="button"
            onClick={onClose}
            className="cursor-pointer rounded-full p-1.5 text-[var(--text-muted)] transition hover:bg-[var(--bg-elevated)] hover:text-[var(--text-primary)]"
            aria-label="Close"
          >
            <X className="h-4 w-4" />
          </button>
        </div>

        <p className="mt-4 rounded-2xl border border-[var(--danger-border)] bg-[var(--danger-bg)] p-3.5 text-xs leading-relaxed text-[var(--danger-text)]">
          If you are in immediate physical danger, please call your local emergency
          services (112 in India/EU, 911 in US/Canada, 999 in UK) or reach out to
          someone you trust right now. Ravisha is a supportive AI companion, not a
          substitute for emergency or clinical care.
        </p>

        <div className="mt-4 space-y-2.5">
          {CRISIS_HELPLINES.map((item) => (
            <div
              key={`${item.region}-${item.name}`}
              className="flex flex-wrap items-center justify-between gap-3 rounded-2xl border border-[var(--border-subtle)] bg-[var(--bg-elevated)] p-3.5"
            >
              <div className="min-w-[200px] flex-1">
                <span className="text-[10px] font-semibold tracking-wider text-[var(--accent)] uppercase">
                  {item.region}
                </span>
                <h3 className="text-sm font-semibold text-[var(--text-primary)]">
                  {item.name}
                </h3>
                <p className="mt-0.5 text-xs text-[var(--text-secondary)]">
                  {item.details}
                </p>
              </div>
              {item.tel ? (
                <a
                  href={item.tel}
                  className="inline-flex items-center gap-1.5 rounded-full bg-[var(--accent)] px-3.5 py-1.5 text-xs font-semibold text-slate-950 transition hover:opacity-90"
                >
                  <Phone className="h-3.5 w-3.5" />
                  {item.number}
                </a>
              ) : (
                <a
                  href={item.url}
                  target="_blank"
                  rel="noreferrer"
                  className="inline-flex items-center gap-1.5 rounded-full border border-[var(--border-strong)] bg-[var(--accent-soft)] px-3.5 py-1.5 text-xs font-semibold text-[var(--accent)] transition hover:opacity-90"
                >
                  {item.number}
                  <ExternalLink className="h-3 w-3" />
                </a>
              )}
            </div>
          ))}
        </div>
      </div>
    </div>
  );
}
