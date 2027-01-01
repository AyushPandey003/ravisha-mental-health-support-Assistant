import { HeartHandshake, Phone, X } from 'lucide-react';

interface CrisisBannerProps {
  onOpenDetails: () => void;
  onDismiss: () => void;
}

export function CrisisBanner({ onOpenDetails, onDismiss }: CrisisBannerProps) {
  return (
    <div
      role="alert"
      className="flex flex-wrap items-center justify-between gap-3 rounded-2xl border border-[var(--danger-border)] bg-[var(--danger-bg)] px-4 py-3 text-sm text-[var(--danger-text)] shadow-lg"
    >
      <div className="flex items-start gap-3">
        <HeartHandshake className="mt-0.5 h-5 w-5 shrink-0" />
        <div>
          <p className="font-semibold">You do not have to carry this alone.</p>
          <p className="mt-0.5 text-xs opacity-90">
            Free, confidential 24/7 support is available right now. India:{' '}
            <a href="tel:14416" className="underline underline-offset-2 font-medium">
              14416
            </a>{' '}
            · US/CA:{' '}
            <a href="tel:988" className="underline underline-offset-2 font-medium">
              988
            </a>{' '}
            · UK:{' '}
            <a href="tel:116123" className="underline underline-offset-2 font-medium">
              116 123
            </a>
          </p>
        </div>
      </div>

      <div className="flex items-center gap-2">
        <button
          type="button"
          onClick={onOpenDetails}
          className="inline-flex cursor-pointer items-center gap-1.5 rounded-full border border-[var(--danger-border)] bg-white/10 px-3 py-1.5 text-xs font-semibold transition hover:bg-white/20"
        >
          <Phone className="h-3.5 w-3.5" />
          All Helplines
        </button>
        <button
          type="button"
          onClick={onDismiss}
          className="inline-flex h-7 w-7 cursor-pointer items-center justify-center rounded-full opacity-75 transition hover:bg-white/10 hover:opacity-100"
          aria-label="Dismiss crisis banner"
        >
          <X className="h-4 w-4" />
        </button>
      </div>
    </div>
  );
}
