import { useEffect, useRef, type ReactNode } from 'react';
import { X } from 'lucide-react';
import { cn } from '@/lib/utils';
import { Button } from './button';

interface DialogProps {
  open: boolean;
  onClose(): void;
  title: string;
  children: ReactNode;
  footer?: ReactNode;
  className?: string;
}

/** Modal built on the native <dialog> element (focus trapping, Escape and backdrop for free). */
export function Dialog({ open, onClose, title, children, footer, className }: DialogProps) {
  const ref = useRef<HTMLDialogElement>(null);

  useEffect(() => {
    const d = ref.current;
    if (!d) return;
    if (open && !d.open) d.showModal();
    if (!open && d.open) d.close();
  }, [open]);

  return (
    <dialog
      ref={ref}
      onClose={onClose}
      onClick={(e) => {
        if (e.target === ref.current) onClose();
      }}
      aria-labelledby="dialog-title"
      className={cn(
        'm-auto max-h-[90dvh] w-[min(32rem,calc(100vw-2rem))] rounded-lg border border-border bg-background p-0 text-foreground shadow-2xl',
        className,
      )}
    >
      {open && (
        <div className="flex h-full max-h-[90dvh] flex-col">
          <header className="flex items-center justify-between border-b border-border px-4 py-2">
            <h2 id="dialog-title" className="text-sm font-semibold">
              {title}
            </h2>
            <Button size="icon" aria-label="Close" onClick={onClose}>
              <X />
            </Button>
          </header>
          <div className="flex min-h-0 flex-1 flex-col overflow-auto p-4">{children}</div>
          {footer && <footer className="flex justify-end gap-2 border-t border-border px-4 py-2">{footer}</footer>}
        </div>
      )}
    </dialog>
  );
}
