import { useId, useRef, useState, type ReactNode } from 'react';
import { MoreVertical } from 'lucide-react';
import { Button } from './ui/button';

/**
 * A "more actions" button with a popover menu (top layer, light dismiss and Escape from the
 * Popover API). It sits at the right end of the header, so the menu opens below it at the right.
 */
export function OverflowMenu({ label, children }: { label: string; children: ReactNode }) {
  const id = useId();
  const menu = useRef<HTMLDivElement>(null);
  const keyboardOpen = useRef(false);
  const [open, setOpen] = useState(false);

  const items = () => [...(menu.current?.querySelectorAll<HTMLButtonElement>('[role="menuitem"]:not(:disabled)') ?? [])];

  return (
    <>
      <Button
        size="icon"
        aria-label={label}
        title={label}
        aria-haspopup="menu"
        aria-expanded={open}
        popoverTarget={id}
        onKeyDown={(e) => {
          if (e.key === 'Enter' || e.key === ' ' || e.key === 'ArrowDown') keyboardOpen.current = true;
          if (e.key === 'ArrowDown') {
            e.preventDefault();
            menu.current?.showPopover();
          }
        }}
      >
        <MoreVertical />
      </Button>
      <div
        ref={menu}
        id={id}
        popover="auto"
        role="menu"
        aria-label={label}
        className="m-0 min-w-52 rounded-lg border border-border bg-background p-1 text-foreground shadow-xl"
        style={{
          inset: 'auto',
          top: 'calc(env(safe-area-inset-top) + 3rem)',
          right: 'calc(env(safe-area-inset-right) + 0.5rem)',
        }}
        onToggle={(e) => {
          const isOpen = e.newState === 'open';
          setOpen(isOpen);
          if (isOpen && keyboardOpen.current) items()[0]?.focus();
          keyboardOpen.current = false;
        }}
        onKeyDown={(e) => {
          const list = items();
          const i = list.indexOf(document.activeElement as HTMLButtonElement);
          const next =
            e.key === 'ArrowDown' ? (i + 1) % list.length : e.key === 'ArrowUp' ? (i - 1 + list.length) % list.length : e.key === 'Home' ? 0 : e.key === 'End' ? list.length - 1 : -1;
          if (next < 0 || list.length === 0) return;
          e.preventDefault();
          list[next].focus();
        }}
        onClick={(e) => {
          if ((e.target as HTMLElement).closest('[role="menuitem"]')) menu.current?.hidePopover();
        }}
      >
        {children}
      </div>
    </>
  );
}

export function OverflowMenuItem({ icon, children, disabled, onSelect }: { icon: ReactNode; children: ReactNode; disabled?: boolean; onSelect(): void }) {
  return (
    <button
      type="button"
      role="menuitem"
      tabIndex={-1}
      disabled={disabled}
      onClick={onSelect}
      className="flex h-11 w-full items-center gap-3 rounded-md px-3 text-left text-sm hover:bg-accent focus-visible:bg-accent disabled:opacity-45 [&_svg]:size-4 [&_svg]:shrink-0"
    >
      {icon}
      {children}
    </button>
  );
}
