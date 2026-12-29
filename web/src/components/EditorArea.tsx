import { useEffect, useRef } from 'react';
import { FileCode2, X } from 'lucide-react';
import { CodeEditor, type EditorCommands } from '@/editor/CodeEditor';
import { basename } from '@/project/vfs';
import { cn } from '@/lib/utils';

interface Props extends EditorCommands {
  tabs: string[];
  active: string | null;
  buffers: Record<string, string>;
  dirty: Set<string>;
  onActivate(path: string): void;
  onCloseTab(path: string): void;
  onReady(api: { getSelection(): string }): void;
  completions: string[];
}

export function EditorArea({ tabs, active, buffers, dirty, onActivate, onCloseTab, onReady, ...commands }: Props) {
  const strip = useRef<HTMLDivElement>(null);

  useEffect(() => {
    strip.current?.querySelector('[aria-selected="true"]')?.scrollIntoView({ block: 'nearest', inline: 'nearest' });
  }, [active]);

  return (
    <section className="flex h-full min-h-0 flex-col" aria-label="Editor">
      <div ref={strip} role="tablist" aria-label="Open files" className="tab-strip h-9 shrink-0 pointer-coarse:h-11 border-b border-border bg-panel">
        {tabs.map((p) => {
          const selected = p === active;
          return (
            <div
              key={p}
              className={cn(
                'relative flex max-w-56 items-center border-r border-border text-sm',
                selected ? 'bg-background text-foreground after:absolute after:inset-x-0 after:top-0 after:border-t-2 after:border-primary' : 'text-muted-foreground hover:bg-accent',
              )}
            >
              <button
                type="button"
                role="tab"
                aria-selected={selected}
                title={p}
                className="flex h-full min-w-0 items-center gap-1.5 pr-1 pl-3"
                onClick={() => onActivate(p)}
                onAuxClick={(e) => e.button === 1 && onCloseTab(p)}
              >
                <FileCode2 className="size-3.5 shrink-0" />
                <span className="truncate">{basename(p)}</span>
                {dirty.has(p) && (
                  <span className="text-primary" aria-label="unsaved changes">
                    ●
                  </span>
                )}
              </button>
              <button
                type="button"
                className="mr-1 grid place-items-center rounded p-0.5 hover:bg-accent pointer-coarse:mr-0 pointer-coarse:size-10 pointer-coarse:p-0"
                aria-label={`Close ${basename(p)}`}
                title="Close"
                onClick={() => onCloseTab(p)}
              >
                <X className="size-3.5" />
              </button>
            </div>
          );
        })}
      </div>
      <div className="relative min-h-0 flex-1">
        <div className={cn('h-full', !active && 'hidden')}>
          <CodeEditor path={active ?? ''} value={active ? (buffers[active] ?? '') : ''} openPaths={tabs} onReady={onReady} {...commands} />
        </div>
        {!active && (
          <div className="flex h-full flex-col items-center justify-center gap-2 p-6 text-center text-sm text-muted-foreground">
            <FileCode2 className="size-10 opacity-40" />
            <p>Open a file from the explorer, or create a new one.</p>
            <p className="text-xs">Ctrl+Enter / F5 runs the file · Ctrl+Shift+Enter / F9 runs the selection · Ctrl+S saves</p>
          </div>
        )}
      </div>
    </section>
  );
}
