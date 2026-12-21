import { useEffect, useRef, useState } from 'react';
import { Eraser, Loader2 } from 'lucide-react';
import { Button } from './ui/button';
import { cn } from '@/lib/utils';

export type ConsoleKind = 'input' | 'output' | 'error' | 'warning' | 'info';

export interface ConsoleEntry {
  id: number;
  kind: ConsoleKind;
  text: string;
}

const kindClass: Record<ConsoleKind, string> = {
  input: 'text-primary font-semibold',
  output: '',
  error: 'text-destructive',
  warning: 'text-warning',
  info: 'text-muted-foreground italic',
};

interface Props {
  entries: ConsoleEntry[];
  running: boolean;
  canRun: boolean;
  onCommand(cmd: string): void;
  onClear(): void;
}

export function ConsolePane({ entries, running, canRun, onCommand, onClear }: Props) {
  const [cmd, setCmd] = useState('');
  const [history, setHistory] = useState<string[]>([]);
  const [histPos, setHistPos] = useState<number | null>(null);
  const scroller = useRef<HTMLDivElement>(null);
  const stick = useRef(true);

  useEffect(() => {
    const el = scroller.current;
    if (el && stick.current) el.scrollTop = el.scrollHeight;
  }, [entries]);

  const submit = () => {
    const text = cmd.trim();
    if (!text || !canRun) return;
    setHistory((h) => (h[h.length - 1] === cmd ? h : [...h, cmd]));
    setHistPos(null);
    setCmd('');
    stick.current = true;
    onCommand(cmd);
  };

  const browse = (delta: number) => {
    if (history.length === 0) return;
    const pos = histPos === null ? (delta < 0 ? history.length - 1 : null) : histPos + delta;
    if (pos === null || pos >= history.length) {
      setHistPos(null);
      setCmd('');
    } else {
      const p = Math.max(0, pos);
      setHistPos(p);
      setCmd(history[p]);
    }
  };

  return (
    <section className="flex h-full min-h-0 flex-col" aria-label="Command window">
      <div className="flex h-9 shrink-0 pointer-coarse:h-12 items-center gap-2 border-b border-border bg-panel px-2">
        <h2 className="text-xs font-semibold tracking-wide text-muted-foreground uppercase">Console</h2>
        {running && (
          <span className="flex items-center gap-1 text-xs text-primary" role="status">
            <Loader2 className="size-3.5 animate-spin" /> running…
          </span>
        )}
        <Button size="sm" className="ml-auto" title="Clear console (clc)" onClick={onClear}>
          <Eraser /> Clear
        </Button>
      </div>
      <div
        ref={scroller}
        className="min-h-0 flex-1 overflow-auto px-3 py-2"
        onScroll={(e) => {
          const el = e.currentTarget;
          stick.current = el.scrollHeight - el.scrollTop - el.clientHeight < 24;
        }}
        role="log"
        aria-live="polite"
      >
        <pre className="font-mono text-[13px] leading-5 break-words whitespace-pre-wrap">
          {entries.map((e) => (
            <span key={e.id} className={kindClass[e.kind]}>
              {e.text}
            </span>
          ))}
        </pre>
      </div>
      <form
        className="flex shrink-0 items-center gap-2 border-t border-border px-3 py-1.5"
        onSubmit={(e) => {
          e.preventDefault();
          submit();
        }}
      >
        <span className="font-mono text-sm font-semibold text-primary" aria-hidden>
          &gt;&gt;
        </span>
        <input
          value={cmd}
          onChange={(e) => setCmd(e.target.value)}
          onKeyDown={(e) => {
            if (e.key === 'ArrowUp') {
              e.preventDefault();
              browse(-1);
            } else if (e.key === 'ArrowDown') {
              e.preventDefault();
              browse(1);
            }
          }}
          aria-label="Command"
          placeholder={canRun ? 'Type a command and press Enter' : running ? 'Running…' : 'Interpreter not ready'}
          spellCheck={false}
          autoComplete="off"
          autoCapitalize="off"
          enterKeyHint="send"
          className={cn('h-7 min-w-0 flex-1 bg-transparent font-mono text-[13px] outline-none placeholder:text-muted-foreground pointer-coarse:h-10 pointer-coarse:text-base')}
        />
      </form>
    </section>
  );
}
