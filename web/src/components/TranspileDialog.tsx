import { useState } from 'react';
import { Check, Copy, Download, Loader2 } from 'lucide-react';
import { Button } from './ui/button';
import { Dialog } from './ui/dialog';
import { RustView } from '@/editor/RustView';
import { download } from '@/lib/utils';

export interface TranspileState {
  path: string;
  loading: boolean;
  rust: string | null;
  error: string | null;
  projectZip?: Uint8Array;
  projectError?: string | null;
}

export function TranspileDialog({ state, onClose }: { state: TranspileState | null; onClose(): void }) {
  const [copied, setCopied] = useState(false);
  const rsName = (state?.path.split('/').pop() ?? 'script.m').replace(/\.m$/, '') + '.rs';

  const copy = async () => {
    if (!state?.rust) return;
    await navigator.clipboard.writeText(state.rust);
    setCopied(true);
    setTimeout(() => setCopied(false), 1500);
  };

  return (
    <Dialog
      open={state !== null}
      onClose={onClose}
      title={state ? `Rust for ${state.path}` : ''}
      className="h-[85dvh] w-[min(64rem,calc(100vw-2rem))]"
      footer={
        <>
          <Button variant="outline" disabled={!state?.rust} onClick={copy}>
            {copied ? <Check /> : <Copy />} {copied ? 'Copied' : 'Copy'}
          </Button>
          <Button variant="primary" disabled={!state?.rust} onClick={() => state?.rust && download(rsName, state.rust)}>
            <Download /> Download {rsName}
          </Button>
          <Button variant="primary" disabled={!state?.projectZip} onClick={() => state?.projectZip && download(rsName.replace(/\.rs$/, '-rust.zip'), state.projectZip.slice().buffer, 'application/zip')}>
            <Download /> Cargo project ZIP
          </Button>
        </>
      }
    >
      {state?.loading && (
        <p className="flex items-center gap-2 text-sm text-muted-foreground">
          <Loader2 className="size-4 animate-spin" /> Transpiling…
        </p>
      )}
      {state?.error && <pre className="font-mono text-sm whitespace-pre-wrap text-destructive">{state.error}</pre>}
      {state?.projectError && <p role="alert" className="text-sm text-destructive">Project export: {state.projectError}</p>}
      {state?.rust && (
        <div className="min-h-48 flex-1 overflow-hidden rounded border border-border">
          <RustView code={state.rust} />
        </div>
      )}
      {state?.rust && (
        <p className="mt-2 text-xs text-muted-foreground">
          Numeric-only scripts depend on the <code>rustmatic</code> crate; others also use <code>rustmatic-script</code>&apos;s runtime.
          {' '}The ZIP includes Cargo.toml, generated source and project assets. Extract it and run <code>cargo run</code>.
        </p>
      )}
    </Dialog>
  );
}
