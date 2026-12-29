import { useState } from 'react';
import { Dialog } from './ui/dialog';
import { Button } from './ui/button';

export function InputDialog({ output, onReply, onStop }: { output: string; onReply(value: string | null): void; onStop(): void }) {
  const [text, setText] = useState('');
  const [error, setError] = useState('');
  const submit = () => {
    try {
      onReply(text);
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e));
    }
  };
  return (
    <Dialog open onClose={() => onReply(null)} title="Script input" footer={
      <>
        <Button variant="outline" onClick={onStop}>Stop script</Button>
        <Button variant="outline" onClick={() => onReply(null)}>Cancel</Button>
        <Button variant="primary" type="submit" form="script-input-form">Submit</Button>
      </>
    }>
      {output && <pre className="mb-3 font-mono text-sm whitespace-pre-wrap">{output}</pre>}
      <form id="script-input-form" onSubmit={(e) => { e.preventDefault(); submit(); }}>
        <label htmlFor="script-input" className="text-sm">Response</label>
        <p id="script-input-hint" className="my-2 text-xs text-muted-foreground">Enter an expression, or text for input(..., &apos;s&apos;). Blank responses are allowed. Maximum: 1 MiB UTF-8.</p>
        <input id="script-input" autoFocus value={text} onChange={(e) => { setText(e.target.value); setError(''); }}
          aria-describedby={`script-input-hint${error ? ' script-input-error' : ''}`} aria-invalid={!!error}
          autoComplete="off" autoCapitalize="off" spellCheck={false}
          onKeyDown={(e) => { if (e.key === 'Enter' && (e.nativeEvent.isComposing || e.keyCode === 229)) e.preventDefault(); }}
          className="h-9 w-full rounded border border-border bg-background px-2 font-mono pointer-coarse:h-11" />
        {error && <p id="script-input-error" role="alert" className="mt-2 text-sm text-destructive">{error}</p>}
      </form>
    </Dialog>
  );
}
