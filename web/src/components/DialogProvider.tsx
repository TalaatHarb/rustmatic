import { useCallback, useMemo, useState, type ReactNode } from 'react';
import { Button } from './ui/button';
import { Dialog } from './ui/dialog';
import { DialogsContext, type Dialogs } from './dialogs-context';

type Request =
  | { kind: 'prompt'; title: string; label: string; initial: string; resolve(v: string | null): void }
  | { kind: 'confirm'; title: string; message: string; action: string; resolve(v: boolean): void };

export function DialogProvider({ children }: { children: ReactNode }) {
  const [req, setReq] = useState<Request | null>(null);
  const [text, setText] = useState('');

  const dialogs = useMemo<Dialogs>(
    () => ({
      prompt: (title, label, initial = '') =>
        new Promise((resolve) => {
          setText(initial);
          setReq({ kind: 'prompt', title, label, initial, resolve });
        }),
      confirm: (title, message, action = 'OK') =>
        new Promise((resolve) => setReq({ kind: 'confirm', title, message, action, resolve })),
    }),
    [],
  );

  const finish = useCallback(
    (ok: boolean) => {
      if (!req) return;
      if (req.kind === 'prompt') req.resolve(ok ? text : null);
      else req.resolve(ok);
      setReq(null);
    },
    [req, text],
  );

  return (
    <DialogsContext.Provider value={dialogs}>
      {children}
      <Dialog
        open={req !== null}
        onClose={() => finish(false)}
        title={req?.title ?? ''}
        footer={
          <>
            <Button variant="outline" onClick={() => finish(false)}>
              Cancel
            </Button>
            <Button
              variant={req?.kind === 'confirm' && req.action === 'Delete' ? 'destructive' : 'primary'}
              onClick={() => finish(true)}
              type="submit"
              form={req?.kind === 'prompt' ? 'prompt-form' : undefined}
            >
              {req?.kind === 'confirm' ? req.action : 'OK'}
            </Button>
          </>
        }
      >
        {req?.kind === 'prompt' ? (
          <form
            id="prompt-form"
            onSubmit={(e) => {
              e.preventDefault();
              finish(true);
            }}
          >
            <label className="flex flex-col gap-1.5 text-sm">
              {req.label}
              <input
                autoFocus
                value={text}
                onChange={(e) => setText(e.target.value)}
                onFocus={(e) => {
                  const dot = e.target.value.lastIndexOf('.');
                  const slash = e.target.value.lastIndexOf('/');
                  e.target.setSelectionRange(slash + 1, dot > slash ? dot : e.target.value.length);
                }}
                spellCheck={false}
                autoComplete="off"
                className="h-8 rounded-md border border-border bg-background px-2 font-mono text-sm pointer-coarse:h-11 pointer-coarse:text-base"
              />
            </label>
          </form>
        ) : (
          <p className="text-sm whitespace-pre-wrap">{req?.message}</p>
        )}
      </Dialog>
    </DialogsContext.Provider>
  );
}
