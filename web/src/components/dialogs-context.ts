import { createContext, useContext } from 'react';

export interface Dialogs {
  /** Asks for a line of text; resolves to null when cancelled. */
  prompt(title: string, label: string, initial?: string): Promise<string | null>;
  confirm(title: string, message: string, action?: string): Promise<boolean>;
}

export const DialogsContext = createContext<Dialogs | null>(null);

export function useDialogs(): Dialogs {
  const d = useContext(DialogsContext);
  if (!d) throw new Error('useDialogs outside DialogProvider');
  return d;
}
