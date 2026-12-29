import { useEffect, useRef } from 'react';
import { defaultKeymap, history, historyKeymap, indentWithTab, toggleComment } from '@codemirror/commands';
import { bracketMatching, indentOnInput, indentUnit, syntaxHighlighting } from '@codemirror/language';
import { highlightSelectionMatches, searchKeymap } from '@codemirror/search';
import { EditorState, Prec, type Extension } from '@codemirror/state';
import {
  drawSelection,
  EditorView,
  highlightActiveLine,
  highlightActiveLineGutter,
  highlightSpecialChars,
  keymap,
  lineNumbers,
} from '@codemirror/view';
import { codeHighlightStyle, octaveLanguage } from './octave';
import { autocompletion, completionKeymap } from '@codemirror/autocomplete';
import { octaveCompletions } from './completion';

export interface EditorCommands {
  onChange(path: string, text: string): void;
  onSave(): void;
  onRun(): void;
  /** Runs the selection, or the cursor line when nothing is selected. */
  onRunSelection(code: string): void;
}

interface Props extends EditorCommands {
  path: string;
  value: string;
  /** Paths of open tabs; editor states (undo history) of other paths are dropped. */
  openPaths: string[];
  onReady?(api: { getSelection(): string }): void;
  completions: string[];
}

function selectionOrLine(view: EditorView): string {
  const { state } = view;
  const parts = state.selection.ranges.filter((r) => !r.empty).map((r) => state.sliceDoc(r.from, r.to));
  return parts.length ? parts.join('\n') : state.doc.lineAt(state.selection.main.head).text;
}

/** CodeMirror 6 editor holding one EditorState per open file (keeps undo history per tab). */
export function CodeEditor({ path, value, openPaths, onReady, completions, ...commands }: Props) {
  const host = useRef<HTMLDivElement>(null);
  const view = useRef<EditorView | null>(null);
  const states = useRef(new Map<string, EditorState>());
  const handlers = useRef<EditorCommands>(commands);
  const names = useRef(completions);

  useEffect(() => {
    handlers.current = commands;
    names.current = completions;
  });

  const extensionsFor = (filePath: string): Extension[] => [
    lineNumbers(),
    highlightActiveLineGutter(),
    highlightSpecialChars(),
    history(),
    drawSelection(),
    indentOnInput(),
    indentUnit.of('  '),
    bracketMatching(),
    highlightActiveLine(),
    highlightSelectionMatches(),
    filePath.endsWith('.m') ? octaveLanguage : [],
    filePath.endsWith('.m') ? autocompletion({ override: [octaveCompletions(() => names.current)] }) : [],
    syntaxHighlighting(codeHighlightStyle),
    Prec.highest(
      keymap.of([
        { key: 'Mod-s', preventDefault: true, run: () => (handlers.current.onSave(), true) },
        { key: 'Mod-Enter', preventDefault: true, run: () => (handlers.current.onRun(), true) },
        { key: 'F5', preventDefault: true, run: () => (handlers.current.onRun(), true) },
        { key: 'Shift-Mod-Enter', preventDefault: true, run: (v) => (handlers.current.onRunSelection(selectionOrLine(v)), true) },
        { key: 'F9', preventDefault: true, run: (v) => (handlers.current.onRunSelection(selectionOrLine(v)), true) },
        { key: 'Mod-/', run: toggleComment },
      ]),
    ),
    keymap.of([...completionKeymap, ...defaultKeymap, ...historyKeymap, ...searchKeymap, indentWithTab]),
    EditorView.updateListener.of((u) => {
      states.current.set(filePath, u.state);
      if (u.docChanged) handlers.current.onChange(filePath, u.state.doc.toString());
    }),
    EditorView.contentAttributes.of({ 'aria-label': `Editor: ${filePath}`, autocapitalize: 'off', autocorrect: 'off', spellcheck: 'false' }),
  ];

  useEffect(() => {
    const v = new EditorView({ parent: host.current! });
    view.current = v;
    onReady?.({ getSelection: () => selectionOrLine(v) });
    return () => {
      v.destroy();
      view.current = null;
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  useEffect(() => {
    const v = view.current;
    if (!v || !path) return;
    let st = states.current.get(path);
    if (!st) {
      st = EditorState.create({ doc: value, extensions: extensionsFor(path) });
      states.current.set(path, st);
    }
    if (v.state !== st) v.setState(st);
    // The file changed outside the editor (script output, rename, revert).
    if (v.state.doc.toString() !== value) {
      v.dispatch({ changes: { from: 0, to: v.state.doc.length, insert: value } });
    }
  }, [path, value]);

  useEffect(() => {
    for (const p of [...states.current.keys()]) if (!openPaths.includes(p)) states.current.delete(p);
  }, [openPaths]);

  useEffect(() => {
    view.current?.focus();
  }, [path]);

  return <div ref={host} className="h-full min-h-0 overflow-hidden" />;
}
