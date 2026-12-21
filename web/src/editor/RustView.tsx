import { useEffect, useRef } from 'react';
import { StreamLanguage, syntaxHighlighting } from '@codemirror/language';
import { rust } from '@codemirror/legacy-modes/mode/rust';
import { EditorState } from '@codemirror/state';
import { EditorView, lineNumbers } from '@codemirror/view';
import { codeHighlightStyle } from './octave';

const rustLanguage = StreamLanguage.define(rust);

/** Read-only, highlighted view of generated Rust source. */
export function RustView({ code }: { code: string }) {
  const host = useRef<HTMLDivElement>(null);

  useEffect(() => {
    const view = new EditorView({
      parent: host.current!,
      state: EditorState.create({
        doc: code,
        extensions: [
          lineNumbers(),
          rustLanguage,
          syntaxHighlighting(codeHighlightStyle),
          EditorState.readOnly.of(true),
          EditorView.editable.of(false),
          EditorView.contentAttributes.of({ 'aria-label': 'Generated Rust code', tabindex: '0' }),
        ],
      }),
    });
    return () => view.destroy();
  }, [code]);

  return <div ref={host} className="h-full min-h-0 overflow-hidden" />;
}
