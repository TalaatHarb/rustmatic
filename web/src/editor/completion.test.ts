import { CompletionContext } from '@codemirror/autocomplete';
import { EditorState } from '@codemirror/state';
import { describe, expect, it } from 'vitest';
import { completionNames, octaveCompletions } from './completion';
import { octaveLanguage } from './octave';

describe('Octave completion', () => {
  it('merges authoritative names, session variables and project declarations', () => {
    expect(completionNames(['polyeig', 'if'], ['live'], [
      'function [a,b] = helper(x)\nlocal = x;\n[a, b] = helper(1);\n% hidden = 1;',
      'function greet()\nend',
    ])).toEqual(['a', 'b', 'greet', 'helper', 'if', 'live', 'local', 'polyeig']);
  });

  it('completes at the cursor but not in comments or strings', () => {
    const complete = octaveCompletions(() => ['polyeig', 'live']);
    const context = (doc: string) => new CompletionContext(EditorState.create({ doc, extensions: [octaveLanguage] }), doc.length, false);
    expect(complete(context('pol'))?.from).toBe(0);
    expect(complete(context('% pol'))).toBeNull();
    expect(complete(context("'pol"))).toBeNull();
  });

  it('ignores declarations in nested block comments and resumes after closing them', () => {
    expect(completionNames([], [], [
      '%{\nfunction hidden()\n%{\nnested = 1;\n%}\n%}\nvisible = 2;\n#{\nfunction also_hidden()\n#}\nfunction helper()\nend',
      'another = 3;',
    ])).toEqual(['another', 'helper', 'visible']);
  });
});
