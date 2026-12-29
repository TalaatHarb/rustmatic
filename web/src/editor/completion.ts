import type { Completion, CompletionContext, CompletionResult } from '@codemirror/autocomplete';
import { syntaxTree } from '@codemirror/language';

/** Local declarations supplement the interpreter's authoritative keyword/builtin names. */
export function completionNames(metadata: readonly string[], workspace: readonly string[], sources: readonly string[]): string[] {
  const names = new Set([...metadata, ...workspace]);
  for (const source of sources) {
    let blockDepth = 0;
    for (const line of source.split('\n')) {
      const marker = line.trim();
      if (marker === '%{' || marker === '#{') {
        blockDepth++;
        continue;
      }
      if ((marker === '%}' || marker === '#}') && blockDepth > 0) {
        blockDepth--;
        continue;
      }
      if (blockDepth > 0) continue;
      if (/^\s*[%#]/.test(line)) continue;
      const fn = /^\s*function\s+(?:(?:\[[^\]]*\]|[A-Za-z_]\w*)\s*=\s*)?([A-Za-z_]\w*)/.exec(line);
      if (fn) names.add(fn[1]);
      const assignment = /^\s*([A-Za-z_]\w*)\s*(?:\([^)]*\)|\{[^}]*\})?\s*=(?!=)/.exec(line);
      if (assignment) names.add(assignment[1]);
      const multiple = /^\s*\[([A-Za-z_\w,\s]+)\]\s*=(?!=)/.exec(line);
      if (multiple) for (const name of multiple[1].match(/[A-Za-z_]\w*/g) ?? []) names.add(name);
    }
  }
  return [...names].filter((name) => /^[A-Za-z_]\w*$/.test(name)).sort();
}

export function octaveCompletions(getNames: () => readonly string[]) {
  return (context: CompletionContext): CompletionResult | null => {
    const node = syntaxTree(context.state).resolveInner(context.pos, -1);
    if (/comment|string/i.test(node.name)) return null;
    const word = context.matchBefore(/[A-Za-z_]\w*/);
    if (!word && !context.explicit) return null;
    const options: Completion[] = getNames().map((label) => ({ label, type: 'variable' }));
    return { from: word?.from ?? context.pos, options, validFor: /^[A-Za-z_]\w*$/ };
  };
}
