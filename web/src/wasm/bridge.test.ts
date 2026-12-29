import { describe, expect, it } from 'vitest';
import { callRaw, decodeExecResult, decodeTranspileResult, exec, metadata, transpileProject, missingExports, workspaceVars, type RustmaticExports } from './bridge';

/** A fake module: echoes the input into a result buffer, growing memory first to detach old views. */
function fakeExports(respond: (input: string) => string): RustmaticExports & { freed: number[] } {
  const memory = new WebAssembly.Memory({ initial: 1, maximum: 10 });
  let next = 16;
  let resultPtr = 0;
  const freed: number[] = [];
  const alloc = (len: number) => {
    const p = next;
    next += len + 8;
    return p;
  };
  const run = (ptr: number, len: number) => {
    const input = new TextDecoder().decode(new Uint8Array(memory.buffer, ptr, len));
    freed.push(ptr);
    memory.grow(1);
    const out = new TextEncoder().encode(respond(input));
    resultPtr = alloc(out.length);
    new Uint8Array(memory.buffer, resultPtr, out.length).set(out);
    return out.length;
  };
  return {
    memory,
    freed,
    rm_alloc: alloc,
    rm_dealloc: () => {},
    rm_exec: run,
    rm_transpile: run,
    rm_transpile_project: run,
    rm_metadata: () => run(0, 0),
    rm_reset: () => {},
    rm_result_ptr: () => resultPtr,
  };
}

describe('bridge', () => {
  it('round-trips UTF-8 through memory even when memory grows', () => {
    const ex = fakeExports((s) => JSON.stringify({ output: `got ${s}` }));
    const r = exec(ex, "disp('héllo ∑')");
    expect(r.output).toBe("got disp('héllo ∑')");
    expect(ex.freed).toHaveLength(1);
  });

  it('decodes a full exec result', () => {
    const r = decodeExecResult(
      JSON.stringify({
        output: 'x = 1\n',
        error: 'boom',
        workspace: [['x', '1x1 double']],
        values: [['x', '1']],
        clearConsole: true,
        figures: [{ name: 'figure1.svg', svg: '<svg/>' }],
        exitRequested: true,
      }),
    );
    expect(r).toEqual({
      output: 'x = 1\n',
      error: 'boom',
      workspace: [['x', '1x1 double']],
      values: [['x', '1']],
      clearConsole: true,
      figures: [{ name: 'figure1.svg', svg: '<svg/>' }],
      exitRequested: true,
    });
  });

  it('tolerates missing or malformed fields', () => {
    const r = decodeExecResult('{"workspace": [["a"], ["b", "2x2 double"]], "figures": [null, {"name": "f.svg"}]}');
    expect(r.output).toBe('');
    expect(r.error).toBeNull();
    expect(r.workspace).toEqual([['b', '2x2 double']]);
    expect(r.figures).toEqual([]);
    expect(r.clearConsole).toBe(false);
  });

  it('decodes transpile results', () => {
    expect(decodeTranspileResult('{"rust": "fn main() {}", "error": null}')).toEqual({ rust: 'fn main() {}', error: null });
    expect(decodeTranspileResult('{"rust": null, "error": "parse error"}')).toEqual({ rust: null, error: 'parse error' });
  });

  it('calls rm_transpile with the source', () => {
    const ex = fakeExports((s) => s.toUpperCase());
    expect(callRaw(ex, 'rm_transpile', 'abc')).toBe('ABC');
  });

  it('reads version and full completion metadata from the module', () => {
    const ex = fakeExports(() => JSON.stringify({ version: '9.8.7', completions: ['input', 'end', 'polyeig', 'input'] }));
    expect(metadata(ex)).toEqual({ version: '9.8.7', completions: ['input', 'end', 'polyeig'] });
    expect(() => metadata(fakeExports(() => '{"version":1}'))).toThrow('Invalid interpreter metadata');
  });

  it('exports a complete project through the ownership ABI including UTF-8', () => {
    const ex = fakeExports((s) => JSON.stringify({ files: [['Cargo.toml', '[package]'], ['src/main.rs', s]], error: null }));
    expect(transpileProject(ex, "disp('héllo')")).toEqual({ files: [['Cargo.toml', '[package]'], ['src/main.rs', "disp('héllo')"]], error: null });
    expect(ex.freed).toHaveLength(1);
    expect(transpileProject(fakeExports(() => '{"files":null,"error":"parse error"}'), '?')).toEqual({ files: null, error: 'parse error' });
    expect(transpileProject(fakeExports(() => '{"files":[["Cargo.toml","manifest"]],"error":null}'), '')).toEqual({
      files: null, error: 'Cargo project is missing its manifest or main source.',
    });
    expect(transpileProject(fakeExports(() => '{"files":[["Cargo.toml",42]],"error":null}'), '').error).toContain('Invalid Cargo project');
  });

  it('joins workspace sizes and previews', () => {
    expect(
      workspaceVars({
        workspace: [
          ['a', '1x1 double'],
          ['s', '1x5 char'],
        ],
        values: [['a', '3']],
      }),
    ).toEqual([
      { name: 'a', size: '1x1 double', preview: '3' },
      { name: 's', size: '1x5 char', preview: '' },
    ]);
  });

  it('lists missing exports', () => {
    expect(missingExports({ memory: 1, rm_exec: 1 })).toEqual(['rm_alloc', 'rm_dealloc', 'rm_transpile', 'rm_transpile_project', 'rm_metadata', 'rm_reset', 'rm_result_ptr']);
  });
});
