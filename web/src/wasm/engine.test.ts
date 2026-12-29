// End-to-end check against the real module when `npm run build:wasm` has produced it.
import { existsSync, readFileSync } from 'node:fs';
import { fileURLToPath } from 'node:url';
import { describe, expect, it } from 'vitest';
import { defaultProject } from '../project/defaults';
import { projectFunctions } from '../project/vfs';
import { createEngine } from './engine';
import { INPUT_UNSUPPORTED } from './input';

const wasmPath = fileURLToPath(new URL('../../public/rustmatic.wasm', import.meta.url));

describe.skipIf(!existsSync(wasmPath))('rustmatic.wasm', () => {
  const load = async () => {
    const streams: string[] = [];
    const module = await WebAssembly.compile(readFileSync(wasmPath));
    const engine = await createEngine(module, (s, t) => streams.push(`${s}:${t}`));
    return { engine, streams };
  };

  it('keeps variables between runs and reports the workspace', async () => {
    const { engine } = await load();
    expect(engine.exec('x = 21;', {}).result.error).toBeNull();
    const { result } = engine.exec('y = x * 2', {});
    expect(result.output).toContain('42');
    expect(result.workspace.map(([n]) => n)).toEqual(expect.arrayContaining(['x', 'y']));
    engine.reset();
    expect(engine.exec('x', {}).result.error).toBeTruthy();
  });

  it('runs every default script', async () => {
    const { engine } = await load();
    const files = defaultProject().files;
    for (const path of Object.keys(files).filter((p) => !files[p].startsWith('function'))) {
      const { result } = engine.exec(projectFunctions(files, path) + files[path], files);
      expect(result.error, path).toBeNull();
    }
  });

  it('runs the extended numeric functions', async () => {
    const { engine } = await load();
    const { result } = engine.exec(
      "disp(tril([1 2; 3 4], -1)); disp(real(ifft2(fft2([1 2; 3 4])))); disp(gallery('minij', 2)); disp(quantile([1 2 3 4], 0.5, 2, 7)); [m, f, c] = mode([1 1 2 2]); disp(c{1}')",
      {},
    );
    expect(result.error).toBeNull();
    expect(result.output).toBe('   0   0\n   3   0\n   1   2\n   3   4\n   1   1\n   1   2\n2.5000\n   1   2\n');
  });

  it('returns figures and syncs written files', async () => {
    const { engine } = await load();
    const files = defaultProject().files;
    const plot = engine.exec(files['plot_sine.m'], files).result;
    expect(plot.figures.length).toBeGreaterThan(0);
    expect(plot.figures[0].svg).toContain('<svg');
    const { result, changes } = engine.exec(files['files_demo.m'], files);
    expect(result.error).toBeNull();
    expect(Object.keys(changes.written).sort()).toEqual(['data.csv', 'notes.txt']);
    expect(changes.written['notes.txt']).toBe('saved 6 values\n');
  });

  it('transpiles to Rust', async () => {
    const { engine } = await load();
    const r = engine.transpile('x = 1 + 2;\ndisp(x)');
    expect(r.error).toBeNull();
    expect(r.rust).toContain('fn main');
  });

  it('exposes release metadata and a complete downloadable Cargo project', async () => {
    const { engine } = await load();
    expect(engine.metadata.version).toMatch(/^\d+\.\d+\.\d+/);
    expect(engine.metadata.completions).toEqual(expect.arrayContaining(['input', 'end', 'polyeig', 'zeros']));
    const result = engine.transpileProject("name = 'héllo'; disp(name)");
    expect(result.error).toBeNull();
    const files = Object.fromEntries(result.files ?? []);
    expect(files['Cargo.toml']).toContain('rustmatic-script');
    expect(files['Cargo.toml']).toContain(`=${engine.metadata.version}`);
    expect(files['src/main.rs']).toContain('fn main');
  });

  it('preserves nested calls, UTF-8 and consecutive blank/expression input without rerunning', async () => {
    const prompts: string[] = [];
    const streams: string[] = [];
    const replies = ['héllo ∑', '', '21 * 2'];
    const module = await WebAssembly.compile(readFileSync(wasmPath));
    const engine = await createEngine(module, (_, text) => streams.push(text), (output) => {
      prompts.push(output);
      expect(streams.join('')).toContain(output);
      return new TextEncoder().encode(replies.shift()!);
    });
    const { result } = engine.exec("count=0; function s=ask(), s=input('name: ', 's'); end; count=count+1; name=ask(); blank=input('blank: ', 's'); value=input('number: '); disp(name); disp(length(blank)); disp(value); disp(count);", {});
    expect(result.error).toBeNull();
    expect(prompts).toHaveLength(3);
    expect(streams.join('') + result.output).toContain('héllo ∑');
    expect(result.output).toContain('42');
    expect(result.values).toContainEqual(['count', '1']);
    expect(result.values).toContainEqual(['blank', "''"]);
    expect(result.output).not.toContain('name: ');
  });

  it('fails unsupported input visibly and continues the persistent session after cancellation', async () => {
    const { engine, streams } = await load();
    const unsupported = engine.exec("before=7; value=input('prompt: ');", {}).result;
    expect(unsupported.error).toBeTruthy();
    expect(streams.join('')).toContain(INPUT_UNSUPPORTED);
    expect(engine.exec('disp(before)', {}).result.output).toBe('7\n');
    const module = await WebAssembly.compile(readFileSync(wasmPath));
    const cancelled = await createEngine(module, () => {}, () => null);
    expect(cancelled.exec("input('cancel: ')", {}).result.error).toBeTruthy();
    expect(cancelled.exec('disp(42)', {}).result.output).toBe('42\n');
  });

  it('uses the runtime when a numeric variable may be undefined', async () => {
    const { engine } = await load();
    const r = engine.transpile('if false, x = 1; end; disp(x)');
    expect(r.error).toBeNull();
    expect(r.rust).toContain('use rustmatic_script::runtime::*;');
  });

  it('uses tmp and captures stderr writes', async () => {
    const { engine, streams } = await load();
    const { result } = engine.exec("f = [tempdir() '/t.txt']; fid = fopen(f, 'w'); fprintf(fid, 'hi'); fclose(fid); fprintf(2, 'oops\\n');", {});
    expect(result.error).toBeNull();
    expect(streams.join('') + result.output).toContain('oops');
  });

  it('uses MAT files within one run and reports that binary files are not retained', async () => {
    const { engine } = await load();
    const { result, changes } = engine.exec(
      "a = [1 2; 3 4]; z = 2+3i; save('-v6', 'values.mat', 'a', 'z'); clear a z; s = load('values.mat'); disp(s.a); disp(imag(s.z));",
      {},
    );
    expect(result.error).toBeNull();
    expect(result.output).toBe('   1   2\n   3   4\n3\n');
    expect(changes.skipped).toContain('values.mat');
    expect(changes.written).not.toHaveProperty('values.mat');
    expect(engine.exec("load('values.mat')", {}).result.error).toContain('unable to find file');
    expect(engine.exec('disp(6 * 7)', {}).result.output).toBe('42\n');
  });

  it('keeps MAT files in the runtime tmp directory between runs', async () => {
    const { engine } = await load();
    const saved = engine.exec("a = [1 2; 3 4]; save('-v7', '/tmp/values.mat', 'a');", { 'main.m': 'unchanged' });
    expect(saved.result.error).toBeNull();
    expect(saved.changes.skipped).toEqual([]);
    const loaded = engine.exec("clear a; s = load('/tmp/values.mat'); disp(s.a)", { 'main.m': 'unchanged' });
    expect(loaded.result.error).toBeNull();
    expect(loaded.result.output).toBe('   1   2\n   3   4\n');
    expect(loaded.changes.written).toEqual({});
  });
});
