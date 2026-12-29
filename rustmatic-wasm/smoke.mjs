// Smoke test for the WASI reactor build of rustmatic-wasm, using Node's built-in WASI.
// Usage: node rustmatic-wasm/smoke.mjs [path/to/rustmatic_wasm.wasm]
import { readFile, mkdtemp, writeFile, rm, readdir } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { WASI } from 'node:wasi';
import assert from 'node:assert/strict';

const wasmPath = process.argv[2] ?? 'target/wasm32-wasip1/release/rustmatic_wasm.wasm';
const root = await mkdtemp(join(tmpdir(), 'rustmatic-wasm-'));
await writeFile(join(root, 'twice.m'), 'function y = twice(x)\n  y = 2 * x;\nend\n');
await writeFile(join(root, 'external.mat'), await readFile(new URL('../rustmatic-script/tests/fixtures/scipy_level5.mat', import.meta.url)));

const wasi = new WASI({ version: 'preview1', preopens: { '/': root }, returnOnExit: true });
let x;
let response = new Uint8Array();
const inputReplies = [];
const inputPrompts = [];
const imports = {
  ...wasi.getImportObject(),
  rustmatic_host: {
    read_input(ptr, len) {
      inputPrompts.push(new TextDecoder().decode(new Uint8Array(x.memory.buffer, ptr, len)));
      const line = inputReplies.shift();
      if (line === undefined || line === null) return -1;
      response = new TextEncoder().encode(line);
      return response.length;
    },
    read_input_byte(index) { return response[index]; },
  },
};
const { instance } = await WebAssembly.instantiate(await readFile(wasmPath), imports);
wasi.initialize(instance);
x = instance.exports;

function call(fn, src) {
  const bytes = new TextEncoder().encode(src);
  const ptr = x.rm_alloc(bytes.length);
  new Uint8Array(x.memory.buffer, ptr, bytes.length).set(bytes);
  const len = x[fn](ptr, bytes.length);
  return JSON.parse(new TextDecoder().decode(new Uint8Array(x.memory.buffer, x.rm_result_ptr(), len)));
}
const exec = (src) => call('rm_exec', src);

try {
  const metadataLength = x.rm_metadata();
  const metadata = JSON.parse(new TextDecoder().decode(new Uint8Array(x.memory.buffer, x.rm_result_ptr(), metadataLength)));
  assert.match(metadata.version, /^\d+\.\d+\.\d+/);
  assert.ok(metadata.completions.includes('input'));
  assert.ok(metadata.completions.includes('sqp'));

  inputReplies.push('base + 2', 'héllo', '');
  let interactive = exec("base = 40; count = 0; for k = 1:3, count = count + 1; if k == 1, x = input('number: '); elseif k == 2, text = input('text: ', 's'); else, empty = input('empty: '); end; end; disp(x); disp(text); disp(count); disp(isempty(empty))");
  assert.equal(interactive.error, null);
  assert.deepEqual(inputPrompts, ['number: ', 'text: ', 'empty: ']);
  assert.equal(interactive.output, '42\nhéllo\n3\n1\n');
  assert.equal(exec('disp(count)').output, '3\n', 'input must not replay earlier statements');
  inputReplies.push(null);
  assert.match(exec("input('cancel: ')").error, /input cancelled/);
  assert.equal(exec('disp(count)').output, '3\n', 'session survives cancellation');
  x.rm_reset();

  let r = exec('x = 6;');
  assert.equal(r.error, null);
  assert.deepEqual(r.workspace, [['x', '1x1 double']]);
  assert.equal(exec('disp(x * 7)').output, '42\n');

  assert.equal(exec('disp(twice(21))').output, '42\n', 'sibling function file lookup');
  assert.match(exec('1 +').error, /parse error/);

  r = exec('tic; a = now; c = clock(); p = getpid(); d = tempdir(); s = sprintf("%d", round(toc >= 0)); disp(s)');
  assert.equal(r.error, null, 'time, getpid and tempdir must not trap');
  assert.equal(r.output, '1\n');

  r = exec('fid = fopen("out.txt", "w"); fprintf(fid, "%d,", 1:3); fclose(fid); disp(fileread("out.txt"))');
  assert.equal(r.error, null);
  assert.equal(r.output, '1,2,3,\n');
  assert.equal(await readFile(join(root, 'out.txt'), 'utf8'), '1,2,3,');

  r = exec("s = load('external.mat', 'a', 'z'); disp(s.a); disp(imag(s.z))");
  assert.equal(r.error, null);
  assert.equal(r.output, '   1   2   3\n   4   5   6\n   2   4\n   6   8\n');
  r = exec("a = [1 2; 3 4]; z = 2+3i; save('-v7', 'values.mat', 'a', 'z'); clear a z; t = load('values.mat'); disp(t.a); disp(imag(t.z))");
  assert.equal(r.error, null);
  assert.equal(r.output, '   1   2\n   3   4\n3\n');
  assert.equal((await readFile(join(root, 'values.mat'))).subarray(0, 19).toString(), 'MATLAB 5.0 MAT-file');

  r = exec('plot(1:3, [1 4 9]); title("squares");');
  assert.equal(r.error, null);
  assert.equal(r.figures.length, 1);
  assert.match(r.figures[0].svg, /^<svg/);
  assert.ok(!(await readdir(root)).some((f) => f.endsWith('.svg')), 'figure files are removed after inlining');

  r = exec('function r = depth(n)\n  if n == 0\n    r = 0;\n  else\n    r = 1 + depth(n - 1);\n  end\nend\ndisp(depth(250))');
  assert.equal(r.error, null, 'deep recursion within max_recursion_depth');
  assert.equal(r.output, '250\n');
  assert.match(exec('depth(300)').error, /max_recursion_depth/);

  r = exec("disp(tril([1 2; 3 4], -1)); disp(real(ifft2(fft2([1 2; 3 4])))); disp(gallery('minij', 2)); disp(quantile([1 2 3 4], 0.5, 2, 7)); [m, f, c] = mode([1 1 2 2]); disp(c{1}')");
  assert.equal(r.error, null);
  assert.equal(r.output, '   0   0\n   3   0\n   1   2\n   3   4\n   1   1\n   1   2\n2.5000\n   1   2\n');

  r = exec("function [a,b] = output_probe(), a = isargout(1); b = isargout(2); end; [~,b] = output_probe(); disp(b); disp(t_test_2([1 2 3 4 5], [2 4 6 8 10], '<') < 0.05)");
  assert.equal(r.error, null);
  assert.equal(r.output, '1\n1\n');
  r = exec('function a = implicit_output_probe(), disp(isargout(1)); a = 0; end; implicit_output_probe();');
  assert.equal(r.error, null);
  assert.equal(r.output, '1\n');

  x.rm_reset();
  assert.deepEqual(exec('').workspace, []);

  const t = call('rm_transpile', 'disp(1)');
  assert.match(t.rust, /^\/\/ Generated by rustmatic-script/);
  const loop = call('rm_transpile', 'i = 0; do, i = i + 1; if i == 1, continue; end; until i >= 1; disp(i)');
  assert.equal(loop.error, null);
  assert.match(loop.rust, /break '__do\d+;/);
  const fallback = call('rm_transpile', 'if false, x = 1; end; disp(x)');
  assert.equal(fallback.error, null);
  assert.match(fallback.rust, /use rustmatic_script::runtime::\*;/);
  const project = call('rm_transpile_project', "disp(input('value: '))");
  assert.equal(project.error, null);
  assert.match(project.files.find(([name]) => name === 'Cargo.toml')[1], new RegExp(`rustmatic-script = "=${metadata.version.replaceAll('.', '\\.')}"`));
  assert.match(project.files.find(([name]) => name === 'src/main.rs')[1], /use rustmatic_script::runtime::\*;/);
  assert.match(call('rm_transpile_project', '1 +').error, /parse error/);
  console.log('rustmatic-wasm smoke test passed');
} finally {
  await rm(root, { recursive: true, force: true });
}
