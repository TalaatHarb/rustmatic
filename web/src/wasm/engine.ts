// Instantiates the rustmatic WASI reactor with an in-memory filesystem. Shared by the
// worker and the tests (no DOM or worker APIs here).
import { ConsoleStdout, Directory, File, OpenFile, PreopenDirectory, WASI } from '@bjorn3/browser_wasi_shim';
import { exec, metadata, missingExports, transpile, transpileProject, type Metadata, type TranspileProjectResult, type ExecResult, type RustmaticExports, type TranspileResult } from './bridge';
import { INPUT_UNSUPPORTED } from './input';
import { collectChanges, populate } from './fsmirror';
import type { RunChanges } from './protocol';

export type StreamSink = (stream: 'stdout' | 'stderr', text: string) => void;

export interface Engine {
  exports: RustmaticExports;
  /** The preopened "/" directory (the interpreter's current directory). */
  root: Directory;
  /** Mirrors `files` into "/", runs `source` and reports the files the script changed. */
  exec(source: string, files: Record<string, string>): { result: ExecResult; changes: RunChanges };
  transpile(source: string): TranspileResult;
  transpileProject(source: string): TranspileProjectResult;
  metadata: Metadata;
  reset(): void;
}

function outputFd(name: 'stdout' | 'stderr', sink: StreamSink): ConsoleStdout {
  const decoder = new TextDecoder();
  return new ConsoleStdout((buf) => {
    const text = decoder.decode(buf, { stream: true });
    if (text) sink(name, text);
  });
}

/** Thrown from `Engine.exec` when the module traps; carries the file changes made so far. */
export class EngineCrash extends Error {
  readonly changes: RunChanges;
  constructor(cause: unknown, changes: RunChanges) {
    super(cause instanceof Error ? cause.message : String(cause));
    this.changes = changes;
  }
}

export async function createEngine(module: WebAssembly.Module, sink: StreamSink, readInput?: (output: string) => Uint8Array | null): Promise<Engine> {
  const preopen = new PreopenDirectory('/', new Map());
  const fds = [new OpenFile(new File([])), outputFd('stdout', sink), outputFd('stderr', sink), preopen];
  const wasi = new WASI(['rustmatic'], ['HOME=/', 'TMPDIR=/tmp'], fds, { debug: false });
  let response: Uint8Array | null = null;
  const instance = await WebAssembly.instantiate(module, {
    wasi_snapshot_preview1: wasi.wasiImport,
    rustmatic_host: {
      read_input(ptr: number, len: number): number {
        const output = new TextDecoder().decode(new Uint8Array(exports.memory.buffer, ptr >>> 0, len >>> 0));
        // The import receives output consumed by the interpreter; it must not be repeated in the final result.
        if (output) sink('stdout', output);
        if (!readInput) {
          sink('stderr', INPUT_UNSUPPORTED + '\n');
          return -1;
        }
        response = readInput(output);
        return response?.length ?? -1;
      },
      read_input_byte: (index: number): number => response?.[index] ?? -1,
    },
  });
  const missing = missingExports(instance.exports);
  if (missing.length) throw new Error(`the module does not export ${missing.join(', ')}`);
  const exports = instance.exports as unknown as RustmaticExports;
  wasi.initialize({ exports: { memory: exports.memory, _initialize: exports._initialize } });
  const root = preopen.dir;
  populate(root, {});
  return {
    exports,
    root,
    metadata: metadata(exports),
    exec(source, files) {
      const snapshot = populate(root, files);
      try {
        const result = exec(exports, source);
        return { result, changes: collectChanges(root, snapshot) };
      } catch (e) {
        throw new EngineCrash(e, collectChanges(root, snapshot));
      }
    },
    transpile: (source) => transpile(exports, source),
    transpileProject: (source) => transpileProject(exports, source),
    reset: () => exports.rm_reset(),
  };
}

/** Fetches and compiles the module, streaming when the server sends `application/wasm`. */
export async function compileWasm(url: string): Promise<WebAssembly.Module> {
  const res = await fetch(url);
  if (!res.ok) throw new Error(`HTTP ${res.status} fetching ${url}`);
  const type = res.headers.get('content-type') ?? '';
  if (type.includes('text/html')) throw new Error(`${url} is missing (the server returned an HTML page)`);
  if (type.includes('application/wasm') && typeof WebAssembly.compileStreaming === 'function') {
    return WebAssembly.compileStreaming(res);
  }
  const bytes = new Uint8Array(await res.arrayBuffer());
  if (bytes.length < 4 || bytes[0] !== 0 || bytes[1] !== 0x61 || bytes[2] !== 0x73 || bytes[3] !== 0x6d) {
    throw new Error(`${url} is not a WebAssembly module`);
  }
  return WebAssembly.compile(bytes);
}
