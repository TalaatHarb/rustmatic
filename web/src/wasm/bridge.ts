// Pure helpers for calling the rustmatic wasm exports and decoding their JSON results.
// Kept free of DOM/worker APIs so they can be unit-tested with a fake exports object.

export interface RustmaticExports {
  memory: WebAssembly.Memory;
  _initialize?: () => void;
  rm_alloc(len: number): number;
  rm_dealloc(ptr: number, len: number): void;
  rm_exec(ptr: number, len: number): number;
  rm_transpile(ptr: number, len: number): number;
  rm_reset(): void;
  rm_result_ptr(): number;
}

export interface Figure {
  name: string;
  svg: string;
}

export interface ExecResult {
  output: string;
  error: string | null;
  /** [name, "RxC class"] pairs. */
  workspace: [string, string][];
  /** [name, preview] pairs. */
  values: [string, string][];
  clearConsole: boolean;
  figures: Figure[];
  exitRequested: boolean;
}

export interface TranspileResult {
  rust: string | null;
  error: string | null;
}

export interface WorkspaceVar {
  name: string;
  size: string;
  preview: string;
}

const REQUIRED = ['memory', 'rm_alloc', 'rm_dealloc', 'rm_exec', 'rm_transpile', 'rm_reset', 'rm_result_ptr'] as const;

/** Names of required exports that `exports` lacks (empty when the module fits the contract). */
export function missingExports(exports: Record<string, unknown>): string[] {
  return REQUIRED.filter((name) => !(name in exports));
}

const encoder = new TextEncoder();
const decoder = new TextDecoder();

/**
 * Passes `source` to an `rm_exec`-style export and returns the raw JSON text it produced.
 * The export takes ownership of (and frees) the input buffer.
 */
export function callRaw(exports: RustmaticExports, fn: 'rm_exec' | 'rm_transpile', source: string): string {
  const bytes = encoder.encode(source);
  const ptr = exports.rm_alloc(bytes.length);
  new Uint8Array(exports.memory.buffer, ptr, bytes.length).set(bytes);
  const len = exports[fn](ptr, bytes.length) >>> 0;
  const resPtr = exports.rm_result_ptr() >>> 0;
  // Re-create the view after the call: memory may have grown and detached older views.
  return decoder.decode(new Uint8Array(exports.memory.buffer, resPtr, len).slice());
}

function str(v: unknown, fallback = ''): string {
  return typeof v === 'string' ? v : fallback;
}

function pairs(v: unknown): [string, string][] {
  if (!Array.isArray(v)) return [];
  return v
    .filter((p): p is unknown[] => Array.isArray(p) && p.length >= 2)
    .map((p) => [String(p[0]), String(p[1])] as [string, string]);
}

/** Parses and normalizes an `rm_exec` JSON result, tolerating missing fields. */
export function decodeExecResult(json: string): ExecResult {
  const raw = JSON.parse(json) as Record<string, unknown>;
  const figures = Array.isArray(raw.figures)
    ? raw.figures
        .filter((f): f is Record<string, unknown> => typeof f === 'object' && f !== null)
        .map((f) => ({ name: str(f.name, 'figure.svg'), svg: str(f.svg) }))
        .filter((f) => f.svg.length > 0)
    : [];
  return {
    output: str(raw.output),
    error: typeof raw.error === 'string' ? raw.error : null,
    workspace: pairs(raw.workspace),
    values: pairs(raw.values),
    clearConsole: raw.clearConsole === true,
    figures,
    exitRequested: raw.exitRequested === true,
  };
}

/** Parses an `rm_transpile` JSON result. */
export function decodeTranspileResult(json: string): TranspileResult {
  const raw = JSON.parse(json) as Record<string, unknown>;
  return {
    rust: typeof raw.rust === 'string' ? raw.rust : null,
    error: typeof raw.error === 'string' ? raw.error : null,
  };
}

export function exec(exports: RustmaticExports, source: string): ExecResult {
  return decodeExecResult(callRaw(exports, 'rm_exec', source));
}

export function transpile(exports: RustmaticExports, source: string): TranspileResult {
  return decodeTranspileResult(callRaw(exports, 'rm_transpile', source));
}

/** Joins the workspace sizes with the value previews, in workspace order. */
export function workspaceVars(r: Pick<ExecResult, 'workspace' | 'values'>): WorkspaceVar[] {
  const previews = new Map(r.values);
  return r.workspace.map(([name, size]) => ({ name, size, preview: previews.get(name) ?? '' }));
}
