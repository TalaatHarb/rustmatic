import type { ExecResult, Metadata, TranspileProjectResult, TranspileResult } from './bridge';
import type { FileChanges } from '../project/vfs';

export type WorkerRequest =
  | { type: 'init'; wasmUrl: string; module?: WebAssembly.Module; inputBuffer?: SharedArrayBuffer }
  | { type: 'exec'; id: number; source: string; files: Record<string, string> }
  | { type: 'transpile'; id: number; source: string }
  | { type: 'transpileProject'; id: number; source: string }
  | { type: 'reset'; id: number };

export type RunChanges = FileChanges & { skipped: string[] };

export type WorkerResponse =
  | { type: 'ready'; module: WebAssembly.Module; metadata: Metadata }
  | { type: 'input'; output: string }
  | { type: 'loadError'; message: string }
  | { type: 'stream'; stream: 'stdout' | 'stderr'; text: string }
  | { type: 'execDone'; id: number; result: ExecResult; changes: RunChanges }
  | { type: 'transpileDone'; id: number; result: TranspileResult }
  | { type: 'transpileProjectDone'; id: number; result: TranspileProjectResult }
  | { type: 'resetDone'; id: number }
  | { type: 'crashed'; id: number; message: string; changes?: RunChanges };
