// Main-thread client for the interpreter worker: request/response bookkeeping, stopping
// (terminate + recreate) and module caching across worker restarts.
import type { ExecResult, Metadata, TranspileProjectResult, TranspileResult } from './bridge';
import type { RunChanges, WorkerRequest, WorkerResponse } from './protocol';
import { createInputBuffer, replyInput } from './input';

export type EngineStatus = 'loading' | 'ready' | 'error';

export interface ClientEvents {
  onStatus(status: EngineStatus, message?: string): void;
  onStream(stream: 'stdout' | 'stderr', text: string): void;
  onMetadata(metadata: Metadata): void;
  onInput(output: string): void;
  onInputCleared(): void;
}

export type ExecOutcome =
  | { kind: 'ok'; result: ExecResult; changes: RunChanges }
  | { kind: 'crashed'; message: string; changes?: RunChanges }
  | { kind: 'stopped' };

export type TranspileOutcome =
  | { kind: 'ok'; result: TranspileResult }
  | { kind: 'crashed'; message: string }
  | { kind: 'stopped' };

export type ProjectOutcome =
  | { kind: 'ok'; result: TranspileProjectResult }
  | { kind: 'crashed'; message: string }
  | { kind: 'stopped' };

type Pending = (msg: WorkerResponse | null) => void;

export const WASM_FILE = 'rustmatic.wasm';

export class RustmaticClient {
  private worker: Worker | null = null;
  private module: WebAssembly.Module | undefined;
  private pending = new Map<number, Pending>();
  private nextId = 1;
  private readonly wasmUrl: string;
  private readonly events: ClientEvents;
  private inputBuffer: SharedArrayBuffer | undefined;
  private inputPending = false;

  constructor(events: ClientEvents, wasmUrl = new URL(WASM_FILE, document.baseURI).href) {
    this.events = events;
    this.wasmUrl = wasmUrl;
    this.start();
  }

  private start() {
    this.events.onStatus('loading');
    const worker = new Worker(new URL('./worker.ts', import.meta.url), { type: 'module' });
    worker.onmessage = (ev: MessageEvent<WorkerResponse>) => {
      if (this.worker === worker) this.receive(ev.data);
    };
    worker.onerror = (ev) => {
      if (this.worker !== worker) return;
      ev.preventDefault();
      this.clearInput();
      this.failPending(ev.message || 'worker failed');
      this.events.onStatus('error', ev.message || 'the interpreter worker failed to start');
    };
    this.worker = worker;
    this.inputBuffer = createInputBuffer();
    this.post({ type: 'init', wasmUrl: this.wasmUrl, module: this.module, inputBuffer: this.inputBuffer });
  }

  private post(msg: WorkerRequest) {
    this.worker?.postMessage(msg);
  }

  private receive(msg: WorkerResponse) {
    switch (msg.type) {
      case 'ready':
        this.module = msg.module;
        this.events.onMetadata(msg.metadata);
        this.events.onStatus('ready');
        return;
      case 'loadError':
        this.clearInput();
        this.failPending(msg.message);
        this.events.onStatus('error', msg.message);
        return;
      case 'stream':
        this.events.onStream(msg.stream, msg.text);
        return;
      case 'input':
        this.inputPending = true;
        this.events.onInput(msg.output);
        return;
      default: {
        const done = this.pending.get(msg.id);
        this.pending.delete(msg.id);
        done?.(msg);
      }
    }
  }

  private request(build: (id: number) => WorkerRequest): Promise<WorkerResponse | null> {
    const id = this.nextId++;
    return new Promise((resolve) => {
      this.pending.set(id, resolve);
      this.post(build(id));
    });
  }

  private failPending(message: string): void {
    const pending = [...this.pending.entries()];
    this.pending.clear();
    for (const [id, done] of pending) done({ type: 'crashed', id, message });
  }

  async exec(source: string, files: Record<string, string>): Promise<ExecOutcome> {
    const msg = await this.request((id) => ({ type: 'exec', id, source, files }));
    if (!msg) return { kind: 'stopped' };
    if (msg.type === 'execDone') return { kind: 'ok', result: msg.result, changes: msg.changes };
    if (msg.type === 'crashed') return { kind: 'crashed', message: msg.message, changes: msg.changes };
    return { kind: 'crashed', message: `unexpected reply ${msg.type}` };
  }

  async transpile(source: string): Promise<TranspileOutcome> {
    const msg = await this.request((id) => ({ type: 'transpile', id, source }));
    if (!msg) return { kind: 'stopped' };
    if (msg.type === 'transpileDone') return { kind: 'ok', result: msg.result };
    if (msg.type === 'crashed') return { kind: 'crashed', message: msg.message };
    return { kind: 'crashed', message: `unexpected reply ${msg.type}` };
  }

  async reset(): Promise<void> {
    this.clearInput();
    await this.request((id) => ({ type: 'reset', id }));
  }

  async transpileProject(source: string): Promise<ProjectOutcome> {
    const msg = await this.request((id) => ({ type: 'transpileProject', id, source }));
    if (!msg) return { kind: 'stopped' };
    if (msg.type === 'transpileProjectDone') return { kind: 'ok', result: msg.result };
    if (msg.type === 'crashed') return { kind: 'crashed', message: msg.message };
    return { kind: 'crashed', message: `unexpected reply ${msg.type}` };
  }

  replyInput(response: string | null): void {
    if (!this.inputPending || !this.inputBuffer) return;
    replyInput(this.inputBuffer, response);
    this.inputPending = false;
    this.events.onInputCleared();
  }

  private clearInput(): void {
    if (this.inputPending) this.replyInput(null);
    else this.events.onInputCleared();
  }

  /** Kills the worker (losing the session) and starts a fresh one. */
  restart() {
    this.clearInput();
    this.worker?.terminate();
    this.worker = null;
    const pending = [...this.pending.values()];
    this.pending.clear();
    for (const p of pending) p(null);
    this.start();
  }

  dispose() {
    this.clearInput();
    this.worker?.terminate();
    this.worker = null;
    for (const p of this.pending.values()) p(null);
    this.pending.clear();
  }
}
