/// <reference lib="webworker" />
// Runs the rustmatic WASI reactor module off the main thread. One persistent interpreter
// session lives here; the main thread terminates the worker to stop a runaway script.
import { compileWasm, createEngine, EngineCrash, type Engine } from './engine';
import type { RunChanges, WorkerRequest, WorkerResponse } from './protocol';
import { prepareInput, waitForInput } from './input';

declare const self: DedicatedWorkerGlobalScope;

const post = (msg: WorkerResponse) => self.postMessage(msg);

let wasmModule: WebAssembly.Module | null = null;
let engine: Engine | null = null;
let inputBuffer: SharedArrayBuffer | undefined;

async function instantiate() {
  engine = null;
  if (!wasmModule) throw new Error('module not loaded');
  engine = await createEngine(wasmModule, (stream, text) => post({ type: 'stream', stream, text }), inputBuffer ? (output) => {
    prepareInput(inputBuffer!);
    post({ type: 'input', output });
    return waitForInput(inputBuffer!);
  } : undefined);
}

function errorMessage(e: unknown): string {
  return e instanceof Error ? e.message : String(e);
}

/** Reports a trap, then re-instantiates so later requests get a working (empty) session. */
async function crashed(id: number, e: unknown, changes?: RunChanges) {
  post({ type: 'crashed', id, message: errorMessage(e), changes });
  try {
    await instantiate();
  } catch (err) {
    post({ type: 'loadError', message: errorMessage(err) });
  }
}

async function handle(msg: WorkerRequest) {
  if (msg.type === 'init') {
    try {
      wasmModule = msg.module ?? (await compileWasm(msg.wasmUrl));
      inputBuffer = msg.inputBuffer;
      await instantiate();
      post({ type: 'ready', module: wasmModule, metadata: engine!.metadata });
    } catch (e) {
      post({ type: 'loadError', message: errorMessage(e) });
    }
    return;
  }
  if (!engine) return crashed(msg.id, new Error('interpreter not loaded'));
  try {
    switch (msg.type) {
      case 'exec': {
        const { result, changes } = engine.exec(msg.source, msg.files);
        post({ type: 'execDone', id: msg.id, result, changes });
        return;
      }
      case 'transpile':
        post({ type: 'transpileDone', id: msg.id, result: engine.transpile(msg.source) });
        return;
      case 'transpileProject':
        post({ type: 'transpileProjectDone', id: msg.id, result: engine.transpileProject(msg.source) });
        return;
      case 'reset':
        engine.reset();
        post({ type: 'resetDone', id: msg.id });
        return;
    }
  } catch (e) {
    await crashed(msg.id, e, e instanceof EngineCrash ? e.changes : undefined);
  }
}

// Requests are handled strictly in order.
let queue: Promise<void> = Promise.resolve();
self.onmessage = (ev: MessageEvent<WorkerRequest>) => {
  queue = queue.then(() => handle(ev.data));
};
