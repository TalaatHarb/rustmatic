import { afterEach, describe, expect, it, vi } from 'vitest';
import { RustmaticClient, type ClientEvents } from './client';
import { MAX_INPUT_BYTES } from './input';
import type { WorkerRequest, WorkerResponse } from './protocol';

class FakeWorker {
  static instances: FakeWorker[] = [];
  onmessage: ((event: { data: WorkerResponse }) => void) | null = null;
  onerror: ((event: { preventDefault(): void; message: string }) => void) | null = null;
  messages: WorkerRequest[] = [];
  terminated = false;
  constructor() { FakeWorker.instances.push(this); }
  postMessage(message: WorkerRequest) { this.messages.push(message); }
  terminate() { this.terminated = true; }
  receive(data: WorkerResponse) { this.onmessage?.({ data }); }
}

function setup() {
  FakeWorker.instances = [];
  vi.stubGlobal('Worker', FakeWorker);
  vi.stubGlobal('crossOriginIsolated', true);
  const events: ClientEvents = {
    onStatus: vi.fn(), onStream: vi.fn(), onMetadata: vi.fn(), onInput: vi.fn(), onInputCleared: vi.fn(),
  };
  const client = new RustmaticClient(events, 'https://localhost/rustmatic.wasm');
  const worker = FakeWorker.instances[0];
  const init = worker.messages[0];
  if (init.type !== 'init' || !init.inputBuffer) throw new Error('expected shared input buffer');
  return { client, worker, events, buffer: init.inputBuffer };
}

afterEach(() => vi.unstubAllGlobals());

describe('worker client', () => {
  it('forwards metadata and output before the input request and preserves blank replies', () => {
    const { client, worker, events, buffer } = setup();
    const metadata = { version: '1.2.3', completions: ['input', 'polyeig'] };
    worker.receive({ type: 'ready', metadata, module: {} as WebAssembly.Module });
    expect(events.onMetadata).toHaveBeenCalledWith(metadata);
    worker.receive({ type: 'stream', stream: 'stdout', text: 'prompt: ' });
    worker.receive({ type: 'input', output: 'prompt: ' });
    expect(vi.mocked(events.onStream).mock.invocationCallOrder[0]).toBeLessThan(vi.mocked(events.onInput).mock.invocationCallOrder[0]);
    expect(() => client.replyInput('a'.repeat(MAX_INPUT_BYTES + 1))).toThrow('1 MiB');
    client.replyInput('');
    expect(Atomics.load(new Int32Array(buffer), 0)).toBe(1);
    expect(Atomics.load(new Int32Array(buffer), 1)).toBe(0);
    expect(events.onInputCleared).toHaveBeenCalledOnce();
    client.dispose();
  });

  it('stop cancels pending input and execution and creates a fresh worker', async () => {
    const { client, worker, buffer, events } = setup();
    const running = client.exec('input()', {});
    worker.receive({ type: 'input', output: '' });
    client.restart();
    expect(Atomics.load(new Int32Array(buffer), 0)).toBe(-1);
    expect(events.onInputCleared).toHaveBeenCalled();
    expect(worker.terminated).toBe(true);
    expect(await running).toEqual({ kind: 'stopped' });
    expect(FakeWorker.instances).toHaveLength(2);
    client.dispose();
  });

  it('reset clears input before queueing reset and project export decodes its reply', async () => {
    const { client, worker, buffer } = setup();
    worker.receive({ type: 'input', output: 'prompt' });
    const resetting = client.reset();
    expect(Atomics.load(new Int32Array(buffer), 0)).toBe(-1);
    const reset = worker.messages.at(-1)!;
    if (reset.type !== 'reset') throw new Error('reset request missing');
    worker.receive({ type: 'resetDone', id: reset.id });
    await resetting;
    const exporting = client.transpileProject('x=1');
    const request = worker.messages.at(-1)!;
    if (request.type !== 'transpileProject') throw new Error('project request missing');
    worker.receive({ type: 'transpileProjectDone', id: request.id, result: { files: [['Cargo.toml', 'manifest']], error: null } });
    expect(await exporting).toEqual({ kind: 'ok', result: { files: [['Cargo.toml', 'manifest']], error: null } });
    client.dispose();
  });

  it('settles outstanding requests and clears input when loading or metadata fails', async () => {
    const { client, worker, buffer, events } = setup();
    const executing = client.exec('input()', {});
    const transpiling = client.transpile('x=1');
    const exporting = client.transpileProject('x=1');
    worker.receive({ type: 'input', output: 'prompt' });
    worker.receive({ type: 'loadError', message: 'Invalid interpreter metadata' });
    expect(Atomics.load(new Int32Array(buffer), 0)).toBe(-1);
    for (const request of [executing, transpiling, exporting]) {
      expect(await request).toEqual({ kind: 'crashed', message: 'Invalid interpreter metadata' });
    }
    expect(events.onStatus).toHaveBeenLastCalledWith('error', 'Invalid interpreter metadata');
    expect(events.onInputCleared).toHaveBeenCalled();
    client.dispose();
  });
});
