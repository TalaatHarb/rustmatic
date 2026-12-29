import { Worker } from 'node:worker_threads';
import { describe, expect, it, vi } from 'vitest';
import { createInputBuffer, MAX_INPUT_BYTES, prepareInput, replyInput, waitForInput } from './input';

describe('synchronous input transport', () => {
  it('feature-detects isolation without preventing noninteractive scripts', () => {
    vi.stubGlobal('crossOriginIsolated', false);
    expect(createInputBuffer()).toBeUndefined();
    vi.stubGlobal('crossOriginIsolated', true);
    expect(createInputBuffer()?.byteLength).toBe(MAX_INPUT_BYTES + 8);
    vi.unstubAllGlobals();
  });

  it('preserves UTF-8, blank responses and cancellation across repeated requests', () => {
    const buffer = new SharedArrayBuffer(MAX_INPUT_BYTES + 8);
    for (const response of ['héllo ∑', '', '[1 2; 3 4]', null]) {
      prepareInput(buffer);
      replyInput(buffer, response);
      const bytes = waitForInput(buffer);
      expect(bytes === null ? null : new TextDecoder().decode(bytes)).toBe(response);
    }
  });

  it('rejects oversized UTF-8 without waking the worker, so the user can retry', () => {
    const buffer = new SharedArrayBuffer(MAX_INPUT_BYTES + 8);
    prepareInput(buffer);
    expect(() => replyInput(buffer, 'é'.repeat(MAX_INPUT_BYTES))).toThrow('1 MiB');
    expect(Atomics.load(new Int32Array(buffer), 0)).toBe(0);
    replyInput(buffer, '');
    expect(waitForInput(buffer)).toHaveLength(0);
  });

  it('wakes a genuinely blocked worker after publishing the response', async () => {
    const buffer = new SharedArrayBuffer(MAX_INPUT_BYTES + 8);
    prepareInput(buffer);
    const worker = new Worker(`
      const { parentPort, workerData } = require('node:worker_threads');
      const state = new Int32Array(workerData, 0, 2);
      parentPort.postMessage('waiting');
      while (Atomics.load(state, 0) === 0) Atomics.wait(state, 0, 0);
      parentPort.postMessage(new TextDecoder().decode(new Uint8Array(workerData, 8, Atomics.load(state, 1))));
    `, { eval: true, workerData: buffer });
    try {
      const response = await new Promise<string>((resolve, reject) => {
        worker.on('error', reject);
        worker.on('message', (message: string) => {
          if (message === 'waiting') replyInput(buffer, 'hello ∑');
          else resolve(message);
        });
      });
      expect(response).toBe('hello ∑');
    } finally {
      await worker.terminate();
    }
  });
});
