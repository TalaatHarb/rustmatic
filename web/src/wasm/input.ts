export const MAX_INPUT_BYTES = 1024 * 1024;
const HEADER_BYTES = 8;
export const INPUT_UNSUPPORTED = 'Interactive input requires SharedArrayBuffer and cross-origin isolation. Serve over HTTPS (or localhost) with COOP: same-origin and COEP: require-corp. The script was not rerun.';

export function createInputBuffer(): SharedArrayBuffer | undefined {
  if (!globalThis.crossOriginIsolated || typeof SharedArrayBuffer === 'undefined') return undefined;
  return new SharedArrayBuffer(HEADER_BYTES + MAX_INPUT_BYTES);
}

export function prepareInput(buffer: SharedArrayBuffer): void {
  const state = new Int32Array(buffer, 0, 2);
  Atomics.store(state, 1, 0);
  Atomics.store(state, 0, 0);
}

/** Publish data before status, so the blocked worker observes the entire response. */
export function replyInput(buffer: SharedArrayBuffer, response: string | null): void {
  const state = new Int32Array(buffer, 0, 2);
  if (response === null) {
    Atomics.store(state, 0, -1);
  } else {
    const bytes = new TextEncoder().encode(response);
    if (bytes.length > MAX_INPUT_BYTES) throw new Error('Response exceeds the 1 MiB UTF-8 input limit. Shorten it or cancel.');
    new Uint8Array(buffer, HEADER_BYTES).set(bytes);
    Atomics.store(state, 1, bytes.length);
    Atomics.store(state, 0, 1);
  }
  Atomics.notify(state, 0);
}

/** Worker-only: waits without unwinding the synchronous WASM/interpreter call stack. */
export function waitForInput(buffer: SharedArrayBuffer): Uint8Array | null {
  const state = new Int32Array(buffer, 0, 2);
  while (Atomics.load(state, 0) === 0) Atomics.wait(state, 0, 0);
  if (Atomics.load(state, 0) < 0) return null;
  const length = Atomics.load(state, 1);
  if (length < 0 || length > MAX_INPUT_BYTES) return null;
  return new Uint8Array(buffer, HEADER_BYTES, length).slice();
}
