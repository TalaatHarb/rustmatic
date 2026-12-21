// Copies the wasm module built by `cargo build -p rustmatic-wasm --target wasm32-wasip1 --profile wasm`
// into public/ so Vite serves it as ./rustmatic.wasm.
import { copyFileSync, existsSync, mkdirSync, statSync } from 'node:fs';
import { dirname, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';

const web = resolve(dirname(fileURLToPath(import.meta.url)), '..');
const src = resolve(web, '../target/wasm32-wasip1/wasm/rustmatic_wasm.wasm');
const dest = resolve(web, 'public/rustmatic.wasm');

if (!existsSync(src)) {
  console.error(`copy-wasm: ${src} not found; build it with cargo first`);
  process.exit(1);
}
mkdirSync(dirname(dest), { recursive: true });
copyFileSync(src, dest);
console.log(`copy-wasm: ${src} -> ${dest} (${(statSync(dest).size / 1048576).toFixed(1)} MB)`);
