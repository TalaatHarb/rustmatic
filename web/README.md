# rustmatic web editor

A responsive browser version of `rustmatic-editor`. It is a React + TypeScript single-page app
(Vite, Tailwind CSS v4, CodeMirror 6). Scripts run in the rustmatic interpreter, which is
compiled to WebAssembly (`wasm32-wasip1`) and executed inside a Web Worker.

Features:

- a project of virtual files persisted in IndexedDB, with create, rename and delete for files and folders
- import of files or folders from disk, and export of a file or the whole project as a zip
- an Octave/MATLAB-highlighted editor with tabs, dirty markers and autocomplete from the interpreter's complete metadata plus workspace variables and project functions
- running the current file or the selection in a persistent session
- a console with a command line and history
- workspace variables
- SVG figures
- transpiling to Rust, with standalone `.rs` downloads and complete Cargo project ZIPs (generated manifest/source plus virtual project assets)
- interactive `input` without rerunning scripts, including expression and string responses
- an interpreter version banner read from the loaded WASM module
- light and dark themes

## Development

Requirements: Node 20+ and npm. Building the wasm module also needs Rust 1.88+ with the
`wasm32-wasip1` target (`rustup target add wasm32-wasip1`).

```sh
cd web
npm install
npm run build:wasm   # cargo build -p rustmatic-wasm --profile wasm, copied to public/rustmatic.wasm
npm run dev          # http://localhost:5173
```

`public/rustmatic.wasm` is git-ignored. If it is missing or fails to load, the app shows a
message asking you to run `npm run build:wasm`.

`web/.npmrc` pins the public npm registry so `package-lock.json` never records a private or
mirror registry (CI fails if it does). If your machine must use a mirror, override it for
your shell only (`npm_config_registry=<mirror> npm install`) and don't commit the lockfile
changes it causes.

| Command | Purpose |
| --- | --- |
| `npm run build` | Type-check (`tsc -b`) and produce a static bundle in `dist/` |
| `npm run preview` | Serve `dist/` locally |
| `npm test` | Vitest unit tests. `src/wasm/engine.test.ts` also runs the real module when `public/rustmatic.wasm` exists |
| `npm run lint` | ESLint |

### Keyboard shortcuts

| Shortcut | Action |
| --- | --- |
| Ctrl/⌘+S | Save |
| Ctrl/⌘+Enter or F5 | Run the current file |
| Shift+Ctrl/⌘+Enter or F9 | Run the selection |
| Ctrl/⌘+/ | Toggle comment |
| Ctrl+Space in the editor or console | Open autocomplete (arrows select, Enter accepts; Escape dismisses) |
| ↑ / ↓ in the console | Command history |

## Deployment

`vite.config.ts` uses `base: './'`, so `dist/` works from any sub-path, such as GitHub Pages.
Build the wasm before `npm run build` so that `dist/rustmatic.wasm` is included. The
server should send `.wasm` files as `application/wasm` so that streaming compilation can be
used. Without that content type, the app falls back to `WebAssembly.compile`.

Interactive input needs a secure context (HTTPS or localhost) and cross-origin isolation:
`Cross-Origin-Opener-Policy: same-origin` and `Cross-Origin-Embedder-Policy: require-corp`.
Vite dev/preview and `nginx.conf` send both headers. The deployment ingress must preserve
them; third-party resources need suitable CORS/CORP permissions. Static hosts that cannot
set these headers still run noninteractive scripts, but `input` fails visibly with an
explanation instead of silently hanging or rerunning the script.

The input dialog accepts empty responses and up to 1 MiB of UTF-8 data. Oversized responses
are rejected in the dialog so they can be shortened. Cancel unblocks the interpreter with
an input error; Stop terminates the worker and clears session variables. Each request
streams preceding output and its prompt to the console before showing the dialog. The
worker waits synchronously using `Atomics.wait` on a shared response buffer, preserving the
interpreter call stack. Reset/dispose clear pending input.

For Cargo exports, extract the ZIP and run `cargo run` from its root. Generated
`Cargo.toml` and `src/main.rs` take precedence over virtual filesystem collisions; reserved
`src`, `.cargo`, `target` paths and `Cargo.lock` assets are not copied. Other virtual files,
including sibling `.m` functions and data, retain their relative runtime paths.

## PWA / offline

The app is an installable Progressive Web App (`vite-plugin-pwa`, Workbox `generateSW`).

- `npm run build` also writes `dist/sw.js` and `dist/manifest.webmanifest`. The service worker
  precaches the app shell, the interpreter worker chunk, the icons and `rustmatic.wasm`
  (the size limit is raised to 16 MB), so after the first visit scripts run offline.
  Navigations fall back to `index.html`.
- `rustmatic.wasm` has no hash in its file name. Workbox revisions it by content, so a rebuilt
  module changes `sw.js` and is picked up as an update.
- Updates use `registerType: 'prompt'`: when a new version is waiting, a small toast offers
  **Reload**. The app also checks for updates hourly. The first install shows
  "Ready to work offline".
- The service worker is not registered by `npm run dev`. Use `npm run build && npm run preview`
  to try it; Chrome DevTools > Application shows the manifest and the service worker.
- Servers should send `sw.js`, `index.html` and `manifest.webmanifest` with
  `Cache-Control: no-cache`, so new deploys are detected. Hashed files in `assets/` can be
  cached for a long time.
- Icons live in `public/` (`icon.svg`, `pwa-192x192.png`, `pwa-512x512.png`,
  `maskable-icon-512x512.png` and `apple-touch-icon-180x180.png`). They are generated from one
  vector definition by `npm install --no-save sharp && node scripts/generate-icons.mjs`.

## Mobile

- On phones, the header keeps Run, Stop and Save. Run selection, Transpile, Reset session and
  the theme switch move to the ⋮ menu. The panes are reached through the bottom tab bar.
- Running a file switches to the Console tab. A run that produces figures switches to Figures.
- The layout uses `100dvh` and `viewport-fit=cover` with `env(safe-area-inset-*)` padding.
  While the on-screen keyboard is open, the app follows the visual viewport and hides the tab
  bar, so the console command line stays visible above the keyboard.
- On touch screens (`pointer: coarse`), buttons and rows are at least 40 px. Inputs and the
  editor use 16 px text, which also stops iOS from zooming in when they are focused. Dialogs
  are limited to 90% of the viewport height and scroll.
## How it works

```
App (React) ──RustmaticClient──▶ Web Worker (worker.ts)
                                   └─ engine.ts: WASI shim + rustmatic.wasm (reactor)
                                        ├─ fsmirror.ts: project files ⇄ PreopenDirectory("/")
                                        └─ bridge.ts: rm_* calls + JSON decoding
```

- **Worker**: `src/wasm/worker.ts` compiles the module once, with `WebAssembly.compileStreaming`
  where possible, and caches it. Requests are handled in order.
  - **Stop** terminates the worker and starts a new one, which reuses the compiled module. The
    session variables are lost.
  - A Rust panic is a WebAssembly trap. The worker catches it, reports "interpreter crashed;
    the session was reset" and creates a new instance.
- **Filesystem**: before each run, the saved project files, overlaid with the open buffers, are
  mirrored as `File`/`Directory` entries into a `PreopenDirectory("/")`, which also contains a
  `tmp` directory. The interpreter's current directory is `/`.
  - After the run, files that were created or changed are merged back into the project, and
    files that were deleted are removed.
  - Binary outputs (including MAT files) are skipped with a warning; binary files cannot be
    imported into the text-only project or exported as part of its zip. A skipped overwrite
    leaves the previous project file unchanged.
  - `/tmp` survives runs in the same worker but is not part of the project and is lost when the
    worker restarts, including when execution is stopped.
- **Sibling functions**: like `rustmatic-script run` and the terminal editor, running a file
  prepends the project's function files (`.m` files that begin with `function`) from the same
  folder.
- **Console streams**: text the module writes to stdout or stderr (warnings, `fprintf(2, ...)`)
  is captured through the shim's `ConsoleStdout`. Stderr text is shown as warnings or errors.

### MAT files

The WASM interpreter supports MATLAB Level 5 MAT files (`-v6` uncompressed and `-v7`/`-mat`
compressed). The default `save` format remains Octave text, even for a `.mat` filename.
Use `/tmp` to share binary files between runs in the same worker:

```octave
a = [1 2; 3 4];
save('-v7', '/tmp/data.mat', 'a');
clear a;
data = load('/tmp/data.mat');
disp(data.a);
```

Binary MAT files are not retained in the browser project or available for download. MATLAB
v4, v7.3/HDF5, sparse arrays, N-D arrays and MATLAB objects are not supported. Numeric
integer and logical arrays load as doubles; multi-row character arrays become cell arrays
of strings. See [`docs/FUNCTIONS.md`](../docs/FUNCTIONS.md) for all `save`/`load` options.

### WASM contract

The module is a WASI preview1 *reactor*. It is instantiated with
`{ wasi_snapshot_preview1: wasi.wasiImport }` and then `wasi.initialize(instance)`; `_start`
is never called.

The file descriptors are:

- 0: an empty stdin
- 1: stdout (`ConsoleStdout`)
- 2: stderr (`ConsoleStdout`)
- 3: `PreopenDirectory("/")`

Exports:

| Export | Signature |
| --- | --- |
| `memory` | linear memory |
| `rm_alloc` | `(len: u32) -> ptr` |
| `rm_dealloc` | `(ptr: u32, len: u32)` |
| `rm_exec` | `(ptr: u32, len: u32) -> resultLen` |
| `rm_transpile` | `(ptr: u32, len: u32) -> resultLen` |
| `rm_reset` | `()` clears the persistent session |
| `rm_result_ptr` | `() -> ptr` of the last result |

To make a call:

1. UTF-8 encode the source.
2. Call `rm_alloc(len)` and copy the bytes into memory at the returned pointer.
3. Call `rm_exec` or `rm_transpile`. The callee frees the input buffer.
4. Read `resultLen` bytes at `rm_result_ptr()`, using a fresh view of `memory.buffer`, and
   `JSON.parse` them.

```ts
// rm_exec
{ output: string, error: string | null,
  workspace: [name, "RxC class"][], values: [name, preview][],
  clearConsole: boolean, figures: { name: string, svg: string }[], exitRequested: boolean }
// rm_transpile
{ rust: string | null, error: string | null }
```

Figures are displayed through `<img src="data:image/svg+xml,...">`, so any script inside an
SVG never runs.

## Layout of `src/`

| Path | Contents |
| --- | --- |
| `wasm/` | `bridge.ts`, `fsmirror.ts`, `engine.ts`, `worker.ts`, `client.ts`, `protocol.ts` |
| `project/` | Virtual file system helpers (`vfs.ts`), default example project, IndexedDB storage, zip import/export |
| `editor/` | CodeMirror editor, Octave stream language, read-only Rust view |
| `components/` | Explorer, editor tabs, console, workspace, figures, transpile dialog, overflow menu, PWA update toast, small UI primitives |
| `App.tsx` | App state, run, stop and transpile, persistence, responsive layout |

The desktop layout uses resizable panels. Phones (portrait and landscape: narrower than 768 px
or shorter than 500 px) and touch tablets narrower than 1000 px get a bottom tab bar with Files,
Editor, Console, Variables and Figures tabs instead; see [Mobile](#mobile).

## Limitations

- Scripts always run with `/` as the current directory. A script in a subfolder must use
  paths relative to the project root to read data files.
- Stopping a run or a crash loses the workspace variables.
- Binary (non-UTF-8) files written by scripts are not synced back into the project.
