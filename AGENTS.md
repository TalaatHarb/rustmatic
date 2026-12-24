# Rustmatic repository guidance

## Build and test

- Rust 1.88+ and edition 2024 are required.
- Run `cargo build` and `cargo test` from the workspace root to build and test everything.
- Build the complete workspace: `cargo build`
- Run the complete test suite: `cargo test --workspace`
- CI runs `cargo build --verbose` and `cargo test --verbose` on Ubuntu.
- Run one crate's tests:
  - `cargo test -p rustmatic`
  - `cargo test -p rustmatic-script`
  - `cargo test -p rustmatic-editor`
  - `cargo test -p rustmatic-examples`
- Run one integration test target or named test:
  - `cargo test -p rustmatic-script --test interpreter output_and_display`
  - `cargo test -p rustmatic-script --test transpile generates_rust_using_core_functions`
- The examples runner supports discovery and execution:
  - `cargo run -p rustmatic-examples -- list`
  - `cargo run -p rustmatic-examples -- run <name>`
  - `cargo run -p rustmatic-examples -- transpile <name>`
- The script CLI supports direct execution and transpilation:
  - `cargo run -p rustmatic-script -- run path/to/script.m`
  - `cargo run -p rustmatic-script -- transpile path/to/script.m [output.rs]`
- The editor entry point is `cargo run -p rustmatic-editor -- [file.m|folder]`.
- For changes affecting the interpreter, shared core, dependencies, WASM or web editor,
  verify the affected behavior in the WASM/web editor setup as well as native tests. Build
  with `npm run build:wasm` in `web/`, run the WASM smoke test with
  `node rustmatic-wasm/smoke.mjs target/wasm32-wasip1/wasm/rustmatic_wasm.wasm` from
  the workspace root, and run the relevant web tests; use `npm run lint` and `npm run build`
  for web changes. Add focused WASM/web regression coverage when behavior changes.
- For new or changed numeric functions, compare results and relevant edge cases against
  real GNU Octave, with appropriate floating-point tolerances. Add or update compatibility
  cases in `rustmatic-octave-compat` where practical; enable comparisons with
  `RUSTMATIC_OCTAVE_TESTS=1` and set `RUSTMATIC_OCTAVE` if Octave is not on `PATH`.
  See `rustmatic-octave-compat/README.md` for commands and limitations. Report when
  Octave or WASM/web verification cannot be run.

There is no dedicated repository lint configuration or lint script. Release builds use
`cargo build --release --target <target> -p rustmatic-script -p rustmatic-editor`.

## Architecture

- The workspace has six crates (only `rustmatic` and `rustmatic-script` are published):
  - `rustmatic` is the numeric core. Public values are `ndarray::Array2<f64>` under the
    `Matrix` alias; scalars are 1x1 matrices.
  - `rustmatic-script` contains lexer, parser, AST, tree-walking interpreter, persistent
    interpreter sessions, project loading, and Rust transpilation.
  - `rustmatic-editor` is a ratatui terminal UI that uses a persistent `Session`: `app.rs`
    holds the app state with `app/keys.rs`, `app/draw.rs` and `app/tests.rs`; `tree.rs` is the
    folder file tree, `view.rs` viewport/wrapping helpers, `buffer.rs` the text buffer with
    selections, `highlight.rs` the Octave syntax highlighter, `clipboard.rs` the clipboard
    (`arboard` with an OSC 52 fallback and an internal copy), and `input.rs` line inputs. Console scroll offsets count
    wrapped rows from the bottom so new output does not move a scrolled-back view.
  - `rustmatic-examples` discovers and runs bundled `.m` scripts and prints generated Rust.
  - `rustmatic-wasm` is a `wasm32-wasip1` reactor (`cdylib`) exposing a persistent `Session` via
    `rm_alloc`/`rm_exec`/`rm_transpile`/`rm_reset`/`rm_result_ptr` with JSON results; build with
    `--profile wasm` and check with `node rustmatic-wasm/smoke.mjs <wasm>`. Under `target_family =
    "wasm"`, `Session` and `with_big_stack` run inline (no threads), and APIs that panic on WASI
    (`std::process::id`, `std::env::temp_dir`) must be avoided or wrapped behind `cfg`.
  - `rustmatic-octave-compat` is test-only: it compares output with real GNU Octave when
    `RUSTMATIC_OCTAVE_TESTS=1` (workflow `octave-compat.yml`); `known_mismatches.txt` lists accepted
    differences.
- `web/` is a React + Vite + TypeScript browser editor that loads `rustmatic-wasm` in a Web Worker
  with `@bjorn3/browser_wasi_shim`; run `npm run build:wasm`, `npm run lint`, `npm test` and
  `npm run build` there.
- `rustmatic/src/builtin.rs` is the shared name-based numeric builtin dispatcher. Core
  modules separate operations: `ops`, `linalg`, `reduce`, `index`, `fft`, `complex`,
  `format`, `plot`, `decomp`, and `builtin`.
- `rustmatic-script/src/ast.rs` is the shared syntax model. `lexer.rs` -> `parser.rs` ->
  `interp.rs` is the interpretation path; the same AST is consumed by `transpile.rs`.
- `Session` runs the interpreter on a dedicated large-stack worker thread and keeps
  variables/functions alive across `exec` calls. Use `with_big_stack`/`STACK_SIZE` for
  recursive or deep interpreter work instead of running the interpreter directly on a
  normal thread.
- `load_project` prepends sibling `.m` files that begin with `function` to the requested
  main script. This is how multi-file examples such as `scripts/statistics/main.m` work;
  the editor's run uses `project_functions` to do the same for its (possibly unsaved) buffer.
- The interpreter has richer types than the core: `interp::Value` may contain a real matrix,
  complex matrix, string, function handle, cell array (`interp_cells.rs`) or struct array.
  String functions that need cells live in `interp_strings.rs`; pp structs, complex `roots`,
  `sqp` and handle-based iterative solvers live in `interp_numeric_ext.rs`. File handles,
  save/load, file system, search path and dates live in `interp_io.rs` (core helpers in
  `fileio.rs`); plotting in `interp_plot.rs` over `rustmatic::plot`; set operations with
  options/cellstr and `polyeig` in `interp_sets.rs`; `eval`, error objects, validation,
  `rng` and integer conversions in `interp_common.rs` (core helpers in `common_extra.rs`).
  `linalg_more`, `signal_more`, `array_more` and `numeric_more` are core modules with an
  `interp_*.rs` counterpart for string, complex, cell and handle forms. Each counterpart lists
  names in `BUILTINS` (always interpreted, so the dynamic backend), `MIXED` (interpreted only when
  an argument is not a real matrix) or `REAL_ONLY` (other arguments are errors). Their core
  dispatchers run first and must return `Invalid call to NAME`, not `Ok(None)`, for new names
  without arguments, because `exist` and the transpiler probe with an empty call.
  `Interpreter::call` tries user functions, then `call_more`, `call_common`, `call_io`, `call_plot`,
  `call_sets`, `call_strings`, `call_numeric_ext`, `call_cells`, `call_functional`, complex
  handling, `call_builtin` and finally `builtin::call`; each module lists its names in a
  `*_BUILTINS` constant used by `exist`. Unknown names are looked up lazily as `name.m`
  in the current directory and the `addpath` search path. Complex support is implemented separately and narrows to a real
  matrix when its imaginary parts are zero.
- The transpiler is hybrid and aims to behave like the interpreter. `transpile_numeric`
  emits plain `rustmatic` code for numeric-only scripts and must reject (never mistranslate)
  anything whose behavior could differ from the interpreter; `transpile` then falls back to
  `transpile_dynamic` (`transpile_dynamic.rs`), which compiles statements, control flow and
  function bodies to Rust on top of `rustmatic_script::runtime` (`interp_runtime.rs`), so
  generated programs also depend on `rustmatic-script`. Only syntax errors are rejected,
  but generated programs can still differ; see `TRANSPILER_GAPS.md`.
- `tests/transpile_parity.rs` compiles every case in `tests/parity/*.m` and every bundled
  example, runs it, and compares stdout, stderr and exit code with `rustmatic-script run`.

## Repository conventions

- For every new development, review and update `README.md`, `ROADMAP.md`, and
  `TRANSPILER_GAPS.md` as needed to reflect current feature and parity status. Record
  confirmed interpreter/transpiler gaps and add focused parity coverage when fixing them.
- Implement numerical behavior in `rustmatic` first. The interpreter and transpiler should
  reuse core helpers and builtin dispatch instead of duplicating numeric algorithms.
- New builtin implementations start in `rustmatic/src/builtin.rs`; interpreter-only I/O or
  string behavior belongs in `rustmatic-script/src/interp.rs`, and transpiler call emission
  belongs in `rustmatic-script/src/transpile.rs`.
- Add a numeric builtin to `rustmatic/src/builtin.rs`. If it requires I/O or script-specific
  values, also add it to the interpreter and to `rustmatic-script/src/transpile.rs` call
  emission. Keep the shared AST unchanged unless syntax support is also being added.
- Script-facing indexing is 1-based; Rust-side `ndarray` indexing remains 0-based. Indexed
  assignment in `rustmatic/src/index.rs` supports Octave-style growth and deletion.
- Every feature should have core unit coverage, script/interpreter or transpiler coverage,
  or an examples-runner assertion where appropriate.
- Octave truthiness is non-empty and every element non-zero. There is no separate logical
  type: 0/1 matrices whose length matches an indexed extent act as masks.
- Core errors use `rustmatic::Error`/`rustmatic::Result` and script errors use
  `rustmatic_script::ScriptError`. Preserve Octave-style error wording where practical.
- Add or update tests alongside behavior:
  - core module unit tests live in `rustmatic/src`;
  - interpreter/transpiler coverage lives in `rustmatic-script/tests`;
  - examples are checked by `rustmatic-examples/tests/examples.rs`;
  - a bundled example should run and transpile; parity with the interpreter is checked by
    `rustmatic-script/tests/transpile_parity.rs` (add cases to `tests/parity/*.m`).
- Generated Rust starts with `// Generated by rustmatic-script. Do not edit by hand.` and
  is the responsibility of `transpile.rs`, not downstream examples or callers.
- Plot and print behavior writes SVG output; tests and example runners should redirect plots
  away from the source tree. The CLI runner saves pending figures as `figureN.svg`.

## README feature boundaries

- The script language supports control flow, user functions, matrix operations and indexing,
  linear algebra, FFT/signals, plotting, formatting/I/O, and complex arithmetic. Preserve
  these surfaces only within the interpreter/transpiler capabilities documented here and in
  `README.md`.
- The current explicit limitations include no separate integer or logical types (`int32(x)`
  and friends round and saturate but return doubles), no N-D
  arrays, and no multi-row character arrays (such results become column cell arrays of
  strings). 0/1 matrices act as masks by context. Function handles and anonymous functions are
  implemented in `interp_functional.rs`; callback-driven numerics (`fzero`, `quad`, `ode45`,
  ...) take Rust closures in the core.
- The transpiler aims to support the interpreter: eligible scripts use the standalone
  `rustmatic` backend; strings, complex numbers, try/catch, cells, structs, function handles,
  I/O and other interpreter features can use the dynamic backend. See `TRANSPILER_GAPS.md`
  for confirmed differences.
- Tag pushes matching `v*` trigger `.github/workflows/release.yml`, publishing the script CLI
  and editor binaries for Linux, Windows, and macOS plus the bundled samples archive, and
  publishing `rustmatic` and `rustmatic-script` to crates.io (trusted publishing). The tag
  must match the workspace version; `rustmatic-editor` and `rustmatic-examples` are `publish = false`.
  The same workflow pushes the web editor image (`web/Dockerfile`, build context = repository
  root) to `ghcr.io/talaatharb/rustmatic/web`; `deploy/k8s/rustmatic-web.yaml` deploys it to
  `rustmatic.nextechincubator.com`.
