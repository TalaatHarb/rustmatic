# rustmatic
Octave/MATLAB-style numerics in Rust. Requires Rust 1.85+ (edition 2024); `cargo build` / `cargo test` at the root builds everything.

## Workspace layout and conventions

| Crate | Role |
|---|---|
| `rustmatic` | Core operations. Everything is a `Matrix` (`ndarray::Array2<f64>`; scalars are 1x1). Modules: `ops` (broadcast arithmetic, comparison, logic, elementwise math/trig), `linalg` (det, inv, solve, norm, dot, cross), `reduce` (sum, mean, sort, find, reshape, ...), `index` (1-based indexing with auto-grow/delete), `format` (Octave-style display, `sprintf`), `plot` (figure state, SVG output), `builtin` (`call(name, args, nargout)` dispatch by name). |
| `rustmatic-script` | Octave/MATLAB-like language: `lexer` -> `parser` -> `interp` (tree-walking interpreter) and `transpile` (emits a standalone Rust program that calls the core). `Session` keeps an interpreter alive for interactive front ends. CLI: `rustmatic-script run <file>` / `transpile <file> [out]`. |
| `rustmatic-editor` | ratatui TUI similar to the Octave UI: script editor, command window, workspace pane. F5/Ctrl-R run, Ctrl-S save, Tab switch focus, Ctrl-Q quit. The command window is a REPL (persistent variables, Up/Down history, cursor editing, `who`/`whos`/`exist`/`clear`/`clc`) and the workspace pane shows size, class and a value preview. `cargo run -p rustmatic-editor -- file.m` |
| `rustmatic-examples` | Sample scripts (single files and multi-file projects in `scripts/<name>/main.m` plus sibling function files). `cargo run -p rustmatic-examples -- list \| run <name> \| transpile <name>`. Figures go to `target/examples-output`. |

Rules of thumb:

- New numerical functionality goes in the core first; the interpreter and transpiler reuse it and never reimplement it. A new builtin is added to `rustmatic/src/builtin.rs` (and, if it needs I/O or strings, to `rustmatic-script/src/interp.rs` plus the transpiler's call emission).
- Indices are 1-based at the script/`index` API level; Rust-side `ndarray` access stays 0-based.
- Every feature gets a test (core unit tests, `rustmatic-script/tests`, or an example checked by `rustmatic-examples/tests`).
- The interpreter is recursive: run it on a large-stack thread (`with_big_stack` / `Session`).

## Supported language

- I/O: `disp`, `printf`, `fprintf`, `sprintf`, `input`, `num2str`, `mat2str`, `error`, `warning`; auto-display of unsuppressed expressions in Octave format.
- Control flow: `if/elseif/else`, `while`, `do ... until`, `for`, `switch`, `break/continue/return`, `try/catch`, user functions (also in sibling `.m` files), `+=`, `x++`.
- Complex numbers: literals `3+4i`, `i`/`j`, `complex real imag conj abs angle`, complex arithmetic (`+ - * / .^ '` and `.'`), `exp log sqrt` (negative reals give complex results), indexing, concatenation and display; results narrow to real when every imaginary part is zero. Not supported by the transpiler.
- Linear algebra (real and complex): `eig` (`[V,D] = eig(A)`), `lu`, `qr` (`qr(A,0)` economy), `chol` (`[R,p] = chol(A)`), `svd` (`[U,S,V] = svd(A)`), `rank pinv null orth expm cond det inv`, complex `\` `/` and matrix powers (`A^-1`, `A^0.5`).
- Signal processing: `fft(x[, n])`, `ifft(x[, n])` (complex results as in Octave), `fftfreq rfftfreq timevec fftshift ifftshift nextpow2`.
- Plotting extras: `subplot(r, c, k)`, `xlim`/`ylim`, and several series per graph (`plot(x, y1, 'r', x, y2, 'b')` or `hold on`).
- Math: arithmetic with broadcasting, `* / \ ^` matrix ops, elementwise ops, comparisons, logic, `zeros ones eye rand linspace magic`, `size reshape repmat diag`, `sum prod mean median std var min max sort find cumsum`, `det inv trace norm dot cross`, rounding, `mod`, `gcd`, `lcm`, `factorial`, ...
- Trigonometry: `sin cos tan asin acos atan atan2 sinh cosh tanh`, `pi`.
- Plotting: `plot scatter bar title xlabel ylabel legend grid hold`, saved as SVG via `print('x.svg')` (or automatically at the end of a CLI run).

## Known limitations

No complex numbers, cells, structs, function handles, N-d arrays, or integer types. There is no separate logical type: 0/1 arrays whose length matches the indexed extent act as masks. The transpiler is stricter than the interpreter: only numeric variables, string literals only as arguments to I/O and plot calls, and no `try/catch`, string variables, or struct fields (`transpile: ...` error).

## Releases

Pushing a tag named `v*` runs `.github/workflows/release.yml`, which publishes `rustmatic-script` and `rustmatic-editor` binaries for Linux, Windows and macOS (x86_64 and aarch64) plus `samples.zip` (the example scripts) to a GitHub release.
