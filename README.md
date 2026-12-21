# rustmatic

Octave/MATLAB-style numerics in Rust, with a script interpreter, Rust transpiler,
terminal editor, and bundled examples.

## Get started from source

Install Rust 1.85 or newer (edition 2024), clone this repository, and run these
commands from the workspace root:

```sh
cargo build
cargo test --workspace
cargo run -p rustmatic-examples -- list
cargo run -p rustmatic-examples -- run hello
cargo run -p rustmatic-script -- run rustmatic-examples/scripts/statistics/main.m
```

Run a single crate or test when working on a change:

```sh
cargo test -p rustmatic
cargo test -p rustmatic-script --test interpreter output_and_display
cargo test -p rustmatic-script --test transpile generates_rust_using_core_functions
```

To open the terminal editor, run `cargo run -p rustmatic-editor -- [file.m | folder]`.
Without a path it opens `untitled.m`; a folder opens in the file tree and becomes the
working directory for scripts and figures. The command line and editor share a
persistent interpreter session.

| Keys | Action |
|---|---|
| **F5** / **Ctrl-R** | Run the editor buffer |
| **Ctrl-S** | Save |
| **Ctrl-O** / **Ctrl-K** | Open a file / folder (Tab completes paths, Esc cancels) |
| **Ctrl-B** | Show or hide the file tree |
| **Tab** / **Shift-Tab** | Cycle focus: file tree, editor, command line, workspace |
| **PageUp/PageDown**, **Ctrl-Home/Ctrl-End** | Page / jump in the focused pane; in the command line they scroll the output (also **Shift-Up/Down**), and **Ctrl-End** resumes following new output |
| **Up/Down** | History in the command line; selection in the file tree (**Enter**/**Right** opens, **Left** collapses, **r** refreshes) |
| **Shift-arrows/Home/End/PgUp/PgDn**, **Ctrl-A** | Select text in the editor (typing, **Backspace** and **Delete** replace the selection, **Esc** clears it) |
| **Ctrl-C** / **Ctrl-Shift-C**, **Ctrl-X**, **Ctrl-V** | Copy the editor or command-window selection, cut (editor), paste into the editor or command line; copies go to the system clipboard, or via OSC 52 over SSH |
| **Ctrl-Y** | Copy the output of the last command |
| Mouse | Wheel scrolls the pane under the pointer, click focuses / opens / places the cursor; drag selects text in the editor (**Shift**-click extends) and in the command window, where releasing the button copies the selection; **F12** toggles mouse capture so the terminal can select text |
| **Ctrl-Q** | Quit |

## Use release binaries

Download assets from the [GitHub Releases](https://github.com/TalaatHarb/rustmatic/releases)
page. Each release includes `rustmatic-script` and `rustmatic-editor` executables
for Linux x86_64, Windows x86_64, and macOS aarch64, plus `samples.zip`.
The binaries run without installing Rust; unpack `samples.zip` to obtain the
`samples` directory. From the directory containing the extracted samples and the
downloaded executables:

```sh
# Linux x86_64 (use the corresponding -macos-aarch64 filenames on macOS)
chmod +x rustmatic-script-linux-x86_64 rustmatic-editor-linux-x86_64
./rustmatic-script-linux-x86_64 run samples/hello.m
./rustmatic-script-linux-x86_64 run samples/statistics/main.m
./rustmatic-editor-linux-x86_64 samples/hello.m
```

On Windows x86_64, in PowerShell:

```powershell
.\rustmatic-script-windows-x86_64.exe run samples\hello.m
.\rustmatic-script-windows-x86_64.exe run samples\statistics\main.m
.\rustmatic-editor-windows-x86_64.exe samples\hello.m
```

`rustmatic-examples` is a source-workspace runner, not a released binary; run
scripts from `samples.zip` with `rustmatic-script` as shown above.

## Running and transpiling scripts

The script CLI has two commands:

```sh
cargo run -p rustmatic-script -- run path/to/script.m
cargo run -p rustmatic-script -- transpile path/to/script.m output.rs
```

Omit `output.rs` to print generated Rust to standard output. The same `run` and
`transpile` arguments work with a downloaded `rustmatic-script` executable.
The CLI loads sibling `.m` files whose first non-comment line starts with
`function` before running or transpiling the main file, so a project such as
`samples/statistics/main.m` needs its sibling function files alongside it.
The editor's F5 does the same: it runs the buffer (even unsaved) after the saved
function files in its folder, and those functions stay callable from the command line.

Transpilation produces Rust source that depends on the `rustmatic` core crate,
not a self-contained executable. To compile it, install Rust, create a Cargo
binary project outside this workspace with `cargo new generated-script`, place
the generated source in its `src/main.rs`, and add a dependency under
`[dependencies]` in its `Cargo.toml`:

```toml
rustmatic = { path = "/absolute/path/to/rustmatic/rustmatic" }
```

Replace the path with the `rustmatic` crate directory in a source checkout, then
run `cargo run` from the generated project. The transpiler supports a smaller
language subset than the interpreter; see the limitations below.

Plots are SVG files. `print('name.svg')` writes to the current working
directory, and the script CLI saves a pending figure as `figureN.svg` there.
The examples runner redirects figures to `target/examples-output`.

## Workspace layout and conventions

| Crate | Role |
|---|---|
| `rustmatic` | Core operations. Everything is a `Matrix` (`ndarray::Array2<f64>`; scalars are 1x1). Modules: `ops` (broadcast arithmetic, comparison, logic, elementwise math/trig), `linalg` (det, inv, solve, norm, dot, cross), `reduce` (sum, mean, sort, find, reshape, ...), `index` (1-based indexing with auto-grow/delete), `format` (Octave-style display, `sprintf`), `plot` (figure state, SVG output), `builtin` (`call(name, args, nargout)` dispatch by name). |
| `rustmatic-script` | Octave/MATLAB-like language: `lexer` -> `parser` -> `interp` (tree-walking interpreter) and `transpile` (emits a standalone Rust program that calls the core). `Session` keeps an interpreter alive for interactive front ends. CLI: `rustmatic-script run <file>` / `transpile <file> [out]`. |
| `rustmatic-editor` | ratatui TUI similar to the Octave UI: file tree, syntax-highlighted script editor, command window, workspace pane. F5/Ctrl-R run, Ctrl-S save, Ctrl-O/Ctrl-K open file/folder, Ctrl-B toggle tree, Tab cycle focus, mouse wheel scrolling, mouse/Shift-arrow selection with Ctrl-C/Ctrl-X/Ctrl-V clipboard support (drag in the command window copies output, Ctrl-Y copies the last command's output), Ctrl-Q quit. The command window is a REPL (persistent variables, Up/Down history, cursor editing, `who`/`whos`/`exist`/`clear`/`clc`) and the workspace pane shows size, class and a value preview. `cargo run -p rustmatic-editor -- [file.m|folder]` |
| `rustmatic-examples` | Sample scripts (single files and multi-file projects in `scripts/<name>/main.m` plus sibling function files). `cargo run -p rustmatic-examples -- list \| run <name> \| transpile <name>`. Figures go to `target/examples-output`. |

Rules of thumb:

- New numerical functionality goes in the core first; the interpreter and transpiler reuse it and never reimplement it. A new builtin is added to `rustmatic/src/builtin.rs` (and, if it needs I/O or strings, to `rustmatic-script/src/interp.rs` plus the transpiler's call emission).
- Indices are 1-based at the script/`index` API level; Rust-side `ndarray` access stays 0-based.
- Every feature gets a test (core unit tests, `rustmatic-script/tests`, or an example checked by `rustmatic-examples/tests`).
- The interpreter is recursive: run it on a large-stack thread (`with_big_stack` / `Session`).

## Supported language

- Full function reference: [docs/FUNCTIONS.md](docs/FUNCTIONS.md).

- I/O: `disp`, `printf`, `fprintf`, `sprintf`, `input`, `num2str`, `mat2str`, `error`, `warning`; auto-display of unsuppressed expressions in Octave format.
- Control flow: `if/elseif/else`, `while`, `do ... until`, `for`, `switch`, `break/continue/return`, `try/catch`, user functions (also in sibling `.m` files), `+=`, `x++`.
- Complex numbers: literals `3+4i`, `i`/`j`, `complex real imag conj abs angle`, complex arithmetic (`+ - * / .^ '` and `.'`), `exp log sqrt` (negative reals give complex results), indexing, concatenation and display; results narrow to real when every imaginary part is zero. Not supported by the transpiler.
- Linear algebra (real and complex): `eig` (`[V,D] = eig(A)`), `lu`, `qr` (`qr(A,0)` economy), `chol` (`[R,p] = chol(A)`), `svd` (`[U,S,V] = svd(A)`), `rank pinv null orth expm cond det inv`, complex `\` `/` and matrix powers (`A^-1`, `A^0.5`).
- Signal processing: `fft(x[, n])`, `ifft(x[, n])` (complex results as in Octave), `fftfreq rfftfreq timevec fftshift ifftshift nextpow2`.
- Function handles: `@sin`, anonymous functions `@(x) x.^2 + a` (capturing `a`), `feval`, `func2str`, `str2func`, `arrayfun`, `bsxfun`, `accumarray(..., @fn)`; functionals `fzero fminbnd fminsearch fminunc fsolve`, `quad quadgk quadl quadv integral dblquad triplequad integral2`, `ode45 ode23`. Interpreter only.
- Cell arrays and structs: `{}` literals, `c{i}`/`c(i)` indexing, comma-separated lists (`c{:}`, `[s.f]`), nested assignment (`s.a.b = 1`, `s(2).x = 3`, `c{end+1} = v`), dynamic fields `s.(name)`, `varargin`/`varargout`, `struct fieldnames isfield rmfield cellfun structfun num2cell cell2mat deal`, and `optimset`/`odeset` option structs for the functionals. Interpreter only.
- Strings: `strsplit strjoin strtok regexp regexpi regexprep`, `dec2bin dec2hex bin2dec hex2dec`, `validatestring`, and cell forms of `strcmp upper lower strtrim strrep`. Multi-row character results are returned as column cell arrays of strings.
- Plotting extras: `subplot(r, c, k)`, `xlim`/`ylim`, and several series per graph (`plot(x, y1, 'r', x, y2, 'b')` or `hold on`).
- Math: arithmetic with broadcasting, `* / \ ^` matrix ops, elementwise ops, comparisons, logic, `zeros ones eye rand linspace magic`, `size reshape repmat diag`, `sum prod mean median std var min max sort find cumsum`, `det inv trace norm dot cross`, rounding, `mod`, `gcd`, `lcm`, `factorial`, ...
- Trigonometry: `sin cos tan asin acos atan atan2 sinh cosh tanh`, `pi`.
- Plotting: `plot scatter bar title xlabel ylabel legend grid hold`, saved as SVG via `print('x.svg')` (or automatically at the end of a CLI run).

## Known limitations

There are no N-D arrays, multi-row character arrays, or separate
integer types. There is no separate logical type: 0/1 arrays whose length matches
the indexed extent act as masks. Complex numbers are supported by the interpreter,
but not the transpiler. The transpiler is stricter than the interpreter: it supports
only numeric variables, allows string literals only as arguments to I/O and plot
calls, and rejects `try/catch`, string variables, cell arrays, structs, and function handles with a
`transpile: ...` error.

## Releases

Pushing a tag named `v*` runs `.github/workflows/release.yml`, which publishes the
platform binaries and `samples.zip` described above to a GitHub release.
