# rustmatic

Octave/MATLAB-style numerics in Rust, with a script interpreter, Rust transpiler,
terminal editor, and bundled examples.

## Try it in the browser

Open **<https://rustmatic.nextechincubator.com/>** to run scripts without installing anything.
The web editor runs the interpreter locally as WebAssembly, keeps your files in the browser,
installs as an app (PWA), and works offline after the first visit.

![Web editor running a plot script, with the workspace and figure panes](img/Web_Editor.PNG)

## Get started from source

Install Rust 1.88 or newer (edition 2024), clone this repository, and run these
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

Both editors display the running `rustmatic-script` version and support interactive
`input(prompt)` and `input(prompt, 's')` without restarting the script. In the terminal,
type the response in the command line and press Enter; Esc cancels the input request.
The web editor opens a response dialog, with Cancel and Stop actions. Browser input
requires HTTPS (or localhost) and cross-origin isolation; the supplied Vite and nginx
configurations set the necessary COOP/COEP headers. Without those headers, input
reports an explicit error rather than rerunning the script.

![Terminal editor with the file tree, editor, workspace and command window](img/Editor.PNG)

| Keys | Action |
|---|---|
| **F5** / **Ctrl-R** | Run the editor buffer |
| **Ctrl-S** | Save |
| **Ctrl-Space**, **Enter**, **Esc** | Show/cycle keyword, builtin, user-function and workspace-variable completions; accept / dismiss |
| **Ctrl-T** / **Ctrl-Shift-T** | Export Rust source / a complete Cargo project folder |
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

Transpilation produces Rust source, not a self-contained executable. The transpiler
aims to match the interpreter, but some generated programs differ; see
[interpreter/transpiler gaps](TRANSPILER_GAPS.md). Scripts accepted by the standalone
numeric backend become programs on the `rustmatic` core crate; the dynamic backend
also handles numeric scripts when variable initialization or names cannot be
translated safely. Scripts requiring
string values, complex numbers, cells, structs, function handles, `try/catch`,
file I/O, `eval` and other interpreter features
are compiled to Rust control flow and functions on top of the
`rustmatic_script::runtime` support library, and also need `rustmatic-script`.
To compile the output, install Rust, create a Cargo binary project outside this
workspace with `cargo new generated-script`, place the generated source in its
`src/main.rs`, and add dependencies under `[dependencies]` in its `Cargo.toml`:

```toml
rustmatic = { path = "/absolute/path/to/rustmatic/rustmatic" }
rustmatic-script = { path = "/absolute/path/to/rustmatic/rustmatic-script" }
```

Replace the paths with the crate directories in a source checkout, then run
`cargo run` from the generated project. `rustmatic-script` is only needed when
the generated source contains `use rustmatic_script::runtime::*;`.

Alternatively, use **Ctrl-Shift-T** in the terminal editor or **Cargo project
ZIP** in the web editor's transpile dialog. These exports contain
`Cargo.toml` and `src/main.rs`, with dependencies pinned exactly to the engine's
release version (currently `=0.1.4`, corresponding to tag `v0.1.4`). Unpack the
ZIP or open the exported folder and run `cargo run`; Rust 1.88+ and access to
crates.io (or a populated Cargo cache) are required. Web exports also retain
project files as runtime assets, excluding Cargo/build configuration that could
override the generated project. Terminal exports contain the generated project;
copy any external data files it needs into its working directory. Existing terminal
project files are never overwritten; source-file replacement requires exporting
to the same path a second time.

Web autocomplete appears while typing or with **Ctrl-Space** and includes the
engine's builtin catalog, keywords, functions defined in the active script and
current workspace variables. The command line offers the same completion sources.

Plots are SVG files. `print('name.svg')` writes to the current working
directory, and the script CLI saves a pending figure as `figureN.svg` there.
The examples runner redirects figures to `target/examples-output`.

<img src="img/SVG_PLOT.PNG" alt="SVG figure written by fft_complex.m: spectrum magnitude and phase subplots" width="480">

### MAT files

`save` defaults to Octave text, regardless of the filename extension. Use `-v7` or `-mat`
for compressed MATLAB Level 5 files, or `-v6` for uncompressed files. `load` detects
supported MAT files automatically:

```octave
a = [1 2; 3 4]; label = 'example';
save('-v7', 'data.mat', 'a', 'label');
clear a label;
load('data.mat', 'a');          % loads a into the workspace
s = load('data.mat', 'label');  % returns selected variables as struct fields
```

Command syntax, wildcard variable names, `-struct`, and `-append` are supported. Real and
complex numeric arrays, character rows, cells, and structs are supported; integer and logical
arrays load as doubles. MAT v4, v7.3/HDF5, sparse arrays, N-D arrays, MATLAB objects and
function handles are unsupported. Multi-row character arrays load as column cell arrays of
strings. See the [function reference](docs/FUNCTIONS.md) and [browser limitations](web/README.md#mat-files).

## Workspace layout and conventions

| Crate | Role |
|---|---|
| `rustmatic` | Core operations. Everything is a `Matrix` (`ndarray::Array2<f64>`; scalars are 1x1). Modules: `ops` (broadcast arithmetic, comparison, logic, elementwise math/trig), `linalg` (det, inv, solve, norm, dot, cross), `reduce` (sum, mean, sort, find, reshape, ...), `index` (1-based indexing with auto-grow/delete), `format` (Octave-style display, `sprintf`), `plot` (figure state, SVG output), `builtin` (`call(name, args, nargout)` dispatch by name). |
| `rustmatic-script` | Octave/MATLAB-like language: `lexer` -> `parser` -> `interp` (tree-walking interpreter) and `transpile` (emits a Rust program that calls the core, falling back to the `runtime` support library when the numeric backend rejects a script). `Session` keeps an interpreter alive for interactive front ends. CLI: `rustmatic-script run <file>` / `transpile <file> [out]`. |
| `rustmatic-editor` | ratatui TUI similar to the Octave UI: file tree, syntax-highlighted script editor, command window, workspace pane. F5/Ctrl-R run, Ctrl-S save, Ctrl-O/Ctrl-K open file/folder, Ctrl-B toggle tree, Tab cycle focus, mouse wheel scrolling, mouse/Shift-arrow selection with Ctrl-C/Ctrl-X/Ctrl-V clipboard support (drag in the command window copies output, Ctrl-Y copies the last command's output), Ctrl-Q quit. The command window is a REPL (persistent variables, Up/Down history, cursor editing, `who`/`whos`/`exist`/`clear`/`clc`) and the workspace pane shows size, class and a value preview. `cargo run -p rustmatic-editor -- [file.m|folder]` |
| `rustmatic-examples` | Sample scripts (single files and multi-file projects in `scripts/<name>/main.m` plus sibling function files). `cargo run -p rustmatic-examples -- list \| run <name> \| transpile <name>`. Figures go to `target/examples-output`. |
| `rustmatic-wasm` | WASI (`wasm32-wasip1`) reactor module exposing a persistent session to JavaScript (`rm_exec`, `rm_transpile`, `rm_reset`; JSON results with inlined figure SVGs). Build: `cargo build -p rustmatic-wasm --target wasm32-wasip1 --profile wasm`; smoke test: `node rustmatic-wasm/smoke.mjs target/wasm32-wasip1/wasm/rustmatic_wasm.wasm`. Not published. |
| `rustmatic-octave-compat` | Test-only crate comparing interpreter output with real GNU Octave (opt-in with `RUSTMATIC_OCTAVE_TESTS=1`; see its README and `.github/workflows/octave-compat.yml`). Not published. |
Rules of thumb:

- New numerical functionality goes in the core first; the interpreter and transpiler reuse it and never reimplement it. A new builtin is added to `rustmatic/src/builtin.rs` (and, if it needs I/O or strings, to `rustmatic-script/src/interp.rs` plus the transpiler's call emission).
- Indices are 1-based at the script/`index` API level; Rust-side `ndarray` access stays 0-based.
- Every feature gets a test (core unit tests, `rustmatic-script/tests`, or an example checked by `rustmatic-examples/tests`).
- The interpreter is recursive: run it on a large-stack thread (`with_big_stack` / `Session`). On WebAssembly there are no threads, so both run inline and `rustmatic-wasm` enlarges the module stack at link time.

## Web editor

`web/` is a React + Vite single-page editor (file tree, tabs, console, workspace, figures, transpile
to Rust) that runs scripts in the browser through the `rustmatic-wasm` module and
`@bjorn3/browser_wasi_shim`. Project files are mirrored into the module's in-memory WASI file
system, so `fopen`, `save`/`load` and sibling function files work within that filesystem.
Browser projects store text only: binary MAT files cannot be imported or retained in the
project. Use `/tmp` for binary MAT files shared between runs in the current worker; they are
lost when the worker restarts.

```sh
rustup target add wasm32-wasip1
cd web
npm install
npm run build:wasm   # builds rustmatic-wasm and copies it to public/rustmatic.wasm
npm run dev
```

See [`web/README.md`](web/README.md) for the module contract and deployment.

The hosted editor is at <https://rustmatic.nextechincubator.com/>. It is an installable PWA that
keeps working offline after the first visit. `web/Dockerfile` (build context: repository root)
builds the wasm module and the site and serves them with nginx; the Kubernetes manifests are in
[`deploy/k8s`](deploy/k8s/README.md).

## Supported language

- Full function reference: [docs/FUNCTIONS.md](docs/FUNCTIONS.md).

- I/O: `disp`, `printf`, `fprintf`, `sprintf`, `input`, `num2str`, `mat2str`, `error`, `warning`; auto-display of unsuppressed expressions in Octave format.
- Files and system: file handles (`fopen fclose fgetl fgets fread fwrite fseek ftell feof`, `fprintf` to files, `fscanf sscanf textscan textread fileread importdata`), `save`/`load` (command and function syntax, Octave text and MATLAB Level 5 formats), `dlmread dlmwrite csvread csvwrite`, file-system functions (`exist` for files, `isfile isfolder dir ls pwd cd mkdir delete copyfile movefile fullfile fileparts tempdir`), `getenv`/`setenv` (interpreter-local), `computer ispc version`, and dates (`clock now datenum datevec datestr weekday etime calendar addtodate`, UTC). File and system functions use the dynamic backend; numeric date forms can use the standalone backend.
- Search path: `addpath`, `rmpath`, `path`, `genpath`, `run`, `source`; an unknown name `f` is loaded lazily from `f.m` in the current directory, then from the path.
- Control flow: `if/elseif/else`, `while`, `do ... until`, `for`, `switch`, `break/continue/return`, `try/catch` (`catch ME` gives a struct with `message`, `identifier`, `stack`), user functions (also in sibling `.m` files), `+=`, `x++`.
- Evaluation and errors: `eval` (with a catch string), `evalc`, `evalin`, `assignin`, `error(id, fmt, ...)`, `MException`, `throw`, `rethrow`, `lasterr`, `assert`, `validateattributes`, `narginchk`, `inputname`, `nthargout`, `isargout`, `rng`. These use the dynamic backend.
- Complex numbers: literals `3+4i`, `i`/`j`, `complex real imag conj abs angle`, complex arithmetic (`+ - * / .^ '` and `.'`), `exp log sqrt` (negative reals give complex results), indexing, concatenation and display; results narrow to real when every imaginary part is zero.
- Linear algebra (real and complex): `eig` (`[V,D] = eig(A)`), `lu`, `qr` (`qr(A,0)` economy), `chol` (`[R,p] = chol(A)`), `svd` (`[U,S,V] = svd(A)`), `rank pinv null orth expm cond det inv`, complex `\` `/` and matrix powers (`A^-1`, `A^0.5`); real `chol`/`qr`/`lu` updates (`cholupdate qrinsert luupdate ...`), `schur balance linsolve` options, `krylov`, `matrix_type`, and `gallery` test matrices.
- Signal processing: `fft(x[, n])`, `ifft(x[, n])` (complex results as in Octave), `fft2 ifft2`, `filter` (with states) `filter2 fftfilt fftconv freqz detrend periodogram stft synthesis`, windows, AR/ARCH helpers, `fftfreq rfftfreq timevec fftshift ifftshift nextpow2`.
- Function handles: `@sin`, anonymous functions `@(x) x.^2 + a` (capturing `a`), `feval`, `func2str`, `str2func`, `arrayfun`, `bsxfun`, `accumarray(..., @fn)`; functionals `fzero fminbnd fminsearch fminunc fsolve`, `quad quadgk quadl quadv integral dblquad triplequad integral2`, `ode45 ode23`. These use the dynamic backend.
- Cell arrays and structs: `{}` literals, `c{i}`/`c(i)` indexing, comma-separated lists (`c{:}`, `[s.f]`), nested assignment (`s.a.b = 1`, `s(2).x = 3`, `c{end+1} = v`), dynamic fields `s.(name)`, `varargin`/`varargout`, `struct fieldnames isfield rmfield cellfun structfun num2cell cell2mat deal`, and `optimset`/`odeset` option structs for the functionals. These use the dynamic backend.
- Strings: `strsplit strjoin strtok regexp regexpi regexprep`, `dec2bin dec2hex bin2dec hex2dec`, `validatestring`, and cell forms of `strcmp upper lower strtrim strrep`. Multi-row character results are returned as column cell arrays of strings.
- Plotting: line plots (`plot semilogx semilogy loglog line plot3 stairs stem area fill errorbar polar quiver scatter scatter3 fplot`), bars and histograms (`bar barh hist histogram pie`), surfaces and images (`imagesc pcolor surf mesh contour contourf colorbar colormap caxis view`), annotation (`title xlabel ylabel zlabel text sgtitle legend grid box axis xticks xlim`), and figure management (`figure(n) subplot hold clf cla close gcf gca`); several series per graph (`plot(x, y1, 'r', x, y2, 'b')` or `hold on`). Output is SVG only, via `print('x.svg')`/`saveas` or automatically at the end of a CLI run. See `rustmatic-examples/scripts/plot_gallery.m`.
- Sets and roots: `unique union intersect setdiff setxor ismember` with index outputs and `'rows'`/`'stable'`/`'legacy'` options on numbers, characters and cell arrays of strings, `powerset`, `uniquetol`, `polyeig`; solver output structs from `fzero fminbnd fminsearch fminunc fsolve`.
- Math: arithmetic with broadcasting, `* / \ ^` matrix ops, elementwise ops, comparisons, logic, `zeros ones eye rand linspace magic`, `size reshape repmat diag`, `sum prod mean median std var min max sort find cumsum` (with `'all'`, `'descend'` and `dim` forms), weighted `std`/`var` and complex-valued reductions/statistics (`sort mean median mode range meansq std var cov corr skewness kurtosis moment iqr quantile prctile`), `cov` NaN-row modes (`'omitrows'`, `'partialrows'`), moving statistics (`movmean movsum movmedian movstd ...`), `normalize rescale histcounts`, `det inv trace norm dot cross`, rounding (`round(x, n)`), `mod`, `gcd`, `lcm`, `factorial`, `factor`, `sub2ind ind2sub`, integer conversions (`int8`..`uint64`, `intmax`, `cast`, `idivide`), ...
- Statistical tests include one-sided alternatives, `kolmogorov_smirnov_test` with named distribution CDFs, and printed one-way `manova`; string options use the dynamic backend.
- Interpolation and quadrature: `interp1`, `interp2` (nearest, linear, pchip, cubic, spline), `spline`, `pchip`, `splinefit`, `conv2` shapes, `quadcc`; `quantile` methods 1-9.
- Trigonometry: `sin cos tan asin acos atan atan2 sinh cosh tanh`, `pi`, `wrapTo180 wrapToPi`.

## Known limitations

There are no N-D arrays, multi-row character arrays, or separate
integer types. Integer types are emulated: `int8`..`uint64` round and saturate but
store doubles, so `class(int8(3))` is `'double'` and later arithmetic is ordinary
double arithmetic; `single` only rounds to `f32` precision. There is no separate logical
type: 0/1 arrays whose length matches the indexed extent act as masks. `save`/`load`
support Octave text and MATLAB Level 5 MAT files, but not MAT v4, v7.3/HDF5 or sparse
arrays. `save` defaults to Octave text even for a `.mat` extension; use `-v7` or `-v6`
to write MATLAB format. Plots
are written only as SVG. `containers.Map`, `inputParser`, `string` objects, classdef
classes and `typecast` are not supported. The transpiler accepts syntactically valid
scripts, but acceptance does not guarantee compiled behavior matches the interpreter.
Scripts outside the numeric subset need the `rustmatic-script` crate at compile time
(see above and [known transpiler gaps](TRANSPILER_GAPS.md)).

## Releases

Pushing a tag named `v*` runs `.github/workflows/release.yml`, which publishes the
platform binaries and `samples.zip` described above to a GitHub release, publishes the
`rustmatic` and `rustmatic-script` crates to crates.io using trusted publishing, and pushes
the web editor image `ghcr.io/talaatharb/rustmatic/web` tagged with the version and `latest`.

To release, bump `version` in the root `Cargo.toml` (both `[workspace.package]` and the
`[workspace.dependencies]` entries) and push a matching tag, for example `v0.0.9`. The job
fails if the tag and crate version differ, and skips crates whose version is already on
crates.io.
