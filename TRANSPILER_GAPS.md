# Interpreter/transpiler gaps

The normal `transpile` entry point first tries the standalone numeric backend,
then falls back to the dynamic backend. The latter generates Rust control flow
using `rustmatic_script::runtime` and shares interpreter operations; features
such as cells, handles, file I/O and `eval` are not interpreter-only.
Generated source requires Rust and the dependencies described in
[README.md](README.md#running-and-transpiling-scripts).
Editor Cargo-project exports provide that manifest and pin dependencies to the
running engine release; they do not change which transpiler backend is selected.
Interactive `input` uses the dynamic backend and reads standard input in exported
programs. Editor input instead uses frontend request/reply transport, preserving
the current execution rather than replaying the script. Browser transport requires
cross-origin isolation. Exported projects still need any external runtime files;
web ZIP exports include project assets, while terminal exports generate Cargo files.

Parity is the goal, not a guarantee. No confirmed behavioral gaps are currently
listed here; this is not a claim that all scripts have parity.

The previously documented differences involving `continue` in `do ... until`,
colliding Rust identifiers, potentially undefined variables and non-scalar
`switch` subjects have regression cases in `tests/parity/features.m`. The numeric
backend now preserves loop and switch behavior and falls back to the dynamic
backend when a variable might be undefined or a generated identifier might collide.
Consequently, some otherwise numeric programs require `rustmatic-script`.
Ignored output tracking via `isargout` and statistical tests with string options
also use the dynamic backend, with regression cases in `tests/parity/statistics_extra.m`.

`rustmatic-script/tests/transpile_parity.rs` compiles and runs the cases in
`rustmatic-script/tests/parity/*.m` and bundled examples, comparing stdout,
stderr and exit code with the CLI interpreter. It does not prove parity for
all scripts or compare generated files. Add confirmed differences here, with
reproductions and parity coverage when discovering or fixing them.
Features missing from both execution paths belong in [ROADMAP.md](ROADMAP.md),
not in this list.
