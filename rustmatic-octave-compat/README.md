# rustmatic-octave-compat

Opt-in integration tests that compare `rustmatic-script` with real GNU Octave. This crate is
`publish = false`; nothing in `rustmatic` or `rustmatic-script` depends on it, and its only
extra dependency ([`mocktave`](https://crates.io/crates/mocktave), native backend) is a
dev-dependency of this crate.

## Tests

- `tests/printed_output.rs` runs every case from `cases/*.m`, `rustmatic-script/tests/parity/*.m`
  and the bundled examples through Octave (all cases in one `octave-cli` process, each in its own
  directory and function workspace) and through the rustmatic interpreter, then compares printed
  output after dropping blank lines and trailing whitespace (column-alignment-only differences
  and differing error messages are reported but pass). Cases using random numbers, clocks, the
  environment or plotting are skipped. Mismatches not listed in `known_mismatches.txt` fail; a
  Markdown report is written to `target/octave-compat/report.md`.
- `tests/numeric_mocktave.rs` evaluates curated expressions (including the `name | expression`
  lines of `cases/numeric_*.txt`) with `mocktave` (which saves Octave's
  workspace) and with rustmatic, and compares the values with a relative tolerance of `1e-9`.

Without `RUSTMATIC_OCTAVE_TESTS=1` the Octave parts print a note and pass, so
`cargo test --workspace` needs no Octave.

## Running

```sh
# Debian/Ubuntu: sudo apt-get install octave
RUSTMATIC_OCTAVE_TESTS=1 cargo test -p rustmatic-octave-compat -- --nocapture
```

| Variable | Meaning |
|---|---|
| `RUSTMATIC_OCTAVE_TESTS=1` | enable the Octave comparisons |
| `RUSTMATIC_OCTAVE` | Octave executable (default `octave-cli` on `PATH`; on Windows e.g. `C:\...\mingw64\bin\octave-cli.exe`) |
| `RUSTMATIC_OCTAVE_DOCKER=<image>` | run the printed-output batch through `docker run <image> octave-cli` (e.g. `gnuoctave/octave:8.4.0`); the numeric test then needs `--features docker` (mocktave's Docker backend, image `gnuoctave/octave:8.1.0`) |
| `RUSTMATIC_OCTAVE_FILTER=<substring>` | only run matching printed-output cases |
| `RUSTMATIC_OCTAVE_BLESS=1` | rewrite `known_mismatches.txt` from the current results |
| `RUSTMATIC_OCTAVE_TIMEOUT=<seconds>` | batch timeout (default 1800) |

The `octave-compat` GitHub Actions workflow installs Octave with apt and runs these tests on
demand, weekly and for pull requests touching the interpreter; the report is attached to the
run summary and uploaded as an artifact.
