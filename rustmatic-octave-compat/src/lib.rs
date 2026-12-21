//! Harness for comparing `rustmatic-script` with real GNU Octave.
//!
//! This crate is never published; it exists only for its opt-in integration tests. Nothing in
//! `rustmatic` or `rustmatic-script` depends on it.
//!
//! * Set `RUSTMATIC_OCTAVE_TESTS=1` to enable the Octave tests; otherwise they print a note and
//!   pass, so `cargo test --workspace` stays fast without Octave.
//! * `RUSTMATIC_OCTAVE` selects the executable (default `octave-cli` on `PATH`), or
//!   `RUSTMATIC_OCTAVE_DOCKER=<image>` (for example `gnuoctave/octave:8.4.0`) runs it through
//!   the Docker CLI instead.
//! * `RUSTMATIC_OCTAVE_FILTER=<substring>` restricts the printed-output corpus to matching cases.
//!
//! All cases of the printed-output corpus run in a single Octave process, so the start-up cost
//! (about a second natively, more with Docker) is paid once.

use std::collections::HashMap;
use std::ffi::OsString;
use std::fs::File;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::time::{Duration, Instant};

/// One named snippet.
#[derive(Clone, Debug)]
pub struct Case {
    pub name: String,
    pub src: String,
}

/// The workspace root directory.
pub fn workspace_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).parent().unwrap().to_path_buf()
}

/// Scratch directory for Octave/rustmatic runs and reports.
pub fn work_dir() -> PathBuf {
    let target = std::env::var_os("CARGO_TARGET_DIR").map(PathBuf::from).unwrap_or_else(|| workspace_root().join("target"));
    let target = if target.is_absolute() { target } else { workspace_root().join(target) };
    target.join("octave-compat")
}

/// Splits a corpus file into cases delimited by `%%%% case <name>` lines.
pub fn parse_cases(text: &str) -> Vec<Case> {
    let mut cases = vec![];
    let mut current: Option<Case> = None;
    for line in text.lines() {
        if let Some(name) = line.strip_prefix("%%%% case ") {
            cases.extend(current.take());
            current = Some(Case { name: name.trim().to_string(), src: String::new() });
        } else if let Some(c) = current.as_mut() {
            c.src.push_str(line);
            c.src.push('\n');
        }
    }
    cases.extend(current);
    cases
}

fn m_files(dir: &Path) -> Vec<PathBuf> {
    let mut files: Vec<_> = std::fs::read_dir(dir)
        .map(|d| d.flatten().map(|e| e.path()).filter(|p| p.extension().is_some_and(|x| x == "m")).collect())
        .unwrap_or_default();
    files.sort();
    files
}

/// The curated cases (`cases/*.m`), the transpiler parity corpus
/// (`rustmatic-script/tests/parity/*.m`, prefixed `parity_`) and the bundled examples
/// (prefixed `example_`).
pub fn corpus() -> Vec<Case> {
    let mut cases = vec![];
    let curated = Path::new(env!("CARGO_MANIFEST_DIR")).join("cases");
    for f in m_files(&curated) {
        cases.extend(parse_cases(&std::fs::read_to_string(&f).unwrap().replace("\r\n", "\n")));
    }
    for f in m_files(&workspace_root().join("rustmatic-script/tests/parity")) {
        for mut c in parse_cases(&std::fs::read_to_string(&f).unwrap().replace("\r\n", "\n")) {
            c.name = format!("parity_{}", c.name);
            cases.push(c);
        }
    }
    let examples = workspace_root().join("rustmatic-examples/scripts");
    let mut entries: Vec<_> = std::fs::read_dir(examples).map(|d| d.flatten().map(|e| e.path()).collect()).unwrap_or_default();
    entries.sort();
    for p in entries {
        let main = if p.is_dir() { p.join("main.m") } else { p.clone() };
        if main.is_file() && main.extension().is_some_and(|x| x == "m") {
            let name = p.file_stem().unwrap().to_string_lossy().to_string();
            cases.push(Case { name: format!("example_{name}"), src: rustmatic_script::load_project(&main).unwrap() });
        }
    }
    if let Ok(filter) = std::env::var("RUSTMATIC_OCTAVE_FILTER") {
        cases.retain(|c| c.name.contains(&filter));
    }
    cases
}

const NONDETERMINISTIC: &[&str] = &[
    "rand", "randn", "randi", "randperm", "rng", "tic", "toc", "clock", "now", "date", "cputime", "time", "pause",
];
const ENVIRONMENT: &[&str] = &[
    "pwd", "cd", "getenv", "setenv", "computer", "version", "OCTAVE_VERSION", "ver", "tempdir", "tempname", "dir",
    "ls", "which", "path", "mfilename", "input", "keyboard", "exit", "quit", "system", "unix", "dos", "whos", "who",
    "lasterr", "dbstack", "evalin", "assignin",
];
const PLOTTING: &[&str] = &[
    "plot", "plot3", "figure", "subplot", "print", "saveas", "hold", "xlabel", "ylabel", "zlabel", "title", "legend",
    "axis", "grid", "bar", "barh", "mesh", "surf", "contour", "scatter", "stem", "stairs", "semilogx", "semilogy",
    "loglog", "area", "pie", "fill", "line", "text", "close", "gcf", "gca", "colorbar", "colormap", "drawnow", "xlim",
    "ylim", "errorbar", "polar", "histogram", "imagesc", "image", "quiver", "clf",
];

fn identifiers(src: &str) -> impl Iterator<Item = &str> {
    src.split(|c: char| !(c.is_ascii_alphanumeric() || c == '_')).filter(|w| w.starts_with(|c: char| c.is_ascii_alphabetic()))
}

/// Why a case cannot be compared deterministically with Octave, if it cannot.
pub fn skip_reason(src: &str) -> Option<String> {
    for (words, why) in [(NONDETERMINISTIC, "nondeterministic"), (ENVIRONMENT, "environment-dependent"), (PLOTTING, "plotting")] {
        if let Some(w) = identifiers(src).find(|w| words.contains(w)) {
            return Some(format!("{why} (`{w}`)"));
        }
    }
    None
}

/// What a script printed and, if it failed, its error message.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Outcome {
    pub output: String,
    pub error: Option<String>,
}

/// How to launch Octave.
#[derive(Clone, Debug)]
pub enum Octave {
    Native(OsString),
    Docker(String),
}

/// Whether the Octave comparison tests were requested with `RUSTMATIC_OCTAVE_TESTS=1`.
pub fn opted_in() -> bool {
    std::env::var("RUSTMATIC_OCTAVE_TESTS").is_ok_and(|v| !v.is_empty() && v != "0")
}

/// The Octave to compare against, or `None` (with a note on stderr) when the tests are not
/// enabled. Once enabled, a missing Octave is an error so that a broken CI setup fails loudly.
pub fn octave_for_tests() -> Option<Octave> {
    if !opted_in() {
        eprintln!("note: skipping Octave comparison (set RUSTMATIC_OCTAVE_TESTS=1 and install octave-cli or Docker)");
        return None;
    }
    let octave = match std::env::var("RUSTMATIC_OCTAVE_DOCKER") {
        Ok(image) if !image.is_empty() => Octave::Docker(image),
        _ => Octave::Native(std::env::var_os("RUSTMATIC_OCTAVE").unwrap_or_else(|| "octave-cli".into())),
    };
    match octave.version() {
        Ok(v) => eprintln!("comparing against {v}"),
        Err(e) => panic!("RUSTMATIC_OCTAVE_TESTS is set but Octave is unavailable: {e}"),
    }
    Some(octave)
}

const OCTAVE_FLAGS: &[&str] = &["--norc", "--no-history", "--quiet", "--no-window-system"];

impl Octave {
    /// Path of the native executable, if this is not the Docker runner.
    pub fn executable(&self) -> Option<&OsString> {
        match self {
            Octave::Native(exe) => Some(exe),
            Octave::Docker(_) => None,
        }
    }

    fn command(&self, dir: &Path) -> Command {
        match self {
            Octave::Native(exe) => {
                let mut cmd = Command::new(exe);
                cmd.current_dir(dir);
                cmd
            }
            Octave::Docker(image) => {
                let mut cmd = Command::new("docker");
                let mount = format!("{}:/work", dir.display());
                cmd.args(["run", "--rm", "-i", "-v", &mount, "-w", "/work", image, "octave-cli"]);
                cmd
            }
        }
    }

    /// The first line of `octave-cli --version`.
    pub fn version(&self) -> Result<String, String> {
        let dir = std::env::current_dir().map_err(|e| e.to_string())?;
        let out = self.command(&dir).arg("--version").stdin(Stdio::null()).output().map_err(|e| format!("{self:?}: {e}"))?;
        if !out.status.success() {
            return Err(format!("{self:?} --version failed: {}", String::from_utf8_lossy(&out.stderr)));
        }
        Ok(String::from_utf8_lossy(&out.stdout).lines().next().unwrap_or_default().to_string())
    }

    /// Runs `script` (an Octave script file inside `dir`) and returns its stdout.
    pub fn run_script(&self, dir: &Path, script: &str, timeout: Duration) -> Result<String, String> {
        let stdout_path = dir.join("octave-stdout.txt");
        let stderr_path = dir.join("octave-stderr.txt");
        let mut child = self
            .command(dir)
            .args(OCTAVE_FLAGS)
            .arg(script)
            .stdin(Stdio::null())
            .stdout(File::create(&stdout_path).map_err(|e| e.to_string())?)
            .stderr(File::create(&stderr_path).map_err(|e| e.to_string())?)
            .spawn()
            .map_err(|e| format!("cannot start {self:?}: {e}"))?;
        let start = Instant::now();
        let status = loop {
            if let Some(status) = child.try_wait().map_err(|e| e.to_string())? {
                break status;
            }
            if start.elapsed() > timeout {
                let _ = child.kill();
                return Err(format!("Octave timed out after {timeout:?}; see {}", stdout_path.display()));
            }
            std::thread::sleep(Duration::from_millis(50));
        };
        let stdout = String::from_utf8_lossy(&std::fs::read(&stdout_path).unwrap_or_default()).replace("\r\n", "\n");
        if !status.success() {
            let stderr = std::fs::read_to_string(&stderr_path).unwrap_or_default();
            return Err(format!("Octave exited with {status}:\n{stderr}\n{stdout}"));
        }
        Ok(stdout)
    }

    /// Runs every case in one Octave process, each in its own directory and function workspace.
    pub fn run_batch(&self, cases: &[Case], work: &Path) -> Result<HashMap<String, Outcome>, String> {
        let _ = std::fs::remove_dir_all(work);
        std::fs::create_dir_all(work.join("cases")).map_err(|e| e.to_string())?;
        // Evaluating inside a function gives every case a fresh workspace; `1;` keeps files that
        // start with `function` (examples with prepended helpers) from being function files.
        std::fs::write(work.join("rustmatic_compat_case.m"), "function rustmatic_compat_case(file__)\n  eval(fileread(file__));\nend\n")
            .map_err(|e| e.to_string())?;
        let mut names = String::new();
        for c in cases {
            let dir = work.join("cases").join(&c.name);
            std::fs::create_dir_all(&dir).map_err(|e| e.to_string())?;
            std::fs::write(dir.join("main.m"), format!("1;\n{}", c.src)).map_err(|e| e.to_string())?;
            names.push_str(&format!("  '{}'\n", c.name.replace('\'', "''")));
        }
        let driver = format!(
            "1;\nmore off;\npage_screen_output(false);\nroot__ = pwd;\naddpath(root__);\nnames__ = {{\n{names}}};\n\
             for k__ = 1:numel(names__)\n  cd(fullfile(root__, 'cases', names__{{k__}}));\n  format short;\n  \
             printf('\\n{CASE_MARK} %s\\n', names__{{k__}}); fflush(stdout);\n  try\n    rustmatic_compat_case('main.m');\n  \
             catch err__\n    printf('\\n{ERROR_MARK} %s\\n', err__.message);\n  end\n  printf('\\n{END_MARK}\\n'); fflush(stdout);\n\
             end\ncd(root__);\n"
        );
        std::fs::write(work.join("rustmatic_compat_driver.m"), driver).map_err(|e| e.to_string())?;
        let timeout = std::env::var("RUSTMATIC_OCTAVE_TIMEOUT").ok().and_then(|s| s.parse().ok()).unwrap_or(1800);
        let stdout = self.run_script(work, "rustmatic_compat_driver.m", Duration::from_secs(timeout))?;
        Ok(split_batch_output(&stdout))
    }
}

const CASE_MARK: &str = "@@RUSTMATIC_CASE@@";
const ERROR_MARK: &str = "@@RUSTMATIC_ERROR@@";
const END_MARK: &str = "@@RUSTMATIC_END@@";

/// Splits the driver's stdout into per-case outcomes.
pub fn split_batch_output(stdout: &str) -> HashMap<String, Outcome> {
    let mut out = HashMap::new();
    let mut current: Option<(String, Outcome)> = None;
    for line in stdout.lines() {
        if let Some(name) = line.strip_prefix(CASE_MARK) {
            current = Some((name.trim().to_string(), Outcome::default()));
        } else if line == END_MARK {
            if let Some((name, o)) = current.take() {
                out.insert(name, o);
            }
        } else if let Some((_, o)) = current.as_mut() {
            if let Some(msg) = line.strip_prefix(ERROR_MARK) {
                o.error = Some(msg.trim().to_string());
            } else if let Some(err) = o.error.as_mut() {
                // Multi-line messages (usage text) continue until the end marker.
                if !line.trim().is_empty() {
                    err.push('\n');
                    err.push_str(line.trim_end());
                }
            } else {
                o.output.push_str(line);
                o.output.push('\n');
            }
        }
    }
    out
}

/// Runs `src` through the rustmatic interpreter with `dir` as the working directory.
///
/// Changes the process working directory, so callers must not run this concurrently.
pub fn run_rustmatic(src: &str, dir: &Path) -> Outcome {
    let _ = std::fs::remove_dir_all(dir);
    std::fs::create_dir_all(dir).unwrap();
    let previous = std::env::current_dir().unwrap();
    std::env::set_current_dir(dir).unwrap();
    let src = src.to_string();
    let result = std::panic::catch_unwind(|| {
        rustmatic_script::with_big_stack(move || {
            let buf = rustmatic_script::SharedBuffer::new();
            let mut it = rustmatic_script::Interpreter::with_io(Box::new(buf.clone()), Box::new(std::io::empty()));
            let result = it.run_source(&src);
            Outcome { output: buf.take().replace("\r\n", "\n"), error: result.err().map(|e| e.to_string()) }
        })
    });
    std::env::set_current_dir(previous).unwrap();
    result.unwrap_or_else(|_| Outcome { output: String::new(), error: Some("rustmatic panicked".into()) })
}

/// Drops trailing whitespace and blank lines (Octave's spacing around displayed values differs
/// between `format loose`/`compact` and versions).
pub fn normalize(s: &str) -> String {
    s.lines().map(str::trim_end).filter(|l| !l.is_empty()).collect::<Vec<_>>().join("\n")
}

/// Additionally collapses runs of spaces, ignoring column-alignment differences.
pub fn collapse_spaces(s: &str) -> String {
    normalize(s).lines().map(|l| l.split_whitespace().collect::<Vec<_>>().join(" ")).collect::<Vec<_>>().join("\n")
}

/// Removes the ` (line N)` suffix rustmatic adds to parse errors.
fn strip_line_suffix(msg: &str) -> &str {
    match msg.rfind(" (line ") {
        Some(i) if msg.ends_with(')') && msg[i + 7..msg.len() - 1].chars().all(|c| c.is_ascii_digit()) => &msg[..i],
        _ => msg,
    }
}

/// Removes the ` near line N, column M` location Octave appends to errors raised in `eval`.
fn strip_octave_location(msg: &str) -> String {
    let mut out = msg.to_string();
    while let Some(i) = out.find(" near line ") {
        let rest = &out[i + " near line ".len()..];
        let digits = |s: &str| s.chars().take_while(char::is_ascii_digit).count();
        let n = digits(rest);
        let Some(after) = rest[n..].strip_prefix(", column ").filter(|_| n > 0) else { break };
        let m = digits(after);
        if m == 0 {
            break;
        }
        let end = out.len() - after.len() + m;
        out.replace_range(i..end, "");
    }
    out
}

/// How rustmatic's outcome relates to Octave's.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum Verdict {
    /// Same output after [`normalize`]; same error state.
    Exact,
    /// Same output after [`collapse_spaces`] (column alignment differs).
    Spacing,
    /// Both failed after the same output, with different messages.
    ErrorMessage,
    /// Different printed output.
    Output,
    /// Octave failed, rustmatic did not.
    OctaveOnlyError,
    /// rustmatic failed, Octave did not.
    RustmaticOnlyError,
}

impl Verdict {
    /// Whether the outcome counts as compatible.
    pub fn passes(self) -> bool {
        matches!(self, Verdict::Exact | Verdict::Spacing | Verdict::ErrorMessage)
    }
}

/// Compares an Octave outcome with rustmatic's.
pub fn compare(octave: &Outcome, rustmatic: &Outcome) -> Verdict {
    match (&octave.error, &rustmatic.error) {
        (Some(_), None) => return Verdict::OctaveOnlyError,
        (None, Some(_)) => return Verdict::RustmaticOnlyError,
        _ => {}
    }
    let same_error = match (&octave.error, &rustmatic.error) {
        (Some(o), Some(r)) => strip_line_suffix(r) == strip_octave_location(o),
        _ => true,
    };
    let verdict = if normalize(&octave.output) == normalize(&rustmatic.output) {
        Verdict::Exact
    } else if collapse_spaces(&octave.output) == collapse_spaces(&rustmatic.output) {
        Verdict::Spacing
    } else {
        return Verdict::Output;
    };
    if same_error { verdict } else { Verdict::ErrorMessage }
}

/// Reads a list of case names, one per line (`#` starts a comment).
pub fn read_name_list(path: &Path) -> Vec<String> {
    std::fs::read_to_string(path)
        .unwrap_or_default()
        .lines()
        .map(|l| l.split('#').next().unwrap().trim().to_string())
        .filter(|l| !l.is_empty())
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn batch_output_is_split_per_case() {
        let out = format!(
            "\n{CASE_MARK} a\nx = 1\n\n{END_MARK}\n\n{CASE_MARK} b\npartial\n{ERROR_MARK} 'y' undefined\nusage\n\n{END_MARK}\n\n{CASE_MARK} c\n"
        );
        let m = split_batch_output(&out);
        assert_eq!(m["a"], Outcome { output: "x = 1\n\n".into(), error: None });
        assert_eq!(m["b"].error.as_deref(), Some("'y' undefined\nusage"));
        assert_eq!(normalize(&m["b"].output), "partial");
        assert!(!m.contains_key("c"), "a case without its end marker did not finish");
    }

    #[test]
    fn comparison_ignores_spacing_but_not_values() {
        let o = |s: &str| Outcome { output: s.into(), error: None };
        assert_eq!(compare(&o("x =\n\n   1   2\n\n"), &o("x =\n   1   2\n")), Verdict::Exact);
        assert_eq!(compare(&o("   1   2\n"), &o("   1  2\n")), Verdict::Spacing);
        assert_eq!(compare(&o("1 2\n"), &o("1 3\n")), Verdict::Output);
        let e = |s: &str, m: &str| Outcome { output: s.into(), error: Some(m.into()) };
        assert_eq!(compare(&e("a\n", "'q' undefined near line 1, column 5"), &e("a", "'q' undefined (line 3)")), Verdict::Exact);
        assert_eq!(compare(&e("a\n", "boom"), &e("a", "bang")), Verdict::ErrorMessage);
        assert_eq!(compare(&e("", "boom"), &o("")), Verdict::OctaveOnlyError);
    }

    #[test]
    fn nondeterministic_and_plotting_cases_are_skipped() {
        assert!(skip_reason("x = rand(3);").is_some());
        assert!(skip_reason("plot(1:3)").is_some());
        assert!(skip_reason("operand = 3; disp(operand)").is_none());
    }

    #[test]
    fn corpus_includes_curated_parity_and_example_cases() {
        let cases = corpus();
        if std::env::var_os("RUSTMATIC_OCTAVE_FILTER").is_none() {
            assert!(cases.iter().any(|c| c.name.starts_with("parity_")));
            assert!(cases.iter().any(|c| c.name.starts_with("example_")));
            assert!(cases.iter().any(|c| c.name.starts_with("curated_")));
        }
        let mut names: Vec<_> = cases.iter().map(|c| &c.name).collect();
        names.sort();
        names.dedup();
        assert_eq!(names.len(), cases.len(), "case names must be unique");
    }
}
