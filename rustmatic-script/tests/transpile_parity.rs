//! Transpiler/interpreter parity: every corpus case (`tests/parity/*.m`) and bundled example
//! is transpiled, compiled into one test program, run as a separate process and compared with
//! `rustmatic-script run` on the same source: stdout, stderr and exit code must be identical.
//!
//! The generated crate lives in `target/transpile-parity` and builds offline against the
//! workspace's `Cargo.lock`. Set `PARITY_FILTER=<substring>` to check a subset of cases.

use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};

struct Case {
    name: String,
    src: String,
}

fn root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).parent().unwrap().to_path_buf()
}

fn corpus() -> Vec<Case> {
    let mut cases = vec![];
    let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/parity");
    let mut files: Vec<_> = std::fs::read_dir(&dir).unwrap().flatten().map(|e| e.path()).filter(|p| p.extension().is_some_and(|x| x == "m")).collect();
    files.sort();
    for f in files {
        let text = std::fs::read_to_string(&f).unwrap().replace("\r\n", "\n");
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
    }
    let examples = root().join("rustmatic-examples/scripts");
    let mut entries: Vec<_> = std::fs::read_dir(examples).unwrap().flatten().map(|e| e.path()).collect();
    entries.sort();
    for p in entries {
        let name = p.file_stem().unwrap().to_string_lossy().to_string();
        let main = if p.is_dir() { p.join("main.m") } else { p.clone() };
        if main.is_file() && main.extension().is_some_and(|x| x == "m") {
            cases.push(Case { name: format!("example_{name}"), src: rustmatic_script::load_project(&main).unwrap() });
        }
    }
    if let Ok(filter) = std::env::var("PARITY_FILTER") {
        cases.retain(|c| c.name.contains(&filter));
    }
    cases
}

/// Runs `cmd` in a fresh `dir` with `5` on stdin; returns stdout, stderr and the exit code.
fn run(cmd: &mut Command, dir: &Path) -> (String, String, i32) {
    let _ = std::fs::remove_dir_all(dir);
    std::fs::create_dir_all(dir).unwrap();
    let mut child = cmd.current_dir(dir).stdin(Stdio::piped()).stdout(Stdio::piped()).stderr(Stdio::piped()).spawn().unwrap();
    child.stdin.take().unwrap().write_all(b"5\n").ok();
    let out = child.wait_with_output().unwrap();
    let text = |b: &[u8]| String::from_utf8_lossy(b).replace("\r\n", "\n");
    (text(&out.stdout), text(&out.stderr), out.status.code().unwrap_or(-1))
}

#[test]
fn transpiled_programs_match_the_interpreter() {
    let cases = corpus();
    let work = root().join("target/transpile-parity");
    let project = work.join("project");
    std::fs::create_dir_all(project.join("src")).unwrap();
    std::fs::create_dir_all(work.join("cases")).unwrap();
    let mut main = String::from("#![allow(unused_parens)]\n");
    let mut dispatch = String::new();
    let mut failures = vec![];
    let mut compiled = std::collections::HashSet::new();
    for (k, c) in cases.iter().enumerate() {
        // One directory per case: `run` also loads sibling function files.
        let case_dir = work.join("cases").join(&c.name);
        std::fs::create_dir_all(&case_dir).unwrap();
        std::fs::write(case_dir.join("main.m"), &c.src).unwrap();
        match rustmatic_script::transpile(&c.src) {
            Ok(rs) => {
                main.push_str(&format!("mod case{k} {{\n{rs}\npub fn entry() {{ main() }}\n}}\n"));
                dispatch.push_str(&format!("        {:?} => case{k}::entry(),\n", c.name));
                compiled.insert(c.name.clone());
            }
            // Scripts with syntax errors cannot be translated; that is the only accepted rejection.
            Err(e) if rustmatic_script::parse(&c.src).is_err() => {
                let _ = e;
            }
            Err(e) => failures.push(format!("{}: transpile failed: {e}", c.name)),
        }
    }
    main.push_str(&format!("\nfn main() {{\n    match std::env::args().nth(1).unwrap_or_default().as_str() {{\n{dispatch}        other => panic!(\"unknown case {{other}}\"),\n    }}\n}}\n"));
    let manifest = format!(
        "[package]\nname = \"transpile-parity\"\nversion = \"0.0.0\"\nedition = \"2024\"\npublish = false\n\n[dependencies]\nrustmatic = {{ path = {:?} }}\nrustmatic-script = {{ path = {:?} }}\n\n[workspace]\n",
        root().join("rustmatic").to_string_lossy().replace('\\', "/"),
        root().join("rustmatic-script").to_string_lossy().replace('\\', "/"),
    );
    let write_if_changed = |p: PathBuf, s: &str| {
        if std::fs::read_to_string(&p).ok().as_deref() != Some(s) { std::fs::write(p, s).unwrap(); }
    };
    write_if_changed(project.join("Cargo.toml"), &manifest);
    write_if_changed(project.join("src/main.rs"), &main);
    std::fs::copy(root().join("Cargo.lock"), project.join("Cargo.lock")).unwrap();
    let cargo = std::env::var("CARGO").unwrap_or_else(|_| "cargo".into());
    let build = Command::new(cargo)
        .args(["build", "--offline", "--quiet"])
        .current_dir(&project)
        .env("CARGO_TARGET_DIR", work.join("target"))
        .env_remove("RUSTFLAGS")
        .output()
        .unwrap();
    assert!(build.status.success(), "generated programs failed to compile:\n{}", String::from_utf8_lossy(&build.stderr));
    let exe = work.join("target/debug").join(format!("transpile-parity{}", std::env::consts::EXE_SUFFIX));
    let interp = env!("CARGO_BIN_EXE_rustmatic-script");
    let dir = work.join("run");
    for c in &cases {
        if !compiled.contains(&c.name) { continue; }
        let script = work.join("cases").join(&c.name).join("main.m");
        let expected = run(Command::new(interp).arg("run").arg(&script), &dir);
        let actual = run(Command::new(&exe).arg(&c.name), &dir);
        if expected != actual {
            failures.push(format!(
                "{}:\n--- interpreter (exit {}) ---\n{}{}\n--- transpiled (exit {}) ---\n{}{}",
                c.name, expected.2, expected.0, expected.1, actual.2, actual.0, actual.1
            ));
        }
    }
    assert!(failures.is_empty(), "{} of {} cases differ:\n\n{}", failures.len(), cases.len(), failures.join("\n\n"));
}
