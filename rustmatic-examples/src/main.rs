//! Runs the bundled example scripts with the rustmatic interpreter or shows their transpiled Rust.
//!
//! ```text
//! cargo run -p rustmatic-examples -- list
//! cargo run -p rustmatic-examples -- run control_flow
//! cargo run -p rustmatic-examples -- transpile statistics
//! ```

use std::path::{Path, PathBuf};
use std::process::ExitCode;

fn scripts_dir() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("scripts")
}

/// An example is either `scripts/<name>.m` (single file) or `scripts/<name>/main.m` (project).
fn resolve(name: &str) -> Option<PathBuf> {
    let single = scripts_dir().join(format!("{name}.m"));
    let project = scripts_dir().join(name).join("main.m");
    [single, project].into_iter().find(|p| p.is_file())
}

fn list() -> Vec<String> {
    let mut names: Vec<String> = std::fs::read_dir(scripts_dir())
        .into_iter()
        .flatten()
        .filter_map(Result::ok)
        .filter_map(|e| {
            let p = e.path();
            let stem = p.file_stem()?.to_str()?.to_string();
            (p.extension().is_some_and(|x| x == "m") || p.join("main.m").is_file()).then_some(stem)
        })
        .collect();
    names.sort();
    names
}

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let (cmd, name) = (args.first().map(String::as_str), args.get(1));
    match (cmd, name) {
        (Some("list"), _) | (None, _) => {
            println!("Available examples:");
            for n in list() {
                let kind = if scripts_dir().join(&n).is_dir() { "project" } else { "script" };
                println!("  {n} ({kind})");
            }
            println!("\nusage: rustmatic-examples run|transpile <name>");
            ExitCode::SUCCESS
        }
        (Some(cmd @ ("run" | "transpile")), Some(name)) => {
            let Some(path) = resolve(name) else {
                eprintln!("unknown example '{name}'; try `list`");
                return ExitCode::from(2);
            };
            if cmd == "run" {
                // Figures are written to the current directory; keep them out of the source tree.
                let out = Path::new(env!("CARGO_MANIFEST_DIR")).join("../target/examples-output");
                if std::fs::create_dir_all(&out).is_ok() {
                    std::env::set_current_dir(&out).ok();
                }
                match rustmatic_script::run_file(&path) {
                    Ok(code) => ExitCode::from(code as u8),
                    Err(e) => {
                        eprintln!("error: {e}");
                        ExitCode::FAILURE
                    }
                }
            } else {
                match rustmatic_script::load_project(&path).map_err(|e| e.to_string()).and_then(|s| rustmatic_script::transpile(&s).map_err(|e| e.to_string())) {
                    Ok(rs) => {
                        print!("{rs}");
                        ExitCode::SUCCESS
                    }
                    Err(e) => {
                        eprintln!("error: {e}");
                        ExitCode::FAILURE
                    }
                }
            }
        }
        _ => {
            eprintln!("usage: rustmatic-examples list | run <name> | transpile <name>");
            ExitCode::from(2)
        }
    }
}
