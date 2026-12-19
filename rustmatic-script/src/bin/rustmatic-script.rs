//! Command-line front end: `rustmatic-script run <file.m>` / `rustmatic-script transpile <file.m>`.

use std::path::Path;
use std::process::ExitCode;

fn usage() -> ExitCode {
    eprintln!("usage: rustmatic-script run <file.m>\n       rustmatic-script transpile <file.m> [output.rs]");
    ExitCode::from(2)
}

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    match args.as_slice() {
        [cmd, file] if cmd == "run" => match rustmatic_script::run_file(Path::new(file)) {
            Ok(code) => ExitCode::from(code as u8),
            Err(e) => {
                eprintln!("error: {e}");
                ExitCode::FAILURE
            }
        },
        [cmd, file, rest @ ..] if cmd == "transpile" && rest.len() <= 1 => {
            let result = rustmatic_script::load_project(Path::new(file))
                .map_err(|e| e.to_string())
                .and_then(|src| rustmatic_script::transpile(&src).map_err(|e| e.to_string()))
                .and_then(|rs| match rest.first() {
                    Some(out) => std::fs::write(out, rs).map_err(|e| e.to_string()),
                    None => {
                        print!("{rs}");
                        Ok(())
                    }
                });
            match result {
                Ok(()) => ExitCode::SUCCESS,
                Err(e) => {
                    eprintln!("error: {e}");
                    ExitCode::FAILURE
                }
            }
        }
        _ => usage(),
    }
}
