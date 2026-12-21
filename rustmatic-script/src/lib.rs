//! Octave/MATLAB-like scripting for rustmatic: an interpreter and a Rust transpiler.

pub mod ast;
pub mod interp;
pub mod lexer;
pub mod parser;
pub mod session;
pub mod transpile;

use std::cell::RefCell;
use std::fmt;
use std::io::{self, Write};
use std::path::Path;
use std::rc::Rc;

pub use interp::{Interpreter, Value};
pub use parser::parse;
pub use session::{Report, Session};
pub use transpile::transpile;

/// Error raised while lexing, parsing, transpiling or running a script.
#[derive(Debug, Clone, PartialEq)]
pub struct ScriptError {
    pub line: Option<usize>,
    pub message: String,
}

impl ScriptError {
    /// Creates a parse error associated with a 1-based source line.
    pub fn parse(line: usize, message: String) -> Self {
        ScriptError { line: Some(line), message }
    }
    /// Creates a runtime or I/O error without a source line.
    pub fn runtime(message: impl Into<String>) -> Self {
        ScriptError { line: None, message: message.into() }
    }
}

impl fmt::Display for ScriptError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self.line {
            Some(l) => write!(f, "{} (line {l})", self.message),
            None => f.write_str(&self.message),
        }
    }
}

impl std::error::Error for ScriptError {}

impl From<rustmatic::Error> for ScriptError {
    fn from(e: rustmatic::Error) -> Self {
        ScriptError::runtime(e.0)
    }
}

/// A cloneable in-memory sink, handy for capturing interpreter output (tests, editor panes).
#[derive(Clone, Default)]
pub struct SharedBuffer(Rc<RefCell<Vec<u8>>>);

impl SharedBuffer {
    pub fn new() -> Self {
        Self::default()
    }
    /// Takes everything written so far as text.
    pub fn take(&self) -> String {
        String::from_utf8_lossy(&std::mem::take(&mut *self.0.borrow_mut())).into_owned()
    }
}

impl Write for SharedBuffer {
    fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
        self.0.borrow_mut().extend_from_slice(buf);
        Ok(buf.len())
    }
    fn flush(&mut self) -> io::Result<()> {
        Ok(())
    }
}

/// Stack size for interpreting deeply recursive scripts.
pub const STACK_SIZE: usize = 256 * 1024 * 1024;

/// Runs `f` on a thread with a large stack (the interpreter is recursive).
pub fn with_big_stack<T: Send + 'static>(f: impl FnOnce() -> T + Send + 'static) -> T {
    std::thread::Builder::new()
        .stack_size(STACK_SIZE)
        .spawn(f)
        .expect("failed to spawn interpreter thread")
        .join()
        .unwrap_or_else(|e| std::panic::resume_unwind(e))
}

/// Parses and runs `src`, returning everything it printed.
pub fn run_to_string(src: &str) -> Result<String, ScriptError> {
    let src = src.to_string();
    with_big_stack(move || {
        let buf = SharedBuffer::new();
        let mut it = Interpreter::with_io(Box::new(buf.clone()), Box::new(io::empty()));
        let result = it.run_source(&src);
        let out = buf.take();
        result.map(|_| out)
    })
}

/// Reads `main` plus the sibling `.m` files that define functions, as one source text.
///
/// This mirrors Octave's path lookup for the common "script + function files" layout: every other
/// `.m` file in the same directory that starts with `function` is prepended to the main script.
pub fn load_project(main: &Path) -> io::Result<String> {
    let main_src = std::fs::read_to_string(main)?;
    let mut src = project_functions(main)?;
    src.push_str(&main_src);
    Ok(src)
}

/// The function files next to main (every other `.m` file in its directory whose first
/// code line starts with `function`), concatenated in name order. `main` itself need not
/// exist, so editors can run an unsaved buffer together with its saved sibling functions.
pub fn project_functions(main: &Path) -> io::Result<String> {
    let dir = main.parent().filter(|p| !p.as_os_str().is_empty()).unwrap_or(Path::new("."));
    let mut siblings: Vec<_> = std::fs::read_dir(dir)?
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| p.extension().is_some_and(|x| x == "m") && p.file_name() != main.file_name())
        .collect();
    siblings.sort();
    let mut src = String::new();
    for p in siblings {
        let text = std::fs::read_to_string(&p)?;
        if text.lines().map(str::trim).find(|l| !l.is_empty() && !l.starts_with(['%', '#'])).is_some_and(|l| l.starts_with("function")) {
            src.push_str(&text);
            src.push('\n');
        }
    }
    Ok(src)
}

/// Runs a script file against stdin/stdout. Unsaved plots are written to `figureN.svg` in the
/// current directory. Returns the process exit code requested by the script.
pub fn run_file(path: &Path) -> Result<i32, ScriptError> {
    let src = load_project(path).map_err(|e| ScriptError::runtime(format!("{}: {e}", path.display())))?;
    with_big_stack(move || {
        let mut it = Interpreter::new();
        let result = it.run_source(&src);
        io::stdout().flush().ok();
        if let Some(saved) = it.save_pending_figure() {
            eprintln!("figure saved to {saved}");
        }
        result.map(|_| it.exit_requested.unwrap_or(0))
    })
}
