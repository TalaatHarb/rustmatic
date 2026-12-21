//! A persistent interpreter running on its own thread, used by interactive front ends (the editor).

use crate::{Interpreter, SharedBuffer};
#[cfg(not(target_family = "wasm"))]
use crate::STACK_SIZE;
#[cfg(not(target_family = "wasm"))]
use std::sync::mpsc::{self, Receiver, Sender};
#[cfg(not(target_family = "wasm"))]
use std::thread::JoinHandle;

/// What one execution produced.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Report {
    pub output: String,
    pub error: Option<String>,
    /// `(name, "RxC class")` for every workspace variable.
    pub workspace: Vec<(String, String)>,
    /// SVG files written for figures created by the executed code.
    /// `(name, short preview)` for every workspace variable; empty for large values.
    pub values: Vec<(String, String)>,
    /// `clc` was executed.
    pub clear_console: bool,
    pub figures: Vec<String>,
    pub exit_requested: bool,
}

/// Runs `src` on `it` and collects everything the editor shows about the result.
fn exec_report(it: &mut Interpreter, buf: &SharedBuffer, src: &str) -> Report {
    let result = it.run_source(src);
    let figures = it.save_pending_figure().into_iter().collect();
    Report {
        output: buf.take(),
        error: result.err().map(|e| e.to_string()),
        workspace: it.workspace(),
        values: it.workspace_values(),
        clear_console: std::mem::take(&mut it.clear_requested),
        figures,
        exit_requested: it.exit_requested.is_some(),
    }
}

/// An interpreter whose variables persist between [`Session::exec`] calls.
#[cfg(not(target_family = "wasm"))]
pub struct Session {
    tx: Option<Sender<(String, Sender<Report>)>>,
    worker: Option<JoinHandle<()>>,
}

#[cfg(not(target_family = "wasm"))]
impl Session {
    /// Starts a persistent interpreter worker on a dedicated large stack.
    pub fn new() -> Self {
        let (tx, rx): (Sender<(String, Sender<Report>)>, Receiver<_>) = mpsc::channel();
        let worker = std::thread::Builder::new()
            .stack_size(STACK_SIZE)
            .spawn(move || {
                let buf = SharedBuffer::new();
                let mut it = Interpreter::with_io(Box::new(buf.clone()), Box::new(std::io::empty()));
                for (src, reply) in rx {
                    if reply.send(exec_report(&mut it, &buf, &src)).is_err() {
                        break;
                    }
                }
            })
            .expect("failed to spawn interpreter thread");
        Session { tx: Some(tx), worker: Some(worker) }
    }

    /// Runs `src` in the session and waits for the result.
    pub fn exec(&self, src: &str) -> Report {
        let (reply_tx, reply_rx) = mpsc::channel();
        let sent = self.tx.as_ref().is_some_and(|tx| tx.send((src.to_string(), reply_tx)).is_ok());
        match sent.then(|| reply_rx.recv()) {
            Some(Ok(r)) => r,
            _ => Report { error: Some("interpreter thread terminated".into()), ..Report::default() },
        }
    }
}

#[cfg(not(target_family = "wasm"))]
impl Drop for Session {
    fn drop(&mut self) {
        self.tx.take();
        if let Some(w) = self.worker.take() {
            w.join().ok();
        }
    }
}

/// An interpreter whose variables persist between [`Session::exec`] calls.
///
/// WebAssembly has no threads, so the interpreter runs inline on the caller's stack.
#[cfg(target_family = "wasm")]
pub struct Session {
    state: std::cell::RefCell<(Interpreter, SharedBuffer)>,
}

#[cfg(target_family = "wasm")]
impl Session {
    pub fn new() -> Self {
        let buf = SharedBuffer::new();
        let it = Interpreter::with_io(Box::new(buf.clone()), Box::new(std::io::empty()));
        Session { state: std::cell::RefCell::new((it, buf)) }
    }

    /// Runs `src` in the session.
    pub fn exec(&self, src: &str) -> Report {
        let (it, buf) = &mut *self.state.borrow_mut();
        exec_report(it, buf, src)
    }
}

impl Default for Session {
    fn default() -> Self {
        Self::new()
    }
}
#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn variables_persist_between_calls() {
        let s = Session::new();
        let r = s.exec("x = 6;");
        assert_eq!(r.workspace, vec![("x".to_string(), "1x1 double".to_string())]);
        let r = s.exec("disp(x * 7)");
        assert_eq!(r.output, "42\n");
        assert!(r.error.is_none());
    }

    #[test]
    fn errors_are_reported_and_session_survives() {
        let s = Session::new();
        assert!(s.exec("1 +").error.unwrap().contains("parse error"));
        assert!(s.exec("y = nosuch(1)").error.unwrap().contains("undefined"));
        assert_eq!(s.exec("disp(1)").output, "1\n");
    }
}
