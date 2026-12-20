//! A persistent interpreter running on its own thread, used by interactive front ends (the editor).

use crate::{Interpreter, SharedBuffer, STACK_SIZE};
use std::sync::mpsc::{self, Receiver, Sender};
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

/// An interpreter whose variables persist between [`Session::exec`] calls.
pub struct Session {
    tx: Option<Sender<(String, Sender<Report>)>>,
    worker: Option<JoinHandle<()>>,
}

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
                    let result = it.run_source(&src);
                    let figures = it.save_pending_figure().into_iter().collect();
                    let report = Report {
                        output: buf.take(),
                        error: result.err().map(|e| e.to_string()),
                        workspace: it.workspace(),
                        values: it.workspace_values(),
                        clear_console: std::mem::take(&mut it.clear_requested),
                        figures,
                        exit_requested: it.exit_requested.is_some(),
                    };
                    if reply.send(report).is_err() {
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

impl Default for Session {
    fn default() -> Self {
        Self::new()
    }
}

impl Drop for Session {
    fn drop(&mut self) {
        self.tx.take();
        if let Some(w) = self.worker.take() {
            w.join().ok();
        }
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
