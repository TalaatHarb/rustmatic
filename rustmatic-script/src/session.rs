//! A persistent interpreter running on its own thread, used by interactive front ends (the editor).

#[cfg(not(target_family = "wasm"))]
use crate::STACK_SIZE;
use crate::{Interpreter, SharedBuffer};
use std::io::{self, BufRead, Read};
#[cfg(not(target_family = "wasm"))]
use std::sync::mpsc::{self, Receiver, Sender};
#[cfg(not(target_family = "wasm"))]
use std::thread::JoinHandle;

type InputHandler = Box<dyn FnMut(&str) -> io::Result<String> + Send>;

struct InteractiveInput {
    output: SharedBuffer,
    handler: InputHandler,
    bytes: Vec<u8>,
    position: usize,
}

impl Read for InteractiveInput {
    fn read(&mut self, out: &mut [u8]) -> io::Result<usize> {
        if out.is_empty() {
            return Ok(0);
        }
        let bytes = self.fill_buf()?;
        let len = out.len().min(bytes.len());
        out[..len].copy_from_slice(&bytes[..len]);
        self.consume(len);
        Ok(len)
    }
}

impl BufRead for InteractiveInput {
    fn fill_buf(&mut self) -> io::Result<&[u8]> {
        if self.position == self.bytes.len() {
            let line = (self.handler)(&self.output.take()).map_err(|e| {
                // read_line retries Interrupted errors, but frontend cancellation is final.
                if e.kind() == io::ErrorKind::Interrupted {
                    io::Error::other(e)
                } else {
                    e
                }
            })?;
            self.bytes = line.into_bytes();
            self.bytes.push(b'\n');
            self.position = 0;
        }
        Ok(&self.bytes[self.position..])
    }

    fn consume(&mut self, len: usize) {
        self.position = (self.position + len).min(self.bytes.len());
    }
}

fn interpreter(handler: Option<InputHandler>) -> (Interpreter, SharedBuffer) {
    let buf = SharedBuffer::new();
    let input: Box<dyn BufRead> = match handler {
        Some(handler) => Box::new(InteractiveInput {
            output: buf.clone(),
            handler,
            bytes: Vec::new(),
            position: 0,
        }),
        None => Box::new(io::empty()),
    };
    (Interpreter::with_io(Box::new(buf.clone()), input), buf)
}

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
        Self::create(None)
    }

    /// Creates a session whose input requests are handled without restarting execution.
    ///
    /// The handler receives all output since the previous request, including the prompt,
    /// and returns a line without its trailing newline. An I/O error cancels the read.
    pub fn with_input(handler: impl FnMut(&str) -> io::Result<String> + Send + 'static) -> Self {
        Self::create(Some(Box::new(handler)))
    }

    fn create(handler: Option<InputHandler>) -> Self {
        let (tx, rx): (Sender<(String, Sender<Report>)>, Receiver<_>) = mpsc::channel();
        let worker = std::thread::Builder::new()
            .stack_size(STACK_SIZE)
            .spawn(move || {
                let (mut it, buf) = interpreter(handler);
                for (src, reply) in rx {
                    if reply.send(exec_report(&mut it, &buf, &src)).is_err() {
                        break;
                    }
                }
            })
            .expect("failed to spawn interpreter thread");
        Session {
            tx: Some(tx),
            worker: Some(worker),
        }
    }

    /// Runs `src` in the session and waits for the result.
    pub fn exec(&self, src: &str) -> Report {
        self.start(src).recv().unwrap_or_else(|_| Report {
            error: Some("interpreter thread terminated".into()),
            ..Report::default()
        })
    }

    /// Queues execution and returns immediately, allowing a frontend to service input requests.
    pub fn start(&self, src: &str) -> Receiver<Report> {
        let (reply_tx, reply_rx) = mpsc::channel();
        let sent = self
            .tx
            .as_ref()
            .is_some_and(|tx| tx.send((src.to_string(), reply_tx.clone())).is_ok());
        if !sent {
            let _ = reply_tx.send(Report {
                error: Some("interpreter thread terminated".into()),
                ..Report::default()
            });
        }
        reply_rx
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
        Self::create(None)
    }

    /// Handles input inline, preserving the interpreter's stack while the host waits.
    /// See the native [`Session::with_input`] contract.
    pub fn with_input(handler: impl FnMut(&str) -> io::Result<String> + Send + 'static) -> Self {
        Self::create(Some(Box::new(handler)))
    }

    fn create(handler: Option<InputHandler>) -> Self {
        let (it, buf) = interpreter(handler);
        Session {
            state: std::cell::RefCell::new((it, buf)),
        }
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

    #[test]
    fn interactive_input_preserves_state_and_accepts_expressions_strings_and_empty_lines() {
        let (tx, rx) = std::sync::mpsc::channel();
        let mut replies = ["base + 2", "héllo", ""].into_iter();
        let s = Session::with_input(move |prompt| {
            tx.send(prompt.to_string()).unwrap();
            Ok(replies.next().unwrap().to_string())
        });
        let r = s.exec(
            "base = 40; count = 0; for k = 1:3, count = count + 1; \
             if k == 1, x = input('number: '); \
             elseif k == 2, text = input('text: ', 's'); \
             else, empty = input('empty: '); end; end; disp(x); disp(text); disp(count); disp(isempty(empty))",
        );
        assert_eq!(r.error, None);
        assert_eq!(rx.try_iter().collect::<Vec<_>>(), ["number: ", "text: ", "empty: "]);
        assert_eq!(r.output, "42\nhéllo\n3\n1\n");
        assert_eq!(s.exec("disp(count)").output, "3\n");
    }

    #[test]
    fn cancelled_input_is_reported_and_session_survives() {
        let s = Session::with_input(|_| Err(io::Error::new(io::ErrorKind::Interrupted, "input cancelled")));
        let r = s.exec("x = 6; input('value: ')");
        assert!(r.error.unwrap().contains("input cancelled"));
        assert_eq!(s.exec("disp(x)").output, "6\n");
    }

    #[test]
    fn async_execution_delivers_output_before_waiting_for_input() {
        let (prompt_tx, prompt_rx) = std::sync::mpsc::channel();
        let (reply_tx, reply_rx) = std::sync::mpsc::channel();
        let s = Session::with_input(move |prompt| {
            prompt_tx.send(prompt.to_string()).unwrap();
            reply_rx.recv().map_err(|e| io::Error::new(io::ErrorKind::BrokenPipe, e))
        });
        let result = s.start("disp('before'); x = input('value: '); disp(x)");
        assert_eq!(
            prompt_rx.recv_timeout(std::time::Duration::from_secs(10)).unwrap(),
            "before\nvalue: "
        );
        assert!(matches!(result.try_recv(), Err(std::sync::mpsc::TryRecvError::Empty)));
        reply_tx.send("42".to_string()).unwrap();
        let r = result.recv_timeout(std::time::Duration::from_secs(10)).unwrap();
        assert_eq!(r.error, None);
        assert_eq!(r.output, "42\n");
    }
}
