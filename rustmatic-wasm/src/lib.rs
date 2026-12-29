//! WASI reactor module that exposes a persistent `rustmatic-script` session to JavaScript.
//!
//! Build with `cargo build -p rustmatic-wasm --target wasm32-wasip1 --release` and load it with a
//! WASI preview1 implementation (for example `@bjorn3/browser_wasi_shim` in browsers or `node:wasi`),
//! calling `_initialize` rather than `_start`. Files, clocks, stdout and stderr go through WASI; the
//! interpreter's current directory is `/`.
//!
//! Calling convention: `rm_alloc(len)` returns a buffer for UTF-8 source text, which `rm_exec` and
//! `rm_transpile` take ownership of. Both return the byte length of a UTF-8 JSON result stored at
//! `rm_result_ptr()`, valid until the next call.

use rustmatic_script::{Report, Session};
use std::cell::RefCell;
use std::fmt::Write;
use std::path::Path;

thread_local! {
    static SESSION: RefCell<Option<Session>> = const { RefCell::new(None) };
    static RESULT: RefCell<Vec<u8>> = const { RefCell::new(Vec::new()) };
}

#[cfg(target_family = "wasm")]
#[link(wasm_import_module = "rustmatic_host")]
unsafe extern "C" {
    fn read_input(ptr: *const u8, len: usize) -> i32;
    fn read_input_byte(index: usize) -> u32;
}

fn new_session() -> Session {
    #[cfg(not(target_family = "wasm"))]
    return Session::new();
    #[cfg(target_family = "wasm")]
    Session::with_input(|prompt| {
        let len = unsafe { read_input(prompt.as_ptr(), prompt.len()) };
        if len < 0 {
            return Err(std::io::Error::new(
                std::io::ErrorKind::Interrupted,
                "input cancelled or unavailable",
            ));
        }
        let mut bytes = Vec::with_capacity(len as usize);
        for index in 0..len as usize {
            let byte = unsafe { read_input_byte(index) };
            bytes.push(
                u8::try_from(byte)
                    .map_err(|_| std::io::Error::new(std::io::ErrorKind::InvalidData, "input host returned an invalid byte"))?,
            );
        }
        String::from_utf8(bytes).map_err(|e| std::io::Error::new(std::io::ErrorKind::InvalidData, e))
    })
}

/// Allocates `len` bytes for the caller to fill with input text.
#[unsafe(no_mangle)]
pub extern "C" fn rm_alloc(len: usize) -> *mut u8 {
    Box::into_raw(vec![0u8; len].into_boxed_slice()).cast()
}

/// Frees a buffer from [`rm_alloc`] that was not passed to `rm_exec`/`rm_transpile`.
///
/// # Safety
/// `ptr` and `len` must come from a single [`rm_alloc`] call that has not been freed.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rm_dealloc(ptr: *mut u8, len: usize) {
    drop(unsafe { take_input(ptr, len) });
}

/// Runs source text in the persistent session; returns the JSON result length.
///
/// # Safety
/// `ptr` and `len` must come from a single [`rm_alloc`] call; ownership passes to this function.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rm_exec(ptr: *mut u8, len: usize) -> usize {
    let src = unsafe { take_input(ptr, len) };
    let report = SESSION.with(|s| s.borrow_mut().get_or_insert_with(new_session).exec(&src));
    set_result(exec_json(&report))
}

/// Transpiles source text to Rust; returns the JSON result length.
///
/// # Safety
/// `ptr` and `len` must come from a single [`rm_alloc`] call; ownership passes to this function.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rm_transpile(ptr: *mut u8, len: usize) -> usize {
    let src = unsafe { take_input(ptr, len) };
    set_result(transpile_json(&src))
}

/// Transpiles to a complete Cargo project; returns `{"files": ..., "error": ...}`.
///
/// # Safety
/// `ptr` and `len` must come from a single [`rm_alloc`] call; ownership passes here.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rm_transpile_project(ptr: *mut u8, len: usize) -> usize {
    let src = unsafe { take_input(ptr, len) };
    set_result(transpile_project_json(&src))
}

/// Reports the actual engine release version and shared completion catalog.
#[unsafe(no_mangle)]
pub extern "C" fn rm_metadata() -> usize {
    set_result(metadata_json())
}

/// Discards all session state (variables, functions, figures).
#[unsafe(no_mangle)]
pub extern "C" fn rm_reset() {
    SESSION.with(|s| s.borrow_mut().take());
}

/// Address of the most recent JSON result.
#[unsafe(no_mangle)]
pub extern "C" fn rm_result_ptr() -> *const u8 {
    RESULT.with(|r| r.borrow().as_ptr())
}

unsafe fn take_input(ptr: *mut u8, len: usize) -> String {
    let bytes = unsafe { Box::from_raw(std::ptr::slice_from_raw_parts_mut(ptr, len)) };
    String::from_utf8_lossy(&bytes).into_owned()
}

fn set_result(json: String) -> usize {
    let len = json.len();
    RESULT.with(|r| *r.borrow_mut() = json.into_bytes());
    len
}

/// Serializes a session report; pending figures are read back, inlined and removed from disk.
pub fn exec_json(r: &Report) -> String {
    let mut o = String::from("{\"output\":");
    push_str(&mut o, &r.output);
    o.push_str(",\"error\":");
    push_opt(&mut o, r.error.as_deref());
    o.push_str(",\"workspace\":");
    push_pairs(&mut o, &r.workspace);
    o.push_str(",\"values\":");
    push_pairs(&mut o, &r.values);
    let _ = write!(o, ",\"clearConsole\":{},\"figures\":[", r.clear_console);
    for (i, path) in r.figures.iter().enumerate() {
        if i > 0 {
            o.push(',');
        }
        let svg = std::fs::read_to_string(path).unwrap_or_default();
        std::fs::remove_file(path).ok();
        let name = Path::new(path)
            .file_name()
            .map_or(path.clone(), |n| n.to_string_lossy().into_owned());
        o.push_str("{\"name\":");
        push_str(&mut o, &name);
        o.push_str(",\"svg\":");
        push_str(&mut o, &svg);
        o.push('}');
    }
    let _ = write!(o, "],\"exitRequested\":{}}}", r.exit_requested);
    o
}

/// Transpiles `src`, returning `{"rust": ..., "error": ...}`.
pub fn transpile_json(src: &str) -> String {
    let (rust, error) = match rustmatic_script::transpile(src) {
        Ok(code) => (Some(code), None),
        Err(e) => (None, Some(e.to_string())),
    };
    let mut o = String::from("{\"rust\":");
    push_opt(&mut o, rust.as_deref());
    o.push_str(",\"error\":");
    push_opt(&mut o, error.as_deref());
    o.push('}');
    o
}

pub fn transpile_project_json(src: &str) -> String {
    let mut o = String::from("{\"files\":");
    match rustmatic_script::transpile_project(src, "script") {
        Ok(files) => {
            push_pairs(&mut o, &files);
            o.push_str(",\"error\":null}");
        }
        Err(error) => {
            o.push_str("null,\"error\":");
            push_str(&mut o, &error.to_string());
            o.push('}');
        }
    }
    o
}

pub fn metadata_json() -> String {
    let mut o = String::from("{\"version\":");
    push_str(&mut o, rustmatic_script::VERSION);
    o.push_str(",\"completions\":[");
    for (index, name) in rustmatic_script::completion_names().iter().enumerate() {
        if index > 0 {
            o.push(',');
        }
        push_str(&mut o, name);
    }
    o.push_str("]}");
    o
}

fn push_pairs(o: &mut String, pairs: &[(String, String)]) {
    o.push('[');
    for (i, (a, b)) in pairs.iter().enumerate() {
        if i > 0 {
            o.push(',');
        }
        o.push('[');
        push_str(o, a);
        o.push(',');
        push_str(o, b);
        o.push(']');
    }
    o.push(']');
}

fn push_opt(o: &mut String, s: Option<&str>) {
    match s {
        Some(s) => push_str(o, s),
        None => o.push_str("null"),
    }
}

fn push_str(o: &mut String, s: &str) {
    o.push('"');
    for c in s.chars() {
        match c {
            '"' => o.push_str("\\\""),
            '\\' => o.push_str("\\\\"),
            '\n' => o.push_str("\\n"),
            '\r' => o.push_str("\\r"),
            '\t' => o.push_str("\\t"),
            c if (c as u32) < 0x20 => {
                let _ = write!(o, "\\u{:04x}", c as u32);
            }
            c => o.push(c),
        }
    }
    o.push('"');
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn exec_json_escapes_text_and_lists_variables() {
        let r = Report {
            output: "a \"q\"\\\n\u{1}".into(),
            error: None,
            workspace: vec![("x".into(), "1x1 double".into())],
            values: vec![("x".into(), "42".into())],
            ..Report::default()
        };
        assert_eq!(
            exec_json(&r),
            r#"{"output":"a \"q\"\\\n\u0001","error":null,"workspace":[["x","1x1 double"]],"values":[["x","42"]],"clearConsole":false,"figures":[],"exitRequested":false}"#
        );
    }

    #[test]
    fn transpile_json_reports_code_or_error() {
        assert!(transpile_json("disp(1)").starts_with(r#"{"rust":"// Generated by rustmatic-script"#));
        assert!(transpile_json("1 +").contains(r#""rust":null,"error":"parse error"#));
    }

    #[test]
    fn project_json_includes_a_pinned_manifest_and_reports_parse_errors() {
        let json = transpile_project_json("disp(input('number: '))");
        assert!(json.contains("[\"Cargo.toml\","));
        assert!(json.contains("[\"src/main.rs\","));
        assert!(json.contains(&format!("rustmatic-script = \\\"={}\\\"", rustmatic_script::VERSION)));
        assert!(transpile_project_json("1 +").starts_with("{\"files\":null,\"error\":"));
    }

    #[test]
    fn metadata_uses_the_engine_version_and_interpreter_catalog() {
        let json = metadata_json();
        assert!(json.starts_with(&format!("{{\"version\":\"{}\",", rustmatic_script::VERSION)));
        assert!(json.contains("\"input\""));
        assert!(json.contains("\"sqp\""));
    }
}
