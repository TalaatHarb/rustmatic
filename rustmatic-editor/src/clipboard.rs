//! Clipboard access: an internal clipboard that always works, mirrored to the system
//! clipboard through `arboard`, with an OSC 52 terminal escape as the fallback for remote
//! sessions (SSH) where no system clipboard is reachable.

use std::io::Write;

pub struct Clipboard {
    internal: String,
    /// Whether to touch the system clipboard / terminal at all (off in tests).
    system: bool,
    board: Option<arboard::Clipboard>,
}

impl Clipboard {
    pub fn new(system: bool) -> Self {
        Clipboard { internal: String::new(), system, board: None }
    }

    #[cfg(test)]
    pub fn internal(&self) -> &str {
        &self.internal
    }

    /// The system clipboard, created on first use and kept alive (on X11 the owning
    /// process serves the clipboard contents).
    fn board(&mut self) -> Option<&mut arboard::Clipboard> {
        if self.board.is_none() {
            self.board = arboard::Clipboard::new().ok();
        }
        self.board.as_mut()
    }

    /// Copies `text`, returning a note on where it went when it is not the system clipboard.
    pub fn copy(&mut self, text: &str) -> &'static str {
        self.internal = text.to_string();
        if !self.system {
            return " (internal clipboard)";
        }
        if self.board().is_some_and(|b| b.set_text(text.to_string()).is_ok()) {
            return "";
        }
        let mut out = std::io::stdout();
        let _ = write!(out, "\x1b]52;c;{}\x07", base64(text.as_bytes()));
        let _ = out.flush();
        " (via terminal OSC 52)"
    }

    /// The text to paste: the system clipboard when readable, else the internal one.
    pub fn paste(&mut self) -> String {
        if self.system {
            if let Some(t) = self.board().and_then(|b| b.get_text().ok()) {
                return t;
            }
        }
        self.internal.clone()
    }
}

/// Standard base64 with padding.
pub fn base64(data: &[u8]) -> String {
    const ALPHABET: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut out = String::with_capacity(data.len().div_ceil(3) * 4);
    for chunk in data.chunks(3) {
        let b = [chunk[0], *chunk.get(1).unwrap_or(&0), *chunk.get(2).unwrap_or(&0)];
        let n = (b[0] as u32) << 16 | (b[1] as u32) << 8 | b[2] as u32;
        for k in 0..4 {
            if k <= chunk.len() {
                out.push(ALPHABET[(n >> (18 - 6 * k) & 63) as usize] as char);
            } else {
                out.push('=');
            }
        }
    }
    out
}

/// Describes copied text for the status bar, e.g. "3 lines" or "12 chars".
pub fn describe(text: &str) -> String {
    let lines = text.split('\n').count();
    if lines > 1 { format!("{lines} lines") } else { format!("{} chars", text.chars().count()) }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn base64_matches_rfc4648_vectors() {
        let cases = [("", ""), ("f", "Zg=="), ("fo", "Zm8="), ("foo", "Zm9v"), ("foob", "Zm9vYg=="), ("fooba", "Zm9vYmE="), ("foobar", "Zm9vYmFy")];
        for (plain, enc) in cases {
            assert_eq!(base64(plain.as_bytes()), enc);
        }
    }

    #[test]
    fn internal_clipboard_round_trips() {
        let mut c = Clipboard::new(false);
        c.copy("a\nb");
        assert_eq!(c.paste(), "a\nb");
        assert_eq!(describe("a\nb"), "2 lines");
        assert_eq!(describe("héllo"), "5 chars");
    }
}
