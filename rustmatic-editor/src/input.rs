//! A single-line text input with a horizontally scrolling viewport, used by the command
//! line and the open-file/folder prompt.

use crate::highlight;
use crate::view::View;
use ratatui::Frame;
use ratatui::crossterm::event::KeyCode;
use ratatui::layout::{Position, Rect};
use ratatui::text::Line;
use ratatui::widgets::{Block, Paragraph};

#[derive(Default)]
pub struct LineInput {
    pub text: String,
    /// Cursor position in chars.
    pub cursor: usize,
    pub view: View,
}

impl LineInput {
    pub fn len(&self) -> usize {
        self.text.chars().count()
    }

    fn byte(&self, chars: usize) -> usize {
        self.text.char_indices().nth(chars).map_or(self.text.len(), |(i, _)| i)
    }

    pub fn set(&mut self, text: String) {
        self.cursor = text.chars().count();
        self.text = text;
    }

    /// Inserts `s` at the cursor; control characters (including newlines) are dropped.
    pub fn insert_str(&mut self, s: &str) {
        let s: String = s.chars().filter(|c| !c.is_control()).collect();
        let at = self.byte(self.cursor);
        self.text.insert_str(at, &s);
        self.cursor += s.chars().count();
    }

    /// Applies a line-editing key; returns false if the key is not an editing key.
    pub fn edit(&mut self, code: KeyCode, ctrl: bool) -> bool {
        let len = self.len();
        match code {
            KeyCode::Char('u') if ctrl => self.set(String::new()),
            KeyCode::Char('w') if ctrl => {
                let upto = self.byte(self.cursor);
                let head = self.text[..upto].trim_end();
                let keep = head.rfind(|c: char| c.is_whitespace() || c == '/' || c == '\\').map_or(0, |i| i + 1);
                let tail = self.text[upto..].to_string();
                self.text = format!("{}{tail}", &self.text[..keep]);
                self.cursor = self.text[..keep].chars().count();
            }
            KeyCode::Char(c) if !ctrl => {
                let at = self.byte(self.cursor);
                self.text.insert(at, c);
                self.cursor += 1;
            }
            KeyCode::Backspace => {
                if self.cursor > 0 {
                    self.cursor -= 1;
                    let at = self.byte(self.cursor);
                    self.text.remove(at);
                }
            }
            KeyCode::Delete => {
                if self.cursor < len {
                    let at = self.byte(self.cursor);
                    self.text.remove(at);
                }
            }
            KeyCode::Left => self.cursor = self.cursor.saturating_sub(1),
            KeyCode::Right => self.cursor = (self.cursor + 1).min(len),
            KeyCode::Home => self.cursor = 0,
            KeyCode::End => self.cursor = len,
            _ => return false,
        }
        true
    }

    /// Renders into `area` (optionally syntax highlighted), returning the cursor's screen position.
    pub fn render(&mut self, f: &mut Frame, block: Block, area: Rect, code: bool) -> Position {
        let inner = block.inner(area);
        let width = (inner.width as usize).saturating_sub(1).max(1);
        self.view.follow_col(self.cursor, width);
        let styles = if code { highlight::styles(&self.text, &mut highlight::State::default()) } else { vec![] };
        let spans = highlight::render(&self.text, &styles, self.view.left, width + 1, None);
        f.render_widget(Paragraph::new(Line::from(spans)).block(block), area);
        Position::new(inner.x + (self.cursor - self.view.left) as u16, inner.y)
    }
}
