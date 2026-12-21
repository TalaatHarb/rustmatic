//! Text buffer for the script editor pane (cursor positions are in characters).

#[derive(Debug, Clone, PartialEq)]
pub struct Buffer {
    pub lines: Vec<String>,
    pub row: usize,
    pub col: usize,
}

impl Default for Buffer {
    fn default() -> Self {
        Buffer { lines: vec![String::new()], row: 0, col: 0 }
    }
}

fn byte_at(s: &str, col: usize) -> usize {
    s.char_indices().nth(col).map_or(s.len(), |(i, _)| i)
}

impl Buffer {
    pub fn from_text(text: &str) -> Self {
        let mut lines: Vec<String> = text.lines().map(str::to_string).collect();
        if lines.is_empty() {
            lines.push(String::new());
        }
        Buffer { lines, row: 0, col: 0 }
    }

    pub fn text(&self) -> String {
        let mut t = self.lines.join("\n");
        t.push('\n');
        t
    }

    fn len(&self, row: usize) -> usize {
        self.lines[row].chars().count()
    }

    pub fn insert_char(&mut self, c: char) {
        let at = byte_at(&self.lines[self.row], self.col);
        self.lines[self.row].insert(at, c);
        self.col += 1;
    }

    #[cfg(test)]
    pub fn insert_str(&mut self, s: &str) {
        for c in s.chars() {
            if c == '\n' { self.newline(); } else { self.insert_char(c); }
        }
    }

    pub fn newline(&mut self) {
        let at = byte_at(&self.lines[self.row], self.col);
        let rest = self.lines[self.row].split_off(at);
        self.row += 1;
        self.lines.insert(self.row, rest);
        self.col = 0;
    }

    pub fn backspace(&mut self) {
        if self.col > 0 {
            let at = byte_at(&self.lines[self.row], self.col - 1);
            self.lines[self.row].remove(at);
            self.col -= 1;
        } else if self.row > 0 {
            let cur = self.lines.remove(self.row);
            self.row -= 1;
            self.col = self.len(self.row);
            self.lines[self.row].push_str(&cur);
        }
    }

    pub fn delete(&mut self) {
        if self.col < self.len(self.row) {
            let at = byte_at(&self.lines[self.row], self.col);
            self.lines[self.row].remove(at);
        } else if self.row + 1 < self.lines.len() {
            let next = self.lines.remove(self.row + 1);
            self.lines[self.row].push_str(&next);
        }
    }

    pub fn left(&mut self) {
        if self.col > 0 {
            self.col -= 1;
        } else if self.row > 0 {
            self.row -= 1;
            self.col = self.len(self.row);
        }
    }

    pub fn right(&mut self) {
        if self.col < self.len(self.row) {
            self.col += 1;
        } else if self.row + 1 < self.lines.len() {
            self.row += 1;
            self.col = 0;
        }
    }

    pub fn up(&mut self) {
        if self.row > 0 {
            self.row -= 1;
            self.col = self.col.min(self.len(self.row));
        }
    }

    pub fn down(&mut self) {
        if self.row + 1 < self.lines.len() {
            self.row += 1;
            self.col = self.col.min(self.len(self.row));
        }
    }

    pub fn home(&mut self) {
        self.col = 0;
    }

    pub fn end(&mut self) {
        self.col = self.len(self.row);
    }

    /// Moves the cursor `delta` rows (clamped), keeping the column where possible.
    pub fn move_rows(&mut self, delta: isize) {
        self.row = self.row.saturating_add_signed(delta).min(self.lines.len() - 1);
        self.col = self.col.min(self.len(self.row));
    }

    /// Places the cursor at `row`/`col`, clamped to the text.
    pub fn goto(&mut self, row: usize, col: usize) {
        self.row = row.min(self.lines.len() - 1);
        self.col = col.min(self.len(self.row));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn typing_and_newlines() {
        let mut b = Buffer::default();
        b.insert_str("ab\ncd");
        assert_eq!(b.lines, vec!["ab", "cd"]);
        b.up();
        b.end();
        b.newline();
        assert_eq!(b.lines, vec!["ab", "", "cd"]);
        assert_eq!((b.row, b.col), (1, 0));
    }

    #[test]
    fn backspace_and_delete_join_lines() {
        let mut b = Buffer::from_text("ab\ncd");
        b.down();
        b.backspace();
        assert_eq!(b.lines, vec!["abcd"]);
        assert_eq!(b.col, 2);
        b.delete();
        assert_eq!(b.lines, vec!["abd"]);
    }

    #[test]
    fn unicode_cursor_is_character_based() {
        let mut b = Buffer::default();
        b.insert_str("héllo");
        b.left();
        b.left();
        b.backspace();
        assert_eq!(b.lines[0], "hélo");
    }

    #[test]
    fn movement_clamps_columns() {
        let mut b = Buffer::from_text("long line\nx");
        b.end();
        b.down();
        assert_eq!(b.col, 1);
        b.right();
        assert_eq!((b.row, b.col), (1, 1));
        assert_eq!(Buffer::from_text("").lines.len(), 1);
        assert_eq!(Buffer::from_text("a\nb").text(), "a\nb\n");
    }

    #[test]
    fn paging_and_goto_clamp() {
        let mut b = Buffer::from_text("abc\nd\nefgh\ni");
        b.end();
        b.move_rows(2);
        assert_eq!((b.row, b.col), (2, 3));
        b.move_rows(10);
        assert_eq!((b.row, b.col), (3, 1));
        b.move_rows(-10);
        assert_eq!(b.row, 0);
        b.goto(9, 9);
        assert_eq!((b.row, b.col), (3, 1));
    }
}
