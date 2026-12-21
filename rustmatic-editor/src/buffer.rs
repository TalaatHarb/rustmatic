//! Text buffer for the script editor pane (cursor positions are in characters).

#[derive(Debug, Clone, PartialEq)]
pub struct Buffer {
    pub lines: Vec<String>,
    pub row: usize,
    pub col: usize,
    /// The other end of the selection (row, col); the cursor is the moving end.
    pub anchor: Option<(usize, usize)>,
}

impl Default for Buffer {
    fn default() -> Self {
        Buffer { lines: vec![String::new()], row: 0, col: 0, anchor: None }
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
        Buffer { lines, row: 0, col: 0, anchor: None }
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

    /// Inserts `s` (which may span several lines) at the cursor, leaving the cursor after it.
    pub fn insert_text(&mut self, s: &str) {
        let s = s.replace("\r\n", "\n").replace('\r', "\n");
        let at = byte_at(&self.lines[self.row], self.col);
        let tail = self.lines[self.row].split_off(at);
        let mut pieces = s.split('\n');
        self.lines[self.row].push_str(pieces.next().unwrap_or(""));
        for piece in pieces {
            self.row += 1;
            self.lines.insert(self.row, piece.to_string());
        }
        self.col = self.len(self.row);
        self.lines[self.row].push_str(&tail);
        self.anchor = None;
    }

    /// Clamps a position to the text.
    fn clamp(&self, (row, col): (usize, usize)) -> (usize, usize) {
        let row = row.min(self.lines.len() - 1);
        (row, col.min(self.len(row)))
    }

    /// The selected range as ordered (start, end) positions, or None when nothing is selected.
    pub fn selection(&self) -> Option<((usize, usize), (usize, usize))> {
        let a = self.clamp(self.anchor?);
        let b = self.clamp((self.row, self.col));
        (a != b).then(|| if a < b { (a, b) } else { (b, a) })
    }

    /// The text between two ordered positions, lines joined with newlines.
    pub fn text_range(&self, start: (usize, usize), end: (usize, usize)) -> String {
        let (start, end) = (self.clamp(start), self.clamp(end));
        let mut out = String::new();
        for r in start.0..=end.0 {
            let line = &self.lines[r];
            let from = if r == start.0 { byte_at(line, start.1) } else { 0 };
            let to = if r == end.0 { byte_at(line, end.1) } else { line.len() };
            out.push_str(&line[from..to.max(from)]);
            if r < end.0 {
                out.push('\n');
            }
        }
        out
    }

    pub fn selected_text(&self) -> Option<String> {
        self.selection().map(|(a, b)| self.text_range(a, b))
    }

    /// Removes the text between two ordered positions and puts the cursor at the start.
    pub fn delete_range(&mut self, start: (usize, usize), end: (usize, usize)) -> String {
        let (start, end) = (self.clamp(start), self.clamp(end));
        let removed = self.text_range(start, end);
        let tail = self.lines[end.0][byte_at(&self.lines[end.0], end.1)..].to_string();
        let head = byte_at(&self.lines[start.0], start.1);
        self.lines[start.0].truncate(head);
        self.lines[start.0].push_str(&tail);
        self.lines.drain(start.0 + 1..=end.0);
        (self.row, self.col) = start;
        self.anchor = None;
        removed
    }

    /// Deletes the selection, if any; returns whether something was deleted.
    pub fn delete_selection(&mut self) -> bool {
        match self.selection() {
            Some((a, b)) => {
                self.delete_range(a, b);
                true
            }
            None => {
                self.anchor = None;
                false
            }
        }
    }

    pub fn select_all(&mut self) {
        self.anchor = Some((0, 0));
        self.goto(usize::MAX, usize::MAX);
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
        b.insert_text("ab\ncd");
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
        b.insert_text("héllo");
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

    #[test]
    fn selection_text_is_ordered_and_multiline() {
        let mut b = Buffer::from_text("héllo\nworld\nxyz");
        b.goto(2, 1);
        b.anchor = Some((0, 1));
        assert_eq!(b.selection(), Some(((0, 1), (2, 1))));
        assert_eq!(b.selected_text().unwrap(), "éllo\nworld\nx");
        b.anchor = Some((2, 1));
        assert_eq!(b.selection(), None);
        b.select_all();
        assert_eq!(b.selected_text().unwrap(), "héllo\nworld\nxyz");
    }

    #[test]
    fn delete_range_joins_lines() {
        let mut b = Buffer::from_text("abc\ndef\nghi");
        assert_eq!(b.delete_range((0, 1), (2, 2)), "bc\ndef\ngh");
        assert_eq!(b.lines, vec!["ai"]);
        assert_eq!((b.row, b.col), (0, 1));
        b.goto(0, 2);
        b.anchor = Some((0, 0));
        assert!(b.delete_selection());
        assert_eq!(b.lines, vec![""]);
        assert!(!b.delete_selection());
    }

    #[test]
    fn insert_multiline_text_at_cursor() {
        let mut b = Buffer::from_text("start end");
        b.goto(0, 6);
        b.insert_text("one\r\ntwo\nthree ");
        assert_eq!(b.lines, vec!["start one", "two", "three end"]);
        assert_eq!((b.row, b.col), (2, 6));
        b.insert_text("!");
        assert_eq!(b.lines[2], "three !end");
    }
}
