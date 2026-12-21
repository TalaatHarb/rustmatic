//! Scrolling helpers shared by the panes: a viewport that follows a cursor or scrolls freely,
//! and text cleanup/wrapping so that every rendered row is exactly one terminal row.

/// Top-left corner of a pane's viewport, in content rows and columns.
#[derive(Debug, Default, Clone, Copy, PartialEq)]
pub struct View {
    pub top: usize,
    pub left: usize,
}

impl View {
    /// Scrolls the minimum amount needed to make `row` visible in a pane `height` rows tall.
    pub fn follow_row(&mut self, row: usize, height: usize) {
        if height == 0 {
            return;
        }
        if row < self.top {
            self.top = row;
        } else if row >= self.top + height {
            self.top = row + 1 - height;
        }
    }

    /// Scrolls the minimum amount needed to make `col` visible in a pane `width` columns wide.
    pub fn follow_col(&mut self, col: usize, width: usize) {
        if width == 0 {
            return;
        }
        if col < self.left {
            self.left = col;
        } else if col >= self.left + width {
            self.left = col + 1 - width;
        }
    }

    /// Scrolls by `delta` rows, keeping the last page of `total` rows filled.
    pub fn scroll(&mut self, delta: isize, total: usize, height: usize) {
        self.top = self.top.saturating_add_signed(delta);
        self.clamp(total, height);
    }

    /// Keeps `top` within `0..=total - height`.
    pub fn clamp(&mut self, total: usize, height: usize) {
        self.top = self.top.min(total.saturating_sub(height));
    }
}

/// Makes interpreter output safe to render: expands tabs to 8-column stops and drops
/// carriage returns and other control characters, which the terminal would otherwise
/// interpret and shift the rest of the screen.
pub fn sanitize(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    let mut col = 0;
    for c in s.chars() {
        match c {
            '\t' => {
                let n = 8 - col % 8;
                out.extend(std::iter::repeat_n(' ', n));
                col += n;
            }
            c if c.is_control() => {}
            c => {
                out.push(c);
                col += 1;
            }
        }
    }
    out
}

/// Wraps each line into rows of at most `width` characters, returning one
/// `(line index, first char, char count)` triple per row (an empty line stays one row).
pub fn wrap_segments(lines: &[String], width: usize) -> Vec<(usize, usize, usize)> {
    let width = width.max(1);
    let mut rows = vec![];
    for (i, line) in lines.iter().enumerate() {
        let n = line.chars().count();
        if n == 0 {
            rows.push((i, 0, 0));
        }
        let mut start = 0;
        while start < n {
            let len = width.min(n - start);
            rows.push((i, start, len));
            start += len;
        }
    }
    rows
}

/// Number of rows `line` occupies when wrapped to `width` columns.
pub fn wrapped_rows(line: &str, width: usize) -> usize {
    line.chars().count().div_ceil(width.max(1)).max(1)
}

/// The characters of `s` in columns `left..left + width`.
pub fn slice_cols(s: &str, left: usize, width: usize) -> String {
    s.chars().skip(left).take(width).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn follow_scrolls_minimally() {
        let mut v = View::default();
        v.follow_row(3, 5);
        assert_eq!(v.top, 0);
        v.follow_row(7, 5);
        assert_eq!(v.top, 3);
        v.follow_row(5, 5);
        assert_eq!(v.top, 3);
        v.follow_row(1, 5);
        assert_eq!(v.top, 1);
        v.follow_col(12, 10);
        assert_eq!(v.left, 3);
    }

    #[test]
    fn scroll_is_clamped() {
        let mut v = View::default();
        v.scroll(-3, 20, 5);
        assert_eq!(v.top, 0);
        v.scroll(100, 20, 5);
        assert_eq!(v.top, 15);
        v.scroll(5, 3, 5);
        assert_eq!(v.top, 0);
    }

    #[test]
    fn sanitize_expands_tabs_and_strips_controls() {
        assert_eq!(sanitize("a\tb"), "a       b");
        assert_eq!(sanitize("abc\r\x07d"), "abcd");
    }

    #[test]
    fn wrapping_counts_rows() {
        let lines = vec!["abcdefg".to_string(), String::new(), "hé".to_string()];
        assert_eq!(wrap_segments(&lines, 3), vec![(0, 0, 3), (0, 3, 3), (0, 6, 1), (1, 0, 0), (2, 0, 2)]);
        assert_eq!(wrapped_rows("abcdefg", 3), 3);
        assert_eq!(wrapped_rows("", 3), 1);
        assert_eq!(slice_cols("hello", 1, 3), "ell");
    }
}
