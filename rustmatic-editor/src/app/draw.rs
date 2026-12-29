//! Rendering of the panes and the status bar.

use super::{App, Areas, Focus, PromptKind, gutter_width};
use crate::highlight;
use crate::tree::FileTree;
use crate::view;
use ratatui::Frame;
use ratatui::layout::{Constraint, Layout, Margin, Position, Rect};
use ratatui::style::{Color, Modifier, Style};
use ratatui::text::{Line, Span};
use ratatui::widgets::{Block, Paragraph, Scrollbar, ScrollbarOrientation, ScrollbarState};

impl App {
    pub(super) fn draw(&mut self, f: &mut Frame) {
        let [top, console, cmd, status] = Layout::vertical([
            Constraint::Percentage(55),
            Constraint::Fill(1),
            Constraint::Length(3),
            Constraint::Length(1),
        ])
        .areas(f.area());
        let show_tree = self.tree.is_some() && self.tree_visible;
        let (tree_area, editor_area, ws_area) = if show_tree {
            let [t, e, w] = Layout::horizontal([Constraint::Length(30), Constraint::Fill(1), Constraint::Length(40)]).areas(top);
            (Some(t), e, w)
        } else {
            let [e, w] = Layout::horizontal([Constraint::Fill(1), Constraint::Length(40)]).areas(top);
            (None, e, w)
        };
        self.areas = Areas { tree: tree_area, editor: editor_area, workspace: ws_area, console, command: cmd };

        if let Some(area) = tree_area {
            self.draw_tree(f, area);
        }
        let editor_cursor = self.draw_editor(f, editor_area);
        self.draw_workspace(f, ws_area);
        self.draw_console(f, console);
        let cmd_cursor = self.draw_command(f, cmd);

        let help = match (self.prompt.is_some(), self.focus) {
            (true, _) => "Tab complete path  Enter confirm  Ctrl-V paste  Esc cancel",
            (_, Focus::Tree) => "↑↓ select  Enter/→ open  ← collapse  r refresh  Ctrl-B hide",
            (_, Focus::Editor) => {
                "F5 run  Ctrl-S save  Ctrl-T export .rs  Ctrl-Shift-T project  Ctrl-Space complete"
            }
            (_, Focus::Command) => {
                "Enter run/input  Ctrl-Space complete  Esc cancel input  ↑↓ history  PgUp/PgDn scroll"
            }
            (_, Focus::Workspace) => "↑↓ PgUp/PgDn scroll",
        };
        let text = if self.status.is_empty() { format!(" {help}  | Tab focus  Ctrl-Q quit") } else { format!(" {}  | {help}", self.status) };
        f.render_widget(Paragraph::new(text).style(Style::default().add_modifier(Modifier::REVERSED)), status);

        if self.prompt.is_some() {
            f.set_cursor_position(cmd_cursor);
        } else {
            match self.focus {
                Focus::Editor => {
                    if let Some(p) = editor_cursor {
                        f.set_cursor_position(p);
                    }
                }
                Focus::Command => f.set_cursor_position(cmd_cursor),
                Focus::Tree | Focus::Workspace => {}
            }
        }
    }

    fn pane(&self, title: String, pane: Focus) -> Block<'static> {
        let style = if self.focus == pane && self.prompt.is_none() { Style::default().fg(Color::Cyan) } else { Style::default() };
        Block::bordered().title(title).border_style(style)
    }

    fn draw_tree(&mut self, f: &mut Frame, area: Rect) {
        let block = self.pane(format!(" {} ", self.tree.as_ref().map(FileTree::title).unwrap_or_default()), Focus::Tree);
        let inner = block.inner(area);
        let h = inner.height as usize;
        let width = (inner.width as usize).saturating_sub(1);
        self.tree_height = h;
        let focused = self.focus == Focus::Tree;
        let follow = self.tree_follow;
        let Some(t) = &mut self.tree else { return };
        if follow {
            t.view.follow_row(t.selected, h);
        }
        t.view.clamp(t.entries.len(), h);
        let lines: Vec<Line> = t
            .entries
            .iter()
            .enumerate()
            .skip(t.view.top)
            .take(h)
            .map(|(i, e)| {
                let text = view::slice_cols(&FileTree::row_text(e), 0, width);
                let mut style = if e.is_dir { Style::default().fg(Color::Blue) } else { Style::default() };
                if i == t.selected {
                    style = if focused { style.add_modifier(Modifier::REVERSED) } else { style.add_modifier(Modifier::BOLD | Modifier::UNDERLINED) };
                }
                Line::styled(text, style)
            })
            .collect();
        let (total, top) = (t.entries.len(), t.view.top);
        f.render_widget(Paragraph::new(lines).block(block), area);
        scrollbar(f, area, total, top, h);
    }

    fn draw_editor(&mut self, f: &mut Frame, area: Rect) -> Option<Position> {
        let title = format!(
            " rustmatic {} — {}{} ",
            rustmatic_script::VERSION,
            self.path.display(),
            if self.dirty { " *" } else { "" }
        );
        let block = self.pane(title, Focus::Editor);
        let inner = block.inner(area);
        let total = self.editor.lines.len();
        let gutter = gutter_width(total);
        let h = inner.height as usize;
        let w = (inner.width as usize).saturating_sub(gutter + 1).max(1);
        self.editor_size = (h, w);
        if self.editor_follow {
            self.editor_view.follow_row(self.editor.row, h);
            self.editor_view.follow_col(self.editor.col, w);
        }
        self.editor_view.clamp(total, h);
        let v = self.editor_view;
        let sel = self.editor.selection();
        let mut state = highlight::state_at(&self.editor.lines, v.top);
        let lines: Vec<Line> = self
            .editor
            .lines
            .iter()
            .enumerate()
            .skip(v.top)
            .take(h)
            .map(|(i, l)| {
                let styles = highlight::styles(l, &mut state);
                let range = sel.and_then(|(a, b)| highlight::line_selection(a, b, i));
                let mut spans = vec![Span::styled(format!("{:>width$} ", i + 1, width = gutter - 1), Style::default().fg(Color::DarkGray))];
                spans.extend(highlight::render(l, &styles, v.left, w, range));
                Line::from(spans)
            })
            .collect();
        f.render_widget(Paragraph::new(lines).block(block), area);
        scrollbar(f, area, total, v.top, h);
        let (row, col) = (self.editor.row, self.editor.col);
        (row >= v.top && row < v.top + h && col >= v.left && col <= v.left + w)
            .then(|| Position::new(inner.x + (gutter + col - v.left) as u16, inner.y + (row - v.top) as u16))
    }

    fn draw_workspace(&mut self, f: &mut Frame, area: Rect) {
        let block = self.pane(" Workspace ".into(), Focus::Workspace);
        let inner = block.inner(area);
        let h = inner.height as usize;
        let w = (inner.width as usize).saturating_sub(1);
        self.ws_height = h;
        self.ws_view.clamp(self.workspace.len(), h);
        let lines: Vec<Line> = self
            .workspace
            .iter()
            .skip(self.ws_view.top)
            .take(h)
            .map(|(n, d, v)| {
                let text = if v.is_empty() { format!("{n}  {d}") } else { format!("{n}  {d}  {v}") };
                Line::from(view::slice_cols(&view::sanitize(&text), 0, w))
            })
            .collect();
        f.render_widget(Paragraph::new(lines).block(block), area);
        scrollbar(f, area, self.workspace.len(), self.ws_view.top, h);
    }

    fn draw_console(&mut self, f: &mut Frame, area: Rect) {
        let inner = Block::bordered().inner(area);
        let h = inner.height as usize;
        // One column is reserved for the scrollbar so wrapping never depends on whether it shows.
        let w = (inner.width as usize).saturating_sub(1).max(1);
        if self.console_size.1 != w {
            // Re-anchor on resize: wrapped row counts change with the width.
            self.console_offset = 0;
        }
        self.console_size = (h, w);
        let segs = view::wrap_segments(&self.console, w);
        let max = segs.len().saturating_sub(h);
        self.console_offset = self.console_offset.min(max);
        let top = max - self.console_offset;
        let title = if self.console_offset > 0 {
            format!(" Command Window — scrolled {} rows up (Ctrl-End follows) ", self.console_offset)
        } else {
            " Command Window ".to_string()
        };
        let sel = self.console_sel_range();
        let mut cached: Option<(usize, Vec<Style>)> = None;
        let lines: Vec<Line> = segs[top..(top + h).min(segs.len())]
            .iter()
            .map(|&(line, start, len)| {
                let text = &self.console[line];
                if cached.as_ref().is_none_or(|c| c.0 != line) {
                    cached = Some((line, highlight::console_styles(text)));
                }
                let styles = cached.as_ref().map_or(&[][..], |c| &c.1[..]);
                let range = sel.and_then(|(a, b)| highlight::line_selection(a, b, line));
                Line::from(highlight::render(text, styles, start, len, range))
            })
            .collect();
        let block = self.pane(title, Focus::Command);
        f.render_widget(Paragraph::new(lines).block(block), area);
        scrollbar(f, area, segs.len(), top, h);
    }

    fn draw_command(&mut self, f: &mut Frame, area: Rect) -> Position {
        let style = Style::default().fg(Color::Cyan);
        if let Some(p) = &mut self.prompt {
            let mut title = match p.kind {
                PromptKind::OpenFile => " Open file ".to_string(),
                PromptKind::OpenFolder => " Open folder ".to_string(),
                PromptKind::ExportRust => {
                    " Export Rust file (existing file: repeat to overwrite) ".to_string()
                }
                PromptKind::ExportProject => {
                    " Export project folder (existing files are preserved) ".to_string()
                }
            };
            if self.dirty && p.kind == PromptKind::OpenFile {
                title.push_str("(unsaved changes!) ");
            }
            return p.input.render(f, Block::bordered().title(title).border_style(style.fg(Color::Yellow)), area, false);
        }
        let block = self.pane(" >> ".into(), Focus::Command);
        self.command.render(f, block, area, true)
    }
}

/// Draws a vertical scrollbar on the right border of `area` when the content overflows.
fn scrollbar(f: &mut Frame, area: Rect, total: usize, top: usize, height: usize) {
    if total <= height || height == 0 {
        return;
    }
    let mut state = ScrollbarState::new(total - height + 1).position(top).viewport_content_length(height);
    let bar = Scrollbar::new(ScrollbarOrientation::VerticalRight).begin_symbol(None).end_symbol(None);
    f.render_stateful_widget(bar, area.inner(Margin::new(0, 1)), &mut state);
}
