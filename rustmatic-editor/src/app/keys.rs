//! Keyboard and mouse handling.

use super::{App, Focus, PromptKind, ConsoleSel, WHEEL, gutter_width, set_mouse_capture};
use ratatui::crossterm::event::{KeyCode, KeyModifiers, MouseButton, MouseEvent, MouseEventKind};
use ratatui::layout::{Margin, Position, Rect};
use crate::view;

impl App {
    pub(super) fn key(&mut self, code: KeyCode, mods: KeyModifiers) {
        let ctrl = mods.contains(KeyModifiers::CONTROL);
        let shift = mods.contains(KeyModifiers::SHIFT);
        if ctrl && matches!(code, KeyCode::Char('q' | 'Q')) {
            self.cancel_input();
            self.quit = true;
            return;
        }
        if self.prompt.is_some() {
            self.prompt_key(code, ctrl);
            return;
        }
        if self.input_reply.is_some() && code == KeyCode::Enter {
            self.completion = None;
            self.run_command();
            return;
        }
        self.discard_stale_completion();
        if ctrl && matches!(code, KeyCode::Char(' ') | KeyCode::Null) {
            self.complete_code();
            return;
        }
        if self.completion.is_some() {
            if code == KeyCode::Enter {
                self.accept_completion();
                return;
            }
            self.completion = None;
            self.status.clear();
            if code == KeyCode::Esc {
                return;
            }
        }
        if code == KeyCode::Esc && self.input_reply.is_some() {
            self.cancel_input();
            return;
        }
        match (code, ctrl) {
            (KeyCode::Char('q'), true) => self.quit = true,
            (KeyCode::Char('s'), true) => self.save(),
            (KeyCode::F(5), _) | (KeyCode::Char('r'), true) => self.run_script(),
            (KeyCode::Char('o'), true) => self.start_prompt(PromptKind::OpenFile),
            (KeyCode::Char('k'), true) => self.start_prompt(PromptKind::OpenFolder),
            (KeyCode::Char('T'), true) => self.start_prompt(PromptKind::ExportProject),
            (KeyCode::Char('t'), true) if shift => self.start_prompt(PromptKind::ExportProject),
            (KeyCode::Char('t'), true) => self.start_prompt(PromptKind::ExportRust),
            // Ctrl-Shift-C may arrive as an upper-case 'C'.
            (KeyCode::Char('c' | 'C'), true) => self.copy(),
            (KeyCode::Char('y' | 'Y'), true) => self.copy_last_output(),
            (KeyCode::Char('v' | 'V'), true) => {
                let text = self.clipboard.paste();
                self.paste_text(&text);
            }
            (KeyCode::Char('b'), true) => {
                if self.tree.is_some() {
                    self.tree_visible = !self.tree_visible;
                    if !self.tree_visible && self.focus == Focus::Tree {
                        self.focus = Focus::Editor;
                    }
                } else {
                    self.start_prompt(PromptKind::OpenFolder);
                }
            }
            (KeyCode::F(12), _) => {
                self.mouse = !self.mouse;
                set_mouse_capture(self.mouse);
                self.status = if self.mouse { "mouse capture on" } else { "mouse capture off — terminal text selection enabled" }.into();
            }
            (KeyCode::Tab, _) => self.cycle_focus(false),
            (KeyCode::BackTab, _) => self.cycle_focus(true),
            _ => match self.focus {
                Focus::Tree => self.tree_key(code),
                Focus::Editor => self.editor_key(code, ctrl, shift),
                Focus::Command => self.command_key(code, ctrl, shift),
                Focus::Workspace => self.workspace_key(code),
            },
        }
    }

    pub(super) fn prompt_key(&mut self, code: KeyCode, ctrl: bool) {
        match code {
            KeyCode::Esc => {
                self.prompt = None;
                self.status = "cancelled".into();
            }
            KeyCode::Tab => self.complete(),
            KeyCode::Char('v') if ctrl => {
                let text = self.clipboard.paste();
                self.paste_text(&text);
            }
            KeyCode::Enter => {
                let Some(p) = self.prompt.take() else { return };
                if p.input.text.trim().is_empty() {
                    return;
                }
                let path = self.resolve(&p.input.text);
                match p.kind {
                    PromptKind::OpenFile => self.open_file(&path),
                    PromptKind::OpenFolder => self.open_folder(&path),
                    PromptKind::ExportRust => self.export(&path, false),
                    PromptKind::ExportProject => self.export(&path, true),
                }
            }
            _ => {
                if let Some(p) = &mut self.prompt {
                    p.input.edit(code, ctrl);
                }
            }
        }
    }

    pub(super) fn editor_key(&mut self, code: KeyCode, ctrl: bool, shift: bool) {
        let page = self.editor_size.0.max(1) as isize;
        match code {
            KeyCode::Char('a') if ctrl => {
                self.editor.select_all();
                self.editor_follow = true;
                return;
            }
            KeyCode::Char('x') if ctrl => {
                self.cut();
                return;
            }
            _ => {}
        }
        let e = &mut self.editor;
        let mut edited = true;
        match code {
            KeyCode::Char(c) if !ctrl => {
                e.delete_selection();
                e.insert_char(c);
            }
            KeyCode::Enter => {
                e.delete_selection();
                e.newline();
            }
            KeyCode::Backspace => {
                if !e.delete_selection() {
                    e.backspace();
                }
            }
            KeyCode::Delete => {
                if !e.delete_selection() {
                    e.delete();
                }
            }
            KeyCode::Esc => {
                e.anchor = None;
                edited = false;
            }
            _ => {
                edited = false;
                // Shift extends the selection from where the cursor was; plain moves clear it.
                let anchor = shift.then(|| e.anchor.unwrap_or((e.row, e.col)));
                match code {
                    KeyCode::Left => e.left(),
                    KeyCode::Right => e.right(),
                    KeyCode::Up => e.up(),
                    KeyCode::Down => e.down(),
                    KeyCode::Home if ctrl => e.goto(0, 0),
                    KeyCode::End if ctrl => e.goto(usize::MAX, usize::MAX),
                    KeyCode::Home => e.home(),
                    KeyCode::End => e.end(),
                    KeyCode::PageUp => e.move_rows(-page),
                    KeyCode::PageDown => e.move_rows(page),
                    _ => return,
                }
                e.anchor = anchor;
            }
        }
        self.dirty |= edited;
        self.editor_follow = true;
    }

    pub(super) fn command_key(&mut self, code: KeyCode, ctrl: bool, shift: bool) {
        let page = self.console_size.0.saturating_sub(1).max(1) as isize;
        match code {
            KeyCode::PageUp => self.scroll_console(page),
            KeyCode::PageDown => self.scroll_console(-page),
            KeyCode::Up if shift => self.scroll_console(1),
            KeyCode::Down if shift => self.scroll_console(-1),
            KeyCode::Home if ctrl => self.scroll_console(isize::MAX),
            KeyCode::End if ctrl => self.console_offset = 0,
            KeyCode::Esc => self.console_sel = None,
            KeyCode::Up => {
                if !self.history.is_empty() {
                    let pos = self.hist_pos.map_or(self.history.len() - 1, |p| p.saturating_sub(1));
                    self.hist_pos = Some(pos);
                    self.command.set(self.history[pos].clone());
                }
            }
            KeyCode::Down => match self.hist_pos {
                Some(p) if p + 1 < self.history.len() => {
                    self.hist_pos = Some(p + 1);
                    self.command.set(self.history[p + 1].clone());
                }
                Some(_) => {
                    self.hist_pos = None;
                    self.command.set(String::new());
                }
                None => {}
            },
            KeyCode::Enter => self.run_command(),
            _ => {
                self.command.edit(code, ctrl);
            }
        }
    }

    pub(super) fn workspace_key(&mut self, code: KeyCode) {
        let (total, h) = (self.workspace.len(), self.ws_height);
        let delta = match code {
            KeyCode::Up => -1,
            KeyCode::Down => 1,
            KeyCode::PageUp => -(h.max(1) as isize),
            KeyCode::PageDown => h.max(1) as isize,
            KeyCode::Home => isize::MIN / 2,
            KeyCode::End => isize::MAX / 2,
            _ => return,
        };
        self.ws_view.scroll(delta, total, h);
    }

    pub(super) fn tree_key(&mut self, code: KeyCode) {
        let page = self.tree_height.max(1) as isize;
        let Some(t) = &mut self.tree else { return };
        self.tree_follow = true;
        match code {
            KeyCode::Up => t.move_by(-1),
            KeyCode::Down => t.move_by(1),
            KeyCode::PageUp => t.move_by(-page),
            KeyCode::PageDown => t.move_by(page),
            KeyCode::Home => t.select(0),
            KeyCode::End => t.select(usize::MAX),
            KeyCode::Left => t.collapse_or_parent(),
            KeyCode::Char('r') => {
                t.refresh();
                self.status = "file tree refreshed".into();
            }
            KeyCode::Right => {
                if t.selected_entry().is_some_and(|e| e.is_dir && !e.expanded) {
                    t.toggle(t.selected);
                } else if t.selected_entry().is_some_and(|e| !e.is_dir) {
                    self.activate_tree();
                }
            }
            KeyCode::Enter => self.activate_tree(),
            _ => {}
        }
    }

    /// Opens the selected file, or expands/collapses the selected folder.
    fn activate_tree(&mut self) {
        let Some(t) = &mut self.tree else { return };
        let Some(e) = t.selected_entry().cloned() else { return };
        if e.is_dir {
            t.toggle(t.selected);
        } else {
            self.open_file(&e.path);
        }
    }

    // ---------- mouse ----------

    pub(super) fn mouse(&mut self, m: MouseEvent) {
        if self.completion.take().is_some() {
            self.status.clear();
        }
        let pos = Position::new(m.column, m.row);
        match m.kind {
            MouseEventKind::Drag(MouseButton::Left) => {
                self.drag_to(pos);
                return;
            }
            MouseEventKind::Up(MouseButton::Left) => {
                self.end_drag();
                return;
            }
            _ => {}
        }
        let a = self.areas;
        let pane = if a.tree.is_some_and(|r| r.contains(pos)) {
            Focus::Tree
        } else if a.editor.contains(pos) {
            Focus::Editor
        } else if a.workspace.contains(pos) {
            Focus::Workspace
        } else if a.console.contains(pos) || a.command.contains(pos) {
            Focus::Command
        } else {
            return;
        };
        let wheel = match m.kind {
            MouseEventKind::ScrollUp => -WHEEL,
            MouseEventKind::ScrollDown => WHEEL,
            MouseEventKind::Down(MouseButton::Left) => {
                if self.prompt.is_none() {
                    self.click(pane, pos, m.modifiers.contains(KeyModifiers::SHIFT));
                }
                return;
            }
            _ => return,
        };
        match pane {
            Focus::Tree => {
                if let Some(t) = &mut self.tree {
                    t.view.scroll(wheel, t.entries.len(), self.tree_height);
                    self.tree_follow = false;
                }
            }
            Focus::Editor => {
                self.editor_view.scroll(wheel, self.editor.lines.len(), self.editor_size.0);
                self.editor_follow = false;
            }
            Focus::Workspace => self.ws_view.scroll(wheel, self.workspace.len(), self.ws_height),
            Focus::Command => self.scroll_console(-wheel),
        }
    }

    fn click(&mut self, pane: Focus, pos: Position, shift: bool) {
        self.focus = pane;
        let inner = |r: Rect| r.inner(Margin::new(1, 1));
        match pane {
            Focus::Tree => {
                let Some(r) = self.areas.tree.map(inner) else { return };
                let Some(t) = &mut self.tree else { return };
                if !r.contains(pos) {
                    return;
                }
                let i = t.view.top + (pos.y - r.y) as usize;
                if i < t.entries.len() {
                    t.select(i);
                    self.activate_tree();
                }
            }
            Focus::Editor => {
                if inner(self.areas.editor).contains(pos) {
                    let (row, col) = self.editor_pos(pos);
                    let e = &mut self.editor;
                    // Shift-click extends the selection; a plain click starts a new one.
                    let anchor = shift.then(|| e.anchor.unwrap_or((e.row, e.col)));
                    e.goto(row, col);
                    e.anchor = Some(anchor.unwrap_or((e.row, e.col)));
                    self.editor_follow = true;
                    self.drag = Some(Focus::Editor);
                    self.drag_moved = false;
                }
            }
            Focus::Command => {
                let r = inner(self.areas.command);
                if r.contains(pos) {
                    self.command.cursor = (self.command.view.left + (pos.x - r.x) as usize).min(self.command.len());
                } else if inner(self.areas.console).contains(pos) {
                    self.console_sel = self.console_pos(pos).map(|p| ConsoleSel { anchor: p, head: p });
                    self.drag = Some(Focus::Command);
                    self.drag_moved = false;
                }
            }
            Focus::Workspace => {}
        }
    }

    /// Text position under `pos` in the editor; points outside the text area map past its
    /// edges so that dragging there scrolls.
    fn editor_pos(&self, pos: Position) -> (usize, usize) {
        let r = self.areas.editor.inner(Margin::new(1, 1));
        let gutter = gutter_width(self.editor.lines.len()) as isize;
        let row = self.editor_view.top as isize + (pos.y as isize - r.y as isize);
        let col = self.editor_view.left as isize + (pos.x as isize - r.x as isize - gutter);
        (row.max(0) as usize, col.max(0) as usize)
    }

    /// Console cell (logical line, char) under `pos`, clamped to the visible rows.
    fn console_pos(&self, pos: Position) -> Option<(usize, usize)> {
        let inner = self.areas.console.inner(Margin::new(1, 1));
        let (h, w) = self.console_size;
        let segs = view::wrap_segments(&self.console, w);
        if segs.is_empty() || h == 0 || inner.height == 0 {
            return None;
        }
        let max = segs.len().saturating_sub(h);
        let top = max - self.console_offset.min(max);
        let y = pos.y.clamp(inner.y, inner.bottom() - 1) - inner.y;
        let row = (top + y as usize).min(segs.len() - 1);
        let (line, start, len) = segs[row];
        let last = segs.get(row + 1).is_none_or(|s| s.0 != line);
        let mut c = (pos.x.saturating_sub(inner.x) as usize).min(len);
        if c == len && !last {
            c = len.saturating_sub(1);
        }
        Some((line, start + c))
    }

    fn drag_to(&mut self, pos: Position) {
        match self.drag {
            Some(Focus::Editor) => {
                let (row, col) = self.editor_pos(pos);
                self.editor.goto(row, col);
                self.editor_follow = true;
            }
            Some(Focus::Command) => {
                let inner = self.areas.console.inner(Margin::new(1, 1));
                if pos.y < inner.y {
                    self.scroll_console(1);
                } else if pos.y >= inner.bottom() {
                    self.scroll_console(-1);
                }
                let head = self.console_pos(pos);
                if let (Some(s), Some(head)) = (&mut self.console_sel, head) {
                    s.head = head;
                }
            }
            _ => return,
        }
        self.drag_moved = true;
    }

    fn end_drag(&mut self) {
        match self.drag.take() {
            Some(Focus::Editor) => {
                if self.editor.selection().is_none() {
                    self.editor.anchor = None;
                }
            }
            Some(Focus::Command) => {
                if !self.drag_moved {
                    self.console_sel = None;
                } else if let Some(t) = self.console_selection_text().filter(|t| !t.is_empty()) {
                    self.copy_text(&t);
                }
            }
            _ => {}
        }
    }
}
