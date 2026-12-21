//! A small terminal editor in the spirit of the Octave GUI: file browser, script editor,
//! command window and workspace.
//!
//! Usage: `rustmatic-editor [file.m | folder]`.
//!
//! Global keys: F5/Ctrl-R run the script, Ctrl-S save, Ctrl-O open file, Ctrl-K open folder,
//! Ctrl-B show/hide the file tree, Tab/Shift-Tab cycle focus, F12 toggle mouse capture
//! (turn it off to select text with the terminal), Ctrl-Q quit.
//!
//! Per pane: the editor pages with PageUp/PageDown and jumps with Ctrl-Home/Ctrl-End; the
//! command line browses history with Up/Down and scrolls the output with PageUp/PageDown,
//! Shift-Up/Shift-Down and Ctrl-Home/Ctrl-End; the file tree moves with the arrows, opens
//! with Enter/Right, collapses with Left and refreshes with `r`. The mouse wheel scrolls the
//! pane under the pointer and a click focuses it.

mod buffer;
mod tree;
mod view;

use buffer::Buffer;
use ratatui::crossterm::event::{self, Event, KeyCode, KeyEventKind, KeyModifiers, MouseButton, MouseEvent, MouseEventKind};
use ratatui::layout::{Constraint, Layout, Margin, Position, Rect};
use ratatui::style::{Color, Modifier, Style};
use ratatui::text::Line;
use ratatui::widgets::{Block, Paragraph, Scrollbar, ScrollbarOrientation, ScrollbarState};
use ratatui::{DefaultTerminal, Frame};
use rustmatic_script::{Report, Session};
use std::path::{Path, PathBuf};
use tree::FileTree;
use view::View;

/// Maximum number of lines kept in the command window.
const CONSOLE_CAP: usize = 10_000;
/// Rows moved per mouse-wheel notch.
const WHEEL: isize = 3;

#[derive(PartialEq, Clone, Copy, Debug)]
enum Focus {
    Tree,
    Editor,
    Command,
    Workspace,
}

#[derive(PartialEq, Clone, Copy, Debug)]
enum PromptKind {
    OpenFile,
    OpenFolder,
}

/// A single-line text input with a horizontally scrolling viewport.
#[derive(Default)]
struct LineInput {
    text: String,
    /// Cursor position in chars.
    cursor: usize,
    view: View,
}

impl LineInput {
    fn len(&self) -> usize {
        self.text.chars().count()
    }

    fn byte(&self, chars: usize) -> usize {
        self.text.char_indices().nth(chars).map_or(self.text.len(), |(i, _)| i)
    }

    fn set(&mut self, text: String) {
        self.cursor = text.chars().count();
        self.text = text;
    }

    /// Applies a line-editing key; returns false if the key is not an editing key.
    fn edit(&mut self, code: KeyCode, ctrl: bool) -> bool {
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

    /// Renders into `inner`, returning the cursor's screen position.
    fn render(&mut self, f: &mut Frame, block: Block, area: Rect) -> Position {
        let inner = block.inner(area);
        let width = (inner.width as usize).saturating_sub(1).max(1);
        self.view.follow_col(self.cursor, width);
        let shown = view::slice_cols(&self.text, self.view.left, width + 1);
        f.render_widget(Paragraph::new(shown).block(block), area);
        Position::new(inner.x + (self.cursor - self.view.left) as u16, inner.y)
    }
}

struct Prompt {
    kind: PromptKind,
    input: LineInput,
}

/// Screen rectangles of the panes from the last draw, used for mouse hit-testing.
#[derive(Default, Clone, Copy)]
struct Areas {
    tree: Option<Rect>,
    editor: Rect,
    workspace: Rect,
    console: Rect,
    command: Rect,
}

struct App {
    path: PathBuf,
    editor: Buffer,
    editor_view: View,
    /// Whether the editor viewport follows the cursor (false after wheel scrolling).
    editor_follow: bool,
    /// Editor text area height/width from the last draw (excluding gutter and scrollbar).
    editor_size: (usize, usize),
    command: LineInput,
    history: Vec<String>,
    /// Index into `history` while browsing with Up/Down.
    hist_pos: Option<usize>,
    focus: Focus,
    console: Vec<String>,
    /// Visual (wrapped) rows scrolled up from the bottom; 0 follows new output.
    console_offset: usize,
    /// Console text area height/width from the last draw.
    console_size: (usize, usize),
    workspace: Vec<(String, String, String)>,
    ws_view: View,
    ws_height: usize,
    tree: Option<FileTree>,
    tree_visible: bool,
    tree_follow: bool,
    tree_height: usize,
    prompt: Option<Prompt>,
    /// A file whose opening was refused because of unsaved changes; opening it again discards them.
    pending_open: Option<PathBuf>,
    /// Change the process working directory when a folder is opened (off in tests).
    chdir: bool,
    mouse: bool,
    areas: Areas,
    status: String,
    session: Session,
    dirty: bool,
    quit: bool,
}

impl App {
    fn new() -> Self {
        App {
            path: PathBuf::from("untitled.m"),
            editor: Buffer::from_text(""),
            editor_view: View::default(),
            editor_follow: true,
            editor_size: (20, 80),
            command: LineInput::default(),
            history: vec![],
            hist_pos: None,
            focus: Focus::Editor,
            console: vec![],
            console_offset: 0,
            console_size: (10, 80),
            workspace: vec![],
            ws_view: View::default(),
            ws_height: 10,
            tree: None,
            tree_visible: false,
            tree_follow: true,
            tree_height: 20,
            prompt: None,
            pending_open: None,
            chdir: true,
            mouse: true,
            areas: Areas::default(),
            status: String::new(),
            session: Session::new(),
            dirty: false,
            quit: false,
        }
    }

    // ---------- console ----------

    fn console_width(&self) -> usize {
        self.console_size.1.max(1)
    }

    fn print(&mut self, text: &str) {
        let width = self.console_width();
        for line in text.split('\n') {
            let line = view::sanitize(line);
            if self.console_offset > 0 {
                // Keep the scrolled-back view fixed while output arrives below it.
                self.console_offset += view::wrapped_rows(&line, width);
            }
            self.console.push(line);
        }
        if self.console.len() > CONSOLE_CAP {
            let extra = self.console.len() - CONSOLE_CAP;
            self.console.drain(..extra);
        }
    }

    fn console_rows(&self) -> usize {
        let width = self.console_width();
        self.console.iter().map(|l| view::wrapped_rows(l, width)).sum()
    }

    /// Scrolls the console; positive `delta` moves back towards older output.
    fn scroll_console(&mut self, delta: isize) {
        let max = self.console_rows().saturating_sub(self.console_size.0);
        self.console_offset = self.console_offset.saturating_add_signed(delta).min(max);
    }

    fn show(&mut self, echo: Option<&str>, r: Report) {
        if r.clear_console {
            self.console.clear();
            self.console_offset = 0;
        }
        if let Some(cmd) = echo {
            self.print(&format!(">> {cmd}"));
        }
        let out = r.output.strip_suffix('\n').unwrap_or(&r.output);
        if !out.is_empty() {
            self.print(out);
        }
        if let Some(e) = r.error {
            self.print(&format!("error: {e}"));
        }
        for f in r.figures {
            self.print(&format!("figure saved to {f}"));
        }
        self.workspace = r
            .workspace
            .into_iter()
            .map(|(n, d)| {
                let v = r.values.iter().find(|(vn, _)| *vn == n).map(|(_, v)| v.clone()).unwrap_or_default();
                (n, d, v)
            })
            .collect();
        self.ws_view.clamp(self.workspace.len(), self.ws_height);
        self.quit |= r.exit_requested;
    }

    /// Runs the buffer (saved or not) together with the function files next to it, like
    /// `rustmatic-script run`, so multi-file projects resolve their helper functions.
    fn run_script(&mut self) {
        let mut src = rustmatic_script::project_functions(&self.path).unwrap_or_default();
        src.push_str(&self.editor.text());
        let report = self.session.exec(&src);
        self.print(&format!(">> run {}", self.path.display()));
        self.show(None, report);
        self.status = "script executed".into();
    }

    fn run_command(&mut self) {
        let cmd = std::mem::take(&mut self.command);
        self.hist_pos = None;
        let cmd = cmd.text;
        if cmd.trim().is_empty() {
            return;
        }
        if self.history.last() != Some(&cmd) {
            self.history.push(cmd.clone());
        }
        self.console_offset = 0;
        let report = self.session.exec(&cmd);
        self.show(Some(&cmd), report);
    }

    // ---------- files ----------

    fn save(&mut self) {
        self.status = match std::fs::write(&self.path, self.editor.text()) {
            Ok(()) => {
                self.dirty = false;
                if let Some(t) = &mut self.tree {
                    t.refresh();
                }
                format!("saved {}", self.path.display())
            }
            Err(e) => format!("save failed: {e}"),
        };
    }

    fn resolve(&self, input: &str) -> PathBuf {
        let p = Path::new(input.trim());
        if p.is_absolute() {
            return p.to_path_buf();
        }
        let base = self.tree.as_ref().map_or_else(|| std::env::current_dir().unwrap_or_default(), |t| t.root.clone());
        base.join(p)
    }

    /// Opens `path` in the editor (a folder opens in the file tree). A missing file starts
    /// a new buffer that is created on save.
    fn open_file(&mut self, path: &Path) {
        if path.is_dir() {
            self.open_folder(path);
            return;
        }
        let path = std::path::absolute(path).unwrap_or_else(|_| path.to_path_buf());
        if self.dirty && path != self.path && self.pending_open.as_ref() != Some(&path) {
            self.status = format!("unsaved changes in {} — Ctrl-S to save, or open again to discard", self.path.display());
            self.pending_open = Some(path);
            return;
        }
        self.pending_open = None;
        let (text, note) = match std::fs::read_to_string(&path) {
            Ok(t) => (t, "opened"),
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => (String::new(), "new file"),
            Err(e) => {
                self.status = format!("cannot open {}: {e}", path.display());
                return;
            }
        };
        self.editor = Buffer::from_text(&text);
        self.editor_view = View::default();
        self.editor_follow = true;
        self.dirty = false;
        self.status = format!("{note} {}", path.display());
        if let Some(t) = &mut self.tree {
            t.reveal(&path);
            self.tree_follow = true;
        }
        self.path = path;
        self.focus = Focus::Editor;
    }

    fn open_folder(&mut self, path: &Path) {
        match FileTree::open(path) {
            Ok(mut t) => {
                if self.chdir {
                    let _ = std::env::set_current_dir(&t.root);
                }
                t.reveal(&std::path::absolute(&self.path).unwrap_or_else(|_| self.path.clone()));
                self.status = format!("opened folder {}", t.root.display());
                self.tree = Some(t);
                self.tree_visible = true;
                self.tree_follow = true;
                self.focus = Focus::Tree;
            }
            Err(e) => self.status = format!("cannot open folder: {e}"),
        }
    }

    fn start_prompt(&mut self, kind: PromptKind) {
        let base = match kind {
            PromptKind::OpenFile => self.path.parent().filter(|p| !p.as_os_str().is_empty()).map(Path::to_path_buf),
            PromptKind::OpenFolder => None,
        };
        let base = base.or_else(|| self.tree.as_ref().map(|t| t.root.clone())).or_else(|| std::env::current_dir().ok());
        let mut text = base.map(|b| b.display().to_string()).unwrap_or_default();
        if !text.is_empty() && !text.ends_with(['/', '\\']) {
            text.push(std::path::MAIN_SEPARATOR);
        }
        let mut input = LineInput::default();
        input.set(text);
        self.prompt = Some(Prompt { kind, input });
    }

    /// Completes the prompt's path: a unique match is filled in (folders get a trailing
    /// separator), several matches are extended to their common prefix and listed.
    fn complete(&mut self) {
        let Some(p) = &self.prompt else { return };
        let text = p.input.text.clone();
        let dirs_only = p.kind == PromptKind::OpenFolder;
        let split = text.rfind(['/', '\\']).map_or(0, |i| i + 1);
        let (dir_part, prefix) = text.split_at(split);
        let dir = self.resolve(if dir_part.is_empty() { "." } else { dir_part });
        let Ok(read) = std::fs::read_dir(&dir) else { return };
        let lower = prefix.to_lowercase();
        let mut matches: Vec<(String, bool)> = read
            .flatten()
            .filter_map(|e| {
                let name = e.file_name().to_string_lossy().into_owned();
                let is_dir = e.path().is_dir();
                (name.to_lowercase().starts_with(&lower) && (is_dir || !dirs_only) && (!name.starts_with('.') || prefix.starts_with('.'))).then_some((name, is_dir))
            })
            .collect();
        matches.sort();
        let completed = match matches.as_slice() {
            [] => {
                self.status = "no matches".into();
                return;
            }
            [(name, is_dir)] => {
                self.status.clear();
                let sep = if *is_dir { std::path::MAIN_SEPARATOR.to_string() } else { String::new() };
                format!("{dir_part}{name}{sep}")
            }
            many => {
                let first: Vec<char> = many[0].0.chars().collect();
                let common = many.iter().skip(1).fold(first.len(), |n, (m, _)| {
                    first.iter().zip(m.chars()).take(n).take_while(|(a, b)| a.to_lowercase().eq(b.to_lowercase())).count()
                });
                let names: Vec<&str> = many.iter().map(|(n, _)| n.as_str()).collect();
                self.status = format!("{} matches: {}", many.len(), names.join("  "));
                let common: String = first[..common.max(prefix.chars().count())].iter().collect();
                format!("{dir_part}{common}")
            }
        };
        if let Some(p) = &mut self.prompt {
            p.input.set(completed);
        }
    }

    fn prompt_key(&mut self, code: KeyCode, ctrl: bool) {
        match code {
            KeyCode::Esc => {
                self.prompt = None;
                self.status = "cancelled".into();
            }
            KeyCode::Tab => self.complete(),
            KeyCode::Enter => {
                let Some(p) = self.prompt.take() else { return };
                if p.input.text.trim().is_empty() {
                    return;
                }
                let path = self.resolve(&p.input.text);
                match p.kind {
                    PromptKind::OpenFile => self.open_file(&path),
                    PromptKind::OpenFolder => self.open_folder(&path),
                }
            }
            _ => {
                if let Some(p) = &mut self.prompt {
                    p.input.edit(code, ctrl);
                }
            }
        }
    }

    // ---------- keys ----------

    fn focus_order(&self) -> Vec<Focus> {
        let mut order = vec![];
        if self.tree.is_some() && self.tree_visible {
            order.push(Focus::Tree);
        }
        order.extend([Focus::Editor, Focus::Command, Focus::Workspace]);
        order
    }

    fn cycle_focus(&mut self, back: bool) {
        let order = self.focus_order();
        let i = order.iter().position(|f| *f == self.focus).unwrap_or(0);
        let n = order.len();
        self.focus = order[if back { (i + n - 1) % n } else { (i + 1) % n }];
    }

    fn key(&mut self, code: KeyCode, mods: KeyModifiers) {
        let ctrl = mods.contains(KeyModifiers::CONTROL);
        let shift = mods.contains(KeyModifiers::SHIFT);
        if self.prompt.is_some() {
            self.prompt_key(code, ctrl);
            return;
        }
        match (code, ctrl) {
            (KeyCode::Char('q'), true) => self.quit = true,
            (KeyCode::Char('s'), true) => self.save(),
            (KeyCode::F(5), _) | (KeyCode::Char('r'), true) => self.run_script(),
            (KeyCode::Char('o'), true) => self.start_prompt(PromptKind::OpenFile),
            (KeyCode::Char('k'), true) => self.start_prompt(PromptKind::OpenFolder),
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
                Focus::Editor => self.editor_key(code, ctrl),
                Focus::Command => self.command_key(code, ctrl, shift),
                Focus::Workspace => self.workspace_key(code),
            },
        }
    }

    fn editor_key(&mut self, code: KeyCode, ctrl: bool) {
        let page = self.editor_size.0.max(1) as isize;
        let e = &mut self.editor;
        let mut edited = true;
        match code {
            KeyCode::Char(c) if !ctrl => e.insert_char(c),
            KeyCode::Enter => e.newline(),
            KeyCode::Backspace => e.backspace(),
            KeyCode::Delete => e.delete(),
            _ => {
                edited = false;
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
            }
        }
        self.dirty |= edited;
        self.editor_follow = true;
    }

    fn command_key(&mut self, code: KeyCode, ctrl: bool, shift: bool) {
        let page = self.console_size.0.saturating_sub(1).max(1) as isize;
        match code {
            KeyCode::PageUp => self.scroll_console(page),
            KeyCode::PageDown => self.scroll_console(-page),
            KeyCode::Up if shift => self.scroll_console(1),
            KeyCode::Down if shift => self.scroll_console(-1),
            KeyCode::Home if ctrl => self.scroll_console(isize::MAX),
            KeyCode::End if ctrl => self.console_offset = 0,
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

    fn workspace_key(&mut self, code: KeyCode) {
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

    fn tree_key(&mut self, code: KeyCode) {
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

    fn mouse(&mut self, m: MouseEvent) {
        let pos = Position::new(m.column, m.row);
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
                    self.click(pane, pos);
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

    fn click(&mut self, pane: Focus, pos: Position) {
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
                let r = inner(self.areas.editor);
                if r.contains(pos) {
                    let gutter = gutter_width(self.editor.lines.len()) as u16;
                    let row = self.editor_view.top + (pos.y - r.y) as usize;
                    let col = self.editor_view.left + pos.x.saturating_sub(r.x + gutter) as usize;
                    self.editor.goto(row, col);
                    self.editor_follow = true;
                }
            }
            Focus::Command => {
                let r = inner(self.areas.command);
                if r.contains(pos) {
                    self.command.cursor = (self.command.view.left + (pos.x - r.x) as usize).min(self.command.len());
                }
            }
            Focus::Workspace => {}
        }
    }

    // ---------- drawing ----------

    fn draw(&mut self, f: &mut Frame) {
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
            (true, _) => "Tab complete  Enter open  Esc cancel",
            (_, Focus::Tree) => "↑↓ select  Enter/→ open  ← collapse  r refresh  Ctrl-B hide",
            (_, Focus::Editor) => "F5 run  Ctrl-S save  Ctrl-O open  Ctrl-K folder  PgUp/PgDn page",
            (_, Focus::Command) => "Enter run  ↑↓ history  PgUp/PgDn Shift-↑↓ scroll  Ctrl-End follow",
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
        let title = format!(" {}{} ", self.path.display(), if self.dirty { " *" } else { "" });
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
        let lines: Vec<Line> = self
            .editor
            .lines
            .iter()
            .enumerate()
            .skip(v.top)
            .take(h)
            .map(|(i, l)| {
                let text: String = l.chars().skip(v.left).take(w).map(|c| if c.is_control() { ' ' } else { c }).collect();
                Line::from(vec![
                    ratatui::text::Span::styled(format!("{:>width$} ", i + 1, width = gutter - 1), Style::default().fg(Color::DarkGray)),
                    ratatui::text::Span::raw(text),
                ])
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
        let rows = view::wrap(&self.console, w);
        let max = rows.len().saturating_sub(h);
        self.console_offset = self.console_offset.min(max);
        let top = max - self.console_offset;
        let title = if self.console_offset > 0 {
            format!(" Command Window — scrolled {} rows up (Ctrl-End follows) ", self.console_offset)
        } else {
            " Command Window ".to_string()
        };
        let lines: Vec<Line> = rows[top..(top + h).min(rows.len())].iter().map(|r| Line::from(*r)).collect();
        let total = rows.len();
        let block = self.pane(title, Focus::Command);
        f.render_widget(Paragraph::new(lines).block(block), area);
        scrollbar(f, area, total, top, h);
    }

    fn draw_command(&mut self, f: &mut Frame, area: Rect) -> Position {
        let style = Style::default().fg(Color::Cyan);
        if let Some(p) = &mut self.prompt {
            let mut title = match p.kind {
                PromptKind::OpenFile => " Open file ".to_string(),
                PromptKind::OpenFolder => " Open folder ".to_string(),
            };
            if self.dirty && p.kind == PromptKind::OpenFile {
                title.push_str("(unsaved changes!) ");
            }
            return p.input.render(f, Block::bordered().title(title).border_style(style.fg(Color::Yellow)), area);
        }
        let block = self.pane(" >> ".into(), Focus::Command);
        self.command.render(f, block, area)
    }
}

/// Width of the line-number gutter, including the separating space.
fn gutter_width(lines: usize) -> usize {
    lines.max(1).to_string().len().max(3) + 1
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

fn set_mouse_capture(on: bool) {
    use ratatui::crossterm::event::{DisableMouseCapture, EnableMouseCapture};
    let mut out = std::io::stdout();
    let _ = if on { ratatui::crossterm::execute!(out, EnableMouseCapture) } else { ratatui::crossterm::execute!(out, DisableMouseCapture) };
}

fn run(terminal: &mut DefaultTerminal, mut app: App) -> std::io::Result<()> {
    while !app.quit {
        terminal.draw(|f| app.draw(f))?;
        match event::read()? {
            Event::Key(k) if k.kind == KeyEventKind::Press => app.key(k.code, k.modifiers),
            Event::Mouse(m) => app.mouse(m),
            _ => {}
        }
    }
    Ok(())
}

fn main() -> std::io::Result<()> {
    let mut app = App::new();
    app.print("rustmatic editor — F5 runs the script, Ctrl-O opens a file, Ctrl-K a folder, Tab switches panes, Ctrl-Q quits.");
    match std::env::args().nth(1).map(PathBuf::from) {
        Some(p) if p.is_dir() => app.open_folder(&p),
        Some(p) => {
            if let Some(dir) = p.parent().filter(|d| !d.as_os_str().is_empty()) {
                app.open_folder(dir);
            } else if let Ok(cwd) = std::env::current_dir() {
                app.open_folder(&cwd);
            }
            app.tree_visible = false;
            app.open_file(&p);
        }
        None => app.path = std::path::absolute("untitled.m").unwrap_or_else(|_| PathBuf::from("untitled.m")),
    }
    app.status.clear();
    let mut terminal = ratatui::init();
    set_mouse_capture(true);
    let result = run(&mut terminal, app);
    set_mouse_capture(false);
    ratatui::restore();
    result
}

#[cfg(test)]
mod tests {
    use super::*;
    use ratatui::Terminal;
    use ratatui::backend::TestBackend;

    fn app() -> App {
        let mut a = App::new();
        a.chdir = false;
        a
    }

    fn render(app: &mut App, w: u16, h: u16) -> Vec<String> {
        let mut term = Terminal::new(TestBackend::new(w, h)).unwrap();
        term.draw(|f| app.draw(f)).unwrap();
        let buf = term.backend().buffer().clone();
        (0..h).map(|y| (0..w).map(|x| buf[(x, y)].symbol().to_string()).collect()).collect()
    }

    fn temp_dir(name: &str) -> PathBuf {
        let d = std::env::temp_dir().join(format!("rustmatic_editor_{name}_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&d);
        std::fs::create_dir_all(&d).unwrap();
        d
    }

    #[test]
    fn console_view_stays_put_while_output_arrives() {
        let mut a = app();
        render(&mut a, 100, 40);
        for i in 0..50 {
            a.print(&format!("line {i}"));
        }
        a.scroll_console(5);
        let before = render(&mut a, 100, 40);
        a.print("new 1\nnew 2\nnew 3");
        let after = render(&mut a, 100, 40);
        let text = |s: &[String]| s[25..35].iter().map(|l| l.chars().take(90).collect::<String>()).collect::<Vec<_>>();
        assert_eq!(text(&before), text(&after));
        assert_eq!(a.console_offset, 8);
        a.command_key(KeyCode::End, true, false);
        assert_eq!(a.console_offset, 0);
    }

    #[test]
    fn console_scroll_is_clamped_and_long_lines_wrap() {
        let mut a = app();
        render(&mut a, 60, 30);
        a.print(&"x".repeat(200));
        a.print("tab\there\r");
        a.scroll_console(1000);
        let rows = a.console_rows();
        assert_eq!(a.console_offset, rows.saturating_sub(a.console_size.0));
        let screen = render(&mut a, 60, 30).join("\n");
        assert!(screen.contains("tab     here"));
        assert!(!screen.contains('\r'));
    }

    #[test]
    fn opening_folders_and_files() {
        let dir = temp_dir("open");
        std::fs::create_dir(dir.join("sub")).unwrap();
        std::fs::write(dir.join("sub").join("b.m"), "x = 2\n").unwrap();
        std::fs::write(dir.join("a.m"), "x = 1\n").unwrap();
        let mut a = app();
        a.open_folder(&dir);
        assert_eq!(a.focus, Focus::Tree);
        let names: Vec<_> = a.tree.as_ref().unwrap().entries.iter().map(|e| e.name.clone()).collect();
        assert_eq!(names, ["sub", "a.m"]);
        a.tree_key(KeyCode::Enter);
        a.tree_key(KeyCode::Down);
        a.tree_key(KeyCode::Enter);
        assert_eq!(a.focus, Focus::Editor);
        assert_eq!(a.editor.text().trim_end(), "x = 2");
        assert!(render(&mut a, 120, 40).join("\n").contains("b.m"));

        a.editor_key(KeyCode::Char('!'), false);
        a.open_file(&dir.join("a.m"));
        assert!(a.status.contains("unsaved"));
        a.open_file(&dir.join("a.m"));
        assert_eq!(a.editor.text().trim_end(), "x = 1");
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn prompt_completes_paths() {
        let dir = temp_dir("complete");
        std::fs::create_dir(dir.join("alps")).unwrap();
        std::fs::write(dir.join("alpha.m"), "").unwrap();
        let mut a = app();
        a.start_prompt(PromptKind::OpenFile);
        let sep = std::path::MAIN_SEPARATOR;
        a.prompt.as_mut().unwrap().input.set(format!("{}{sep}al", dir.display()));
        a.complete();
        assert_eq!(a.prompt.as_ref().unwrap().input.text, format!("{}{sep}alp", dir.display()));
        assert!(a.status.contains("2 matches"));
        a.prompt.as_mut().unwrap().input.edit(KeyCode::Char('s'), false);
        a.complete();
        assert_eq!(a.prompt.as_ref().unwrap().input.text, format!("{}{sep}alps{sep}", dir.display()));
        a.prompt_key(KeyCode::Esc, false);
        assert!(a.prompt.is_none());
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn editor_follows_cursor_but_wheel_scrolls_freely() {
        let mut a = app();
        a.editor = Buffer::from_text(&(1..=100).map(|i| format!("y{i} = {i}")).collect::<Vec<_>>().join("\n"));
        render(&mut a, 100, 40);
        let h = a.editor_size.0;
        a.editor_key(KeyCode::PageDown, false);
        assert_eq!(a.editor.row, h);
        render(&mut a, 100, 40);
        assert_eq!(a.editor_view.top, 1);
        a.mouse(MouseEvent { kind: MouseEventKind::ScrollDown, column: 10, row: 5, modifiers: KeyModifiers::NONE });
        render(&mut a, 100, 40);
        assert_eq!(a.editor_view.top, 1 + WHEEL as usize);
        assert_eq!(a.editor.row, h);
        a.editor_key(KeyCode::End, true);
        render(&mut a, 100, 40);
        assert_eq!(a.editor_view.top, 100 - h);
    }

    #[test]
    fn running_a_script_loads_sibling_function_files() {
        let dir = temp_dir("project");
        std::fs::write(dir.join("twice.m"), "function y = twice(x)\n  y = 2 * x;\nend\n").unwrap();
        std::fs::write(dir.join("main.m"), "disp(twice(21))\n").unwrap();
        let mut a = app();
        a.open_file(&dir.join("main.m"));
        a.run_script();
        assert!(a.console.iter().any(|l| l.trim() == "42"), "{:?}", a.console);
        a.command.set("twice(5)".into());
        a.run_command();
        assert!(a.console.iter().any(|l| l.contains("10")), "{:?}", a.console);
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn long_command_scrolls_horizontally() {
        let mut a = app();
        a.focus = Focus::Command;
        a.command.set("z".repeat(150) + "END");
        let screen = render(&mut a, 80, 30);
        assert!(screen.iter().any(|l| l.contains("zEND")));
    }
}
