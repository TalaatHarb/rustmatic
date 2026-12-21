//! Application state and the non-drawing logic: console, running code, files, prompts,
//! selections and the clipboard. Key/mouse handling lives in `keys`, rendering in `draw`.

mod draw;
mod keys;
#[cfg(test)]
mod tests;

use crate::buffer::Buffer;
use crate::clipboard::{self, Clipboard};
use crate::input::LineInput;
use crate::tree::FileTree;
use crate::view::{self, View};
use ratatui::DefaultTerminal;
use ratatui::crossterm::event::{self, Event, KeyEventKind};
use ratatui::layout::Rect;
use rustmatic_script::{Report, Session};
use std::path::{Path, PathBuf};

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

/// A mouse selection in the command window, in (logical line, char) cells; both ends are
/// inclusive, like a terminal selection.
#[derive(Clone, Copy, Debug, PartialEq)]
struct ConsoleSel {
    anchor: (usize, usize),
    head: (usize, usize),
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
    console_sel: Option<ConsoleSel>,
    /// The pane a left-button drag started in (Editor or Command).
    drag: Option<Focus>,
    /// Whether the pointer moved since the drag started (a plain click selects nothing).
    drag_moved: bool,
    clipboard: Clipboard,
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
            console_sel: None,
            drag: None,
            drag_moved: false,
            clipboard: Clipboard::new(true),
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
            self.console_sel = self.console_sel.and_then(|s| {
                (s.anchor.0 >= extra && s.head.0 >= extra)
                    .then(|| ConsoleSel { anchor: (s.anchor.0 - extra, s.anchor.1), head: (s.head.0 - extra, s.head.1) })
            });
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

    /// The console selection as an ordered start (inclusive) and end (exclusive) position.
    fn console_sel_range(&self) -> Option<((usize, usize), (usize, usize))> {
        let s = self.console_sel?;
        let (a, b) = if s.anchor <= s.head { (s.anchor, s.head) } else { (s.head, s.anchor) };
        Some((a, (b.0, b.1 + 1)))
    }

    /// The selected console text; wrapped rows of one line join without a line break.
    fn console_selection_text(&self) -> Option<String> {
        let (a, b) = self.console_sel_range()?;
        let last = b.0.min(self.console.len().checked_sub(1)?);
        let parts: Vec<String> = (a.0..=last)
            .map(|l| {
                let chars: Vec<char> = self.console[l].chars().collect();
                let from = if l == a.0 { a.1.min(chars.len()) } else { 0 };
                let to = if l == b.0 { b.1.min(chars.len()) } else { chars.len() };
                chars[from..to.max(from)].iter().collect()
            })
            .collect();
        Some(parts.join("\n"))
    }

    /// The output printed after the most recent `>> command` echo.
    fn last_output(&self) -> Option<String> {
        let i = self.console.iter().rposition(|l| l.starts_with(">> "))?;
        let out = &self.console[i + 1..];
        (!out.is_empty()).then(|| out.join("\n"))
    }

    fn show(&mut self, echo: Option<&str>, r: Report) {
        if r.clear_console {
            self.console.clear();
            self.console_offset = 0;
            self.console_sel = None;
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

    // ---------- clipboard ----------

    fn copy_text(&mut self, text: &str) {
        let via = self.clipboard.copy(text);
        self.status = format!("copied {}{via}", clipboard::describe(text));
    }

    /// Copies the editor selection (when the editor has focus) or the command-window selection.
    fn copy(&mut self) {
        let text = if self.focus == Focus::Editor { self.editor.selected_text() } else { None };
        match text.or_else(|| self.console_selection_text()).filter(|t| !t.is_empty()) {
            Some(t) => self.copy_text(&t),
            None => self.status = "nothing selected — drag over text, or Ctrl-Y copies the last output".into(),
        }
    }

    fn copy_last_output(&mut self) {
        match self.last_output() {
            Some(t) => self.copy_text(&t),
            None => self.status = "no command output to copy".into(),
        }
    }

    fn cut(&mut self) {
        match self.editor.selected_text() {
            Some(t) => {
                self.copy_text(&t);
                self.editor.delete_selection();
                self.dirty = true;
                self.editor_follow = true;
                self.status = format!("cut {}", clipboard::describe(&t));
            }
            None => self.status = "nothing selected".into(),
        }
    }

    /// Inserts pasted text into the focused input. Pasting several lines into the command
    /// line joins them into one statement list.
    fn paste_text(&mut self, text: &str) {
        if let Some(p) = &mut self.prompt {
            p.input.insert_str(text.lines().next().unwrap_or(""));
            return;
        }
        match self.focus {
            Focus::Editor => {
                self.editor.delete_selection();
                self.editor.insert_text(text);
                self.dirty = true;
                self.editor_follow = true;
            }
            Focus::Command => {
                let mut joined = String::new();
                for line in text.lines().map(str::trim_end).filter(|l| !l.trim().is_empty()) {
                    if !joined.is_empty() {
                        joined.push_str(if joined.ends_with([';', ',']) { " " } else { ", " });
                    }
                    joined.push_str(line);
                }
                self.command.insert_str(&joined);
            }
            Focus::Tree | Focus::Workspace => self.status = "focus the editor or the command line to paste".into(),
        }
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

    // ---------- focus ----------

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
}

/// Width of the line-number gutter, including the separating space.
fn gutter_width(lines: usize) -> usize {
    lines.max(1).to_string().len().max(3) + 1
}

fn set_mouse_capture(on: bool) {
    use ratatui::crossterm::event::{DisableMouseCapture, EnableMouseCapture};
    let mut out = std::io::stdout();
    let _ = if on { ratatui::crossterm::execute!(out, EnableMouseCapture) } else { ratatui::crossterm::execute!(out, DisableMouseCapture) };
}

fn set_bracketed_paste(on: bool) {
    use ratatui::crossterm::event::{DisableBracketedPaste, EnableBracketedPaste};
    let mut out = std::io::stdout();
    let _ = if on { ratatui::crossterm::execute!(out, EnableBracketedPaste) } else { ratatui::crossterm::execute!(out, DisableBracketedPaste) };
}

fn run(terminal: &mut DefaultTerminal, mut app: App) -> std::io::Result<()> {
    while !app.quit {
        terminal.draw(|f| app.draw(f))?;
        match event::read()? {
            Event::Key(k) if k.kind == KeyEventKind::Press => app.key(k.code, k.modifiers),
            Event::Mouse(m) => app.mouse(m),
            Event::Paste(text) => app.paste_text(&text),
            _ => {}
        }
    }
    Ok(())
}

/// Runs the editor on an optional file or folder argument.
pub fn start(arg: Option<PathBuf>) -> std::io::Result<()> {
    let mut app = App::new();
    app.print("rustmatic editor — F5 runs the script, Ctrl-O opens a file, Ctrl-K a folder, Tab switches panes, Ctrl-Q quits.");
    app.print("Drag the mouse over output to copy it; Ctrl-Y copies the last command's output.");
    match arg {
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
    set_bracketed_paste(true);
    let result = run(&mut terminal, app);
    set_bracketed_paste(false);
    set_mouse_capture(false);
    ratatui::restore();
    result
}
