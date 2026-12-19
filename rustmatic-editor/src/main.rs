//! A small terminal editor in the spirit of the Octave GUI: script editor, command window and workspace.
//!
//! Keys: F5/Ctrl-R run the script, Ctrl-S save, Tab switch focus (editor / command line), Ctrl-Q quit.

mod buffer;

use buffer::Buffer;
use ratatui::crossterm::event::{self, Event, KeyCode, KeyEventKind, KeyModifiers};
use ratatui::layout::{Constraint, Layout, Position};
use ratatui::style::{Color, Modifier, Style};
use ratatui::text::Line;
use ratatui::widgets::{Block, Borders, List, ListItem, Paragraph};
use ratatui::{DefaultTerminal, Frame};
use rustmatic_script::{Report, Session};
use std::path::PathBuf;

#[derive(PartialEq, Clone, Copy)]
enum Focus {
    Editor,
    Command,
}

struct App {
    path: PathBuf,
    editor: Buffer,
    command: String,
    focus: Focus,
    console: Vec<String>,
    workspace: Vec<(String, String)>,
    status: String,
    session: Session,
    scroll: usize,
    dirty: bool,
    quit: bool,
}

impl App {
    fn new(path: PathBuf) -> Self {
        let text = std::fs::read_to_string(&path).unwrap_or_default();
        App {
            editor: Buffer::from_text(&text),
            path,
            command: String::new(),
            focus: Focus::Editor,
            console: vec!["rustmatic editor — F5 runs the script, Tab switches to the command line, Ctrl-Q quits.".into()],
            workspace: vec![],
            status: String::new(),
            session: Session::new(),
            scroll: 0,
            dirty: false,
            quit: false,
        }
    }

    fn show(&mut self, echo: Option<&str>, r: Report) {
        if let Some(cmd) = echo {
            self.console.push(format!(">> {cmd}"));
        }
        self.console.extend(r.output.lines().map(str::to_string));
        if let Some(e) = r.error {
            self.console.push(format!("error: {e}"));
        }
        for f in r.figures {
            self.console.push(format!("figure saved to {f}"));
        }
        self.workspace = r.workspace;
        self.quit |= r.exit_requested;
    }

    fn run_script(&mut self) {
        let report = self.session.exec(&self.editor.text());
        self.console.push(format!(">> run {}", self.path.display()));
        self.show(None, report);
        self.status = "script executed".into();
    }

    fn save(&mut self) {
        self.status = match std::fs::write(&self.path, self.editor.text()) {
            Ok(()) => {
                self.dirty = false;
                format!("saved {}", self.path.display())
            }
            Err(e) => format!("save failed: {e}"),
        };
    }

    fn key(&mut self, code: KeyCode, mods: KeyModifiers) {
        let ctrl = mods.contains(KeyModifiers::CONTROL);
        match (code, ctrl) {
            (KeyCode::Char('q'), true) => self.quit = true,
            (KeyCode::Char('s'), true) => self.save(),
            (KeyCode::F(5), _) | (KeyCode::Char('r'), true) => self.run_script(),
            (KeyCode::Tab, _) | (KeyCode::BackTab, _) => {
                self.focus = if self.focus == Focus::Editor { Focus::Command } else { Focus::Editor };
            }
            (KeyCode::PageUp, _) => self.scroll = self.scroll.saturating_add(5),
            (KeyCode::PageDown, _) => self.scroll = self.scroll.saturating_sub(5),
            _ if self.focus == Focus::Editor => {
                self.dirty = true;
                match code {
                    KeyCode::Char(c) if !ctrl => self.editor.insert_char(c),
                    KeyCode::Enter => self.editor.newline(),
                    KeyCode::Backspace => self.editor.backspace(),
                    KeyCode::Delete => self.editor.delete(),
                    KeyCode::Left => { self.editor.left(); self.dirty = false }
                    KeyCode::Right => { self.editor.right(); self.dirty = false }
                    KeyCode::Up => { self.editor.up(); self.dirty = false }
                    KeyCode::Down => { self.editor.down(); self.dirty = false }
                    KeyCode::Home => { self.editor.home(); self.dirty = false }
                    KeyCode::End => { self.editor.end(); self.dirty = false }
                    _ => self.dirty = false,
                }
            }
            _ => match code {
                KeyCode::Char(c) if !ctrl => self.command.push(c),
                KeyCode::Backspace => { self.command.pop(); }
                KeyCode::Enter => {
                    let cmd = std::mem::take(&mut self.command);
                    if !cmd.trim().is_empty() {
                        self.scroll = 0;
                        let report = self.session.exec(&cmd);
                        self.show(Some(&cmd), report);
                    }
                }
                _ => {}
            },
        }
    }

    fn draw(&self, f: &mut Frame) {
        let [top, console, cmd, status] = Layout::vertical([
            Constraint::Percentage(55),
            Constraint::Fill(1),
            Constraint::Length(3),
            Constraint::Length(1),
        ])
        .areas(f.area());
        let [editor_area, ws_area] = Layout::horizontal([Constraint::Fill(1), Constraint::Length(28)]).areas(top);

        let title = format!(" {}{} ", self.path.display(), if self.dirty { " *" } else { "" });
        let focus_style = |focused: bool| if focused { Style::default().fg(Color::Cyan) } else { Style::default() };
        let block = Block::default().borders(Borders::ALL).title(title).border_style(focus_style(self.focus == Focus::Editor));
        let inner = block.inner(editor_area);
        let first = self.editor.row.saturating_sub(inner.height.saturating_sub(1) as usize);
        let lines: Vec<Line> = self
            .editor
            .lines
            .iter()
            .enumerate()
            .skip(first)
            .take(inner.height as usize)
            .map(|(i, l)| Line::from(format!("{:>3} {l}", i + 1)))
            .collect();
        f.render_widget(Paragraph::new(lines).block(block), editor_area);

        let ws: Vec<ListItem> = self.workspace.iter().map(|(n, d)| ListItem::new(format!("{n}  {d}"))).collect();
        f.render_widget(List::new(ws).block(Block::default().borders(Borders::ALL).title(" Workspace ")), ws_area);

        let block = Block::default().borders(Borders::ALL).title(" Command Window ");
        let height = block.inner(console).height as usize;
        let end = self.console.len().saturating_sub(self.scroll);
        let start = end.saturating_sub(height);
        let text: Vec<Line> = self.console[start..end].iter().map(|l| Line::from(l.as_str())).collect();
        f.render_widget(Paragraph::new(text).block(block), console);

        let block = Block::default().borders(Borders::ALL).title(" >> ").border_style(focus_style(self.focus == Focus::Command));
        f.render_widget(Paragraph::new(self.command.as_str()).block(block), cmd);
        f.render_widget(
            Paragraph::new(format!(" {}  | F5 run  Ctrl-S save  Tab focus  Ctrl-Q quit", self.status)).style(Style::default().add_modifier(Modifier::REVERSED)),
            status,
        );

        match self.focus {
            Focus::Editor => {
                let row = self.editor.row - first;
                f.set_cursor_position(Position::new(inner.x + 4 + self.editor.col as u16, inner.y + row as u16));
            }
            Focus::Command => f.set_cursor_position(Position::new(cmd.x + 1 + self.command.chars().count() as u16, cmd.y + 1)),
        }
    }
}

fn run(terminal: &mut DefaultTerminal, mut app: App) -> std::io::Result<()> {
    while !app.quit {
        terminal.draw(|f| app.draw(f))?;
        if let Event::Key(k) = event::read()? {
            if k.kind == KeyEventKind::Press {
                app.key(k.code, k.modifiers);
            }
        }
    }
    Ok(())
}

fn main() -> std::io::Result<()> {
    let path = std::env::args().nth(1).map_or_else(|| PathBuf::from("untitled.m"), PathBuf::from);
    let app = App::new(path);
    let mut terminal = ratatui::init();
    let result = run(&mut terminal, app);
    ratatui::restore();
    result
}
