use super::*;
use crate::highlight::Kind;
use ratatui::Terminal;
use ratatui::backend::TestBackend;
use ratatui::crossterm::event::{KeyCode, KeyModifiers, MouseButton, MouseEvent, MouseEventKind};
use ratatui::layout::Margin;
use ratatui::style::Modifier;

fn app() -> App {
    let mut a = App::new();
    a.chdir = false;
    a.clipboard = Clipboard::new(false);
    a
}

fn draw(app: &mut App, w: u16, h: u16) -> ratatui::buffer::Buffer {
    let mut term = Terminal::new(TestBackend::new(w, h)).unwrap();
    term.draw(|f| app.draw(f)).unwrap();
    term.backend().buffer().clone()
}

fn render(app: &mut App, w: u16, h: u16) -> Vec<String> {
    let buf = draw(app, w, h);
    (0..h).map(|y| (0..w).map(|x| buf[(x, y)].symbol().to_string()).collect()).collect()
}

fn temp_dir(name: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!("rustmatic_editor_{name}_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(&d).unwrap();
    d
}

fn mouse(a: &mut App, kind: MouseEventKind, x: u16, y: u16) {
    a.mouse(MouseEvent { kind, column: x, row: y, modifiers: KeyModifiers::NONE });
}

fn drag(a: &mut App, from: (u16, u16), to: (u16, u16)) {
    mouse(a, MouseEventKind::Down(MouseButton::Left), from.0, from.1);
    mouse(a, MouseEventKind::Drag(MouseButton::Left), to.0, to.1);
    mouse(a, MouseEventKind::Up(MouseButton::Left), to.0, to.1);
}

fn ctrl(a: &mut App, c: char) {
    a.key(KeyCode::Char(c), KeyModifiers::CONTROL);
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

    a.editor_key(KeyCode::Char('!'), false, false);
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
    a.editor_key(KeyCode::PageDown, false, false);
    assert_eq!(a.editor.row, h);
    render(&mut a, 100, 40);
    assert_eq!(a.editor_view.top, 1);
    mouse(&mut a, MouseEventKind::ScrollDown, 10, 5);
    render(&mut a, 100, 40);
    assert_eq!(a.editor_view.top, 1 + WHEEL as usize);
    assert_eq!(a.editor.row, h);
    a.editor_key(KeyCode::End, true, false);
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

#[test]
fn drag_in_console_selects_highlights_and_copies() {
    let mut a = app();
    render(&mut a, 100, 40);
    a.print("alpha beta\ngamma delta");
    render(&mut a, 100, 40);
    let r = a.areas.console.inner(Margin::new(1, 1));
    drag(&mut a, (r.x + 6, r.y), (r.x + 4, r.y + 1));
    assert_eq!(a.focus, Focus::Command);
    assert_eq!(a.clipboard.internal(), "beta\ngamma");
    assert!(a.status.contains("copied 2 lines"), "{}", a.status);
    let buf = draw(&mut a, 100, 40);
    assert!(buf[(r.x + 6, r.y)].modifier.contains(Modifier::REVERSED));
    assert!(!buf[(r.x + 5, r.y)].modifier.contains(Modifier::REVERSED));
    assert!(buf[(r.x + 4, r.y + 1)].modifier.contains(Modifier::REVERSED));
    assert!(!buf[(r.x + 5, r.y + 1)].modifier.contains(Modifier::REVERSED));

    // A plain click clears the selection without copying.
    a.clipboard.copy("kept");
    mouse(&mut a, MouseEventKind::Down(MouseButton::Left), r.x + 1, r.y);
    mouse(&mut a, MouseEventKind::Up(MouseButton::Left), r.x + 1, r.y);
    assert!(a.console_sel.is_none());
    assert_eq!(a.clipboard.internal(), "kept");
}

#[test]
fn console_selection_across_wrapped_rows_joins_without_newline() {
    let mut a = app();
    render(&mut a, 60, 30);
    let line: String = (0..150).map(|i| (b'a' + (i % 26) as u8) as char).collect();
    a.print(&line);
    render(&mut a, 60, 30);
    let r = a.areas.console.inner(Margin::new(1, 1));
    let w = a.console_size.1;
    drag(&mut a, (r.x + w as u16 - 3, r.y), (r.x + 2, r.y + 1));
    let expected: String = line.chars().skip(w - 3).take(6).collect();
    assert_eq!(a.clipboard.internal(), expected);
    ctrl(&mut a, 'c');
    assert_eq!(a.clipboard.internal(), expected);
}

#[test]
fn dragging_past_the_console_edge_scrolls() {
    let mut a = app();
    render(&mut a, 100, 40);
    for i in 0..50 {
        a.print(&format!("line {i}"));
    }
    render(&mut a, 100, 40);
    let r = a.areas.console.inner(Margin::new(1, 1));
    let h = a.console_size.0;
    mouse(&mut a, MouseEventKind::Down(MouseButton::Left), r.x, r.bottom() - 1);
    mouse(&mut a, MouseEventKind::Drag(MouseButton::Left), r.x, r.y - 2);
    mouse(&mut a, MouseEventKind::Drag(MouseButton::Left), r.x, r.y - 2);
    mouse(&mut a, MouseEventKind::Up(MouseButton::Left), r.x, r.y - 2);
    assert_eq!(a.console_offset, 2);
    let first = 50 - h - 2;
    let mut expected: Vec<String> = (first..49).map(|i| format!("line {i}")).collect();
    expected.push("l".into());
    assert_eq!(a.clipboard.internal(), expected.join("\n"));
}

#[test]
fn ctrl_y_copies_the_last_command_output() {
    let mut a = app();
    ctrl(&mut a, 'y');
    assert!(a.status.contains("no command output"));
    a.print(">> first\nold");
    a.print(">> x\n1\n2");
    ctrl(&mut a, 'y');
    assert_eq!(a.clipboard.internal(), "1\n2");
}

#[test]
fn editor_selection_copy_cut_paste() {
    let mut a = app();
    a.editor = Buffer::from_text("hello world");
    for _ in 0..5 {
        a.key(KeyCode::Right, KeyModifiers::SHIFT);
    }
    ctrl(&mut a, 'c');
    assert_eq!(a.clipboard.internal(), "hello");
    ctrl(&mut a, 'x');
    assert_eq!(a.editor.lines, vec![" world"]);
    assert!(a.dirty);
    a.key(KeyCode::End, KeyModifiers::NONE);
    ctrl(&mut a, 'v');
    assert_eq!(a.editor.lines, vec![" worldhello"]);
    a.key(KeyCode::Home, KeyModifiers::SHIFT);
    a.key(KeyCode::Char('z'), KeyModifiers::NONE);
    assert_eq!(a.editor.lines, vec!["z"]);
    a.paste_text("a\nb");
    ctrl(&mut a, 'a');
    a.key(KeyCode::Backspace, KeyModifiers::NONE);
    assert_eq!(a.editor.lines, vec![""]);
}

#[test]
fn mouse_drag_selects_in_editor() {
    let mut a = app();
    a.editor = Buffer::from_text("hello\nworld");
    render(&mut a, 100, 40);
    let r = a.areas.editor.inner(Margin::new(1, 1));
    let x0 = r.x + gutter_width(2) as u16;
    drag(&mut a, (x0 + 1, r.y), (x0 + 2, r.y + 1));
    assert_eq!(a.editor.selected_text().as_deref(), Some("ello\nwo"));
    let buf = draw(&mut a, 100, 40);
    assert!(buf[(x0 + 1, r.y)].modifier.contains(Modifier::REVERSED));
    assert!(!buf[(x0, r.y)].modifier.contains(Modifier::REVERSED));
    // A click without dragging leaves no selection.
    drag(&mut a, (x0, r.y), (x0, r.y));
    assert_eq!(a.editor.selection(), None);
}

#[test]
fn pasting_into_the_command_line_joins_lines() {
    let mut a = app();
    a.focus = Focus::Command;
    a.paste_text("x = 1\ny = 2;\n\nz\n");
    assert_eq!(a.command.text, "x = 1, y = 2; z");
}

#[test]
fn editor_and_console_are_syntax_highlighted() {
    let mut a = app();
    a.editor = Buffer::from_text("if x\n  s = 'a'; % c\nend");
    a.print("error: boom");
    let buf = draw(&mut a, 100, 40);
    let r = a.areas.editor.inner(Margin::new(1, 1));
    let x0 = r.x + gutter_width(3) as u16;
    assert_eq!(buf[(x0, r.y)].symbol(), "i");
    assert_eq!(buf[(x0, r.y)].style().fg, Kind::Keyword.style().fg);
    assert!(buf[(x0, r.y)].modifier.contains(Modifier::BOLD));
    assert_eq!(buf[(x0 + 6, r.y + 1)].style().fg, Kind::Str.style().fg);
    assert_eq!(buf[(x0 + 11, r.y + 1)].symbol(), "%");
    assert_eq!(buf[(x0 + 11, r.y + 1)].style().fg, Kind::Comment.style().fg);
    let c = a.areas.console.inner(Margin::new(1, 1));
    assert_eq!(buf[(c.x, c.y)].style().fg, Some(ratatui::style::Color::LightRed));
}
