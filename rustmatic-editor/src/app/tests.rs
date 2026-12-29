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
    let d = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("target")
        .join(format!("editor_test_{name}_{}", std::process::id()));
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

fn wait_until(a: &mut App, ready: impl Fn(&App) -> bool) {
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(10);
    while !ready(a) {
        a.poll_session();
        assert!(
            std::time::Instant::now() < deadline,
            "timed out: {}",
            a.status
        );
        std::thread::sleep(std::time::Duration::from_millis(5));
    }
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
    wait_until(&mut a, |a| a.running.is_none());
    assert!(a.console.iter().any(|l| l.trim() == "42"), "{:?}", a.console);
    a.command.set("twice(5)".into());
    a.run_command();
    wait_until(&mut a, |a| a.running.is_none());
    assert!(a.console.iter().any(|l| l.contains("10")), "{:?}", a.console);
    std::fs::remove_dir_all(&dir).unwrap();
}

#[test]
fn async_input_prompts_and_preserves_session_without_replay() {
    let mut a = app();
    a.command
        .set("x = 1; v = input('value? '); x = x + v;".into());
    a.run_command();
    wait_until(&mut a, |a| a.input_reply.is_some());
    assert!(a.console.join("\n").contains("value?"));
    a.command.set("4".into());
    a.run_command();
    wait_until(&mut a, |a| a.running.is_none());
    assert_eq!(
        a.workspace
            .iter()
            .find(|(n, _, _)| n == "x")
            .unwrap()
            .2
            .trim(),
        "5"
    );
    assert_eq!(a.console.join("\n").matches("value?").count(), 2); // command echo and prompt
}

#[test]
fn cancelling_input_unblocks_worker_and_keeps_app_responsive() {
    let mut a = app();
    a.command.set("x = input('number? ');".into());
    a.run_command();
    wait_until(&mut a, |a| a.input_reply.is_some());
    a.key(KeyCode::Esc, KeyModifiers::NONE);
    wait_until(&mut a, |a| a.running.is_none());
    a.command.set("y = 7;".into());
    a.run_command();
    wait_until(&mut a, |a| a.running.is_none());
    assert!(a.workspace.iter().any(|(n, _, _)| n == "y"));
}

#[test]
fn pasted_input_preserves_spaces_and_empty_first_line() {
    let mut a = app();
    a.command.set("x = input('first: ', 's'); y = input('second: ', 's'); disp(['<' x '>']); disp(['<' y '>']);".into());
    a.run_command();
    wait_until(&mut a, |a| a.input_reply.is_some());
    a.paste_text("  spaced  \r\nignored");
    assert_eq!(a.command.text, "  spaced  ");
    a.run_command();
    wait_until(&mut a, |a| a.input_reply.is_some());
    a.paste_text("\nignored");
    assert_eq!(a.command.text, "");
    a.run_command();
    wait_until(&mut a, |a| a.running.is_none());
    let output = a.console.join("\n");
    assert!(output.contains("<  spaced  >"), "{output}");
    assert!(output.contains("<>"), "{output}");
}

#[test]
fn completion_cycles_and_accepts_without_changing_tab_focus() {
    let mut a = app();
    a.editor = Buffer::from_text("function y = zcustom(x)\ny=x;\nend\nzcu");
    a.editor.goto(3, 3);
    a.key(KeyCode::Char(' '), KeyModifiers::CONTROL);
    assert!(a.status.contains("zcustom"));
    a.key(KeyCode::Enter, KeyModifiers::NONE);
    assert_eq!(a.editor.lines[3], "zcustom");
    a.focus = Focus::Command;
    a.workspace
        .push(("zvalue".into(), String::new(), String::new()));
    a.command.set("zv".into());
    a.key(KeyCode::Char(' '), KeyModifiers::CONTROL);
    a.key(KeyCode::Enter, KeyModifiers::NONE);
    assert_eq!(a.command.text, "zvalue");
    a.key(KeyCode::Tab, KeyModifiers::NONE);
    assert_eq!(a.focus, Focus::Workspace);
}

#[test]
fn completion_replaces_identifier_at_cursor_and_cycles() {
    let mut a = app();
    a.focus = Focus::Command;
    a.workspace
        .push(("zzzalpha".into(), String::new(), String::new()));
    a.workspace
        .push(("zzzbeta".into(), String::new(), String::new()));
    a.command.set("zzzold + 1".into());
    a.command.cursor = 3;
    a.key(KeyCode::Char(' '), KeyModifiers::CONTROL);
    assert!(a.status.contains("zzzalpha"));
    a.key(KeyCode::Char(' '), KeyModifiers::CONTROL);
    assert!(a.status.contains("zzzbeta"));
    a.key(KeyCode::Enter, KeyModifiers::NONE);
    assert_eq!(a.command.text, "zzzbeta + 1");
}

#[test]
fn completion_is_discarded_on_mouse_paste_and_external_cursor_changes() {
    let mut a = app();
    a.editor = Buffer::from_text("pri\nkeep");
    a.editor.goto(0, 3);
    render(&mut a, 100, 40);
    a.key(KeyCode::Char(' '), KeyModifiers::CONTROL);
    assert!(a.completion.is_some());
    let r = a.areas.editor.inner(Margin::new(1, 1));
    mouse(&mut a, MouseEventKind::Down(MouseButton::Left), r.x + 4, r.y + 1);
    assert!(a.completion.is_none());
    a.key(KeyCode::Enter, KeyModifiers::NONE);
    assert_eq!(a.editor.lines, ["pri", "", "keep"]);

    a.editor.goto(0, 3);
    a.key(KeyCode::Char(' '), KeyModifiers::CONTROL);
    a.paste_text("x");
    assert!(a.completion.is_none());
    assert_eq!(a.editor.lines[0], "prix");

    a.editor = Buffer::from_text("pri\nkeep");
    a.editor.goto(0, 3);
    a.key(KeyCode::Char(' '), KeyModifiers::CONTROL);
    a.editor.goto(1, 0);
    a.key(KeyCode::Enter, KeyModifiers::NONE);
    assert_eq!(a.editor.lines, ["pri", "", "keep"]);
}

#[test]
fn input_enter_submits_from_other_panes_and_restores_suspended_prompt() {
    let mut a = app();
    a.editor = Buffer::from_text("x = input('value? ');");
    a.run_script();
    a.start_prompt(PromptKind::OpenFile);
    a.prompt.as_mut().unwrap().input.set("draft path".into());
    wait_until(&mut a, |a| a.input_reply.is_some());
    assert!(a.prompt.is_none());
    a.command.set("12".into());
    a.key(KeyCode::Tab, KeyModifiers::NONE);
    assert_eq!(a.focus, Focus::Workspace);
    a.key(KeyCode::Enter, KeyModifiers::NONE);
    assert!(a.input_reply.is_none());
    assert_eq!(a.prompt.as_ref().unwrap().input.text, "draft path");
    wait_until(&mut a, |a| a.running.is_none());
    assert!(a.workspace.iter().any(|(n, _, _)| n == "x"));
}

#[test]
fn project_source_errors_are_visible_and_do_not_export() {
    let dir = temp_dir("source_error");
    let mut a = app();
    a.path = dir.join("missing").join("main.m");
    let source = dir.join("out.rs");
    let project = dir.join("project");
    a.export(&source, false);
    assert!(a.status.contains("export failed"));
    assert!(!source.exists());
    a.export(&project, true);
    assert!(a.status.contains("export failed"));
    assert!(!project.exists());
    a.run_script();
    assert!(a.status.contains("run failed"));
    assert!(a.running.is_none());
    std::fs::remove_dir_all(dir).unwrap();
}

#[test]
fn input_request_preserves_unsubmitted_command() {
    let mut a = app();
    a.editor = Buffer::from_text("x = input('value? ');");
    a.command.set("saved draft".into());
    a.run_script();
    wait_until(&mut a, |a| a.input_reply.is_some());
    assert!(a.command.text.is_empty());
    a.command.set("12".into());
    a.run_command();
    assert_eq!(a.command.text, "saved draft");
    wait_until(&mut a, |a| a.running.is_none());
}

#[test]
fn export_preserves_existing_files_until_explicit_confirmation() {
    let dir = temp_dir("export");
    let mut a = app();
    a.editor = Buffer::from_text("disp(42)");
    let output = dir.join("main.rs");
    std::fs::write(&output, "original").unwrap();
    a.export(&output, false);
    assert_eq!(std::fs::read_to_string(&output).unwrap(), "original");
    a.export(&output, false);
    assert!(
        std::fs::read_to_string(&output)
            .unwrap()
            .contains("Generated by")
    );
    let project = dir.join("project");
    a.export(&project, true);
    assert!(project.join("Cargo.toml").exists(), "{}", a.status);
    std::fs::write(project.join("Cargo.toml"), "original").unwrap();
    a.export(&project, true);
    assert_eq!(
        std::fs::read_to_string(project.join("Cargo.toml")).unwrap(),
        "original"
    );
    assert!(a.status.contains("failed"));
    std::fs::remove_dir_all(dir).unwrap();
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
