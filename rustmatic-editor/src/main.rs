//! A small terminal editor in the spirit of the Octave GUI: file browser, syntax-highlighted
//! script editor, command window and workspace.
//!
//! Usage: `rustmatic-editor [file.m | folder]`.
//!
//! Global keys: F5/Ctrl-R run the script, Ctrl-S save, Ctrl-O open file, Ctrl-K open folder,
//! Ctrl-T export Rust, Ctrl-Shift-T export a Cargo project, Ctrl-Space cycle completions
//! (Enter accepts), Esc cancels an input request,
//! Ctrl-B show/hide the file tree, Tab/Shift-Tab cycle focus, Ctrl-C (or Ctrl-Shift-C) copy
//! the selection, Ctrl-V paste, Ctrl-Y copy the output of the last command, F12 toggle mouse
//! capture (turn it off to select text with the terminal), Ctrl-Q quit.
//!
//! Per pane: the editor selects with Shift+arrows/Home/End/PgUp/PgDn, mouse drag or
//! Shift-click, selects all with Ctrl-A, cuts with Ctrl-X (typing, Backspace and Delete
//! replace the selection; Esc clears it), pages with PageUp/PageDown and jumps with
//! Ctrl-Home/Ctrl-End; the command line browses history with Up/Down and scrolls the output
//! with PageUp/PageDown, Shift-Up/Shift-Down and Ctrl-Home/Ctrl-End; dragging over the
//! command window selects text (scrolling when dragged past its edge) and copies it on
//! release, Esc clears the selection; the file tree moves with the arrows, opens with
//! Enter/Right, collapses with Left and refreshes with `r`. The mouse wheel scrolls the pane
//! under the pointer and a click focuses it. Terminal pastes (bracketed paste) go to the
//! focused editor or command line; multi-line pastes into the command line are joined with
//! commas.
//!
//! Copies go to an internal clipboard and the system clipboard (`arboard`), falling back
//! to the OSC 52 terminal escape when no system clipboard is reachable (e.g. over SSH).

mod app;
mod buffer;
mod clipboard;
mod highlight;
mod input;
mod tree;
mod view;

fn main() -> std::io::Result<()> {
    app::start(std::env::args().nth(1).map(std::path::PathBuf::from))
}