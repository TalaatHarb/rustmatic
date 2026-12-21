//! File tree for exploring an opened folder. Directories expand in place; hidden entries
//! (names starting with `.`) are skipped. Directories sort before files, by name.

use crate::view::View;
use std::collections::HashSet;
use std::path::{Path, PathBuf};

#[derive(Debug, Clone, PartialEq)]
pub struct Entry {
    pub path: PathBuf,
    pub name: String,
    pub depth: usize,
    pub is_dir: bool,
    pub expanded: bool,
}

pub struct FileTree {
    pub root: PathBuf,
    /// Visible entries in display order.
    pub entries: Vec<Entry>,
    pub selected: usize,
    pub view: View,
}

fn children(dir: &Path, depth: usize) -> Vec<Entry> {
    let Ok(read) = std::fs::read_dir(dir) else { return vec![] };
    let mut out: Vec<Entry> = read
        .flatten()
        .filter_map(|e| {
            let name = e.file_name().to_string_lossy().into_owned();
            if name.starts_with('.') {
                return None;
            }
            let path = e.path();
            Some(Entry { is_dir: path.is_dir(), path, name, depth, expanded: false })
        })
        .collect();
    out.sort_by(|a, b| b.is_dir.cmp(&a.is_dir).then_with(|| a.name.to_lowercase().cmp(&b.name.to_lowercase())));
    out
}

impl FileTree {
    pub fn open(root: &Path) -> std::io::Result<FileTree> {
        let root = std::path::absolute(root)?;
        if !root.is_dir() {
            return Err(std::io::Error::other(format!("{} is not a folder", root.display())));
        }
        Ok(FileTree { entries: children(&root, 0), root, selected: 0, view: View::default() })
    }

    /// Display name of the root folder.
    pub fn title(&self) -> String {
        self.root.file_name().map_or_else(|| self.root.display().to_string(), |n| n.to_string_lossy().into_owned())
    }

    pub fn selected_entry(&self) -> Option<&Entry> {
        self.entries.get(self.selected)
    }

    pub fn select(&mut self, i: usize) {
        self.selected = i.min(self.entries.len().saturating_sub(1));
    }

    pub fn move_by(&mut self, delta: isize) {
        self.select(self.selected.saturating_add_signed(delta));
    }

    /// Expands a collapsed directory or collapses an expanded one.
    pub fn toggle(&mut self, i: usize) {
        let Some(e) = self.entries.get(i) else { return };
        if !e.is_dir {
            return;
        }
        if e.expanded {
            let depth = e.depth;
            let end = self.entries[i + 1..].iter().position(|x| x.depth <= depth).map_or(self.entries.len(), |p| i + 1 + p);
            self.entries.drain(i + 1..end);
            if (i + 1..end).contains(&self.selected) {
                self.selected = i;
            } else if self.selected >= end {
                self.selected -= end - i - 1;
            }
            self.entries[i].expanded = false;
        } else {
            let kids = children(&e.path, e.depth + 1);
            let n = kids.len();
            self.entries.splice(i + 1..i + 1, kids);
            if self.selected > i {
                self.selected += n;
            }
            self.entries[i].expanded = true;
        }
    }

    /// Left arrow: collapses the selected directory, or moves to the parent directory.
    pub fn collapse_or_parent(&mut self) {
        let Some(e) = self.selected_entry() else { return };
        if e.is_dir && e.expanded {
            self.toggle(self.selected);
        } else if e.depth > 0 {
            let depth = e.depth;
            if let Some(p) = self.entries[..self.selected].iter().rposition(|x| x.depth < depth) {
                self.selected = p;
            }
        }
    }

    /// Re-reads the folder, keeping expanded directories and the selection.
    pub fn refresh(&mut self) {
        let expanded: HashSet<PathBuf> = self.entries.iter().filter(|e| e.expanded).map(|e| e.path.clone()).collect();
        let selected = self.selected_entry().map(|e| e.path.clone());
        self.entries = children(&self.root, 0);
        let mut i = 0;
        while i < self.entries.len() {
            if self.entries[i].is_dir && expanded.contains(&self.entries[i].path) {
                self.toggle(i);
            }
            i += 1;
        }
        self.selected = selected.and_then(|p| self.entries.iter().position(|e| e.path == p)).unwrap_or(0).min(self.entries.len().saturating_sub(1));
    }

    /// Expands the ancestors of `path` (if it is inside the root) and selects it.
    pub fn reveal(&mut self, path: &Path) {
        let Ok(path) = std::path::absolute(path) else { return };
        let Ok(rel) = path.strip_prefix(&self.root) else { return };
        let mut cur = self.root.clone();
        let comps: Vec<_> = rel.components().collect();
        for (k, c) in comps.iter().enumerate() {
            cur.push(c);
            let Some(i) = self.entries.iter().position(|e| e.path == cur) else { return };
            if k + 1 < comps.len() && self.entries[i].is_dir && !self.entries[i].expanded {
                self.toggle(i);
            }
            if k + 1 == comps.len() {
                self.selected = i;
            }
        }
    }

    /// One display row per entry: indentation, a disclosure marker and the name.
    pub fn row_text(e: &Entry) -> String {
        let marker = if !e.is_dir { "  " } else if e.expanded { "▾ " } else { "▸ " };
        format!("{}{marker}{}{}", "  ".repeat(e.depth), e.name, if e.is_dir { "/" } else { "" })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample() -> (PathBuf, FileTree) {
        let dir = std::env::temp_dir().join(format!("rustmatic-tree-{}-{:?}", std::process::id(), std::thread::current().id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(dir.join("lib/deep")).unwrap();
        std::fs::write(dir.join("main.m"), "x = 1").unwrap();
        std::fs::write(dir.join("B.m"), "").unwrap();
        std::fs::write(dir.join(".hidden"), "").unwrap();
        std::fs::write(dir.join("lib/f.m"), "").unwrap();
        std::fs::write(dir.join("lib/deep/g.m"), "").unwrap();
        let t = FileTree::open(&dir).unwrap();
        (dir, t)
    }

    fn names(t: &FileTree) -> Vec<String> {
        t.entries.iter().map(FileTree::row_text).collect()
    }

    #[test]
    fn lists_directories_first_and_skips_hidden() {
        let (dir, t) = sample();
        assert_eq!(names(&t), vec!["▸ lib/", "  B.m", "  main.m"]);
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn expand_collapse_and_parent_navigation() {
        let (dir, mut t) = sample();
        t.toggle(0);
        assert_eq!(names(&t), vec!["▾ lib/", "  ▸ deep/", "    f.m", "  B.m", "  main.m"]);
        t.select(2);
        t.collapse_or_parent();
        assert_eq!(t.selected, 0);
        t.collapse_or_parent();
        assert_eq!(t.entries.len(), 3);
        t.select(2);
        t.toggle(0);
        assert_eq!(t.selected, 4);
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn reveal_and_refresh_keep_state() {
        let (dir, mut t) = sample();
        t.reveal(&dir.join("lib/deep/g.m"));
        assert_eq!(t.selected_entry().unwrap().name, "g.m");
        std::fs::write(dir.join("lib/new.m"), "").unwrap();
        t.refresh();
        assert_eq!(t.selected_entry().unwrap().name, "g.m");
        assert!(t.entries.iter().any(|e| e.name == "new.m"));
        std::fs::remove_dir_all(dir).unwrap();
    }
}
