// Mirrors project files into the WASI shim's in-memory filesystem and detects the files a
// script created, changed or deleted.
import { Directory, File, type Inode } from '@bjorn3/browser_wasi_shim';
import type { FileChanges } from '../project/vfs';

/** Root entries owned by the runtime rather than the project (never synced back). */
export const RUNTIME_DIRS = new Set(['tmp']);

export type Snapshot = Map<string, Uint8Array>;

const encoder = new TextEncoder();

function setParent(child: Inode, parent: Directory) {
  // `parent` is private in the shim's typings but is what `..` resolves to.
  if (child instanceof Directory) (child as unknown as { parent: Directory }).parent = parent;
}

/**
 * Replaces the project part of `root` with `files` (keeping runtime directories such as
 * `tmp`) and returns a snapshot of the data that was written.
 */
export function populate(root: Directory, files: Record<string, string>): Snapshot {
  for (const name of [...root.contents.keys()]) {
    if (!RUNTIME_DIRS.has(name)) root.contents.delete(name);
  }
  for (const name of RUNTIME_DIRS) {
    if (!(root.contents.get(name) instanceof Directory)) {
      const dir = new Directory(new Map());
      setParent(dir, root);
      root.contents.set(name, dir);
    }
  }
  const snapshot: Snapshot = new Map();
  for (const [path, text] of Object.entries(files)) {
    const parts = path.split('/');
    if (RUNTIME_DIRS.has(parts[0])) continue;
    let dir = root;
    for (const part of parts.slice(0, -1)) {
      let next = dir.contents.get(part);
      if (!(next instanceof Directory)) {
        next = new Directory(new Map());
        setParent(next, dir);
        dir.contents.set(part, next);
      }
      dir = next as Directory;
    }
    const data = encoder.encode(text);
    dir.contents.set(parts[parts.length - 1], new File(data));
    // Copy: the shim may write into the file's buffer in place.
    snapshot.set(path, data.slice());
  }
  return snapshot;
}

/** Every file below `dir` as `path -> data`, skipping runtime directories at the root. */
export function listFiles(dir: Directory, prefix = ''): Map<string, Uint8Array> {
  const out = new Map<string, Uint8Array>();
  for (const [name, entry] of dir.contents) {
    const path = prefix ? `${prefix}/${name}` : name;
    if (!prefix && RUNTIME_DIRS.has(name)) continue;
    if (entry instanceof File) out.set(path, entry.data);
    else if (entry instanceof Directory) for (const [p, d] of listFiles(entry, path)) out.set(p, d);
  }
  return out;
}

function sameBytes(a: Uint8Array, b: Uint8Array): boolean {
  if (a.length !== b.length) return false;
  for (let i = 0; i < a.length; i++) if (a[i] !== b[i]) return false;
  return true;
}

/**
 * Files created or modified since `populate` (decoded as UTF-8 text; binary files are
 * reported in `skipped`) and the project files that were deleted.
 */
export function collectChanges(root: Directory, snapshot: Snapshot): FileChanges & { skipped: string[] } {
  const now = listFiles(root);
  const written: Record<string, string> = {};
  const skipped: string[] = [];
  const strict = new TextDecoder('utf-8', { fatal: true });
  for (const [path, data] of now) {
    const before = snapshot.get(path);
    if (before && sameBytes(before, data)) continue;
    try {
      written[path] = strict.decode(data);
    } catch {
      skipped.push(path);
    }
  }
  const deleted = [...snapshot.keys()].filter((p) => !now.has(p));
  return { written, deleted, skipped };
}
