import { strToU8, unzipSync, zipSync, type Zippable } from 'fflate';
import { normalizePath, type Project } from './vfs';

/** The project's files as a zip archive (empty folders included). */
export function projectToZip(project: Project): Uint8Array {
  const tree: Zippable = {};
  for (const f of project.folders) tree[`${f}/`] = new Uint8Array(0);
  for (const [path, text] of Object.entries(project.files)) tree[path] = strToU8(text);
  return zipSync(tree, { level: 6 });
}

/** Assets retain their VFS paths; generated Cargo files always win collisions. */
export function rustProjectToZip(generated: [string, string][], assets: Record<string, string>): Uint8Array {
  const tree: Zippable = {};
  for (const [path, text] of Object.entries(assets)) {
    const safe = normalizePath(path);
    if (safe === 'Cargo.toml' || safe === 'Cargo.lock' || safe === 'src' || safe.startsWith('src/') || safe === '.cargo' || safe.startsWith('.cargo/') || safe === 'target' || safe.startsWith('target/')) continue;
    tree[safe] = strToU8(text);
  }
  for (const [path, text] of generated) tree[normalizePath(path)] = strToU8(text);
  return zipSync(tree, { level: 6 });
}

/** Decodes bytes as UTF-8 text, or null for binary content. */
export function decodeText(bytes: Uint8Array): string | null {
  if (bytes.includes(0)) return null;
  try {
    return new TextDecoder('utf-8', { fatal: true }).decode(bytes);
  } catch {
    return null;
  }
}

/** Text files of a zip archive; binary entries are listed in `skipped`. */
export function filesFromZip(bytes: Uint8Array): { files: Record<string, string>; folders: string[]; skipped: string[] } {
  const entries = unzipSync(bytes);
  const files: Record<string, string> = {};
  const folders: string[] = [];
  const skipped: string[] = [];
  for (const [name, data] of Object.entries(entries)) {
    if (name.startsWith('__MACOSX/')) continue;
    let path: string;
    try {
      path = normalizePath(name);
    } catch {
      continue;
    }
    if (name.endsWith('/')) {
      folders.push(path);
      continue;
    }
    const text = decodeText(data);
    if (text === null) skipped.push(path);
    else files[path] = text;
  }
  return { files, folders, skipped };
}
