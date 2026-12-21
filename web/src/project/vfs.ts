// Virtual project: a flat map of slash-separated paths to text contents plus explicit
// (possibly empty) folders. All helpers are pure and return new objects.

export interface Project {
  files: Record<string, string>;
  folders: string[];
}

export interface TreeNode {
  name: string;
  path: string;
  type: 'file' | 'folder';
  children: TreeNode[];
}

export interface FileChanges {
  written: Record<string, string>;
  deleted: string[];
}

/** Normalizes a user path to `a/b/c.m` form; throws on empty names or `..` segments. */
export function normalizePath(p: string): string {
  const parts = p
    .replace(/\\/g, '/')
    .split('/')
    .map((s) => s.trim())
    .filter((s) => s !== '' && s !== '.');
  if (parts.length === 0) throw new Error('empty path');
  if (parts.some((s) => s === '..')) throw new Error('".." is not allowed in paths');
  return parts.join('/');
}

export function dirname(path: string): string {
  const i = path.lastIndexOf('/');
  return i < 0 ? '' : path.slice(0, i);
}

export function basename(path: string): string {
  return path.slice(path.lastIndexOf('/') + 1);
}

export function joinPath(dir: string, name: string): string {
  return dir ? `${dir}/${name}` : name;
}

export function isUnder(path: string, folder: string): boolean {
  return path === folder || path.startsWith(`${folder}/`);
}

/** Every folder of the project: explicit ones and the parents of every file and folder. */
export function allFolders(project: Project): string[] {
  const set = new Set<string>();
  const addParents = (p: string) => {
    for (let d = dirname(p); d; d = dirname(d)) set.add(d);
  };
  for (const f of project.folders) {
    set.add(f);
    addParents(f);
  }
  for (const f of Object.keys(project.files)) addParents(f);
  return [...set].sort();
}

export function exists(project: Project, path: string): boolean {
  return path in project.files || allFolders(project).includes(path);
}

function sortNodes(nodes: TreeNode[]): TreeNode[] {
  nodes.sort((a, b) => (a.type === b.type ? a.name.localeCompare(b.name) : a.type === 'folder' ? -1 : 1));
  for (const n of nodes) sortNodes(n.children);
  return nodes;
}

/** The project as a sorted tree (folders first). */
export function buildTree(project: Project): TreeNode[] {
  const root: TreeNode = { name: '', path: '', type: 'folder', children: [] };
  const folders = new Map<string, TreeNode>([['', root]]);
  const folderNode = (path: string): TreeNode => {
    let node = folders.get(path);
    if (!node) {
      node = { name: basename(path), path, type: 'folder', children: [] };
      folders.set(path, node);
      folderNode(dirname(path)).children.push(node);
    }
    return node;
  };
  for (const f of allFolders(project)) folderNode(f);
  for (const f of Object.keys(project.files)) {
    folderNode(dirname(f)).children.push({ name: basename(f), path: f, type: 'file', children: [] });
  }
  return sortNodes(root.children);
}

export function createFile(project: Project, path: string, content = ''): Project {
  const p = normalizePath(path);
  if (exists(project, p)) throw new Error(`${p} already exists`);
  return { ...project, files: { ...project.files, [p]: content } };
}

export function createFolder(project: Project, path: string): Project {
  const p = normalizePath(path);
  if (exists(project, p)) throw new Error(`${p} already exists`);
  return { ...project, folders: [...project.folders, p] };
}

export function writeFile(project: Project, path: string, content: string): Project {
  return { ...project, files: { ...project.files, [normalizePath(path)]: content } };
}

/** Moves a file or a folder (with everything below it). Returns the project and a path map. */
export function renameEntry(project: Project, from: string, to: string): { project: Project; moved: Map<string, string> } {
  const src = normalizePath(from);
  const dst = normalizePath(to);
  const moved = new Map<string, string>();
  if (src === dst) return { project, moved };
  if (exists(project, dst)) throw new Error(`${dst} already exists`);
  if (isUnder(dst, src)) throw new Error('cannot move a folder into itself');
  const remap = (p: string) => (isUnder(p, src) ? dst + p.slice(src.length) : p);
  const files: Record<string, string> = {};
  for (const [p, text] of Object.entries(project.files)) {
    const np = remap(p);
    if (np !== p) moved.set(p, np);
    files[np] = text;
  }
  if (!(src in project.files) && moved.size === 0 && !allFolders(project).includes(src)) {
    throw new Error(`${src} does not exist`);
  }
  const folders = project.folders.map(remap);
  if (!(src in project.files) && !folders.includes(dst)) folders.push(dst);
  return { project: { files, folders }, moved };
}

export function deleteEntry(project: Project, path: string): Project {
  const p = normalizePath(path);
  const files = Object.fromEntries(Object.entries(project.files).filter(([f]) => !isUnder(f, p)));
  return { files, folders: project.folders.filter((f) => !isUnder(f, p)) };
}

export function applyFileChanges(project: Project, changes: FileChanges): Project {
  const files = { ...project.files, ...changes.written };
  for (const d of changes.deleted) delete files[d];
  return { ...project, files };
}

/** A path like `dir/name.m` that does not exist yet (`name_1.m`, `name_2.m`, ...). */
export function uniquePath(project: Project, path: string): string {
  const p = normalizePath(path);
  if (!exists(project, p)) return p;
  const dir = dirname(p);
  const base = basename(p);
  const dot = base.lastIndexOf('.');
  const [stem, ext] = dot > 0 ? [base.slice(0, dot), base.slice(dot)] : [base, ''];
  for (let i = 1; ; i++) {
    const candidate = joinPath(dir, `${stem}_${i}${ext}`);
    if (!exists(project, candidate)) return candidate;
  }
}

/** Whether the first code line (skipping blanks and comments) starts with `function`. */
export function isFunctionFile(text: string): boolean {
  for (const raw of text.split('\n')) {
    const line = raw.trim();
    if (line === '' || line.startsWith('%') || line.startsWith('#')) continue;
    return line.startsWith('function');
  }
  return false;
}

/**
 * The function files next to `main` (every other `.m` file in its folder whose first code
 * line starts with `function`), concatenated in name order — like `rustmatic-script run`.
 */
export function projectFunctions(files: Record<string, string>, main: string): string {
  const dir = dirname(main);
  return Object.keys(files)
    .filter((p) => p !== main && dirname(p) === dir && p.endsWith('.m'))
    .sort()
    .filter((p) => isFunctionFile(files[p]))
    .map((p) => `${files[p]}\n`)
    .join('');
}
