import { describe, expect, it } from 'vitest';
import {
  applyFileChanges,
  buildTree,
  createFile,
  createFolder,
  deleteEntry,
  normalizePath,
  projectFunctions,
  renameEntry,
  uniquePath,
  type Project,
} from './vfs';

const project: Project = {
  files: {
    'main.m': 'x = 1',
    'stats/main.m': 'm = mean_std(1)',
    'stats/mean_std.m': '% helper\nfunction m = mean_std(x)\n  m = x;\nend',
    'stats/script.m': 'disp(1)',
    'stats/b_fn.m': 'function b()\nend',
    'stats/deep/c.m': 'function c()\nend',
  },
  folders: ['empty'],
};

describe('vfs', () => {
  it('normalizes paths', () => {
    expect(normalizePath(' /a\\b//./c.m ')).toBe('a/b/c.m');
    expect(() => normalizePath('a/../b')).toThrow();
    expect(() => normalizePath('/')).toThrow();
  });

  it('builds a sorted tree with folders first', () => {
    const tree = buildTree(project);
    expect(tree.map((n) => n.name)).toEqual(['empty', 'stats', 'main.m']);
    const stats = tree[1];
    expect(stats.children.map((n) => n.path)).toEqual(['stats/deep', 'stats/b_fn.m', 'stats/main.m', 'stats/mean_std.m', 'stats/script.m']);
  });

  it('creates files and folders, refusing duplicates', () => {
    const p = createFolder(createFile(project, 'new/x.m', 'a'), 'other');
    expect(p.files['new/x.m']).toBe('a');
    expect(p.folders).toContain('other');
    expect(() => createFile(project, 'main.m')).toThrow(/exists/);
    expect(() => createFolder(project, 'stats')).toThrow(/exists/);
  });

  it('renames folders with their contents', () => {
    const { project: p, moved } = renameEntry(project, 'stats', 'lib/stats2');
    expect(Object.keys(p.files).sort()).toEqual(['lib/stats2/b_fn.m', 'lib/stats2/deep/c.m', 'lib/stats2/main.m', 'lib/stats2/mean_std.m', 'lib/stats2/script.m', 'main.m']);
    expect(moved.get('stats/main.m')).toBe('lib/stats2/main.m');
    expect(() => renameEntry(project, 'stats', 'stats/inner')).toThrow();
    expect(() => renameEntry(project, 'main.m', 'stats/main.m')).toThrow(/exists/);
    expect(renameEntry(project, 'empty', 'full').project.folders).toEqual(['full']);
  });

  it('deletes folders recursively', () => {
    const p = deleteEntry(project, 'stats');
    expect(Object.keys(p.files)).toEqual(['main.m']);
  });

  it('applies script file changes', () => {
    const p = applyFileChanges(project, { written: { 'out.csv': '1,2', 'main.m': 'y' }, deleted: ['stats/script.m'] });
    expect(p.files['out.csv']).toBe('1,2');
    expect(p.files['main.m']).toBe('y');
    expect(p.files['stats/script.m']).toBeUndefined();
  });

  it('finds unique names', () => {
    expect(uniquePath(project, 'main.m')).toBe('main_1.m');
    expect(uniquePath(project, 'fresh.m')).toBe('fresh.m');
  });

  it('collects sibling function files like rustmatic-script run', () => {
    const src = projectFunctions(project.files, 'stats/main.m');
    expect(src).toBe('function b()\nend\n% helper\nfunction m = mean_std(x)\n  m = x;\nend\n');
    expect(projectFunctions(project.files, 'main.m')).toBe('');
  });
});
