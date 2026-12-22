import { Directory, File } from '@bjorn3/browser_wasi_shim';
import { describe, expect, it } from 'vitest';
import { collectChanges, listFiles, populate } from './fsmirror';

describe('fsmirror', () => {
  it('mirrors files into directories and keeps tmp', () => {
    const root = new Directory(new Map());
    populate(root, { 'a.m': 'x', 'lib/b.m': 'y' });
    expect(root.contents.get('tmp')).toBeInstanceOf(Directory);
    expect([...listFiles(root).keys()].sort()).toEqual(['a.m', 'lib/b.m']);

    const tmp = root.contents.get('tmp') as Directory;
    tmp.contents.set('scratch', new File(new Uint8Array([1])));
    populate(root, { 'c.m': 'z' });
    expect([...listFiles(root).keys()]).toEqual(['c.m']);
    expect(root.contents.get('tmp')).toBe(tmp);
  });

  it('reports created, modified (even in place) and deleted files', () => {
    const root = new Directory(new Map());
    const snap = populate(root, { 'keep.m': 'same', 'edit.txt': 'abc', 'gone.m': 'bye' });
    (root.contents.get('edit.txt') as File).data.set([65], 0);
    root.contents.delete('gone.m');
    root.contents.set('new.csv', new File(new TextEncoder().encode('1,2\n')));
    root.contents.set('bin.dat', new File(new Uint8Array([0xff, 0xfe, 0x00])));
    root.contents.set('nul.mat', new File(new Uint8Array([0x4d, 0x41, 0x54, 0x00, 0x01])));
    const changes = collectChanges(root, snap);
    expect(changes.written).toEqual({ 'edit.txt': 'Abc', 'new.csv': '1,2\n' });
    expect(changes.deleted).toEqual(['gone.m']);
    expect(changes.skipped).toEqual(['bin.dat', 'nul.mat']);
  });
});
