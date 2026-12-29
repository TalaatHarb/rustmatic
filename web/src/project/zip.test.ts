import { describe, expect, it } from 'vitest';
import { decodeText, filesFromZip, projectToZip, rustProjectToZip } from './zip';

describe('zip', () => {
  it('round-trips a project including empty folders', () => {
    const zip = projectToZip({ files: { 'a.m': 'x = 1', 'lib/b.m': 'ünïcode' }, folders: ['empty'] });
    expect(filesFromZip(zip)).toEqual({ files: { 'a.m': 'x = 1', 'lib/b.m': 'ünïcode' }, folders: ['empty'], skipped: [] });
  });

  it('rejects binary content', () => {
    expect(decodeText(new Uint8Array([0x61, 0, 0x62]))).toBeNull();
    expect(decodeText(new Uint8Array([0xff, 0xfe]))).toBeNull();
    expect(decodeText(new TextEncoder().encode('ok'))).toBe('ok');
  });

  it('packages generated Cargo source with runtime assets, protecting reserved paths', () => {
    const zip = rustProjectToZip([['Cargo.toml', 'generated manifest'], ['src/main.rs', 'generated main']], {
      'Cargo.toml': 'wrong', 'Cargo.lock': 'wrong lock', 'src/main.rs': 'wrong main', 'src/other.rs': 'wrong source',
      'target/debug/stale': 'stale', 'data/values.csv': '1,2', 'helper.m': 'function y=helper(x)\ny=x;\nend',
    });
    expect(filesFromZip(zip).files).toEqual({
      'Cargo.toml': 'generated manifest', 'src/main.rs': 'generated main',
      'data/values.csv': '1,2', 'helper.m': 'function y=helper(x)\ny=x;\nend',
    });
    expect(() => rustProjectToZip([['../escape', 'bad']], {})).toThrow();
  });
});
