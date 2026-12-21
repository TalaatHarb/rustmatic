import { describe, expect, it } from 'vitest';
import { decodeText, filesFromZip, projectToZip } from './zip';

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
});
