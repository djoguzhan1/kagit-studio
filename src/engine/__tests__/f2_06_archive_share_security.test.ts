import { describe, it, expect, vi, beforeEach, afterEach } from 'vitest';

// Deterministic in-memory IndexedDB backing store so db.ts runs full real IDB + lease rollback paths!
const memIdb = new Map<string, unknown>();
const idbStats = { sets: 0, dels: 0 };

vi.mock('idb-keyval', () => ({
  get: async (k: string) => memIdb.get(k),
  set: async (k: string, v: unknown) => {
    idbStats.sets += 1;
    memIdb.set(k, v);
  },
  del: async (k: string) => {
    idbStats.dels += 1;
    memIdb.delete(k);
  },
  clear: async () => {
    memIdb.clear();
  },
  keys: async () => Array.from(memIdb.keys()),
  setMany: async (entries: [string, unknown][]) => {
    for (const [k, v] of entries) {
      idbStats.sets += 1;
      memIdb.set(k, v);
    }
  },
  delMany: async (keys: string[]) => {
    for (const k of keys) {
      idbStats.dels += 1;
      memIdb.delete(k);
    }
  },
}));

import {
  ArchiveValidationError,
  MAX_ARCHIVE_COMPRESSED_BYTES,
  MAX_ARCHIVE_SINGLE_ENTRY_BYTES,
  isSafeArchiveEntryPath,
  parseSafeJson,
  preflightVerifyZipCentralDir,
  validateZipFilePreflight,
} from '../archiveValidator';
import {
  buildZipBlob,
  deflateRawSync,
  extractZipEntries,
} from '../zipBuilder';
import {
  exportPortableBackupZip,
  importPortableBackupZip,
  resolveSharedSnapshotFromLocation,
} from '../portableVaultArchive';
import { decodeSharedStage, encodeSharedStage } from '../shareCodec';
import { inflateRawSync } from '../zipBuilder';
import {
  exportKagit25dPackage,
  importKagit25dPackage,
  isSafeCloudPipelineEndpoint,
  loadSavedCloudUrl,
  pingCloudPipeline,
  saveCloudUrl,
  synthesizeCharacterVoiceRemote,
} from '../kagit25dPipeline';
import {
  clearScopedStorage,
  loadBlob,
  saveBlob,
  setActiveStorageScope,
  withTransientBlobLease,
} from '../db';
import { defaultViewAnchors, type CharacterMasterRig } from '../../types/masterRig';
import type { FilmActor, FilmProjectGraph } from '../../types/film';
import type { StudioProject } from '../../types/studio';

// ============================================================================
// REAL BINARY PNG / WAV / ADVERSARIAL ZIP PACKET CRAFTERS
// ============================================================================

const CRC_TABLE = (() => {
  const t = new Uint32Array(256);
  for (let i = 0; i < 256; i++) {
    let c = i;
    for (let k = 0; k < 8; k++) c = c & 1 ? 0xedb88320 ^ (c >>> 1) : c >>> 1;
    t[i] = c >>> 0;
  }
  return t;
})();

function crc32(u8: Uint8Array): number {
  let c = 0xffffffff;
  for (let i = 0; i < u8.byteLength; i++) c = CRC_TABLE[(c ^ u8[i]) & 0xff] ^ (c >>> 8);
  return (c ^ 0xffffffff) >>> 0;
}

function adler32(u8: Uint8Array): number {
  let s1 = 1;
  let s2 = 0;
  for (let i = 0; i < u8.byteLength; i++) {
    s1 = (s1 + u8[i]) % 65521;
    s2 = (s2 + s1) % 65521;
  }
  return ((s2 << 16) | s1) >>> 0;
}

function zlibCompressSync(raw: Uint8Array): Uint8Array {
  const deflated = deflateRawSync(raw);
  const out = new Uint8Array(2 + deflated.byteLength + 4);
  out[0] = 0x78;
  out[1] = 0x9c;
  out.set(deflated, 2);
  writeU32BE(out, 2 + deflated.byteLength, adler32(raw));
  return out;
}

function writeU16LE(b: Uint8Array, o: number, v: number): void {
  b[o] = v & 0xff;
  b[o + 1] = (v >>> 8) & 0xff;
}

function writeU32LE(b: Uint8Array, o: number, v: number): void {
  b[o] = v & 0xff;
  b[o + 1] = (v >>> 8) & 0xff;
  b[o + 2] = (v >>> 16) & 0xff;
  b[o + 3] = (v >>> 24) & 0xff;
}

function writeU32BE(b: Uint8Array, o: number, v: number): void {
  b[o] = (v >>> 24) & 0xff;
  b[o + 1] = (v >>> 16) & 0xff;
  b[o + 2] = (v >>> 8) & 0xff;
  b[o + 3] = v & 0xff;
}

function concatBytes(...parts: Uint8Array[]): Uint8Array {
  const len = parts.reduce((s, p) => s + p.byteLength, 0);
  const out = new Uint8Array(len);
  let pos = 0;
  for (const p of parts) {
    out.set(p, pos);
    pos += p.byteLength;
  }
  return out;
}

function makePngBytes(seedByte = 0x42, w = 16, h = 16): Uint8Array {
  const sig = new Uint8Array([0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a]);
  const ihdr = new Uint8Array(13);
  writeU32BE(ihdr, 0, w);
  writeU32BE(ihdr, 4, h);
  ihdr[8] = 8;
  ihdr[9] = 6;

  const raw = new Uint8Array(h * (1 + w * 4));
  for (let y = 0; y < h; y++) {
    const row = y * (1 + w * 4);
    raw[row] = 0;
    for (let x = 0; x < w; x++) {
      const p = row + 1 + x * 4;
      raw[p] = seedByte;
      raw[p + 1] = (seedByte + x * 7) & 0xff;
      raw[p + 2] = (seedByte + y * 11) & 0xff;
      raw[p + 3] = 255;
    }
  }
  const idatPayload = zlibCompressSync(raw);

  const chunk = (type: string, data: Uint8Array) => {
    const c = new Uint8Array(12 + data.byteLength);
    writeU32BE(c, 0, data.byteLength);
    for (let i = 0; i < 4; i++) c[4 + i] = type.charCodeAt(i);
    c.set(data, 8);
    writeU32BE(c, 8 + data.byteLength, crc32(c.subarray(4, 8 + data.byteLength)));
    return c;
  };

  return concatBytes(
    sig,
    chunk('IHDR', ihdr),
    chunk('IDAT', idatPayload),
    chunk('IEND', new Uint8Array(0))
  );
}

function makeMinimalWavBytes(): Uint8Array {
  const numSamples = 64;
  const dataLen = numSamples * 2;
  const out = new Uint8Array(44 + dataLen);
  out.set(new TextEncoder().encode('RIFF'), 0);
  writeU32LE(out, 4, 36 + dataLen);
  out.set(new TextEncoder().encode('WAVEfmt '), 8);
  writeU32LE(out, 16, 16);
  writeU16LE(out, 20, 1);
  writeU16LE(out, 22, 1);
  writeU32LE(out, 24, 22050);
  writeU32LE(out, 28, 44100);
  writeU16LE(out, 32, 2);
  writeU16LE(out, 34, 16);
  out.set(new TextEncoder().encode('data'), 36);
  writeU32LE(out, 40, dataLen);
  return out;
}

function toBase64Url(bytes: Uint8Array): string {
  let bin = '';
  for (let i = 0; i < bytes.byteLength; i += 0x4000) {
    bin += String.fromCharCode(...bytes.subarray(i, i + 0x4000));
  }
  return btoa(bin).replace(/\+/g, '-').replace(/\//g, '_').replace(/=+$/g, '');
}

function toBlobFromBytes(u8: Uint8Array, mime = 'application/zip'): Blob {
  const copy = new Uint8Array(u8.byteLength);
  copy.set(u8);
  return new Blob([copy.buffer], { type: mime });
}

function craftOverlappingOffsetZipBomb(): Uint8Array {
  const payload = new TextEncoder().encode('{"format":"kagit-backup-v2"}');
  const crc = crc32(payload);
  const name1 = new TextEncoder().encode('blobs/blob_one');
  const name2 = new TextEncoder().encode('blobs/blob_two');

  const local = new Uint8Array(30 + name1.byteLength + payload.byteLength);
  writeU32LE(local, 0, 0x04034b50);
  writeU16LE(local, 4, 20);
  writeU16LE(local, 6, 0);
  writeU16LE(local, 8, 0);
  writeU32LE(local, 14, crc);
  writeU32LE(local, 18, payload.byteLength);
  writeU32LE(local, 22, payload.byteLength);
  writeU16LE(local, 26, name1.byteLength);
  local.set(name1, 30);
  local.set(payload, 30 + name1.byteLength);

  const makeCd = (nameBytes: Uint8Array, localOffset: number) => {
    const cd = new Uint8Array(46 + nameBytes.byteLength);
    writeU32LE(cd, 0, 0x02014b50);
    writeU16LE(cd, 4, 20);
    writeU16LE(cd, 6, 20);
    writeU16LE(cd, 10, 0);
    writeU32LE(cd, 16, crc);
    writeU32LE(cd, 20, payload.byteLength);
    writeU32LE(cd, 24, payload.byteLength);
    writeU16LE(cd, 28, nameBytes.byteLength);
    writeU32LE(cd, 42, localOffset);
    cd.set(nameBytes, 46);
    return cd;
  };

  const cd1 = makeCd(name1, 0);
  const cd2 = makeCd(name2, 0);
  const cdSize = cd1.byteLength + cd2.byteLength;
  const cdOffset = local.byteLength;

  const eocd = new Uint8Array(22);
  writeU32LE(eocd, 0, 0x06054b50);
  writeU16LE(eocd, 8, 2);
  writeU16LE(eocd, 10, 2);
  writeU32LE(eocd, 12, cdSize);
  writeU32LE(eocd, 16, cdOffset);

  return concatBytes(local, cd1, cd2, eocd);
}

function craftLyingStreamingDeflateBombZip(actualInflatedBytes: number): Uint8Array {
  const hugeZeros = new Uint8Array(actualInflatedBytes);
  const compressed = deflateRawSync(hugeZeros);
  const realCrc = crc32(hugeZeros);
  const fakeDeclaredUncompressed = 128;
  const nameBytes = new TextEncoder().encode('manifest.json');

  const local = new Uint8Array(30 + nameBytes.byteLength + compressed.byteLength);
  writeU32LE(local, 0, 0x04034b50);
  writeU16LE(local, 4, 20);
  writeU16LE(local, 6, 0x0008);
  writeU16LE(local, 8, 8);
  writeU32LE(local, 14, realCrc);
  writeU32LE(local, 18, compressed.byteLength);
  writeU32LE(local, 22, fakeDeclaredUncompressed);
  writeU16LE(local, 26, nameBytes.byteLength);
  local.set(nameBytes, 30);
  local.set(compressed, 30 + nameBytes.byteLength);

  const cd = new Uint8Array(46 + nameBytes.byteLength);
  writeU32LE(cd, 0, 0x02014b50);
  writeU16LE(cd, 4, 20);
  writeU16LE(cd, 6, 20);
  writeU16LE(cd, 8, 0x0008);
  writeU16LE(cd, 10, 8);
  writeU32LE(cd, 16, realCrc);
  writeU32LE(cd, 20, compressed.byteLength);
  writeU32LE(cd, 24, fakeDeclaredUncompressed);
  writeU16LE(cd, 28, nameBytes.byteLength);
  writeU32LE(cd, 42, 0);
  cd.set(nameBytes, 46);

  const eocd = new Uint8Array(22);
  writeU32LE(eocd, 0, 0x06054b50);
  writeU16LE(eocd, 8, 1);
  writeU16LE(eocd, 10, 1);
  writeU32LE(eocd, 12, cd.byteLength);
  writeU32LE(eocd, 16, local.byteLength);

  return concatBytes(local, cd, eocd);
}

function listStoredIdbBlobKeys(): string[] {
  return Array.from(memIdb.keys()).filter((k) => k.includes(':blob:') || k.startsWith('kagit:blob:'));
}

beforeEach(async () => {
  memIdb.clear();
  idbStats.sets = 0;
  idbStats.dels = 0;
  setActiveStorageScope('guest');
  await clearScopedStorage('guest');
});

afterEach(() => {
  vi.restoreAllMocks();
});

// ============================================================================
// SUITE 1: 260 MB PREFLIGHT, CORRUPT EOCD, OVERLAPPING OFFSETS, STREAMING BOMB & PATH TRAVERSAL
// ============================================================================

describe('F2-06 Archive Security — 260 MB Preflight, EOCD, Zip Bombs & Path Traversal', () => {
  it('rejects > 260 MB archives at O(1) preflight before reading bytes into RAM', async () => {
    const fakeGiantZip = toBlobFromBytes(new Uint8Array(32));
    Object.defineProperty(fakeGiantZip, 'size', {
      value: MAX_ARCHIVE_COMPRESSED_BYTES + 4096,
    });

    expect(() => validateZipFilePreflight(fakeGiantZip)).toThrowError(ArchiveValidationError);
    try {
      validateZipFilePreflight(fakeGiantZip);
    } catch (err) {
      expect((err as ArchiveValidationError).code).toBe('ARCHIVE_TOO_LARGE');
      expect((err as ArchiveValidationError).translationKey).toBe('archiveErrTooLarge');
    }

    await expect(importPortableBackupZip(fakeGiantZip, 'tr')).rejects.toThrow();
    await expect(importKagit25dPackage(fakeGiantZip, 'tr')).rejects.toThrow();
  });

  it('rejects corrupt / missing EOCD and out-of-bounds Central Directory pointers', async () => {
    const garbage = new Uint8Array([0x50, 0x4b, 0x03, 0x04, 0xde, 0xad, 0xbe, 0xef]);
    expect(() => preflightVerifyZipCentralDir(garbage)).toThrowError(ArchiveValidationError);

    const badEocd = new Uint8Array(32);
    writeU32LE(badEocd, 10, 0x06054b50);
    writeU16LE(badEocd, 18, 1);
    writeU16LE(badEocd, 20, 1);
    writeU32LE(badEocd, 22, 46);
    writeU32LE(badEocd, 26, 999_999);
    expect(() => preflightVerifyZipCentralDir(badEocd)).toThrowError(ArchiveValidationError);

    await expect(importPortableBackupZip(toBlobFromBytes(badEocd), 'en')).rejects.toThrow();
  });

  it('rejects overlapping seenLocalOffsets ZIP bombs sharing a single Local File Header', () => {
    const overlapBomb = craftOverlappingOffsetZipBomb();

    expect(() => preflightVerifyZipCentralDir(overlapBomb)).toThrowError(ArchiveValidationError);
    try {
      preflightVerifyZipCentralDir(overlapBomb);
    } catch (err) {
      expect((err as ArchiveValidationError).code).toBe('UNSAFE_CONTENT');
    }

    expect(() => extractZipEntries(overlapBomb)).toThrowError(ArchiveValidationError);
  });

  it('aborts lying streaming deflate bombs mid-inflate (runningActualBytes > ceiling) without OOM', async () => {
    const streamingBomb = craftLyingStreamingDeflateBombZip(
      MAX_ARCHIVE_SINGLE_ENTRY_BYTES + 128 * 1024
    );
    expect(streamingBomb.byteLength).toBeLessThan(256 * 1024); // ~207 KB compressed inflating past 32 MB!

    let thrown: unknown = null;
    try {
      extractZipEntries(streamingBomb);
    } catch (err) {
      thrown = err;
    }
    expect(thrown).toBeInstanceOf(ArchiveValidationError);
    expect(['ENTRY_TOO_LARGE', 'ARCHIVE_TOO_LARGE', 'UNSAFE_CONTENT']).toContain(
      (thrown as ArchiveValidationError).code
    );

    const twoChunkZipBlob = buildZipBlob([
      { name: 'blobs/blob_1', data: new Uint8Array(90_000).fill(0x41) },
      { name: 'blobs/blob_2', data: new Uint8Array(90_000).fill(0x42) },
    ]);
    const twoChunkBytes = new Uint8Array(await twoChunkZipBlob.arrayBuffer());
    expect(() =>
      extractZipEntries(twoChunkBytes, { maxTotalUncompressedBytes: 120_000 })
    ).toThrowError(ArchiveValidationError);
  });

  it('rejects ../../etc/passwd, \\evil.png, leading-slash, and NUL-byte path traversal in ZIP entries', async () => {
    for (const badPath of [
      '../../etc/passwd',
      'blobs/../../etc/passwd',
      '\\evil.png',
      'blobs\\evil.png',
      '/etc/shadow',
      'blobs/evil\x00.png',
    ]) {
      expect(isSafeArchiveEntryPath(badPath)).toBe(false);
    }

    const traversalZip = buildZipBlob([
      { name: '../../etc/passwd', data: new TextEncoder().encode('root:x:0:0') },
    ]);
    const backslashZip = buildZipBlob([{ name: '\\evil.png', data: makePngBytes(0x11) }]);

    expect(() =>
      preflightVerifyZipCentralDir(new Uint8Array([]))
    ).toThrowError(ArchiveValidationError);

    const travBytes = new Uint8Array(await traversalZip.arrayBuffer());
    const bsBytes = new Uint8Array(await backslashZip.arrayBuffer());
    expect(() => preflightVerifyZipCentralDir(travBytes)).toThrowError(ArchiveValidationError);
    expect(() => preflightVerifyZipCentralDir(bsBytes)).toThrowError(ArchiveValidationError);

    await expect(importPortableBackupZip(traversalZip, 'tr')).rejects.toThrow();
    await expect(importPortableBackupZip(backslashZip, 'tr')).rejects.toThrow();
  });
});

// ============================================================================
// SUITE 2: ATOMIC LEASE ROLLBACK (`withTransientBlobLease` -> 0 ORPHAN BLOBS)
// ============================================================================

describe('F2-06 Lease Rollback Proof — Poisoned .inktrope.zip & Mid-Lease Rollback Leave 0 Orphan Blobs', () => {
  it('rejects .inktrope.zip where 1st blob is valid PNG and 2nd blob is .png-disguised <svg onload=...> with 0 orphan blobs in DB', async () => {
    const validPng = makePngBytes(0x77, 16, 16);
    const disguisedSvg = new TextEncoder().encode(
      '<svg xmlns="http://www.w3.org/2000/svg" onload="alert(document.domain)"><rect width="16" height="16"/></svg>'
    );

    const now = new Date().toISOString();
    const manifestProject: StudioProject = {
      id: 'prj_poisoned',
      name: 'Zehirli Arşiv',
      aspect: '16:9',
      width: 1280,
      height: 720,
      fps: 12,
      paperColor: '#FAF6EE',
      paperStyle: 'bristol',
      paperGrain: 0.25,
      frames: [
        {
          id: 'frm_1',
          hold: 1,
          layers: [
            {
              id: 'lyr_1',
              name: 'Mürekkep 1',
              role: 'ink',
              visible: true,
              locked: false,
              opacity: 1,
              blendMode: 'source-over',
              blobKey: 'blob_good_first',
            },
            {
              id: 'lyr_2',
              name: 'Mürekkep 2',
              role: 'ink',
              visible: true,
              locked: false,
              opacity: 1,
              blendMode: 'source-over',
              blobKey: 'blob_svg_second',
            },
          ],
        },
      ],
      rigs: [],
      audio: null,
      references: [],
      palette: ['#1C1917'],
      createdAt: now,
      updatedAt: now,
    };

    const poisonedZip = buildZipBlob([
      {
        name: 'manifest.json',
        data: new TextEncoder().encode(
          JSON.stringify({
            format: 'kagit-backup-v2',
            exportedAt: now,
            project: manifestProject,
            mimeMap: {
              blob_good_first: 'image/png',
              blob_svg_second: 'image/png',
            },
          })
        ),
      },
      { name: 'blobs/blob_good_first', data: validPng },
      { name: 'blobs/blob_svg_second', data: disguisedSvg },
    ]);

    await expect(importPortableBackupZip(poisonedZip, 'tr')).rejects.toThrow();

    expect(listStoredIdbBlobKeys()).toEqual([]);
    expect(await loadBlob('blob_good_first')).toBeNull();
    expect(await loadBlob('blob_svg_second')).toBeNull();
  });

  it('actually writes 1st valid PNG to DB then deletes it on 2nd SVG XSS failure inside withTransientBlobLease (0 orphan blobs)', async () => {
    const validPng = makePngBytes(0x55, 16, 16);
    const disguisedSvg = new TextEncoder().encode('<svg onload="alert(1)"></svg>');

    const snapJson = JSON.stringify({
      v: 1,
      kind: 'project',
      name: 'Kira Geri Alma Kanıtı',
      aspect: '16:9',
      width: 640,
      height: 360,
      fps: 12,
      paperColor: '#FAF6EE',
      frames: [
        { hold: 1, mime: 'image/png', dataB64u: toBase64Url(validPng) },
        { hold: 1, mime: 'image/png', dataB64u: toBase64Url(disguisedSvg) },
      ],
    });
    const payloadB64u = toBase64Url(deflateRawSync(new TextEncoder().encode(snapJson)));

    idbStats.sets = 0;
    idbStats.dels = 0;

    const resolved = await resolveSharedSnapshotFromLocation(
      `https://inktrope.com/#inktrope-snap=${payloadB64u}`
    );
    expect(resolved).toBeNull();

    expect(idbStats.sets).toBeGreaterThanOrEqual(1);
    expect(idbStats.dels).toBeGreaterThanOrEqual(1);
    expect(listStoredIdbBlobKeys()).toEqual([]);

    let leakedFirstKey = '';
    await expect(
      withTransientBlobLease(
        async (lease) => {
          leakedFirstKey = await lease.saveLeasedBlob(
            toBlobFromBytes(validPng, 'image/png'),
            'blob_transient_1'
          );
          expect(await loadBlob(leakedFirstKey)).not.toBeNull();
          expect(listStoredIdbBlobKeys().length).toBe(1);
          throw new Error('Simulated mid-archive failure on 2nd entry');
        },
        { rollbackOnError: true }
      )
    ).rejects.toThrow('Simulated mid-archive failure');

    expect(await loadBlob(leakedFirstKey)).toBeNull();
    expect(listStoredIdbBlobKeys()).toEqual([]);
  });
});

// ============================================================================
// SUITE 3: LEGITIMATE STUDIO PROJECT + MASTER RIG (`project.masterRig` & `fg.actors[0].masterRig`) ROUND-TRIP
// ============================================================================

describe('F2-06 MasterRig & FilmGraph Multi-Actor Round-Trip Integrity', () => {
  it('preserves and remaps every blobKey across project.masterRig and filmGraph.actors[0].masterRig on export -> import', async () => {
    const kFrameInk = await saveBlob(
      toBlobFromBytes(makePngBytes(0x10), 'image/png'),
      'blob_orig_frame'
    );
    const kProjFront = await saveBlob(
      toBlobFromBytes(makePngBytes(0x21), 'image/png'),
      'blob_orig_p_front'
    );
    const kProjSide = await saveBlob(
      toBlobFromBytes(makePngBytes(0x22), 'image/png'),
      'blob_orig_p_side'
    );
    const kProjMouthA = await saveBlob(
      toBlobFromBytes(makePngBytes(0x23), 'image/png'),
      'blob_orig_p_mouth_a'
    );
    const kProjEyeHappy = await saveBlob(
      toBlobFromBytes(makePngBytes(0x24), 'image/png'),
      'blob_orig_p_eye_h'
    );

    const kActorSrc = await saveBlob(
      toBlobFromBytes(makePngBytes(0x31), 'image/png'),
      'blob_orig_a0_src'
    );
    const kActorFront = await saveBlob(
      toBlobFromBytes(makePngBytes(0x32), 'image/png'),
      'blob_orig_a0_front'
    );
    const kActor3Q = await saveBlob(
      toBlobFromBytes(makePngBytes(0x33), 'image/png'),
      'blob_orig_a0_3q'
    );
    const kActorMouthO = await saveBlob(
      toBlobFromBytes(makePngBytes(0x34), 'image/png'),
      'blob_orig_a0_mouth_o'
    );
    const kVoiceWav = await saveBlob(
      toBlobFromBytes(makeMinimalWavBytes(), 'audio/wav'),
      'blob_orig_voice'
    );

    const safeMiniDataUrl = `data:image/png;base64,${btoa(
      String.fromCharCode(...makePngBytes(0x99, 8, 8))
    )}`;

    const projectMasterRig: CharacterMasterRig = {
      id: 'rig_proj_main',
      name: 'Başrol MasterRig',
      creatureClass: 'humanoid',
      views: {
        front: {
          angle: 'front',
          dataUrl: safeMiniDataUrl,
          blobKey: kProjFront,
          source: 'original_drawing',
          anchors: defaultViewAnchors(),
          width: 16,
          height: 16,
          createdAt: 1700000000000,
        },
        side: {
          angle: 'side',
          dataUrl: safeMiniDataUrl,
          blobKey: kProjSide,
          source: 'traced_drawing',
          anchors: defaultViewAnchors(),
          width: 16,
          height: 16,
          createdAt: 1700000000000,
        },
      },
      faceSprites: {
        autoInkStyle: false,
        mouthBlobKeys: { A: kProjMouthA },
        eyeBlobKeys: { happy: kProjEyeHappy },
      },
      updatedAt: 1700000000000,
    };

    const actor0MasterRig: CharacterMasterRig = {
      id: 'rig_actor_zero',
      name: 'Oyuncu-0 360 Rig',
      creatureClass: 'biped_tailed',
      views: {
        front: {
          angle: 'front',
          dataUrl: safeMiniDataUrl,
          blobKey: kActorFront,
          source: 'original_drawing',
          anchors: defaultViewAnchors(),
          width: 16,
          height: 16,
          createdAt: 1700000000000,
        },
        threeQuarter: {
          angle: 'threeQuarter',
          dataUrl: safeMiniDataUrl,
          blobKey: kActor3Q,
          source: 'ai_style_locked',
          anchors: defaultViewAnchors(),
          width: 16,
          height: 16,
          createdAt: 1700000000000,
        },
      },
      faceSprites: {
        autoInkStyle: false,
        mouthBlobKeys: { O: kActorMouthO },
      },
      updatedAt: 1700000000000,
    };

    const castActor0: FilmActor = {
      id: 'act_hero_0',
      name: 'Tilki Kaptan',
      sourceBlobKey: kActorSrc,
      sourceW: 16,
      sourceH: 16,
      styleDna: {
        palette: ['#1C1917', '#E54D2E', '#FAF6EE'],
        inkColor: '#1C1917',
        accentColor: '#E54D2E',
        warmTemp: 0.2,
        contrast: 0.8,
        lineWeightPx: 3,
        styleTag: 'ink-watercolor',
      },
      rigidHeadEndY: 0.36,
      secondaryPhysics: true,
      creatureClass: 'biped_tailed',
      masterRig: actor0MasterRig,
    };

    const filmGraph: FilmProjectGraph = {
      version: '2.5d-v1',
      prompt: 'Tilki kaptan tepede el sallar.',
      actor: castActor0,
      actors: [castActor0],
      world: {
        setId: 'golden-hill',
        customBgBlobKey: null,
        horizonY: 0.58,
        weather: 'wind-leaves',
        weatherIntensity: 0.4,
        windStrength: 0.3,
        klausLighting: true,
        cinemaGrade: true,
        lightAngleDeg: 30,
        harmonizeToStyleDna: true,
      },
      shots: [
        {
          id: 'sht_1',
          title: 'Plan 1',
          durationSec: 2.5,
          framing: 'medium',
          timingMode: 'on2s-12fps',
          action: 'wave',
          emotion: 'happy',
          prop: 'none',
          headAngleX: 10,
          motionPath: [
            { x: 0.3, y: 0.78 },
            { x: 0.5, y: 0.78 },
          ],
          lookAt: null,
          dialogue: 'Merhaba!',
          voiceTrack: {
            audioBlobKey: kVoiceWav,
            durationSec: 1.0,
            sampleRateHz: 22050,
            frames: [{ t: 0, energy: 0.6, viseme: 'AA' }],
            waveform: [0.5, 0.7],
            source: 'mic',
            label: 'Replik',
          },
          lightningAtSec: null,
          camera: {
            fromX: 0,
            fromY: 0,
            fromZoom: 1,
            toX: 0.05,
            toY: 0,
            toZoom: 1.1,
            tiltDeg: 0,
            dofStrength: 0.2,
            handheld: 0.1,
          },
          transition: 'cut',
        },
      ],
      foleyEnabled: true,
      musicBedEnabled: true,
    };

    const now = new Date().toISOString();
    const originalProject: StudioProject = {
      id: 'prj_masterrig_source',
      name: 'MasterRig Tam Tur',
      aspect: '16:9',
      width: 1280,
      height: 720,
      fps: 12,
      paperColor: '#FAF6EE',
      paperStyle: 'bristol',
      paperGrain: 0.25,
      frames: [
        {
          id: 'frm_main',
          hold: 2,
          layers: [
            {
              id: 'lyr_ink',
              name: 'Mürekkep',
              role: 'ink',
              visible: true,
              locked: false,
              opacity: 1,
              blendMode: 'source-over',
              blobKey: kFrameInk,
            },
          ],
        },
      ],
      rigs: [],
      masterRig: projectMasterRig,
      filmGraph,
      audio: null,
      references: [],
      palette: ['#1C1917', '#E54D2E'],
      createdAt: now,
      updatedAt: now,
    };

    const exported = await exportPortableBackupZip(originalProject);
    expect(exported.blob.size).toBeGreaterThan(200);

    setActiveStorageScope('usr_clean_restore_target');
    await clearScopedStorage('usr_clean_restore_target');
    expect(await loadBlob(kProjFront)).toBeNull();

    const restored = await importPortableBackupZip(exported.blob, 'tr');

    const newFrameInk = restored.frames[0].layers[0].blobKey!;
    const newProjFront = restored.masterRig?.views.front?.blobKey;
    const newProjSide = restored.masterRig?.views.side?.blobKey;
    const newProjMouthA = restored.masterRig?.faceSprites?.mouthBlobKeys?.A;
    const newProjEyeH = restored.masterRig?.faceSprites?.eyeBlobKeys?.happy;

    const restoredActor0 = restored.filmGraph?.actors?.[0];
    const newActorSrc = restoredActor0?.sourceBlobKey;
    const newActorFront = restoredActor0?.masterRig?.views.front?.blobKey;
    const newActor3Q = restoredActor0?.masterRig?.views.threeQuarter?.blobKey;
    const newActorMouthO = restoredActor0?.masterRig?.faceSprites?.mouthBlobKeys?.O;
    const newVoiceWav = restored.filmGraph?.shots[0].voiceTrack?.audioBlobKey;

    const remappedPairs: [string, string | null | undefined][] = [
      [kFrameInk, newFrameInk],
      [kProjFront, newProjFront],
      [kProjSide, newProjSide],
      [kProjMouthA, newProjMouthA],
      [kProjEyeHappy, newProjEyeH],
      [kActorSrc, newActorSrc],
      [kActorFront, newActorFront],
      [kActor3Q, newActor3Q],
      [kActorMouthO, newActorMouthO],
      [kVoiceWav, newVoiceWav],
    ];

    for (const [oldKey, freshKey] of remappedPairs) {
      expect(freshKey).toBeTruthy();
      expect(freshKey).not.toBe(oldKey);
      const loaded = await loadBlob(freshKey!);
      expect(loaded).not.toBeNull();
      expect(loaded!.size).toBeGreaterThan(20);
    }

    expect(restored.filmGraph?.actor.masterRig?.views.threeQuarter?.blobKey).toBe(newActor3Q);
    expect(typeof exportKagit25dPackage).toBe('function');
  });
});

// ============================================================================
// SUITE 4: PROTOTYPE POLLUTION IMMUNITY & HTTPS ZERO-LOCALHOST:8090 NETWORK GUARANTEE
// ============================================================================

describe('F2-06 Prototype Pollution Immunity & HTTPS Zero-Localhost-8090 Enforcement', () => {
  it('blocks {"__proto__":{"polluted":true}} in both parseSafeJson and shareCodec.decodeSharedStage', () => {
    const validToken = encodeSharedStage({
      strokes: [
        {
          color: '#1C1917',
          width: 4,
          points: [
            { x: 40, y: 50 },
            { x: 90, y: 110 },
          ],
        },
      ],
      toy: 'dance',
      world: 'rainy',
      mood: 'joy',
      prop: 'none',
      voiceFx: 'natural',
    });
    const b64Part = validToken.slice(2).replace(/-/g, '+').replace(/_/g, '/');
    const padded = b64Part + '==='.slice((b64Part.length + 3) % 4);
    const bin = atob(padded);
    const rawTokBytes = new Uint8Array(bin.length);
    for (let i = 0; i < bin.length; i++) rawTokBytes[i] = bin.charCodeAt(i);
    const baseV2Json = new TextDecoder().decode(inflateRawSync(rawTokBytes, 65_536));
    const maliciousV2Json =
      baseV2Json.slice(0, -1) +
      ',"__proto__":{"polluted":true},"nested":{"constructor":{"prototype":{"pollutedNested":true}}}}';

    const safeObj = parseSafeJson<Record<string, unknown>>(maliciousV2Json);
    expect(({} as Record<string, unknown>).polluted).toBeUndefined();
    expect(({} as Record<string, unknown>).pollutedNested).toBeUndefined();
    expect(Object.prototype.hasOwnProperty.call(safeObj, '__proto__')).toBe(false);
    expect(Object.getPrototypeOf(safeObj)).toBe(Object.prototype);

    const compressedPayload = `z.${toBase64Url(
      deflateRawSync(new TextEncoder().encode(maliciousV2Json))
    )}`;
    const decodedStage = decodeSharedStage(`#inktrope=${compressedPayload}`);
    expect(decodedStage).not.toBeNull();
    expect(decodedStage?.toy).toBe('dance');
    expect(({} as Record<string, unknown>).polluted).toBeUndefined();
    expect(({} as Record<string, unknown>).pollutedNested).toBeUndefined();

    // Oversized deflate bomb (> 512 KB inflated) in decodeSharedStage returns null safely
    const stageBomb = `z.${toBase64Url(deflateRawSync(new Uint8Array(620 * 1024).fill(0x7b)))}`;
    expect(decodeSharedStage(`#inktrope=${stageBomb}`)).toBeNull();
  });

  it('guarantees kagit25dPipeline makes ZERO network requests to localhost:8090 / 127.0.0.1 from an https: origin', async () => {
    const prevWindow = (globalThis as { window?: unknown }).window;
    const prevLocalStorage = (globalThis as { localStorage?: unknown }).localStorage;

    const storageMap = new Map<string, string>([
      ['kagit:cloud25d:url', 'http://localhost:8090'],
    ]);

    (globalThis as { window?: unknown }).window = {
      location: {
        protocol: 'https:',
        origin: 'https://inktrope.com',
        hostname: 'inktrope.com',
        href: 'https://inktrope.com/',
      },
    };
    (globalThis as { localStorage?: unknown }).localStorage = {
      getItem: (k: string) => storageMap.get(k) ?? null,
      setItem: (k: string, v: string) => {
        storageMap.set(k, v);
      },
      removeItem: (k: string) => {
        storageMap.delete(k);
      },
    };

    const fetchSpy = vi.spyOn(globalThis, 'fetch').mockImplementation(async () => {
      throw new Error('fetch MUST NOT be invoked for localhost on https: origin!');
    });

    try {
      expect(isSafeCloudPipelineEndpoint('http://localhost:8090')).toBe('');
      expect(isSafeCloudPipelineEndpoint('http://127.0.0.1:8090')).toBe('');
      expect(isSafeCloudPipelineEndpoint('http://[::1]:8090')).toBe('');
      expect(isSafeCloudPipelineEndpoint('http://192.168.1.25:8090')).toBe('');

      saveCloudUrl('http://localhost:8090');
      expect(loadSavedCloudUrl()).toBe('');

      const pingLocalhost = await pingCloudPipeline('http://localhost:8090');
      expect(pingLocalhost.online).toBe(false);
      expect(pingLocalhost.mode).toBe('offline');

      const pingLoopback = await pingCloudPipeline('http://127.0.0.1:8090');
      expect(pingLoopback.online).toBe(false);

      await expect(
        synthesizeCharacterVoiceRemote('http://localhost:8090', 'Merhaba', 'happy')
      ).rejects.toThrow();

      expect(fetchSpy).toHaveBeenCalledTimes(0);
    } finally {
      if (prevWindow === undefined) {
        delete (globalThis as { window?: unknown }).window;
      } else {
        (globalThis as { window?: unknown }).window = prevWindow;
      }
      if (prevLocalStorage === undefined) {
        delete (globalThis as { localStorage?: unknown }).localStorage;
      } else {
        (globalThis as { localStorage?: unknown }).localStorage = prevLocalStorage;
      }
    }
  });
});
