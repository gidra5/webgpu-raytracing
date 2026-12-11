import { expect, it } from 'vitest';
import {
  splitPointPoolLayout,
  splitPointPoolByteRanges,
} from '../src/pointPoolPaging';
import {
  sparseHistoryAddress,
  sparseHistoryLayout,
  sparseRecordFields,
} from '../src/sparseHistory';

it.each([127, 128, 139, 140, 157, 158, 169, 170])(
  'preserves logical record IDs and metadata through split optical storage (%s words)',
  (words) => {
    const fields = sparseRecordFields(words),
      capacity = 8,
      fresh = 17;
    const layout = splitPointPoolLayout(
      words,
      fields.optical,
      87,
      capacity,
      fresh,
      65536
    );
    expect(layout.hotWords).toBe(words - 87);
    expect(layout.logicalBytes).toBe(
      16 + capacity * (words + 4) * 4 + 8 * (1 + fresh)
    );
    expect(layout.bytes).toBe(layout.logicalBytes + 16);
    expect(layout.hotBytes + layout.opticalBytes).toBe(layout.bytes);
    expect(layout.opticalResidentWords).toBe(capacity * 87);
    const logical = new Uint32Array(layout.logicalBytes / 4);
    for (let i = 0; i < logical.length; i++)
      logical[i] = (Math.imul(i + 1, 0x9e3779b9) ^ 0xa511e9b3) >>> 0;
    logical.set([capacity, 0, capacity, 0]);
    for (let point = 0; point < capacity; point++) {
      logical[4 + point * words + 8] = 100 + point;
      logical[4 + point * words + fields.optical] = 0x12340000 + point;
    }
    const bytes = new Uint8Array(logical.buffer);
    const physical = {
      hot: new Uint8Array(layout.hotBytes).fill(0xaa),
      optical: new Uint8Array(layout.opticalBytes).fill(0xaa),
    };
    let cursor = 0;
    for (const range of splitPointPoolByteRanges(layout, 0, bytes.length)) {
      physical[range.buffer].set(
        bytes.subarray(cursor, cursor + range.size),
        range.offset
      );
      cursor += range.size;
    }
    expect(cursor).toBe(bytes.length);
    // The independent optical routing header is not part of logical records.
    expect([...physical.optical.slice(0, 16)]).toEqual(Array(16).fill(0xaa));
    const read = (offset: number, size: number) => {
      const output = new Uint8Array(size);
      let at = 0;
      for (const range of splitPointPoolByteRanges(layout, offset, size)) {
        output.set(
          physical[range.buffer].subarray(
            range.offset,
            range.offset + range.size
          ),
          at
        );
        at += range.size;
      }
      expect(at).toBe(size);
      return output;
    };
    expect(read(0, bytes.length)).toEqual(bytes);
    // CPU snapshots use the unchanged sparse point ID, not an optical ID table.
    const sparse = sparseHistoryLayout(
      [{ width: 1, height: 1, layers: 1 }],
      3,
      words,
      true
    );
    const indices = new Uint32Array(sparse.payload + 3);
    indices.set([8, 1, 4], sparse.payload);
    for (let slot = 0; slot < 3; slot++) {
      const at = sparseHistoryAddress(sparse, indices, slot);
      const restored = new Uint32Array(read(16 + at * 4, words * 4).buffer);
      const point = indices[sparse.payload + slot] - 1;
      expect(restored).toEqual(
        logical.slice(4 + point * words, 4 + (point + 1) * words)
      );
      expect(restored[fields.optical]).toBe(0x12340000 + point);
      expect(restored[8]).toBe(100 + point);
    }
    expect(
      splitPointPoolByteRanges(layout, 16 + capacity * words * 4, 8)
    ).toEqual([
      { buffer: 'hot', offset: 16 + capacity * layout.hotWords * 4, size: 8 },
    ]);
  }
);

it('round-trips optical words across the resident-cold/overflow-hot boundary', () => {
  const words = 127,
    capacity = 24;
  const layout = splitPointPoolLayout(words, 40, 87, capacity, 0, 8192);
  expect(layout.hotBytes).toBeLessThanOrEqual(8192);
  expect(layout.opticalBytes).toBeLessThanOrEqual(8192);
  expect(layout.opticalResidentWords).toBeLessThan(capacity * 87);
  const resident = layout.opticalResidentWords;
  expect(resident % 87).not.toBe(0);
  const point = Math.floor(resident / 87),
    word = resident % 87;
  const logicalStart = 16 + (point * words + 40 + word - 1) * 4;
  expect(splitPointPoolByteRanges(layout, logicalStart, 12)).toEqual([
    { buffer: 'optical', offset: 16 + (resident - 1) * 4, size: 4 },
    { buffer: 'hot', offset: 16 + layout.hotOverflowBaseWords * 4, size: 8 },
  ]);
});

it('keeps the old 2,328 MiB population within both physical binding limits', () => {
  const capacity = 4650554,
    fresh = 524288,
    limit = 2 ** 31;
  const layout = splitPointPoolLayout(127, 40, 87, capacity, fresh, limit);
  expect(layout.logicalBytes).toBe(16 + capacity * 524 + 8 * (1 + fresh));
  expect(layout.hotBytes).toBeLessThan(limit);
  expect(layout.opticalBytes).toBeLessThan(limit);
  expect(layout.opticalResidentWords).toBe(capacity * 87);
  expect(layout.bytes).toBe(layout.logicalBytes + 16);
});

it('rejects out-of-range and unaligned logical inspection reads', () => {
  const layout = splitPointPoolLayout(127, 40, 87, 8, 17, 65536);
  for (const [offset, size] of [
    [-4, 4],
    [1, 4],
    [0, 3],
    [layout.logicalBytes - 4, 8],
  ])
    expect(() => splitPointPoolByteRanges(layout, offset, size)).toThrow();
});
