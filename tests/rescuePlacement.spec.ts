import { expect, it } from 'vitest';
import {
  footprintCells,
  matchCells,
  analyseRescuePlacement,
  type FailureSnapshot,
} from './support/rescuePlacement';
import { sampleHistoryLayout } from '../src/shaders/sampleHistory';

it('uses half-open footprints with one or several eligible owner cells', () => {
  expect(footprintCells(1, 1, 4)).toEqual([1]);
  expect(footprintCells(0.74, 1.5, 4)).toEqual([0]);
  expect(footprintCells(0.75, 1.5, 4)).toEqual([0, 1]);
  expect(footprintCells(1.24, 1.5, 4)).toEqual([0, 1]);
  expect(footprintCells(1.25, 1.5, 4)).toEqual([1]);
  expect(footprintCells(1, 2, 4)).toEqual([0, 1]);
});

it('matches exhaustive small capacity assignments including pinned slots', () => {
  let seed = 17;
  const random = () => {
    seed = (Math.imul(seed, 1664525) + 1013904223) >>> 0;
    return seed;
  };
  for (let trial = 0; trial < 160; trial++) {
    const n = 1 + (random() % 5),
      cells = 1 + (random() % 4),
      capacity = 1 + (random() % 2),
      pinned = Uint32Array.from(
        { length: cells },
        () => random() % (capacity + 1)
      ),
      rows = Array.from({ length: n }, () =>
        Array.from({ length: cells }, (_, i) => i).filter(
          () => random() % 3 !== 0
        )
      ),
      offsets = new Uint32Array(n + 1);
    rows.forEach((r, i) => (offsets[i + 1] = offsets[i] + r.length));
    const edges = Uint32Array.from(rows.flat()),
      used = Array.from(pinned);
    const brute = (at: number): number => {
      if (at === n) return 0;
      let best = brute(at + 1);
      for (const cell of rows[at])
        if (used[cell] < capacity) {
          used[cell]++;
          best = Math.max(best, 1 + brute(at + 1));
          used[cell]--;
        }
      return best;
    };
    const result = matchCells(offsets, edges, cells, capacity, pinned);
    expect(result.matched).toBe(brute(0));
    const assigned = Array.from(result.owners).filter((v) => v >= 0);
    expect(new Set(assigned).size).toBe(result.matched);
    result.owners.forEach((slot, row) => {
      if (slot >= 0) {
        expect(rows[row]).toContain(Math.floor(slot / capacity));
        expect(slot % capacity).toBeGreaterThanOrEqual(
          pinned[Math.floor(slot / capacity)]
        );
      }
    });
  }
});

it('shares cells across surfaces and discovers overlapping auxiliary owners through neighbors', () => {
  const layout = sampleHistoryLayout(2, 1),
    raw = new Uint32Array(layout.bytes / 4),
    fields = Object.fromEntries(
      layout.sampleArrays.map((a) => [a.name, a.offset / 4])
    );
  for (let i = 0; i < 2; i++) {
    raw[fields.births + i] = 1;
    raw[fields.surfaces + i * 2 + 1] = 0xffffffff;
  }
  const records = new Uint32Array(64),
    f = new Float32Array(records.buffer);
  for (let i = 0; i < 2; i++) {
    const at = i * 32;
    f[at] = i + 1;
    records[at + 3] = i;
    records[at + 5] = 1;
    f[at + 6] = 0.9;
    f[at + 7] = 0.5;
    records[at + 8] = 0;
    f[at + 12] = 0.9;
    f[at + 13] = 0.5;
    f[at + 14] = 0.5;
    records[at + 15] = 4;
    f[at + 22] = 0.9;
    f[at + 23] = 0.5;
    f[at + 24] = 0.5;
    records[at + 25] = 16;
  }
  const snapshot: FailureSnapshot = {
    width: 2,
    height: 1,
    depth: 1,
    layers: 1,
    capacity: 1,
    planeWidths: [2, 2, 1, 1],
    starts: [0, 2, 4, 5],
    recordWords: 32,
    searchRadius: 1,
    counters: Array(32).fill(0),
    records,
    occupancy: new Uint32Array([1, 1]),
  };
  const report = analyseRescuePlacement(snapshot, raw.buffer);
  expect(report.counts.noMatchingRasterLayer).toBe(2);
  expect(report.replays.find((r) => r.name === 'mixed-center')?.remaining).toBe(
    1
  );
  const overlap = report.replays.find(
    (r) => r.name === 'auxiliary-overlap-1.5'
  )!;
  expect(overlap.remaining).toBe(0);
  expect(overlap.neighborOwners).toBe(1);
  expect(overlap.auxiliaryAnchorMisses).toBe(0);
  expect(overlap.primaryQueryMisses).toBe(0);
});
