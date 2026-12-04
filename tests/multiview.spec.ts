import { expect, it } from 'vitest';
import {
  defaultMultiviewSettings,
  PlaneSelection,
  validateMultiview,
} from '../src/multiview/types';
import {
  resolveCache,
  ownerView,
  toView,
  fromView,
  depthMap,
  depthInverse,
  phi,
  inversePhi,
  planeOrder,
  cacheRay,
  fragmentInterval,
  cellFor,
  type V3,
} from '../src/multiview/projection';
import { sparseIndex } from '../src/multiview/sparse';
import {
  buildSnapshot,
  packIndices,
  type CacheRecord,
} from '../src/multiview/cache';

const camera = {
  fov: Math.PI / 2,
  fovOrientation: 0,
  projectionType: 2,
  near: 0.01,
  far: 1000,
};
it('defaults to six enabled views, five planes and the agreed depth/capacity scales', () => {
  const s = defaultMultiviewSettings();
  expect(s.linearRange).toBe(4);
  expect(s.depthResolution).toBe(128);
  expect(s.reprojectionCapacityScale).toBe(2);
  expect(s.views).toHaveLength(6);
  expect(
    s.views.every(
      (v) =>
        v.enabled &&
        v.capacity === 0 &&
        v.capacityScale === 0.5 &&
        v.resolutionScale === 0.5 &&
        v.occupancyScale === 0.5 &&
        v.planes.length === 5 &&
        v.planes.every((p) => p.enabled)
    )
  ).toBe(true);
});
it('assigns shared view and far-depth boundaries to the owning cell', () => {
  const layout = resolveCache(defaultMultiviewSettings(), camera, 32, 32, 1),
    v = layout.views[0],
    xy = layout.layers.find(
      (d) => d.view === 0 && d.plane === 0 && d.layer === 0
    )!,
    xz = layout.layers.find(
      (d) => d.view === 0 && d.plane === 1 && d.layer === 0
    )!;
  expect(ownerView([layout.a, layout.b, 1], layout.a, layout.b)).toBe(0);
  expect(cellFor([v.halfU, v.halfV, 1], xy, v)).toEqual([31, 31]);
  expect(cellFor([v.halfU, 1, 0], xz, v)).toEqual([
    xz.width - 1,
    xz.height - 1,
  ]);
  expect(cellFor([v.halfU * 1.01, 0, 0], xy, v)).toBeUndefined();
});
it('tiles six angular domains, preserves seams and inverts view and logarithmic coordinates', () => {
  for (const ratio of [0.5, 1, 16 / 9, 3]) {
    const s = defaultMultiviewSettings(),
      layout = resolveCache(s, camera, Math.round(240 * ratio), 240, 1);
    for (let i = 0; i < 3000; i++) {
      const p: V3 = [
        10 * Math.sin(i * 7.3 + 0.1),
        10 * Math.sin(i * 9.1 + 0.3),
        10 * Math.sin(i * 3.7 + 0.7),
      ];
      const owner = ownerView(p, layout.a, layout.b),
        local = toView(p, owner),
        v = layout.views[owner];
      expect(Math.abs(local[0] / local[2])).toBeLessThanOrEqual(
        v.halfU + 1e-12
      );
      expect(Math.abs(local[1] / local[2])).toBeLessThanOrEqual(
        v.halfV + 1e-12
      );
      fromView(local, owner).forEach((x, k) => expect(x).toBeCloseTo(p[k], 12));
      inversePhi(phi(local, v), v).forEach((x, k) =>
        expect(x).toBeCloseTo(local[k], 10)
      );
    }
    expect(ownerView([layout.a, layout.b, 1], layout.a, layout.b)).toBe(0);
    for (const linearRange of [0, 4, 1e9])
      for (const v of resolveCache({ ...s, linearRange }, camera, 320, 180, 1)
        .views)
        for (const t of [0, 1e-7, 0.5, 1])
          expect(depthMap(depthInverse(t, v), v)).toBeCloseTo(t, 10);
  }
});
it('constructs center-out rays and conservative intervals independently of shading normals', () => {
  const layout = resolveCache(defaultMultiviewSettings(), camera, 64, 36, 1);
  for (const d of layout.layers.filter((d) => d.layer === 0)) {
    const v = layout.views[d.view],
      x = Math.floor(d.width / 2),
      y = Math.floor(d.height / 2),
      r = cacheRay(v, d, x, y);
    const t = (r.min + r.max) / 2,
      p = r.origin.map((o, k) => o + r.direction[k] * t) as unknown as V3;
    const n: V3 =
      d.plane === 0 ? [0, 0, 1] : d.plane < 3 ? [0, 1, 0] : [1, 0, 0];
    const interval = fragmentInterval(p, n, v, d, x, y)!;
    expect(interval).toBeDefined();
    expect(interval[0]).toBeLessThanOrEqual(interval[1]);
    const q = phi(p, v),
      depth =
        d.plane === 0 ? q[2] : d.plane < 3 ? Math.abs(q[1]) : Math.abs(q[0]);
    expect(depth).toBeGreaterThanOrEqual(interval[0] - 1e-10);
    expect(depth).toBeLessThanOrEqual(interval[1] + 1e-10);
  }
  for (const selection of [
    PlaneSelection.TransformedCell,
    PlaneSelection.WorldRay,
  ]) {
    const settings = { ...defaultMultiviewSettings(), selection },
      v = resolveCache(settings, camera, 320, 180, 1).views[0];
    expect(
      planeOrder([1, 0, 1], [-0.382683, 0, 0.92388], v, settings).length
    ).toBeGreaterThan(0);
  }
});
it('packs sparse edge tiles and ranks every occupied pixel without payload for empty cells', () => {
  const points = Array.from(
      { length: 137 },
      (_, i) => [i % 19, Math.floor(i / 19)] as const
    ),
    s = sparseIndex(19, 11, points);
  expect(s.count).toBe(points.length);
  const indices = points.map(([x, y]) => s.lookup(x, y));
  expect(new Set(indices).size).toBe(points.length);
  expect(Math.min(...indices)).toBe(0);
  expect(Math.max(...indices)).toBe(points.length - 1);
  expect(s.lookup(18, 10)).toBe(-1);
  expect(s.lookup(-1, 0)).toBe(-1);
});

it('retains known fragments without center-ray hits and attributes bounded losses', () => {
  const s = defaultMultiviewSettings();
  s.views.forEach((v) => {
    v.resolutionMode = 1;
    v.resolution = { u: 16, v: 16, w: 16 };
    v.capacity = 1;
    v.planes[0].layers = 2;
  });
  const layout = resolveCache(s, camera, 16, 16, 1),
    identity = (p: V3) => p;
  const point = (x: number, z: number, birth = 1): CacheRecord => ({
    position: [x, 0.1, z],
    normal: [0, 0, 1],
    radiance: [1, 0.5, 0.1],
    face: z === 2 ? 0 : 1,
    object: 0,
    side: 1,
    birth,
    priority: 0,
    updates: 7,
    lastUpdate: 8,
    flags: 0,
    lens: [0, 0],
  });
  const input = [
    point(0.1, 2),
    point(0.12, 2, 2),
    point(0.1, 3),
    point(0.1, -2),
    point(1e8, 1e8),
  ];
  const a = buildSnapshot(layout, input, [], identity, 2, true, false, 1e-4);
  expect(a.records.length).toBeGreaterThan(1);
  expect(a.outside).toBe(1);
  expect(a.records[0].updates).toBe(7);
  expect(a.records.some((p) => p.position[2] < 0)).toBe(true);
  const back = (p: V3): V3 => [-p[0], p[1], -p[2]];
  const b = buildSnapshot(
    layout,
    a.records,
    [],
    back,
    2,
    true,
    false,
    1e-4,
    a.neighbors
  );
  expect(b.records.length).toBe(a.records.length);
  const packed = packIndices(a);
  expect(packed.references.length).toBe(a.records.length);
  expect(new Set(packed.references).size).toBe(a.records.length);
  for (const f of a.fragments) {
    const d = layout.layers[f.dataset];
    expect(f.samples.length).toBeLessThanOrEqual(d.capacity);
  }
});

it('keeps shared GI counters and neighbors when a different lens reference survives', () => {
  const settings = defaultMultiviewSettings(),
    layout = resolveCache(settings, camera, 16, 16, 1);
  const a: CacheRecord = {
    position: [0.1, 0.1, 2],
    normal: [0, 0, 1],
    radiance: [1, 1, 1],
    face: 0,
    object: 0,
    side: 1,
    birth: 1,
    priority: 0,
    updates: 7,
    lastUpdate: 8,
    flags: 0,
    lens: [0, 0],
  };
  const b = { ...a, birth: 2, lens: [0.2, 0] as const },
    c = { ...a, position: [0.6, 0.1, 2] as V3, birth: 3 };
  const s = buildSnapshot(
    layout,
    [a, b, c],
    [],
    (p) => p,
    0,
    true,
    true,
    1e-4,
    new Uint32Array([2, 1, 0, 0, 0, 1]),
    1
  );
  expect(s.records).toHaveLength(2);
  expect(s.records[0].lens).toEqual([0.2, 0]);
  expect(s.records[0].updates).toBe(7);
  expect(Array.from(s.neighbors)).toEqual([1, 1, 0, 1]);
});

it('retains the same bounded population regardless of worklist arrival order', () => {
  const settings = defaultMultiviewSettings();
  settings.views[0].capacity = 2;
  settings.views[0].planes.forEach((p, i) => {
    p.enabled = i === 0;
    p.layers = 1;
  });
  const layout = resolveCache(settings, camera, 16, 16, 2);
  const records: CacheRecord[] = Array.from({ length: 8 }, (_, i) => ({
    position: [0.1 + i * 0.01, 0.1, 2],
    normal: [0, 0, 1],
    radiance: [1, 1, 1],
    face: 0,
    object: 0,
    side: 1,
    birth: 1,
    priority: i * 34567891,
    updates: 0,
    lastUpdate: 0,
    flags: 0,
    lens: [0, 0],
  }));
  for (const policy of [0, 1, 2]) {
    const retain = (input: CacheRecord[]) =>
      buildSnapshot(layout, input, [], (p) => p, policy, false, false, 1e-4)
        .records.map((r) => r.position[0])
        .sort();
    expect(retain(records)).toHaveLength(2);
    expect(retain(records.slice().reverse())).toEqual(retain(records));
  }
});

it.each([false, true])(
  'keeps reprojected collisions up to 2N without fresh growth (background %s)',
  (background) => {
    const settings = defaultMultiviewSettings();
    settings.views.forEach((v, i) => {
      v.enabled = i === 0;
      v.capacity = 1;
      v.planes.forEach((p, j) => {
        p.enabled = j === 0;
        p.layers = 1;
      });
    });
    const point = (x: number, birth: number): CacheRecord => ({
      position: [x, 0.1, 2],
      normal: [0, 0, 1],
      radiance: [1, 0.5, 0.1],
      face: 0,
      object: background ? 0xffffffff : 0,
      side: background ? 0 : 1,
      birth,
      priority: birth * 34567891,
      updates: 7,
      lastUpdate: 8,
      flags: 0,
      lens: [0, 0],
    });
    const layout = resolveCache(settings, camera, 16, 16, 1);
    const initial = buildSnapshot(
      layout,
      [point(0.14, 1), point(0.26, 2)],
      [],
      (p) => p,
      0,
      false,
      false,
      1e-4
    );
    expect(initial.records).toHaveLength(2);
    const shifted = (p: V3, direction = false): V3 => [
      p[0] - (direction && !background ? 0 : 0.04),
      p[1],
      p[2],
    ];
    const build = (records: CacheRecord[], inherited: number, policy: number) =>
      buildSnapshot(
        layout,
        records,
        [],
        shifted,
        policy,
        false,
        false,
        1e-4,
        undefined,
        0,
        0,
        inherited
      );
    for (const policy of [0, 1, 2]) {
      const migrated = build(initial.records, 2, policy);
      expect(migrated.records).toHaveLength(2);
      expect(migrated.capacityDropped).toBe(0);
      const fresh = [point(0.2, 3), point(0.21, 4), point(0.22, 5)];
      const updated = build([...migrated.records, ...fresh], 2, policy);
      expect(updated.records).toHaveLength(2);
      expect(updated.capacityDropped).toBe(3);
      if (background)
        expect(updated.backgroundGroups.flatMap((g) => g.samples)).toHaveLength(
          2
        );
      else expect(packIndices(updated).references).toHaveLength(2);
      if (policy === 0)
        expect(updated.records.map((r) => r.birth).sort()).toEqual([4, 5]);
      if (policy === 2)
        expect(updated.records.map((r) => r.birth).sort()).toEqual([1, 2]);
    }
    expect(
      build([point(0.2, 1), point(0.21, 2), point(0.22, 3)], 0, 0).records
    ).toHaveLength(1);
    settings.reprojectionCapacityScale = 1;
    expect(build(initial.records, 2, 0).records).toHaveLength(1);
  }
);

it('bounds reprojection grace at 128 inherited records while fresh capacity remains 64', () => {
  const settings = defaultMultiviewSettings();
  settings.views[0].capacity = 64;
  settings.views[0].planes.forEach((p, i) => {
    p.enabled = i === 0;
    p.layers = 1;
  });
  const layout = resolveCache(settings, camera, 16, 16, 64);
  const input: CacheRecord[] = Array.from({ length: 129 }, (_, i) => ({
    position: [0.1 + i * 0.0001, 0.1, 2],
    normal: [0, 0, 1],
    radiance: [1, 1, 1],
    face: 0,
    object: 0,
    side: 1,
    birth: i + 1,
    priority: 0,
    updates: 0,
    lastUpdate: 0,
    flags: 0,
    lens: [0, 0],
  }));
  const build = (inherited: number) =>
    buildSnapshot(
      layout,
      input,
      [],
      (p) => p,
      0,
      false,
      false,
      1e-4,
      undefined,
      0,
      0,
      inherited
    );
  expect(build(0).records).toHaveLength(64);
  expect(build(input.length).records).toHaveLength(128);
  settings.reprojectionCapacityScale = 64;
  expect(() => validateMultiview(settings)).not.toThrow();
  expect(build(input.length).records).toHaveLength(129);
  settings.reprojectionCapacityScale = 65;
  expect(() => validateMultiview(settings)).toThrow('capacity multiplier');
});
