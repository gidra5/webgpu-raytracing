import { expect, it } from 'vitest';
import { defaultMultiviewSettings } from '../src/multiview/types';
import {
  resolveCache,
  triangleFragmentInterval,
  fragmentInterval,
  depthMap,
  type V3,
} from '../src/multiview/projection';
import { trianglePlane, type SurfaceTriangle } from '../src/multiview/surfaces';
import {
  buildSnapshot,
  surfaceKey,
  type CacheRecord,
} from '../src/multiview/cache';
import { geometryJobs } from '../src/multiview/geometryJobs';

const camera = {
  fov: Math.PI / 2,
  fovOrientation: 0,
  projectionType: 2,
  near: 0.01,
  far: 1000,
};
it('clips a sloping triangle to its actual footprint rather than extending its plane', () => {
  const layout = resolveCache(defaultMultiviewSettings(), camera, 16, 16, 1);
  const v = layout.views[0],
    d = layout.layers[0];
  const triangle: SurfaceTriangle = [
    [0.05, 0.05, 2],
    [0.15, 0.05, 2.2],
    [0.05, 0.15, 2],
  ];
  const plane = trianglePlane(triangle)!;
  const clipped = triangleFragmentInterval(triangle, v, d, 8, 8)!;
  const extended = fragmentInterval(plane.position, plane.normal, v, d, 8, 8)!;
  expect(clipped[0]).toBeCloseTo(depthMap(2, v), 6);
  expect(clipped[1]).toBeCloseTo(depthMap(2.2, v), 6);
  expect(clipped[1]).toBeLessThan(extended[1]);
  expect(triangleFragmentInterval(triangle, v, d, 0, 0)).toBeUndefined();
});

it('preserves the geometry and inherited population across repeated shuffled rebuilds', () => {
  const settings = defaultMultiviewSettings();
  settings.views.forEach((v, i) => {
    v.enabled = i === 0;
    v.capacity = 8;
  });
  const layout = resolveCache(settings, camera, 16, 16, 8);
  const triangles: SurfaceTriangle[] = [
    [
      [-0.2, -0.2, 2],
      [0.4, -0.2, 2],
      [0.4, 0.4, 2],
    ],
    [
      [-0.2, -0.2, 2],
      [-0.2, 0.4, 2],
      [0.4, 0.4, 2],
    ],
    [
      [-0.2, -0.2, 2.01],
      [0.4, -0.2, 2.01],
      [0.4, 0.4, 2.01],
    ],
    [
      [-0.2, -0.2, 2.01],
      [-0.2, 0.4, 2.01],
      [0.4, 0.4, 2.01],
    ],
  ];
  const records: CacheRecord[] = triangles.flatMap((t, face) =>
    [0.2, 0.5, 0.8].map((a, birth) => ({
      position: t[0].map(
        (x, k) => x * 0.2 + t[1][k] * a * 0.8 + t[2][k] * (1 - a) * 0.8
      ) as unknown as V3,
      // Deliberately use non-geometric shading normals. Plane assignment must
      // depend on the triangle, rather than which shading sample discovered it.
      normal: [1, 0, 0] as V3,
      radiance: [0.2, 0.4, 0.6] as V3,
      face,
      object: 0,
      side: 1,
      birth: birth + 1,
      priority: face * 1337,
      updates: 17,
      lastUpdate: 23,
      flags: 0,
      lens: [0, 0] as const,
    }))
  );
  const surface = (_: number, face: number) => triangles[face];
  for (const policy of [0, 1, 2]) {
    let previous = buildSnapshot(
      layout,
      records,
      [],
      (p) => p,
      policy,
      true,
      false,
      1e-5,
      undefined,
      0,
      0,
      0,
      surface
    );
    expect(previous.records.length).toBeGreaterThan(0);
    const expected = previous.records.map(surfaceKey).sort();
    const geometry = previous.fragments.map(({ min, max, samples, ...f }) => f);
    for (let n = 0; n < 6; n++) {
      const diagnostics: Parameters<typeof buildSnapshot>[14] = [];
      const next = buildSnapshot(
        layout,
        [...previous.records].reverse(),
        [...geometry].reverse(),
        (p) => p,
        policy,
        true,
        false,
        1e-5,
        undefined,
        0,
        0,
        previous.records.length,
        surface,
        previous,
        diagnostics
      );
      expect(diagnostics).toEqual([]);
      expect(next.records.map(surfaceKey).sort()).toEqual(expected);
      expect(
        next.records.every((r) => r.updates === 17 && r.lastUpdate === 23)
      ).toBe(true);
      previous = next;
    }
  }
});

it('batches a complete geometry domain once and shares only identical ray grids', () => {
  const settings = defaultMultiviewSettings();
  settings.views.forEach((v) => {
    v.resolutionScale = 1;
  });
  const layout = resolveCache(settings, camera, 160, 90, 1);
  const jobs = geometryJobs(layout, 65536);
  expect(jobs.commands[0].first).toBe(0);
  let first = 0;
  for (const c of jobs.commands) {
    expect(c.first).toBe(first);
    expect(c.traversals).toBeLessThanOrEqual(65536);
    expect(c.count).toBeGreaterThan(0);
    first += c.count;
  }
  expect(first).toBe(jobs.pixels);
  expect(jobs.traversals).toBeLessThan(
    layout.layers.reduce(
      (sum, d) => sum + d.width * d.height * (d.layer + 1),
      0
    )
  );
  for (const d of layout.layers) {
    const j = jobs.descriptors.subarray(d.index * 4, d.index * 4 + 4);
    expect(j[1] - j[0]).toBe(d.width * d.height);
    expect(j[2]).toBeGreaterThan(0);
  }
});

it('keeps distinct deep cells when a non-power-of-two grid splits one primary cell', () => {
  const settings = defaultMultiviewSettings();
  settings.views.forEach((v, i) => {
    v.enabled = i === 0;
    v.capacity = 4;
    v.planes.forEach((p, j) => {
      p.enabled = j === 0;
      p.layers = 2;
    });
  });
  const layout = resolveCache(settings, camera, 9, 9, 4);
  expect(layout.layers.map((d) => d.width)).toEqual([9, 5]);
  const triangles: SurfaceTriangle[] = [
    [
      [-4, -4, 2],
      [4, -4, 2],
      [0, 4, 2],
    ],
    [
      [-4, -4, 4],
      [4, -4, 4],
      [0, 4, 4],
    ],
  ];
  const point = (x: number): CacheRecord => ({
    position: [x, 0.2, 4],
    normal: [0, 0, 1],
    radiance: [1, 1, 1],
    face: 1,
    object: 0,
    side: 1,
    birth: 1,
    priority: 0,
    updates: 0,
    lastUpdate: 0,
    flags: 0,
    lens: [0, 0],
  });
  const records = [point(0.6), point(1)];
  const geometry = [
    {
      dataset: 0,
      x: 5,
      y: 4,
      position: [0.4, 0.1, 2] as V3,
      normal: [0, 0, 1] as V3,
      face: 0,
      object: 0,
    },
  ];
  const snapshot = buildSnapshot(
    layout,
    records,
    geometry,
    (p) => p,
    0,
    false,
    false,
    1e-5,
    undefined,
    0,
    0,
    0,
    (_, f) => triangles[f]
  );
  expect(snapshot.records).toHaveLength(2);
  expect(
    snapshot.fragments
      .filter((f) => f.dataset === 1 && f.samples.length)
      .map((f) => f.x)
      .sort()
  ).toEqual([2, 3]);
});
