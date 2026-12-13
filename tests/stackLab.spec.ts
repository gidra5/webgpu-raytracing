import { nearbyPose } from '../src/geometryRaster';
import { mat4 } from 'gl-matrix';
import { geometryGrid, indexGrid, useScaledGrid } from '../src/geometryGrid';
import { regionErrors } from '../scripts/support/stack-regions';
import { createGPU } from '../src/gpu';
import { GeometryOracle } from '../scripts/support/stack-compare';
import { expect, it } from 'vitest';
import {
  atlasOffsets,
  compactMaps,
  compactSlices,
  unpackAtlas,
} from '../scripts/support/stack-atlas';
import { scaledBinLayout } from '../scripts/support/adaptive-scale';
import { Lineage, survival } from '../scripts/support/stack-audit';
import {
  labOptions,
  labSizes,
  stackOffsets,
  labFragment,
  labFinish,
} from '../scripts/support/stack-lab';
import { compareGeometry } from '../scripts/support/adaptive-benchmark';
import { chunkOrder } from '../scripts/support/stack-chunks';
import type { Model, Material } from '../src/scene/geometry';

it('uses history only for small relative camera changes, even far from the origin', () => {
  const a = mat4.fromTranslation(mat4.create(), [200, -50, 1000]);
  function move(angle: number, x: number) {
    const delta = mat4.fromYRotation(mat4.create(), angle);
    delta[12] = x;
    return nearbyPose(a, mat4.multiply(delta, delta, a));
  }
  expect(move(0, 0)).toBe(true);
  expect(move(0.015, 0.2)).toBe(true);
  expect(move(0.03, 0)).toBe(false);
  expect(move(0, 0.3)).toBe(false);
});

it('keeps shallow low-overdraw grids dense', () => {
  expect(useScaledGrid(1, 9000)).toBe(false);
  expect(useScaledGrid(2, 4095)).toBe(false);
  expect(useScaledGrid(2, 4096)).toBe(true);
  expect(useScaledGrid(8, 16)).toBe(true);
});

it('addresses all and only scaled cell centers for odd atlas sizes', () => {
  const planes = [
    { width: 17, height: 11, x: 0, y: 0 },
    { width: 15, height: 9, x: 17, y: 2 },
  ];
  for (const scale of [50, 75, 875, 100])
    for (const k of [2, 4, 8, 16]) {
      const o = labOptions('lab+r2+scale' + scale, k);
      const mask = scaledBinLayout(32, 11, k, planes, o.scale).requests;
      const { slices, count, words } = atlasOffsets(mask);
      expect(slices).toBe(compactSlices(o, planes, 32, 11));
      expect(count).toBeLessThanOrEqual((slices - 1) * mask.length);
      const tex = { depthOrArrayLayers: slices } as GPUTexture;
      compactMaps.set(tex, { layers: k, mask });
      const data = Uint32Array.from(
        { length: slices * mask.length * 3 },
        (_, i) => i + 1
      );
      const cells = unpackAtlas(tex, data);
      let flat = 0;
      for (let p = 0; p < mask.length; p++) {
        if (words[p * 2 + 1] !== flat) throw Error('Wrong prefix');
        for (let l = 0; l < k; l++) {
          const at = (p * k + l) * 3;
          if (l && !(mask[p] & (1 << l))) {
            if (cells[at + 2] !== 0xffffffff)
              throw Error('missing empty sentinel');
            continue;
          }
          const physical = l
            ? (flat % mask.length) * slices + 1 + Math.floor(flat / mask.length)
            : p * slices;
          if (cells[at] !== data[physical * 3])
            throw Error('packed tail alias');
          if (l) flat++;
        }
      }
      expect(flat).toBe(count);
    }
});
it('keeps capacity fixed separately from fixing overflow bytes', () => {
  const size = (extra: string) =>
    labSizes(labOptions('lab' + extra, 8), 32768, false);
  for (const block of [2, 4, 8]) {
    const words = size('+block' + block)[2] - 1024;
    expect((words / (8 * block + 4)) * block).toBe(32768 * 7);
    expect(size('+page' + block + '+budget')[2]).toBeLessThanOrEqual(
      size('')[2]
    );
  }
});
it('never emits profiling atomics or unresolved templates in timed shaders', () => {
  for (const name of [
    'lab',
    'lab+wide+tiles',
    'lab+mid+slots',
    'lab+r3+pack',
    'lab+r3+thin+pack',
    'lab+r3+thin+sparse+wide+split+pack',
    'lab+r3+thin+sparse+wide+confirm+nearfirst',
    'lab+r3+thin+pack+wide+longest+spillonly+slack50',
    'lab+split+simple',
    'lab+block4+early',
  ]) {
    const o = labOptions(name, 8);
    for (const local of [true, false]) {
      const code =
        labFragment(o, 1, true, local, false, false) +
        labFinish(o, true, local, false, false);
      expect(code).not.toContain('$' + '{');
      expect(code).not.toContain('stats[');
      if (o.pack)
        expect(code).toContain(
          'textureStore(outputMap,vec2i(addr.xy),addr.z-1u,'
        );
    }
  }
});
it('matches once across shifted ranks and ignores unsampled rank holes', () => {
  const ref = Uint32Array.of(1, 2, 3, 2, 3, 4, 3, 4, 5);
  const observed = Uint32Array.of(1, 2, 3, 0, 0, 0, 3, 4, 5);
  const [r] = compareGeometry([ref], [observed], 3, [Uint16Array.of(4)], true);
  expect([r.gaps, r.front, r.requestedMatches, r.missing]).toEqual([
    0, 0, 1, 1,
  ]);
});
it('counts a duplicate owner once and separates recycling from migration', () => {
  const ids = new Lineage();
  const read = (...values: number[]) =>
    ids.identify(
      { rows: Uint32Array.from(values), labels: ['0/0/0', '1/3/1'] },
      false
    );
  const before = ids.identify({
    rows: Uint32Array.of(7, 1, 0, 4, 0x80000003, 4, 3, 2, 4, 1, 0, 1),
    labels: ['0/0/0', '1/3/1'],
  });
  const control = read(7, 1, 4, 4, 0x80000003, 4);
  const candidate = read(3, 2, 1, 1, 0, 1, 3, 2, 4, 1, 0, 1, 7, 3, 0, 1, 0, 1);
  expect(survival(before, candidate, control)).toMatchObject({
    retained: 1,
    admitted: 1,
    evicted: 1,
    recovered: 1,
    moved: 1,
    mass: 4,
    lostPaths: 1,
    completed: 1,
    depth: 3,
  });
});
it('clusters shared mesh geometry once while preserving primitive IDs', () => {
  const m = {
    vertices: [[0, 0, 0]],
    faces: Array.from({ length: 257 }, (_, i) => ({
      points: [{ position: 0 }],
      e1: [1, i, 0],
      e2: [0, 1, i],
      area: 1,
      materialIdx: i % 3,
    })),
  } as unknown as Model;
  const mats = [
    {},
    { alphaCutoff: 0.5 },
    { alphaCutoff: 0.5, baseColorTexture: {} },
  ] as Material[];
  for (const method of ['area', 'longest', 'morton']) {
    const { ids, ends } = chunkOrder(
      [m, { source: m } as Model],
      mats,
      labOptions('lab+split+' + method, 8)
    );
    expect(Array.from(ids.slice().sort())).toEqual(m.faces.map((_, i) => i));
    expect(ends).toEqual([4, 8, 12]);
  }
});

it('reuses compact hit slots only across separate bands', () => {
  const { index, capacity } = stackOffsets(
    Uint16Array.of(0, 2, 4, 0, 2, 2, 0, 2, 0, 4),
    4
  );
  expect(Array.from(index)).toEqual([0, 0, 1, 0, 0, 1, 0, 2, 0, 0]);
  expect(capacity).toEqual(3);
  expect(() => labOptions('lab+sparse', 8)).toThrow();
});

it('checks identities, depth, normal and visibility after a sparse rank shift on GPU', async () => {
  const gpu = await createGPU(new OffscreenCanvas(1, 1).getContext('webgpu')!);
  const { device: d } = gpu;
  const oracle = new GeometryOracle(d);
  d.pushErrorScope('validation');
  try {
    const texture = (label: string, format: GPUTextureFormat, n: number) =>
      d.createTexture({
        label,
        size: [1, 1, n],
        format,
        usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST,
      });
    const source = texture('secondary', 'rgba32uint', 3);
    const vis = texture('Visibility secondary', 'rgba32float', 12);
    const write = (t: GPUTexture, z: number, row: number[]) =>
      d.queue.writeTexture(
        { texture: t, origin: [0, 0, z] },
        t.format === 'rgba32float'
          ? new Float32Array(row)
          : new Uint32Array(row),
        {},
        [1, 1]
      );
    for (let i = 0; i < 3; i++) write(source, i, [1 + i, 8 + i, 2, 0]);
    await oracle.compare('pair', [source, vis], true);
    const candidate = texture('secondary', 'rgba32uint', 2);
    write(candidate, 0, [1, 8, 2, 0]);
    write(candidate, 1, [3, 10, 2, 0]);
    write(vis, 4, [0, 1, 0, 0]);
    const mask = Uint16Array.of(2);
    compactMaps.set(candidate, { layers: 3, mask });
    const [s] = await oracle.compare(
      'pair',
      [candidate, vis],
      false,
      [mask],
      true
    );
    expect(await d.popErrorScope()).toBeNull();
    expect(s).toMatchObject({
      deeper: 2,
      missing: 1,
      requested: 1,
      requestedMatches: 0,
      front: 0,
      deeperPayload: 1,
      gaps: 0,
    });
    const g = texture('main', 'rgba32float', 2),
      ids = texture('ids', 'rg32uint', 2);
    write(g, 0, [0, 1, 0, 1]);
    write(g, 1, [0, 1, 0, 2]);
    await oracle.compare('main', [g, ids], true);
    write(g, 0, [1, 0, 0, 1]);
    write(ids, 1, [1, 1]);
    const [m] = await oracle.compare('main', [g, ids], false);
    expect(m).toMatchObject({
      front: 0,
      frontPayload: 1,
      deeper: 1,
      missing: 1,
      redundant: 1,
    });
    write(ids, 0, [9, 4]);
    const inspectFront = async () =>
      (await oracle.compare('main', [g, ids], false))[0];
    expect(await inspectFront()).toMatchObject({
      frontTies: 1,
      frontDepth: 0,
      frontCoverage: 0,
    });
    write(g, 0, [0, 1, 0, 1 + 2 ** -23]);
    expect(await inspectFront()).toMatchObject({
      frontTies: 0,
      frontDepth: 1,
      maxDepthULP: 1,
    });
    write(ids, 0, [0xffffffff, 0xffffffff]);
    expect(await inspectFront()).toMatchObject({
      frontTies: 0,
      frontDepth: 0,
      frontCoverage: 1,
    });
  } finally {
    oracle.dispose();
    d.destroy();
  }
});

it('separates material errors and changed-instance coverage from dark pixels', () => {
  const a = Float32Array.of(1, 1, 1, 1, 1, 1, 1, 1),
    b = Float32Array.of(1, 1, 1, 1, 0, 0, 0, 0);
  const metrics = regionErrors(
    a,
    b,
    2,
    Uint32Array.of(0x40000001, 0x80000002),
    Uint32Array.of(0x40000001, 0)
  );
  expect(metrics.metal.rmse).toEqual(0);
  expect(metrics.glass.rmse).toEqual(1);
  expect(metrics.transition.missing).toEqual(1);
  expect(metrics.silhouette.count).toEqual(2);
});

it('sizes the low-layer inline floor independently of resolve ranks', () => {
  for (const k of [2, 4, 8, 16]) {
    const opts = labOptions('lab+r3+thin+wide+short+sparse+floor16', k);
    expect(opts.inline).toBe(Math.max(k * 2, 16));
    expect(opts.capacity).toBe(k + 4);
  }
  expect(() => labOptions('lab+floor16+slots', 4)).toThrow();
});

it('preserves sparse layer ranks across raster strips and non-nested grids', () => {
  const planes = [
    { width: 35, height: 17, x: 0, y: 0 },
    { width: 12, height: 21, x: 35, y: 4 },
  ];
  for (const k of [2, 4, 8, 16]) {
    for (const scale of [0.5, 0.75, 0.875]) {
      const g = geometryGrid(47, 25, k, planes, scale)!;
      const expected = atlasOffsets(g.mask);
      expect(g.slices).toBe(expected.slices);
      for (const rows of [1, 7, 25]) {
        const pixels = rows * 47;
        const capacity = indexGrid(g, pixels);
        let count = 0;
        for (let i = 0; i < g.mask.length; i++) {
          if (i % pixels === 0) count = 0;
          if (
            g.words[i * 4] !== expected.words[i * 2] ||
            g.words[i * 4 + 1] !== expected.words[i * 2 + 1]
          )
            throw Error('Layer alias');
          if (g.mask[i] && (g.words[i * 4 + 2] !== count++ || count > capacity))
            throw Error('Strip alias');
        }
      }
    }
  }
  expect(geometryGrid(47, 25, 1, planes, 0.75)).toBeUndefined();
  expect(geometryGrid(47, 25, 8, planes, 1)).toBeUndefined();
});

it('keeps equal centroids deterministic across median splits and partial chunks', () => {
  for (const n of [65, 127, 128, 129, 841]) {
    const mesh = {
      vertices: [[0, 0, 0]],
      faces: Array.from({ length: n }, (_, i) => ({
        points: [{ position: 0 }],
        e1: [3 * ((i * 101) % 37), 0, 0],
        e2: [0, 1, 0],
        area: 1,
        materialIdx: 0,
      })),
    } as unknown as Model;
    const { ids } = chunkOrder([mesh], [], labOptions('lab+longest', 8));
    const sorted = Array.from({ length: n }, (_, i) => i).sort(
      (i, j) => ((i * 101) % 37) - ((j * 101) % 37) || i - j
    );
    expect(Array.from(ids)).toEqual(sorted);
  }
});
