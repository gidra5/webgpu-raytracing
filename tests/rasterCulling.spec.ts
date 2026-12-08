import { mat4, quat } from 'gl-matrix';
import { describe, expect, it, vi } from 'vitest';
import {
  cacheFrustumIntersectsBounds,
  rasterCullCameraPlanes,
} from '../src/rasterCulling';
import { fromView, toView } from './support/cacheCoordinates';

vi.hoisted(() => {
  // Shader layout reflection reads this enum at import time. CPU tests need
  // only its numeric values; browser runs retain the native WebGPU enum.
  if (typeof GPUShaderStage === 'undefined')
    vi.stubGlobal('GPUShaderStage', { VERTEX: 1, FRAGMENT: 2, COMPUTE: 4 });
});

type Point = [number, number, number];
type Bounds = readonly [number, number, number, number];
const identity = mat4.create();
const bounds: Bounds = [1, 0.75, 1, 10];

// This oracle transforms individual points, then uses the fragment domain's
// perspective ratios. It does not share the culler's AABB/plane support math.
function transformPoint(point: Point, matrix: ArrayLike<number>): Point {
  return [
    matrix[0] * point[0] +
      matrix[4] * point[1] +
      matrix[8] * point[2] +
      matrix[12],
    matrix[1] * point[0] +
      matrix[5] * point[1] +
      matrix[9] * point[2] +
      matrix[13],
    matrix[2] * point[0] +
      matrix[6] * point[1] +
      matrix[10] * point[2] +
      matrix[14],
  ];
}

function pointInDomain(point: Point, range: Bounds, kind: number) {
  const [x, y, z] = point;
  if (
    z < range[2] ||
    z > range[3] ||
    Math.abs(x / z) > range[0] ||
    Math.abs(y / z) > range[1]
  )
    return false;
  if (kind === 1) return y >= 0;
  if (kind === 2) return y <= 0;
  if (kind === 3) return x >= 0;
  if (kind === 4) return x <= 0;
  return true;
}

function randomStream(seed: number) {
  return () => {
    seed = (Math.imul(seed, 1664525) + 1013904223) >>> 0;
    return (seed + 0.5) / 4294967296;
  };
}

describe('raster camera culling covectors', () => {
  it.each([0, 1, 2, 3, 4, 5])(
    'matches independent perspective and half-domain membership in view %i',
    (view) => {
      const range: Bounds = [1.25, 0.625, 0.5, 16];
      const random = randomStream(0x57a121e3 + view);
      const localPoints: Point[] = [
        [0, 0, 4],
        [1, 1, 4],
        [-1, -1, 4],
        [0, 0, 0.5],
        [0, 0, 16],
        [-5, 0, 4],
        [5, 0, 4],
        [0, -2.5, 4],
        [0, 2.5, 4],
        [0, 0, 0.25],
        [0, 0, 17],
        [-6, 0, 4],
        [6, 0, 4],
        [0, -3, 4],
        [0, 3, 4],
      ];
      for (let sample = 0; sample < 300; sample++)
        localPoints.push([
          random() * 50 - 25,
          random() * 30 - 15,
          random() * 24 - 4,
        ]);

      for (let kind = 0; kind < 5; kind++) {
        const planes = rasterCullCameraPlanes(view, range, kind);
        expect(planes).toHaveLength(7);
        planes.forEach((plane, i) => {
          expect(plane).toHaveLength(4);
          expect(plane.every(Number.isFinite)).toBe(true);
          if (i < 6 || kind > 0)
            expect(Math.hypot(plane[0], plane[1], plane[2])).toBeCloseTo(1, 12);
        });
        if (kind === 0) {
          expect(Math.hypot(...planes[6].slice(0, 3))).toBe(0);
          expect(planes[6][3]).toBe(1);
        }

        for (const local of localPoints) {
          const forward = fromView(local, view);
          const camera: Point = [forward[0], forward[1], -forward[2]];
          const accepted = planes.every(
            (p) =>
              p[0] * camera[0] + p[1] * camera[1] + p[2] * camera[2] + p[3] >=
              -1e-10
          );
          const projected = toView(
            [camera[0], camera[1], -camera[2]],
            view
          ) as Point;
          expect(
            accepted,
            `view ${view}, kind ${kind}, camera point ${camera}`
          ).toBe(pointInDomain(projected, range, kind));
        }
      }
    }
  );
});

describe('cache raster instance bounds culling', () => {
  it.each<{
    plane: string;
    min: Point;
    max: Point;
  }>([
    { plane: 'near', min: [-0.1, -0.1, 0.2], max: [0.1, 0.1, 0.8] },
    { plane: 'far', min: [-0.1, -0.1, 10.2], max: [0.1, 0.1, 11] },
    { plane: 'left', min: [-5, -0.1, 3], max: [-4.5, 0.1, 4] },
    { plane: 'right', min: [4.5, -0.1, 3], max: [5, 0.1, 4] },
    { plane: 'bottom', min: [-0.1, -4, 3], max: [0.1, -3.5, 4] },
    { plane: 'top', min: [-0.1, 3.5, 3], max: [0.1, 4, 4] },
  ])('rejects an AABB wholly outside the $plane plane', ({ min, max }) => {
    expect(cacheFrustumIntersectsBounds(min, max, identity, bounds, 0)).toBe(
      false
    );
  });

  it.each<{
    plane: string;
    min: Point;
    max: Point;
  }>([
    { plane: 'near', min: [-0.1, -0.1, 0.5], max: [0.1, 0.1, 1.5] },
    { plane: 'far', min: [-0.1, -0.1, 9.5], max: [0.1, 0.1, 10.5] },
    { plane: 'left', min: [-4.5, -0.1, 3], max: [-2.5, 0.1, 4] },
    { plane: 'right', min: [2.5, -0.1, 3], max: [4.5, 0.1, 4] },
    { plane: 'bottom', min: [-0.1, -3.5, 3], max: [0.1, -2, 4] },
    { plane: 'top', min: [-0.1, 2, 3], max: [0.1, 3.5, 4] },
  ])('keeps an AABB straddling the $plane plane', ({ min, max }) => {
    expect(cacheFrustumIntersectsBounds(min, max, identity, bounds, 0)).toBe(
      true
    );
  });

  it('keeps closed boundaries and tiny floating-point excursions beyond them', () => {
    const roundoff = 8 * Number.EPSILON;
    const points: Point[] = [
      [0, 0, 1],
      [0, 0, 10],
      [-3, 0, 3],
      [3, 0, 3],
      [0, -2.25, 3],
      [0, 2.25, 3],
      [0, 0, 1 - roundoff],
      [0, 0, 10 + roundoff],
      [3 + roundoff, 0, 3],
      [0, 2.25 + roundoff, 3],
    ];
    for (const point of points)
      expect(
        cacheFrustumIntersectsBounds(point, point, identity, bounds, 0),
        `boundary point ${point}`
      ).toBe(true);
  });

  it('keeps intersecting boxes even when no transformed corner is in the domain', () => {
    for (const [min, max] of [
      [
        [-10, -10, 2],
        [10, 10, 4],
      ],
      [
        [-0.1, -0.1, -100],
        [0.1, 0.1, 100],
      ],
    ] satisfies [Point, Point][]) {
      for (let corner = 0; corner < 8; corner++) {
        const point = min.map((v, axis) =>
          corner & (1 << axis) ? max[axis] : v
        ) as Point;
        expect(pointInDomain(point, bounds, 0)).toBe(false);
      }
      expect(cacheFrustumIntersectsBounds(min, max, identity, bounds, 0)).toBe(
        true
      );
    }
  });

  it.each([
    { kind: 1, axis: 1, sign: 1 },
    { kind: 2, axis: 1, sign: -1 },
    { kind: 3, axis: 0, sign: 1 },
    { kind: 4, axis: 0, sign: -1 },
  ])('uses the signed central half-domain for auxiliary kind $kind', (view) => {
    const accepted: Point = [-0.5, -0.5, 3];
    accepted[view.axis] = view.sign * 0.5;
    const rejected: Point = [...accepted];
    rejected[view.axis] *= -1;
    expect(
      cacheFrustumIntersectsBounds(
        accepted,
        accepted,
        identity,
        bounds,
        view.kind
      )
    ).toBe(true);
    expect(
      cacheFrustumIntersectsBounds(
        rejected,
        rejected,
        identity,
        bounds,
        view.kind
      )
    ).toBe(false);
    // XY has no auxiliary sign restriction.
    expect(
      cacheFrustumIntersectsBounds(rejected, rejected, identity, bounds, 0)
    ).toBe(true);

    const seam: Point = [...accepted];
    seam[view.axis] = 0;
    const justAcross: Point = [...seam];
    justAcross[view.axis] = -view.sign * 8 * Number.EPSILON;
    for (const point of [seam, justAcross])
      expect(
        cacheFrustumIntersectsBounds(point, point, identity, bounds, view.kind)
      ).toBe(true);

    const min: Point = [-0.5, -0.5, 2];
    const max: Point = [0.5, 0.5, 4];
    expect(
      cacheFrustumIntersectsBounds(min, max, identity, bounds, view.kind)
    ).toBe(true);
  });

  it('handles column-major rotations, nonuniform scales, and reflected instances', () => {
    const min: Point = [-1, -0.5, -0.25];
    const max: Point = [1, 0.5, 0.25];
    const rotation = quat.fromEuler(quat.create(), 31, 67, -23);
    for (const scale of [
      [2.5, 0.25, 1.75],
      [-2.5, 0.25, 1.75],
      [2.5, -0.25, -1.75],
    ] satisfies Point[]) {
      const matrix = mat4.fromRotationTranslationScale(
        mat4.create(),
        rotation,
        [0, 0, 4],
        scale
      );
      // The local origin is an actual contained point for every signed half.
      expect(transformPoint([0, 0, 0], matrix)).toEqual([0, 0, 4]);
      for (let kind = 0; kind < 5; kind++)
        expect(
          cacheFrustumIntersectsBounds(min, max, matrix, bounds, kind),
          `scale ${scale}, kind ${kind}`
        ).toBe(true);

      // Rotated/scaled extents must still permit useful whole-instance culling.
      for (const translation of [
        [30, 0, 4],
        [-30, 0, 4],
        [0, 30, 4],
        [0, -30, 4],
        [0, 0, -10],
        [0, 0, 30],
      ] satisfies Point[]) {
        mat4.fromRotationTranslationScale(matrix, rotation, translation, scale);
        expect(
          cacheFrustumIntersectsBounds(min, max, matrix, bounds, 0),
          `scale ${scale}, translation ${translation}`
        ).toBe(false);
      }
    }
  });

  it('never culls a transformed AABB with a densely sampled point inside the domain', () => {
    const random = randomStream(0x9e31b4d7);
    const witnessed = [0, 0, 0, 0, 0];
    const rejected = [0, 0, 0, 0, 0];
    const intervals = 6;
    for (let sample = 0; sample < 240; sample++) {
      const min = Array.from({ length: 3 }, () => random() * 6 - 3) as Point;
      const max = min.map((v) => v + 0.01 + random() * 4) as Point;
      const range: Bounds = [
        0.25 + random() * 1.75,
        0.25 + random() * 1.75,
        0.1 + random() * 2,
        7 + random() * 20,
      ];
      const scale = Array.from(
        { length: 3 },
        () => (random() < 0.5 ? -1 : 1) * (0.1 + random() * 4)
      ) as Point;
      const rotation = quat.fromEuler(
        quat.create(),
        random() * 360,
        random() * 360,
        random() * 360
      );
      const matrix = mat4.fromRotationTranslationScale(
        mat4.create(),
        rotation,
        [random() * 40 - 20, random() * 40 - 20, random() * 30 - 10],
        scale
      );

      if (sample % 2 === 0) {
        // Anchor an arbitrary grid point in the frustum, to guarantee coverage
        // of off-center contained points under every transform orientation.
        const local = min.map(
          (v, axis) =>
            v +
            ((max[axis] - v) * Math.floor(random() * (intervals + 1))) /
              intervals
        ) as Point;
        const transformed = transformPoint(local, matrix);
        const z = range[2] + (range[3] - range[2]) * (0.1 + random() * 0.8);
        const target: Point = [
          (random() * 1.8 - 0.9) * range[0] * z,
          (random() * 1.8 - 0.9) * range[1] * z,
          z,
        ];
        for (let axis = 0; axis < 3; axis++)
          matrix[12 + axis] += target[axis] - transformed[axis];
      }

      const hasWitness = [false, false, false, false, false];
      for (let x = 0; x <= intervals; x++)
        for (let y = 0; y <= intervals; y++)
          for (let z = 0; z <= intervals; z++) {
            const fractions = [x, y, z];
            const local = min.map(
              (v, axis) => v + ((max[axis] - v) * fractions[axis]) / intervals
            ) as Point;
            const point = transformPoint(local, matrix);
            for (let kind = 0; kind < 5; kind++)
              hasWitness[kind] ||= pointInDomain(point, range, kind);
          }

      for (let kind = 0; kind < 5; kind++) {
        const keep = cacheFrustumIntersectsBounds(
          min,
          max,
          matrix,
          range,
          kind
        );
        if (hasWitness[kind]) {
          witnessed[kind]++;
          expect(keep, `sample ${sample}, kind ${kind}`).toBe(true);
        }
        rejected[kind] += Number(!keep);
      }
    }
    // Ensure the deterministic sample exercises both outcomes in every kind.
    for (let kind = 0; kind < 5; kind++) {
      expect(
        witnessed[kind],
        `inside witnesses for kind ${kind}`
      ).toBeGreaterThan(40);
      expect(rejected[kind], `rejections for kind ${kind}`).toBeGreaterThan(20);
    }
  });
});
