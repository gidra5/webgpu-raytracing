import type { V3 } from './projection';

export type SurfaceTriangle = readonly [V3, V3, V3];
export type SurfaceLookup = (
  object: number,
  face: number
) => SurfaceTriangle | undefined;

/** A triangle's geometric plane is independent of the particular ray hit used
 * to discover it. Shading normals and material seams do not alter this plane. */
export function trianglePlane(t: SurfaceTriangle) {
  const a = t[1].map((x, i) => x - t[0][i]),
    b = t[2].map((x, i) => x - t[0][i]);
  const n: V3 = [
    a[1] * b[2] - a[2] * b[1],
    a[2] * b[0] - a[0] * b[2],
    a[0] * b[1] - a[1] * b[0],
  ];
  const length = Math.hypot(...n);
  return length > 0 && Number.isFinite(length)
    ? { position: t[0], normal: n.map((x) => x / length) as unknown as V3 }
    : undefined;
}
