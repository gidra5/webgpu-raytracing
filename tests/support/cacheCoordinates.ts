import type { V3, CacheView } from '../../src/multiview/projection';

/** Positive forward z, relative to the display camera's right/up/forward basis. */
export function toView(p: V3, id: number): V3 {
  const [x, y, z] = p;
  switch (id) {
    case 0:
      return [x, y, z];
    case 1:
      return [-x, y, -z];
    case 2:
      return [-z, y, x];
    case 3:
      return [z, y, -x];
    case 4:
      return [x, -z, y];
    default:
      return [x, z, -y];
  }
}

export function fromView(p: V3, id: number): V3 {
  const [x, y, z] = p;
  switch (id) {
    case 0:
      return [x, y, z];
    case 1:
      return [-x, y, -z];
    case 2:
      return [z, y, -x];
    case 3:
      return [-z, y, x];
    case 4:
      return [x, z, -y];
    default:
      return [x, -z, y];
  }
}

export function ownerView(p: V3, a: number, b: number) {
  const x = Math.abs(p[0]) / a,
    y = Math.abs(p[1]) / b,
    z = Math.abs(p[2]);
  if (z >= x && z >= y) return p[2] >= 0 ? 0 : 1;
  if (x >= y) return p[0] >= 0 ? 2 : 3;
  return p[1] >= 0 ? 4 : 5;
}

export function depthMap(z: number, v: CacheView) {
  return Math.log1p((z - v.near) / (v.b + v.near)) / v.logRange;
}

export function depthInverse(w: number, v: CacheView) {
  return v.near + (v.b + v.near) * Math.expm1(w * v.logRange);
}

export function phi(p: V3, v: CacheView): V3 {
  return [p[0] / p[2], p[1] / p[2], depthMap(p[2], v)];
}

export function inversePhi(q: V3, v: CacheView): V3 {
  const z = depthInverse(q[2], v);
  return [q[0] * z, q[1] * z, z];
}
