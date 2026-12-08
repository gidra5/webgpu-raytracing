import type { BoundingVolume } from '../bv';

/** Binned surface-area split over complete instance bounds. */
export function instancePartition(
  bounds: BoundingVolume[],
  ids: number[]
): [number[], number[]] | undefined {
  const bins = 16;
  const area = (lo: number[], hi: number[]) => {
    const x = Math.max(0, hi[0] - lo[0]);
    const y = Math.max(0, hi[1] - lo[1]);
    const z = Math.max(0, hi[2] - lo[2]);
    return 2 * (x * y + y * z + z * x);
  };
  let best = Infinity;
  let split:
    | { axis: number; low: number; scale: number; bin: number }
    | undefined;
  for (let axis = 0; axis < 3; axis++) {
    let low = Infinity,
      high = -Infinity;
    for (const id of ids) {
      const c = (bounds[id].min[axis] + bounds[id].max[axis]) * 0.5;
      low = Math.min(low, c);
      high = Math.max(high, c);
    }
    if (!(high > low)) continue;
    const scale = bins / (high - low);
    const buckets = Array.from({ length: bins }, () => ({
      count: 0,
      lo: [Infinity, Infinity, Infinity],
      hi: [-Infinity, -Infinity, -Infinity],
    }));
    for (const id of ids) {
      const center = (bounds[id].min[axis] + bounds[id].max[axis]) * 0.5;
      const b = buckets[Math.min(bins - 1, Math.floor((center - low) * scale))];
      b.count++;
      for (let a = 0; a < 3; a++) {
        b.lo[a] = Math.min(b.lo[a], bounds[id].min[a]);
        b.hi[a] = Math.max(b.hi[a], bounds[id].max[a]);
      }
    }
    const suffix = new Float64Array(bins);
    let count = 0,
      lo = [Infinity, Infinity, Infinity],
      hi = [-Infinity, -Infinity, -Infinity];
    for (let b = bins - 1; b >= 0; b--) {
      count += buckets[b].count;
      for (let a = 0; a < 3; a++) {
        lo[a] = Math.min(lo[a], buckets[b].lo[a]);
        hi[a] = Math.max(hi[a], buckets[b].hi[a]);
      }
      suffix[b] = count ? count * area(lo, hi) : 0;
    }
    count = 0;
    lo = [Infinity, Infinity, Infinity];
    hi = [-Infinity, -Infinity, -Infinity];
    for (let b = 0; b < bins - 1; b++) {
      count += buckets[b].count;
      for (let a = 0; a < 3; a++) {
        lo[a] = Math.min(lo[a], buckets[b].lo[a]);
        hi[a] = Math.max(hi[a], buckets[b].hi[a]);
      }
      if (!count || count === ids.length) continue;
      const cost = count * area(lo, hi) + suffix[b + 1];
      // Stable axis/bin order resolves equal costs consistently.
      if (cost < best) {
        best = cost;
        split = { axis, low, scale, bin: b };
      }
    }
  }
  if (!split) return undefined;
  const { axis, low, scale, bin } = split;
  const left: number[] = [],
    right: number[] = [];
  for (const id of ids) {
    const center = (bounds[id].min[axis] + bounds[id].max[axis]) * 0.5;
    (Math.min(bins - 1, Math.floor((center - low) * scale)) <= bin
      ? left
      : right
    ).push(id);
  }
  return left.length && right.length ? [left, right] : undefined;
}
