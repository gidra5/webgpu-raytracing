export type RasterRect = {
  x: number;
  y: number;
  width: number;
  height: number;
};

/** Bottom-left packing keeps projections rectangular without reserving a full
 * row for every short view. Scissoring isolates their raster regions. */
export function packRasterAtlas(
  sizes: { width: number; height: number }[],
  limit: number
) {
  const order = sizes
    .map((s, i) => ({ ...s, i }))
    .sort((a, b) => b.height - a.height);
  const minimum = Math.max(...sizes.map((s) => s.width));
  if (minimum > limit || sizes.some((s) => s.height > limit))
    throw Error('Geometry raster atlas exceeds the device texture limits.');
  const widths = new Set([minimum, limit]);
  for (
    let width = minimum;
    width < limit;
    width = Math.max(width + 1, Math.ceil(width * 1.25))
  )
    widths.add(width);
  widths.add(
    Math.min(
      limit,
      sizes.reduce((n, s) => n + s.width, 0)
    )
  );
  let best: { width: number; height: number; rects: RasterRect[] } | undefined;
  for (const width of widths) {
    const rects: RasterRect[] = [];
    for (const s of order) {
      const placed = rects.filter(Boolean);
      const xs = [0, ...placed.map((r) => r.x + r.width)].sort((a, b) => a - b);
      const ys = [0, ...placed.map((r) => r.y + r.height)].sort(
        (a, b) => a - b
      );
      let next: RasterRect | undefined;
      for (const y of ys) {
        for (const x of xs) {
          if (x + s.width > width || y + s.height > limit) continue;
          if (
            placed.some(
              (r) =>
                x < r.x + r.width &&
                x + s.width > r.x &&
                y < r.y + r.height &&
                y + s.height > r.y
            )
          )
            continue;
          next = { x, y, width: s.width, height: s.height };
          break;
        }
        if (next) break;
      }
      if (!next) break;
      rects[s.i] = next;
    }
    if (rects.filter(Boolean).length !== sizes.length) continue;
    const used = Math.max(...rects.map((r) => r.x + r.width));
    const height = Math.max(...rects.map((r) => r.y + r.height));
    if (!best || used * height < best.width * best.height)
      best = { width: used, height, rects };
  }
  if (!best)
    throw Error('Geometry raster atlas exceeds the device texture limits.');
  return best;
}

let batching = true;
/** Development comparison only. Both modes use identical storage and shaders. */
export function setRasterBatchingEnabled(value: boolean) {
  if (import.meta.env.DEV) batching = value;
}
export const rasterBatchingEnabled = () => !import.meta.env.DEV || batching;
