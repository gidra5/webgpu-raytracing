import type { CacheLayout } from './projection';

/** Geometry rays with identical origins/directions share their traversal. Layers
 * with different grids remain separate jobs: their center rays are different. */
export function geometryJobs(layout: CacheLayout, budget = 65536) {
  if (!Number.isInteger(budget) || budget < 16)
    throw Error('Geometry job budget must be an integer of at least 16');
  const descriptors = new Uint32Array(layout.layers.length * 4);
  const commands: { first: number; count: number; traversals: number }[] = [];
  let cursor = 0,
    first = 0,
    count = 0,
    traversals = 0,
    totalTraversals = 0;
  const flush = () => {
    if (count) commands.push({ first, count, traversals });
    first = cursor;
    count = 0;
    traversals = 0;
  };
  for (let i = 0; i < layout.layers.length; ) {
    const d = layout.layers[i];
    let end = i + 1;
    while (end < layout.layers.length) {
      const other = layout.layers[end];
      if (
        other.view !== d.view ||
        other.plane !== d.plane ||
        other.width !== d.width ||
        other.height !== d.height
      )
        break;
      end++;
    }
    const pixels = d.width * d.height;
    const peels = layout.layers[end - 1].layer + 1;
    for (let j = i; j < end; j++)
      descriptors.set([cursor, cursor + pixels, end - i, peels], j * 4);
    let remaining = pixels;
    while (remaining) {
      const available = Math.floor((budget - traversals) / peels);
      if (!available) {
        flush();
        continue;
      }
      const n = Math.min(remaining, available);
      cursor += n;
      count += n;
      traversals += n * peels;
      totalTraversals += n * peels;
      remaining -= n;
      if (traversals + peels > budget) flush();
    }
    i = end;
  }
  flush();
  return { descriptors, commands, pixels: cursor, traversals: totalTraversals };
}
