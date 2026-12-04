import type { CacheLayout } from './projection';
import { geometryJobs } from './geometryJobs';

export const CACHE_PARAMETER_BYTES = 256 + 384 + 480 * 64;
export function cacheCellLayout(layout: CacheLayout) {
  const starts: number[] = [];
  let cells = 0;
  for (const d of layout.layers) {
    starts.push(cells);
    cells += d.width * d.height;
  }
  const backgrounds = Array<number>(6).fill(0xffffffff);
  let buckets = cells;
  for (let view = 0; view < 6; view++) {
    const d = layout.layers.find(
      (d) => d.view === view && d.plane === 0 && d.layer === 0
    );
    if (d) {
      backgrounds[view] = buckets;
      buckets += d.width * d.height;
    }
  }
  const first = Array.from(
    { length: 30 },
    (_, i) =>
      layout.layers.find((d) => d.view * 5 + d.plane === i && d.layer === 0)
        ?.index ?? 0xffffffff
  );
  let choices = 1;
  for (let v = 0; v < 6; v++) {
    const n = (plane: number) =>
      layout.layers.filter((d) => d.view === v && d.plane === plane).length;
    choices = Math.max(
      choices,
      n(0) + Math.max(n(1), n(2)) + Math.max(n(3), n(4))
    );
  }
  return { starts, cells, backgrounds, buckets, first, choices };
}
/** Shared immutable layout metadata. Counts, pool offsets and viewport work
 * addresses are owned by the controller, rather than this descriptor writer. */
export function writeCacheDescriptors(
  words: Uint32Array,
  layout: CacheLayout,
  tables?: Uint32Array
) {
  const floats = new Float32Array(words.buffer, words.byteOffset, words.length);
  floats.set([layout.a, layout.b, layout.near, layout.far], 44);
  for (const v of layout.views)
    floats.set(
      [
        v.halfU,
        v.halfV,
        v.near,
        v.far,
        v.b,
        v.logRange,
        v.scale,
        0,
        v.axes.u,
        v.axes.v,
        v.axes.w,
        0,
        0,
        0,
        0,
        0,
      ],
      64 + v.id * 16
    );
  const jobs = geometryJobs(layout);
  let first = 0;
  for (const d of layout.layers) {
    words.set(
      [
        d.view,
        d.plane,
        d.layer,
        d.width,
        d.height,
        d.capacity,
        tables?.[d.index * 8 + 6] ?? 0,
        tables?.[d.index * 8 + 7] ?? 0,
      ],
      160 + d.index * 16
    );
    words.set(
      jobs.descriptors.subarray(d.index * 4, d.index * 4 + 4),
      168 + d.index * 16
    );
    words.set(
      [first, d.layer ? d.index - 1 : 0xffffffff, 0, 0],
      172 + d.index * 16
    );
    first += d.width * d.height;
  }
}
