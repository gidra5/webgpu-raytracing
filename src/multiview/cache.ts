import {
  fragmentInterval,
  triangleFragmentInterval,
  phi,
  planeOrder,
  planePoint,
  cellFor,
  cellPath,
  ownerView,
  toView,
  depthInverse,
  type CacheLayout,
  type V3,
} from './projection';
import { sparseIndex } from './sparse';
import {
  trianglePlane,
  type SurfaceLookup,
  type SurfaceTriangle,
} from './surfaces';

/** Transfer records are temporary. Persistent GPU storage is columnar. */
export const TRANSFER_WORDS = 20;
export type CacheRecord = {
  position: V3;
  normal: V3;
  radiance: V3;
  face: number;
  object: number;
  side: number;
  birth: number;
  priority: number;
  updates: number;
  lastUpdate: number;
  flags: number;
  lens: readonly [number, number];
};
export type Fragment = {
  dataset: number;
  x: number;
  y: number;
  position: V3;
  normal: V3;
  face: number;
  object: number;
  min: number;
  max: number;
  samples: number[];
};
export type CacheSnapshot = {
  layout: CacheLayout;
  fragments: Fragment[];
  records: CacheRecord[];
  neighbors: Uint32Array;
  owners: Uint32Array;
  backgroundGroups: { view: number; samples: number[] }[];
  capacityDropped: number;
  separationDropped: number;
  outside: number;
  invalid: number;
};
export type RejectionDiagnostic = {
  source: number;
  reason: 'invalid' | 'outside' | 'capacity' | 'separation';
  attempts: {
    dataset: number;
    cell: readonly [number, number];
    reason: 'no-fragment' | 'surface-mismatch' | 'full' | 'retained';
    fragment?: Pick<Fragment, 'face' | 'object' | 'min' | 'max'>;
  }[];
};
/** Valid only for one geometry/layout/camera epoch. Lighting updates cannot
 * change these canonical triangles or their clipped cell footprints. */
export function createGeometryMemo() {
  return {
    triangles: new Map<string, SurfaceTriangle | undefined>(),
    planes: new Map<string, ReturnType<typeof trianglePlane>>(),
    localTriangles: new Map<string, SurfaceTriangle>(),
    intervals: new Map<string, readonly [number, number] | undefined>(),
  };
}
const f32bits = new Float32Array(1),
  u32bits = new Uint32Array(f32bits.buffer);
export function bits(x: number) {
  f32bits[0] = x === 0 ? 0 : x;
  return u32bits[0];
}
export function surfaceKey(s: CacheRecord) {
  return `${s.object}:${s.face}:${s.side}:${bits(s.position[0])}:${bits(s.position[1])}:${bits(s.position[2])}`;
}
export function referenceKey(s: CacheRecord, gi: boolean, lens: boolean) {
  return (
    surfaceKey(s) +
    (lens ? `:${bits(s.lens[0])}:${bits(s.lens[1])}` : '') +
    (gi ? '' : `:${s.birth}:${s.priority}`)
  );
}
export function decodeRecord(raw: Uint32Array, offset: number): CacheRecord {
  const f = new Float32Array(raw.buffer, raw.byteOffset, raw.length);
  const object = raw[offset + 7];
  return {
    position: [f[offset], f[offset + 1], f[offset + 2]],
    face: raw[offset + 3],
    radiance: [f[offset + 4], f[offset + 5], f[offset + 6]],
    object: object === 0xffffffff ? object : object & 0x7fffffff,
    side: object === 0xffffffff ? 0 : object >>> 31,
    birth: raw[offset + 8],
    priority: raw[offset + 9],
    updates: raw[offset + 10],
    lastUpdate: raw[offset + 11],
    flags: raw[offset + 12],
    lens: [f[offset + 14], f[offset + 15]],
    normal: [f[offset + 16], f[offset + 17], f[offset + 18]],
  };
}
const dot = (a: V3, b: V3) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
// Match the random-priority permutation used by sampleOrderWGSL.
function priorityRank(s: CacheRecord) {
  let x = (s.priority ^ (Math.imul(s.birth, 747796405) + 2891336453)) >>> 0;
  x = Math.imul(x ^ (x >>> 16), 2246822519) >>> 0;
  x = Math.imul(x ^ (x >>> 13), 3266489917) >>> 0;
  return (x ^ (x >>> 16)) >>> 0;
}
function pointOrder(a: CacheRecord, b: CacheRecord) {
  return (
    a.position[0] - b.position[0] ||
    a.position[1] - b.position[1] ||
    a.position[2] - b.position[2] ||
    a.object - b.object ||
    a.face - b.face ||
    a.side - b.side ||
    a.lens[0] - b.lens[0] ||
    a.lens[1] - b.lens[1]
  );
}
function compatible(
  a: Fragment,
  p: V3,
  n: V3,
  object: number,
  face: number,
  tolerance: number,
  triangle?: SurfaceTriangle
) {
  if (a.object !== object) return false;
  if (a.face === face) return true;
  const agreement = Math.abs(dot(a.normal, n));
  if (agreement < 1 - 1e-6) return false;
  const delta = p.map((v, i) => v - a.position[i]) as unknown as V3;
  const perpendicular = Math.abs(dot(delta, a.normal));
  // Only coplanar triangles may share a geometric fragment. User matching
  // tolerance must not join two separate close parallel walls into one layer.
  const roundoff =
    2e-7 * Math.max(1, ...p.map(Math.abs), ...a.position.map(Math.abs));
  const threshold = Math.min(tolerance, roundoff);
  if (perpendicular > threshold) return false;
  return (
    !triangle ||
    triangle.every(
      (v) =>
        Math.abs(
          dot(a.normal, [
            v[0] - a.position[0],
            v[1] - a.position[1],
            v[2] - a.position[2],
          ])
        ) <= threshold
    )
  );
}
/** Stable, data-driven bucket formation. Geometry and observations share no color averages. */
export function buildSnapshot(
  layout: CacheLayout,
  records: CacheRecord[],
  geometry: readonly Omit<Fragment, 'min' | 'max' | 'samples'>[],
  worldToCamera: (p: V3, direction?: boolean) => V3,
  policy: number,
  gi: boolean,
  lens: boolean,
  tolerance: number,
  neighbors?: Uint32Array,
  neighborCount = 0,
  previousNeighborCount = neighborCount,
  retainedCount = 0,
  surfaces?: SurfaceLookup,
  previous?: CacheSnapshot,
  diagnostics?: RejectionDiagnostic[],
  memo = createGeometryMemo()
): CacheSnapshot {
  const preferred = new Map<string, { view: number; plane: number }>();
  if (previous)
    for (const f of previous.fragments) {
      const d = previous.layout.layers[f.dataset];
      for (const i of f.samples)
        if (i < retainedCount)
          preferred.set(referenceKey(previous.records[i], gi, lens), {
            view: d.view,
            plane: d.plane,
          });
    }
  const triangles = memo.triangles;
  const surface = (object: number, face: number) => {
    const key = object + ':' + face;
    if (!triangles.has(key)) triangles.set(key, surfaces?.(object, face));
    return triangles.get(key);
  };
  const canonical = (object: number, face: number) => {
    const key = object + ':' + face;
    if (!memo.planes.has(key)) {
      const t = surface(object, face);
      memo.planes.set(key, t && trianglePlane(t));
    }
    return memo.planes.get(key);
  };
  const local = records.map((r) => {
    return {
      p: worldToCamera(r.position, r.object === 0xffffffff),
      n: worldToCamera(canonical(r.object, r.face)?.normal ?? r.normal, true),
    };
  });
  const fragments: Fragment[] = [],
    lookup = layout.layers.map(() => new Map<number, number>());
  const byPlane = Array.from({ length: 30 }, () => [] as CacheLayout['layers']);
  for (const d of layout.layers) byPlane[d.view * 5 + d.plane].push(d);
  // Geometry worklists are grouped by view/plane; retained positions supplement center rays.
  const inputs = Array.from(
    { length: 30 },
    () => [] as { position: V3; normal: V3; face: number; object: number }[]
  );
  for (const g of geometry) {
    const d = layout.layers[g.dataset];
    if (d) inputs[d.view * 5 + d.plane].push(g);
  }
  for (let i = 0; i < records.length; i++) {
    const s = records[i];
    if (s.object === 0xffffffff) continue;
    const p = local[i].p,
      id = ownerView(p, layout.a, layout.b),
      v = layout.views[id],
      point = toView(p, id),
      normal = toView(local[i].n, id);
    if (
      !layout.settings.views[id].enabled ||
      point[2] < v.near ||
      point[2] > v.far
    )
      continue;
    for (const plane of planeOrder(point, normal, v, layout.settings))
      inputs[id * 5 + plane].push({
        position: s.position,
        normal: s.normal,
        face: s.face,
        object: s.object,
      });
  }
  for (let view = 0; view < 6; view++)
    for (let plane = 0; plane < 5; plane++) {
      const v = layout.views[view],
        datasets = byPlane[view * 5 + plane];
      const discovered = new Set<string>();
      let pending = inputs[view * 5 + plane]
        .flatMap((g) => {
          const p = toView(worldToCamera(g.position), view),
            triangle = surface(g.object, g.face),
            geometric = canonical(g.object, g.face),
            normal = geometric?.normal ?? g.normal,
            n = toView(worldToCamera(normal, true), view),
            q = planePoint(phi(p, v), plane);
          const key = g.object + ':' + g.face;
          if (triangle && datasets.length) {
            const xy = cellFor(q, datasets[0], v);
            if (!xy) return [];
            const discovery = key + ':' + cellPath(q, datasets, v);
            if (discovered.has(discovery)) return [];
            discovered.add(discovery);
          }
          const transformed = view + ':' + key;
          if (triangle && !memo.localTriangles.has(transformed))
            memo.localTriangles.set(
              transformed,
              triangle.map((p) =>
                toView(worldToCamera(p), view)
              ) as unknown as SurfaceTriangle
            );
          const t = memo.localTriangles.get(transformed);
          return [
            {
              ...g,
              normal,
              p,
              n,
              q,
              triangle: t,
              origin: geometric?.position ?? g.position,
            },
          ];
        })
        .filter((g) => g.q[2] >= 0 && g.q.every(Number.isFinite))
        .sort(
          (a, b) => a.q[2] - b.q[2] || a.object - b.object || a.face - b.face
        );
      let previous: Float32Array | undefined,
        previousWidth = 0,
        previousHeight = 0;
      for (const d of datasets) {
        const floor = new Float32Array(d.width * d.height);
        if (previous)
          for (let y = 0; y < d.height; y++)
            for (let x = 0; x < d.width; x++) {
              let maximum = 0;
              for (
                let yy = Math.floor((y * previousHeight) / d.height);
                yy < Math.ceil(((y + 1) * previousHeight) / d.height);
                yy++
              )
                for (
                  let xx = Math.floor((x * previousWidth) / d.width);
                  xx < Math.ceil(((x + 1) * previousWidth) / d.width);
                  xx++
                )
                  maximum = Math.max(
                    maximum,
                    previous[xx + yy * previousWidth]
                  );
              floor[x + y * d.width] = maximum;
            }
        const deferred: typeof pending = [];
        const candidates = pending
          .flatMap((g) => {
            const xy = cellFor(g.q, d, v);
            if (!xy) return [];
            const [x, y] = xy,
              key = x + y * d.width;
            const surfaceCell =
              d.index + ':' + key + ':' + g.object + ':' + g.face;
            // Equal cells share the clipped-interval memo, but their anchors
            // must all reach deferred layers: those grids may split this cell.
            if (g.triangle && !memo.intervals.has(surfaceCell))
              memo.intervals.set(
                surfaceCell,
                triangleFragmentInterval(g.triangle, v, d, x, y)
              );
            const interval = g.triangle
              ? memo.intervals.get(surfaceCell)
              : fragmentInterval(g.p, g.n, v, d, x, y);
            if (!interval || interval[0] > interval[1]) return [];
            return [{ g, x, y, key, interval }];
          })
          .sort(
            (a, b) =>
              a.key - b.key ||
              a.interval[0] - b.interval[0] ||
              a.interval[1] - b.interval[1] ||
              a.g.object - b.g.object ||
              a.g.face - b.g.face
          );
        for (const { g, x, y, key, interval } of candidates) {
          const minimumZ = g.triangle
            ? depthInverse(d.plane === 0 ? interval[0] : y / d.height, v)
            : g.p[2];
          const gap = Math.max(
            1e-7,
            d.plane === 0
              ? tolerance / ((v.b + minimumZ) * v.logRange)
              : tolerance / minimumZ
          );
          if (d.layer > 0 && interval[0] <= floor[key] + gap) continue;
          const existing = lookup[d.index].get(key);
          if (existing !== undefined) {
            const f = fragments[existing];
            if (
              compatible(
                f,
                g.position,
                g.normal,
                g.object,
                g.face,
                tolerance,
                surface(g.object, g.face)
              )
            ) {
              f.min = Math.min(f.min, interval[0]);
              f.max = Math.max(f.max, interval[1]);
            } else if (interval[0] > f.max + gap) deferred.push(g);
          } else {
            lookup[d.index].set(key, fragments.length);
            fragments.push({
              dataset: d.index,
              x,
              y,
              position: g.origin,
              normal: g.normal,
              object: g.object,
              face: g.face,
              min: interval[0],
              max: interval[1],
              samples: [],
            });
          }
        }
        for (const [key, index] of lookup[d.index])
          floor[key] = Math.max(floor[key], fragments[index].max);
        previous = floor;
        previousWidth = d.width;
        previousHeight = d.height;
        pending = deferred;
      }
    }
  const ranks = policy === 1 ? records.map(priorityRank) : [];
  const compare = (a: number, b: number) => {
    const x = records[a],
      y = records[b];
    if (policy === 1)
      return ranks[a] - ranks[b] || x.birth - y.birth || pointOrder(x, y);
    return (
      (policy === 0 ? y.birth - x.birth : x.birth - y.birth) || pointOrder(x, y)
    );
  };
  const order = records
    .map((_, i) => i)
    .sort((a, b) => {
      // Reserve inherited points before admitting fresh observations. Only
      // inherited points can grow a bucket into its reprojection grace region.
      return (
        Number(a >= retainedCount) - Number(b >= retainedCount) || compare(a, b)
      );
    });
  let capacityDropped = 0,
    separationDropped = 0,
    outside = 0,
    invalid = 0;
  const selected = new Set<number>(),
    backgrounds = new Map<string, number[]>();
  const retain = (bucket: number[], i: number, capacity: number) => {
    const inherited = i < retainedCount;
    const limit = inherited
      ? capacity * layout.settings.reprojectionCapacityScale
      : capacity;
    if (bucket.length < limit) {
      bucket.push(i);
      selected.add(i);
      return true;
    }
    // A fresh observation may replace a worse record, including above N, but
    // can never increase an already full bucket. Keep-first uses the same rank.
    if (!inherited && bucket.length) {
      let worst = 0;
      for (let k = 1; k < bucket.length; k++)
        if (compare(bucket[k], bucket[worst]) > 0) worst = k;
      if (compare(i, bucket[worst]) < 0) {
        diagnostics?.push({
          source: bucket[worst],
          reason: 'capacity',
          attempts: [],
        });
        selected.delete(bucket[worst]);
        bucket[worst] = i;
        selected.add(i);
        capacityDropped++;
        return true;
      }
    }
    return false;
  };
  for (const i of order) {
    const attempts: RejectionDiagnostic['attempts'] | undefined =
      diagnostics && [];
    const reject = (reason: RejectionDiagnostic['reason']) =>
      diagnostics?.push({ source: i, reason, attempts: attempts! });
    const s = records[i],
      p = local[i].p;
    if (
      ![...s.position, ...s.radiance].every(Number.isFinite) ||
      !s.birth ||
      (s.object !== 0xffffffff &&
        (!local[i].n.every(Number.isFinite) || !Math.hypot(...local[i].n)))
    ) {
      invalid++;
      reject('invalid');
      continue;
    }
    const view = ownerView(p, layout.a, layout.b),
      v = layout.views[view],
      q = toView(p, view);
    if (!layout.settings.views[view].enabled) {
      outside++;
      reject('outside');
      continue;
    }
    if (s.object === 0xffffffff) {
      const d = layout.layers.find(
        (d) => d.view === view && d.plane === 0 && d.layer === 0
      );
      if (!d) {
        outside++;
        reject('outside');
        continue;
      }
      const xy = cellFor([q[0] / q[2], q[1] / q[2], 0], d, v);
      if (!xy) {
        outside++;
        reject('outside');
        continue;
      }
      const key = view + ':' + xy[0] + ':' + xy[1],
        bucket = backgrounds.get(key) ?? [];
      if (retain(bucket, i, d.capacity)) {
        backgrounds.set(key, bucket);
      } else {
        capacityDropped++;
        reject('capacity');
      }
      continue;
    }
    if (q[2] < v.near || q[2] > v.far) {
      outside++;
      reject('outside');
      continue;
    }
    let admitted = false,
      full = false;
    const planes = planeOrder(q, toView(local[i].n, view), v, layout.settings);
    const old =
      i < retainedCount ? preferred.get(referenceKey(s, gi, lens)) : undefined;
    if (old?.view === view && planes.includes(old.plane)) {
      planes.splice(planes.indexOf(old.plane), 1);
      planes.unshift(old.plane);
    }
    for (const plane of planes) {
      const projected = planePoint(phi(q, v), plane);
      for (const d of byPlane[view * 5 + plane]) {
        const xy = cellFor(projected, d, v);
        if (!xy) continue;
        const index = lookup[d.index].get(xy[0] + xy[1] * d.width);
        const fragment = index === undefined ? undefined : fragments[index];
        const match =
          fragment &&
          compatible(
            fragment,
            s.position,
            canonical(s.object, s.face)?.normal ?? s.normal,
            s.object,
            s.face,
            tolerance,
            surface(s.object, s.face)
          );
        const attempt: RejectionDiagnostic['attempts'][number] | undefined =
          attempts && {
            dataset: d.index,
            cell: xy,
            reason: fragment
              ? match
                ? 'full'
                : 'surface-mismatch'
              : 'no-fragment',
            fragment: fragment && {
              face: fragment.face,
              object: fragment.object,
              min: fragment.min,
              max: fragment.max,
            },
          };
        if (attempt) attempts!.push(attempt);
        if (index === undefined) continue;
        const f = fragments[index];
        if (!match) continue;
        if (!retain(f.samples, i, d.capacity)) {
          full = true;
          continue;
        }
        admitted = true;
        if (attempt) attempt.reason = 'retained';
        break;
      }
      if (admitted) break;
    }
    if (!admitted) {
      if (full) capacityDropped++;
      else separationDropped++;
      reject(full ? 'capacity' : 'separation');
    }
  }
  // Packed references are remapped once; the physical surface key remains the GI identity.
  const kept = [...selected].sort((a, b) => a - b);
  const remap = new Int32Array(records.length).fill(-1);
  kept.forEach((id, i) => (remap[id] = i));
  for (const f of fragments) f.samples = f.samples.map((i) => remap[i]);
  const retained = kept.map((i) => records[i]),
    owners = new Uint32Array(retained.length),
    keys = new Map<string, number>();
  retained.forEach((r, i) => {
    const key = surfaceKey(r),
      owner = gi ? (keys.get(key) ?? i) : i;
    owners[i] = owner;
    keys.set(key, owner);
  });
  const edges = new Uint32Array(retained.length * neighborCount * 2);
  const previousOwners = new Map<string, number>();
  if (gi)
    records.forEach((r, i) => {
      const key = surfaceKey(r);
      if (!previousOwners.has(key)) previousOwners.set(key, i);
    });
  if (neighbors)
    kept.forEach((old, i) => {
      const source = gi ? previousOwners.get(surfaceKey(records[old]))! : old;
      for (let n = 0; n < Math.min(neighborCount, previousNeighborCount); n++) {
        const at = (source * previousNeighborCount + n) * 2,
          target = neighbors[at];
        const mapped =
          remap[target] >= 0
            ? remap[target]
            : gi && records[target]
              ? keys.get(surfaceKey(records[target]))
              : undefined;
        if (neighbors[at + 1] && mapped !== undefined) {
          edges[(i * neighborCount + n) * 2] = mapped;
          edges[(i * neighborCount + n) * 2 + 1] = 1;
        }
      }
    });
  // References with another aperture coordinate share one GI field, not its projection.
  if (gi)
    retained.forEach((r, i) => {
      const owner = retained[owners[i]];
      if (owner !== r) {
        r.radiance = owner.radiance;
        r.updates = owner.updates;
        r.lastUpdate = owner.lastUpdate;
      }
    });
  void lens;
  return {
    layout,
    fragments,
    records: retained,
    backgroundGroups: [...backgrounds.entries()].map(([key, samples]) => ({
      view: Number(key.split(':')[0]),
      samples: samples.map((i) => remap[i]),
    })),
    owners,
    neighbors: edges,
    capacityDropped,
    separationDropped,
    outside,
    invalid,
  };
}

/** Dense first-layer addressing, sparse prefix/rank addressing thereafter. */
export function packIndices(snapshot: CacheSnapshot) {
  const data: number[] = [],
    descriptors: number[] = [],
    buckets: number[] = [],
    references: number[] = [];
  const byDataset = Array.from(
    { length: snapshot.layout.layers.length },
    () => [] as { f: Fragment; i: number }[]
  );
  snapshot.fragments.forEach((f, i) => byDataset[f.dataset].push({ f, i }));
  for (const d of snapshot.layout.layers) {
    const entries = byDataset[d.index];
    let tableOffset = data.length,
      kind = 0;
    if (d.layer === 0) {
      const table = new Uint32Array(d.width * d.height);
      for (const { f, i } of entries) table[f.x + f.y * d.width] = i + 1;
      for (const value of table) data.push(value);
    } else {
      kind = 1;
      const index = sparseIndex(
        d.width,
        d.height,
        entries.map(({ f }) => [f.x, f.y])
      );
      const words = new Uint32Array((index.masks.length / 2) * 3 + index.count);
      const tiles = index.masks.length / 2;
      for (let t = 0; t < tiles; t++)
        words.set(
          [index.masks[t * 2], index.masks[t * 2 + 1], index.offsets[t]],
          t * 3
        );
      for (const { f, i } of entries)
        words[tiles * 3 + index.lookup(f.x, f.y)] = i + 1;
      for (const value of words) data.push(value);
    }
    descriptors.push(
      d.view,
      d.plane,
      d.layer,
      d.width,
      d.height,
      d.capacity,
      tableOffset,
      kind
    );
  }
  for (const f of snapshot.fragments) {
    buckets.push(
      references.length,
      f.samples.length,
      bits(f.min),
      bits(f.max),
      f.face,
      f.object,
      f.x + f.y * 65536,
      f.dataset
    );
    references.push(...f.samples);
  }
  return {
    indices: new Uint32Array(data),
    descriptors: new Uint32Array(descriptors),
    buckets: new Uint32Array(buckets),
    references: new Uint32Array(references),
  };
}
