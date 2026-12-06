import {
  createBufferPages,
  pageRanges,
  writePages,
  clearPages,
  type BufferPages,
} from './pages';
import { createSignal } from 'solid-js';
import type { GPUContext } from '../gpu';
import type { AppState } from '../store';
import {
  ShadingModel,
  usesLegacyGI,
  usesTransportHistory,
  usesSixViewRescue,
} from '../store';
import {
  resolveCache,
  ownerView,
  toView,
  phi,
  planePoint,
  cellFor,
  cellPath,
  planeOrder,
  type CacheLayout,
  type V3,
} from './projection';
import {
  buildSnapshot,
  createGeometryMemo,
  decodeRecord,
  packIndices,
  referenceKey,
  surfaceKey,
  bits,
  type CacheRecord,
  type CacheSnapshot,
  type Fragment,
  TRANSFER_WORDS,
} from './cache';
import { emptyMultiviewMetrics, type MultiviewMetrics } from './types';
import type { SurfaceLookup } from './surfaces';
import { geometryJobs } from './geometryJobs';

export const MV_FLAG = 0x80000000;
export const MV_MAIN_FLAG = 0x40000000;
export const MV_PARAMETER_BYTES = 256 + 384 + 480 * 64;
// Uniform ABI: 16 vec4 control rows, six 16-word views, 480 16-word layers.
// Rows: 0 counts; 1/2 sample columns; 3 owners/hash indices; 4 descriptor indices;
// 5 pixel CSR; 6 origin/map/delta/neighbor work; 7 exports; 8 geometry exports;
// 9 anchors/references; 10 scan/fresh work; 11 frustum; 12 selection;
// 13 tolerances; 14 page boundaries. Geometry and lighting exports are separate.
export function multiviewActive(s: AppState['store']) {
  return (
    s.multiview.enabled &&
    !usesSixViewRescue(s) &&
    s.shadingModel === ShadingModel.Diffuse &&
    !usesTransportHistory(s) &&
    s.reprojection.enabled
  );
}
export function hashWords(words: readonly number[]) {
  let h = 2166136261;
  for (let x of words) {
    x = Math.imul(x ^ (x >>> 16), 2246822519);
    x = Math.imul(x ^ (x >>> 13), 3266489917);
    h = Math.imul(h ^ (x ^ (x >>> 16)), 16777619);
  }
  return h >>> 0;
}
export function recordHash(
  s: CacheRecord,
  reference: boolean,
  gi: boolean,
  lens: boolean
) {
  const words = [...s.position.map(bits), s.object, s.face, s.side];
  if (reference) {
    if (!gi) words.push(s.birth, s.priority);
    if (lens) words.push(...s.lens.map(bits));
  }
  return hashWords(words);
}
type Resources = {
  samples: BufferPages;
  index: BufferPages;
  work: BufferPages;
  parameters: GPUBuffer;
  commands: GPUBuffer;
  capacity: number;
  geometryCapacity: number;
  workOffsets: number[];
  sampleOffsets: number[];
  neighborCount: number;
  exportStride: number;
  exportCapacity: number;
  bytes: number;
};
type Dispatch = (
  entry: string,
  encoder: GPUCommandEncoder,
  groups: number
) => void;
function flatten(chunks: Uint32Array[]) {
  const a = new Uint32Array(chunks.reduce((s, c) => s + c.length, 0));
  let at = 0;
  for (const c of chunks) {
    a.set(c, at);
    at += c.length;
  }
  return a;
}

/** Cache control and sparse allocation are explicit and serialized with renderer frames.
 * Only compact geometry and changed observations are read back; lighting stays on GPU.
 */
export function createMultiviewResources(
  gpu: GPUContext,
  state: AppState,
  surfaces?: SurfaceLookup
) {
  const profile = gpu.profiling;
  let snapshot: CacheSnapshot | undefined,
    geometry: Omit<Fragment, 'min' | 'max' | 'samples'>[] = [],
    pose: number[] = [],
    geometrySignature = '',
    radianceSignature = '';
  let latestFrame = -1,
    disposed = false,
    statistics = emptyMultiviewMetrics();
  let resources: Resources | undefined;
  let lastGoodSettings: AppState['store']['multiview'] | undefined;
  let previousPolicy = -1;
  let geometryMemo = createGeometryMemo();
  let knownGeometry = new Map<
    string,
    Omit<Fragment, 'min' | 'max' | 'samples'>
  >();
  const retired = new Set<Resources>();
  let uploadDirty = true;
  let layoutKey = '',
    resolvedLayout: CacheLayout | undefined;
  const [generation, setGeneration] = createSignal(0);
  const neighborCapacity = () =>
    usesLegacyGI(state.store) && state.store.gi.walkDepth > 1
      ? state.store.gi.cacheSize
      : 0;
  const owned = new Set<GPUBuffer>();
  const readbacks = new Map<string, GPUBuffer>();
  const buffer = (words: number, label: string, usage: number) => {
    const bytes = Math.max(16, Math.ceil(words) * 4),
      limit = Math.min(
        gpu.device.limits.maxBufferSize,
        gpu.device.limits.maxStorageBufferBindingSize
      );
    if (bytes > limit)
      throw Error(
        `${label} needs ${(bytes / 1048576).toFixed(1)} MiB; this device permits ${(limit / 1048576).toFixed(1)} MiB per buffer. Reduce multiview resolutions, peels, or capacities.`
      );
    const b = gpu.tagResource(
      gpu.device.createBuffer({ label, size: bytes, usage }),
      'multiview'
    );
    owned.add(b);
    return b;
  };
  const pages = (words: number, label: string, usage: number) =>
    createBufferPages(
      words,
      Math.min(
        gpu.device.limits.maxBufferSize,
        gpu.device.limits.maxStorageBufferBindingSize
      ),
      label,
      usage,
      buffer
    );
  const destroy = (r: Resources) => {
    for (const b of [
      ...r.samples.buffers,
      ...r.index.buffers,
      ...r.work.buffers,
      r.parameters,
      r.commands,
    ]) {
      b.destroy();
      owned.delete(b);
    }
  };
  function allocate(
    capacity: number,
    geometryCapacity: number,
    indexWords: number,
    layout: CacheLayout,
    width: number,
    height: number
  ) {
    const gi = usesLegacyGI(state.store),
      lens = state.store.camera.circleOfConfusion > 0,
      reservoir = state.store.gBuffer.policy === 1;
    const neighborCount = neighborCapacity(),
      exportStride = 1 + TRANSFER_WORDS + neighborCount * 2;
    const sampleOffsets: number[] = [];
    let words = 0;
    for (const stride of [
      3,
      2,
      1,
      3,
      reservoir ? 1 : 0,
      gi ? 3 : 0,
      lens ? 2 : 0,
      neighborCount * 2,
      gi ? 1 : 0,
    ]) {
      sampleOffsets.push(words);
      words += stride * capacity;
    }
    const pixels = width * height,
      slots = pixels * state.store.gBuffer.layers * state.store.gBuffer.samples;
    const workOffsets: number[] = [];
    let work = 16;
    const regions = [
      pixels,
      pixels + 1,
      pixels,
      capacity,
      slots,
      capacity,
      capacity * 5,
      capacity,
      0,
      Math.max(slots + capacity, 2 * Math.ceil(pixels / 256)),
      0,
      0,
      pixels * state.store.gBuffer.layers * 4,
      capacity,
    ];
    const vertices =
      state.store.gi.bouncesDepth + Number(gi && state.store.gi.progressive);
    const exportCapacity =
      slots +
      capacity +
      pixels *
        state.store.gBuffer.layers *
        (state.store.gi.samplesPerBounce * (gi ? vertices : 1) +
          (gi ? state.store.gi.walkDepth * Math.max(0, vertices - 1) : 0));
    regions[8] = exportCapacity * exportStride;
    regions[10] = geometryCapacity * 10;
    for (const size of regions) {
      workOffsets.push(work);
      work += Math.max(1, size);
    }
    // Upload transfer space aliases the export space; commands run before exports.
    const samples = pages(
      words,
      'Multiview sample columns',
      GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC
    );
    const index = pages(
      indexWords,
      'Multiview sparse indices and fragments',
      GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST
    );
    const workspace = pages(
      work,
      'Multiview scan, scatter and observation worklists',
      GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC
    );
    const parameters = buffer(
      MV_PARAMETER_BYTES / 4,
      'Multiview descriptors',
      GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST
    );
    const commandsList = geometryJobs(layout).commands.flatMap((c) => [
      c.first,
      c.count,
    ]);
    const commands = buffer(
      Math.max(4, commandsList.length),
      'Multiview geometry commands',
      GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST
    );
    gpu.device.queue.writeBuffer(
      commands,
      0,
      new Uint32Array(commandsList.length ? commandsList : [0, 0])
    );
    return {
      samples,
      index,
      work: workspace,
      parameters,
      commands,
      capacity,
      geometryCapacity,
      workOffsets,
      sampleOffsets,
      neighborCount,
      exportStride,
      exportCapacity,
      bytes:
        samples.allocatedBytes +
        index.allocatedBytes +
        workspace.allocatedBytes +
        parameters.size +
        commands.size,
    };
  }
  function writeDescriptors(
    u: Uint32Array,
    layout: CacheLayout,
    descriptors?: Uint32Array
  ) {
    const f = new Float32Array(u.buffer);
    for (const v of layout.views)
      f.set(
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
    for (const d of layout.layers)
      u.set(
        [
          d.view,
          d.plane,
          d.layer,
          d.width,
          d.height,
          d.capacity,
          descriptors?.[d.index * 8 + 6] ?? 0,
          descriptors?.[d.index * 8 + 7] ?? 0,
        ],
        160 + d.index * 16
      );
    const jobs = geometryJobs(layout);
    for (const d of layout.layers)
      u.set(
        jobs.descriptors.subarray(d.index * 4, d.index * 4 + 4),
        168 + d.index * 16
      );
  }
  function uploadGeometryParameters(r: Resources, layout: CacheLayout) {
    const u = new Uint32Array(MV_PARAMETER_BYTES / 4);
    u[16] = layout.layers.length;
    u.set([4, r.workOffsets[10], r.geometryCapacity, 0], 32);
    new Float32Array(u.buffer).set(
      [layout.a, layout.b, layout.near, layout.far],
      44
    );
    u.set([r.samples.pageWords, r.index.pageWords, r.work.pageWords, 0], 56);
    writeDescriptors(u, layout);
    gpu.device.queue.writeBuffer(r.parameters, 0, u);
  }
  // Geometry discovery needs descriptors and scratch space, not a re-binned or
  // re-uploaded sample population. Previous records remain immutable until the
  // complete new geometry maps are available.
  function prepareGeometry(
    layout: CacheLayout,
    width: number,
    height: number,
    force: boolean
  ) {
    if (!resources || force) {
      const previous = resources;
      const estimate = Math.max(
        64,
        Math.ceil(
          layout.layers.reduce(
            (sum, d) => sum + d.width * d.height * d.occupancy,
            0
          )
        )
      );
      resources = allocate(
        Math.max(64, snapshot?.records.length ?? 0, previous?.capacity ?? 0),
        estimate,
        previous ? previous.index.size / 4 : 16,
        layout,
        width,
        height
      );
      if (previous) retired.add(previous);
      setGeneration(generation() + 1);
    }
    uploadGeometryParameters(resources, layout);
    return resources;
  }
  function ensure(
    layout: CacheLayout,
    width: number,
    height: number,
    force = false
  ) {
    return profile.sync('cache.ensure', () =>
      ensureImpl(layout, width, height, force)
    );
  }
  function ensureImpl(
    layout: CacheLayout,
    width: number,
    height: number,
    force = false
  ) {
    const count = snapshot?.records.length ?? 0,
      estimate = Math.ceil(
        layout.layers.reduce((s, d) => s + d.width * d.height * d.occupancy, 0)
      );
    const packed = snapshot
      ? profile.sync('cache.packIndices', () => packIndices(snapshot))
      : {
          indices: new Uint32Array(0),
          descriptors: new Uint32Array(0),
          buckets: new Uint32Array(0),
          references: new Uint32Array(0),
        };
    const capacity = Math.max(
        64,
        count,
        force ? 0 : (resources?.capacity ?? 0)
      ),
      hashSize = capacity * 2 + 1;
    const indexWords =
      packed.indices.length +
      packed.buckets.length +
      packed.references.length +
      hashSize * 2 +
      (snapshot?.records.filter((s) => s.object === 0xffffffff).length ?? 0) +
      Math.ceil(count / 32);
    if (
      !resources ||
      force ||
      resources.capacity < count ||
      resources.index.size < indexWords * 4
    ) {
      const previous = resources,
        before = new Set(owned);
      try {
        resources = allocate(
          Math.max(capacity, Math.ceil(count * 1.25)),
          Math.max(
            64,
            force ? estimate : previous?.geometryCapacity || estimate
          ),
          // Reserve headroom for actual growth, not when reusing an existing
          // allocation's size during geometry-only recreation.
          Math.max(
            indexWords,
            Math.min(
              2 *
                Math.floor(
                  Math.min(
                    gpu.device.limits.maxBufferSize,
                    gpu.device.limits.maxStorageBufferBindingSize
                  ) / 4
                ),
              Math.ceil(indexWords * 1.25)
            )
          ),
          layout,
          width,
          height
        );
        setGeneration(generation() + 1);
        if (previous) retired.add(previous);
      } catch (error) {
        for (const b of owned)
          if (!before.has(b)) {
            b.destroy();
            owned.delete(b);
          }
        resources = previous;
        throw error;
      }
    }
    const r = resources!;
    const u = new Uint32Array(MV_PARAMETER_BYTES / 4),
      f = new Float32Array(u.buffer);
    const p = (row: number, values: number[]) => u.set(values, row * 4);
    p(0, [
      count,
      r.capacity,
      width * height * state.store.gBuffer.layers * state.store.gBuffer.samples,
      width * height,
    ]);
    p(1, r.sampleOffsets.slice(0, 4));
    p(2, r.sampleOffsets.slice(4, 8));
    const indicesOffset = 0,
      bucketsOffset = packed.indices.length,
      refsOffset = bucketsOffset + packed.buckets.length,
      worldHashOffset = refsOffset + packed.references.length,
      referenceHashOffset = worldHashOffset + hashSize;
    p(3, [r.sampleOffsets[8], worldHashOffset, referenceHashOffset, hashSize]);
    p(4, [
      layout.layers.length,
      snapshot?.fragments.length ?? 0,
      indicesOffset,
      bucketsOffset,
    ]);
    p(5, r.workOffsets.slice(0, 4));
    p(6, r.workOffsets.slice(4, 8));
    p(7, [2, r.workOffsets[8], r.exportCapacity, r.exportStride]);
    p(8, [4, r.workOffsets[10], r.geometryCapacity, 0]);
    p(9, [
      r.workOffsets[11],
      refsOffset,
      r.neighborCount,
      state.store.gBuffer.layers,
    ]);
    p(10, [r.workOffsets[9], 0, r.workOffsets[12], r.workOffsets[13]]);
    f.set([layout.a, layout.b, layout.near, layout.far], 44);
    p(12, [state.store.multiview.selection, 0, 0, 0]);
    p(14, [r.samples.pageWords, r.index.pageWords, r.work.pageWords, 0]);
    const backgrounds = new Uint32Array(
      snapshot?.records.flatMap((s, i) =>
        s.object === 0xffffffff ? [i] : []
      ) ?? []
    );
    const fullBuckets = new Uint32Array(Math.ceil(count / 32));
    const markFull = (indices: number[]) => {
      for (const i of indices) fullBuckets[i >>> 5] |= 1 << (i & 31);
    };
    if (snapshot) {
      for (const f of snapshot.fragments)
        if (f.samples.length >= layout.layers[f.dataset].capacity)
          markFull(f.samples);
      for (const b of snapshot.backgroundGroups)
        if (
          b.samples.length >=
          (layout.settings.views[b.view].capacity ||
            state.store.gBuffer.samples)
        )
          markFull(b.samples);
    }
    p(15, [
      referenceHashOffset + hashSize,
      backgrounds.length,
      referenceHashOffset + hashSize + backgrounds.length,
      0,
    ]);
    f.set(
      [
        state.store.multiview.worldThreshold,
        state.store.multiview.cellThreshold,
        state.store.reprojection.pointAccuracy,
        0,
      ],
      52
    );
    writeDescriptors(u, layout, packed.descriptors);
    const worldHash = new Uint32Array(hashSize),
      referenceHash = new Uint32Array(hashSize);
    const data = new Uint32Array(r.samples.size / 4),
      sf = new Float32Array(data.buffer);
    const endPacking = profile.scope('cache.samplePacking');
    if (snapshot)
      snapshot.records.forEach((s, i) => {
        sf.set(s.position, r.sampleOffsets[0] + i * 3);
        data.set(
          [
            s.face,
            s.object === 0xffffffff
              ? s.object
              : (s.object | (s.side << 31)) >>> 0,
          ],
          r.sampleOffsets[1] + i * 2
        );
        data[r.sampleOffsets[2] + i] = s.birth;
        sf.set(s.radiance, r.sampleOffsets[3] + i * 3);
        if (state.store.gBuffer.policy === 1)
          data[r.sampleOffsets[4] + i] = s.priority;
        if (usesLegacyGI(state.store)) {
          data.set(
            [s.updates, s.lastUpdate, s.flags],
            r.sampleOffsets[5] + i * 3
          );
          data[r.sampleOffsets[8] + i] = snapshot!.owners[i];
        }
        if (state.store.camera.circleOfConfusion > 0)
          sf.set(s.lens, r.sampleOffsets[6] + i * 2);
        if (r.neighborCount)
          data.set(
            snapshot!.neighbors.subarray(
              i * r.neighborCount * 2,
              (i + 1) * r.neighborCount * 2
            ),
            r.sampleOffsets[7] + i * r.neighborCount * 2
          );
        for (const [reference, table] of [
          [false, worldHash],
          [true, referenceHash],
        ] as const) {
          let cell =
            recordHash(
              s,
              reference,
              usesLegacyGI(state.store),
              state.store.camera.circleOfConfusion > 0
            ) % hashSize;
          while (table[cell]) {
            const old = snapshot!.records[table[cell] - 1];
            if (
              (reference
                ? referenceKey(
                    old,
                    usesLegacyGI(state.store),
                    state.store.camera.circleOfConfusion > 0
                  )
                : surfaceKey(old)) ===
              (reference
                ? referenceKey(
                    s,
                    usesLegacyGI(state.store),
                    state.store.camera.circleOfConfusion > 0
                  )
                : surfaceKey(s))
            )
              break;
            cell = (cell + 1) % hashSize;
          }
          if (!table[cell]) table[cell] = i + 1;
        }
      });
    endPacking();
    const endUpload = profile.scope('cache.upload');
    writePages(gpu.device.queue, r.samples, data);
    writePages(
      gpu.device.queue,
      r.index,
      flatten([
        packed.indices,
        packed.buckets,
        packed.references,
        worldHash,
        referenceHash,
        backgrounds,
        fullBuckets,
      ])
    );
    gpu.device.queue.writeBuffer(r.parameters, 0, u);
    endUpload();
    return r;
  }
  async function read(
    pool: BufferPages,
    offset: number,
    bytes: number,
    label: string
  ) {
    if (label.endsWith('Payload'))
      profile.count('cache.payloadReadbackBytes', bytes);
    return profile.async('cache.readback.' + label, () =>
      readImpl(pool, offset, bytes, label)
    );
  }
  async function readImpl(
    pool: BufferPages,
    offset: number,
    bytes: number,
    label: string
  ) {
    profile.count('cache.readbackBytes', bytes);
    const result = new Uint32Array(bytes / 4);
    let page = 0;
    for (const range of pageRanges(pool, offset, bytes)) {
      const key = label + ':' + page++;
      let b = readbacks.get(key);
      if (!b || !owned.has(b) || b.size < range.bytes) {
        if (b) {
          b.destroy();
          owned.delete(b);
        }
        b = gpu.device.createBuffer({
          label: 'Multiview diagnostic staging ' + key,
          size: Math.max(4, range.bytes),
          usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST,
        });
        readbacks.set(key, b);
        owned.add(b);
      }
      try {
        const encoder = gpu.device.createCommandEncoder();
        encoder.copyBufferToBuffer(
          range.buffer,
          range.offset,
          b,
          0,
          range.bytes
        );
        gpu.device.queue.submit([encoder.finish()]);
        await b.mapAsync(GPUMapMode.READ);
        result.set(
          new Uint32Array(b.getMappedRange(0, range.bytes)),
          range.source / 4
        );
      } finally {
        b.unmap();
      }
    }
    return result;
  }
  async function checkedAllocation<T>(allocate: () => T): Promise<T> {
    gpu.device.pushErrorScope('out-of-memory');
    gpu.device.pushErrorScope('validation');
    let result: T | undefined, failure: unknown;
    try {
      result = allocate();
    } catch (error) {
      failure = error;
    }
    const validation = await gpu.device.popErrorScope();
    const memory = await gpu.device.popErrorScope();
    if (failure) throw failure;
    if (validation || memory) throw Error((validation || memory)!.message);
    return result!;
  }
  let matrix: ArrayLike<number> = new Float32Array(16);
  const worldToCamera = (p: V3, direction = false): V3 => [
    matrix[0] * p[0] +
      matrix[4] * p[1] +
      matrix[8] * p[2] +
      (direction ? 0 : matrix[12]),
    matrix[1] * p[0] +
      matrix[5] * p[1] +
      matrix[9] * p[2] +
      (direction ? 0 : matrix[13]),
    -(
      matrix[2] * p[0] +
      matrix[6] * p[1] +
      matrix[10] * p[2] +
      (direction ? 0 : matrix[14])
    ),
  ];
  function rebuild(
    layout: CacheLayout,
    records = snapshot?.records ?? [],
    neighbors = snapshot?.neighbors,
    retainedCount = records.length
  ) {
    const start = performance.now();
    // Discarding a lighting observation must not erase the surface geometry
    // which established separation. Keep discoveries for this geometry epoch.
    const base = new Map<number, CacheLayout['layers'][number]>();
    const planeLayers = new Map<number, CacheLayout['layers']>();
    for (const d of layout.layers) {
      const key = d.view * 5 + d.plane;
      if (!base.has(key)) base.set(key, d);
      const layers = planeLayers.get(key) ?? [];
      layers.push(d);
      planeLayers.set(key, layers);
    }
    const remember = (
      source: { position: V3; normal: V3; object: number; face: number },
      forced?: number
    ) => {
      if (source.object === 0xffffffff) return;
      const local = worldToCamera(source.position),
        view = ownerView(local, layout.a, layout.b),
        v = layout.views[view];
      if (!layout.settings.views[view].enabled) return;
      const p = toView(local, view),
        normal = toView(worldToCamera(source.normal, true), view);
      if (p[2] < v.near || p[2] > v.far) return;
      for (const plane of forced === undefined
        ? planeOrder(p, normal, v, layout.settings)
        : [forced]) {
        const d = base.get(view * 5 + plane);
        if (!d) continue;
        const projected = planePoint(phi(p, v), plane);
        const xy = cellFor(projected, d, v);
        if (!xy) continue;
        const key = [
          d.index,
          cellPath(projected, planeLayers.get(view * 5 + plane)!, v),
          source.object,
          source.face,
        ].join(':');
        if (!knownGeometry.has(key))
          knownGeometry.set(key, {
            ...source,
            dataset: d.index,
            x: xy[0],
            y: xy[1],
          });
      }
    };
    for (const g of geometry) remember(g, layout.layers[g.dataset]?.plane);
    for (const r of records) remember(r);
    geometry = [...knownGeometry.values()];
    const previous = snapshot;
    snapshot = profile.sync('cache.rebuild', () =>
      buildSnapshot(
        layout,
        records,
        geometry,
        worldToCamera,
        state.store.gBuffer.policy,
        usesLegacyGI(state.store),
        state.store.camera.circleOfConfusion > 0,
        state.store.reprojection.pointAccuracy,
        neighbors,
        neighborCapacity(),
        records.length && neighbors
          ? neighbors.length / (records.length * 2)
          : 0,
        retainedCount,
        surfaces,
        previous,
        undefined,
        geometryMemo
      )
    );
    uploadDirty = true;
    profile.count('cache.rebuildInputSamples', records.length);
    profile.count('cache.rebuildRetainedSamples', snapshot.records.length);
    profile.count('cache.rebuildCapacityDrops', snapshot.capacityDropped);
    profile.count('cache.rebuildSeparationDrops', snapshot.separationDropped);
    profile.count('cache.rebuildOutsideDrops', snapshot.outside);
    profile.count('cache.rebuildInvalidDrops', snapshot.invalid);
    statistics.migrationMs = performance.now() - start;
  }
  return {
    generation,
    get buffers() {
      generation();
      if (!resources) {
        const usage =
          GPUBufferUsage.STORAGE |
          GPUBufferUsage.COPY_DST |
          GPUBufferUsage.COPY_SRC;
        resources = {
          samples: pages(4, 'Multiview pending samples', usage),
          index: pages(4, 'Multiview pending indices', usage),
          work: pages(16, 'Multiview pending work', usage),
          parameters: buffer(
            MV_PARAMETER_BYTES / 4,
            'Multiview pending descriptors',
            GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST
          ),
          commands: buffer(4, 'Multiview pending commands', usage),
          capacity: 0,
          geometryCapacity: 0,
          workOffsets: [],
          sampleOffsets: [],
          neighborCount: 0,
          exportStride: 0,
          exportCapacity: 0,
          bytes: 0,
        };
      }
      return resources;
    },
    async prepare(
      width: number,
      height: number,
      inverse: ArrayLike<number>,
      frame: number,
      dispatch: Dispatch
    ) {
      if (
        !multiviewActive(state.store) ||
        gpu.device.limits.maxStorageBuffersPerShaderStage < 16
      ) {
        // Inactive PBR/transport paths must not retain a second unused allocation.
        if (resources) {
          destroy(resources);
          resources = undefined;
          setGeneration(generation() + 1);
        }
        for (const r of retired) destroy(r);
        retired.clear();
        snapshot = undefined;
        geometry = [];
        knownGeometry = new Map();
        geometrySignature = '';
        pose = [];
        uploadDirty = true;
        statistics = emptyMultiviewMetrics();
        statistics.reason =
          gpu.device.limits.maxStorageBuffersPerShaderStage < 16
            ? 'Multiview requires 16 storage bindings per compute stage; this device exposes ' +
              gpu.device.limits.maxStorageBuffersPerShaderStage
            : !state.store.multiview.enabled
              ? 'Disabled'
              : usesTransportHistory(state.store)
                ? 'Transport uses its existing renderer'
                : state.store.shadingModel !== ShadingModel.Diffuse
                  ? 'Shared cache requires diffuse shading'
                  : 'Reprojection is disabled';
        if (!usesSixViewRescue(state.store))
          state.setRuntime('multiview', statistics);
        return false;
      }
      const backup = {
        snapshot,
        geometry,
        pose,
        matrix,
        geometrySignature,
        radianceSignature,
        latestFrame,
        resources,
        owned: new Set(owned),
        previousPolicy,
        knownGeometry,
        geometryMemo,
      };
      try {
        matrix = Array.from(inverse);
        const c = state.store.camera;
        const key = JSON.stringify([
          state.store.multiview,
          c.fov,
          c.fovOrientation,
          c.projectionType,
          c.near,
          c.far,
          width,
          height,
          state.store.gBuffer.samples,
        ]);
        if (!resolvedLayout || key !== layoutKey) {
          resolvedLayout = resolveCache(
            JSON.parse(JSON.stringify(state.store.multiview)),
            state.store.camera,
            width,
            height,
            state.store.gBuffer.samples
          );
          layoutKey = key;
        }
        const layout = resolvedLayout;
        const limit = Math.min(
          gpu.device.limits.maxStorageBufferBindingSize,
          gpu.device.limits.maxBufferSize
        );
        const lookupWords = layout.layers.reduce(
          (sum, d) =>
            sum +
            (d.layer === 0
              ? d.width * d.height
              : Math.ceil(d.width / 8) * Math.ceil(d.height / 8) * 3),
          0
        );
        const reservedFragments = Math.max(
          64,
          Math.ceil(
            layout.layers.reduce(
              (sum, d) => sum + d.width * d.height * d.occupancy,
              0
            )
          )
        );
        if (
          layout.layers.some((d) => d.width > 65535 || d.height > 65535) ||
          lookupWords * 4 > limit * 2 ||
          reservedFragments * 40 > limit * 2
        )
          throw Error(
            'Cache layout exceeds the device buffer/address limits. Reduce axis resolutions, layer counts, or the initial occupancy reservation.'
          );
        const signature = JSON.stringify([
          layoutKey,
          width,
          height,
          state.store.gBuffer,
          state.store.gi.enabled,
          state.store.gi.cacheSize,
          state.store.gi.samplesPerBounce,
          state.store.gi.bouncesDepth,
          state.store.gi.walkDepth,
          state.store.gi.progressive,
          state.store.camera.circleOfConfusion > 0,
        ]);
        const lighting = JSON.stringify([
          state.store.skybox,
          state.store.environmentIntensity,
          state.store.sunDirection,
          state.store.sunIntensity,
          state.store.shadingModel,
          state.store.normalsType,
          state.store.gi.bouncesDepth,
          state.store.gi.enabled,
          state.store.gi.progressive,
          state.store.randomSeed,
          state.store.sampling.method,
        ]);
        const changed =
          geometrySignature !== signature ||
          pose.some((v, i) => v !== inverse[i]) ||
          !pose.length;
        if (snapshot && previousPolicy !== state.store.gBuffer.policy) {
          snapshot = {
            ...snapshot,
            records: snapshot.records.map((r) => ({
              ...r,
              priority:
                state.store.gBuffer.policy === 1
                  ? hashWords([
                      ...r.position.map(bits),
                      r.birth,
                      r.object,
                      r.face,
                      r.side,
                      state.store.randomSeed ^ 0xa73b46c1,
                    ])
                  : 0,
            })),
          };
        }
        if (frame <= latestFrame || lighting !== radianceSignature) {
          snapshot = undefined;
        }
        latestFrame = frame;
        radianceSignature = lighting;
        statistics = { ...emptyMultiviewMetrics(), active: true };
        if (changed) {
          geometry = [];
          knownGeometry = new Map();
          geometryMemo = createGeometryMemo();
        }
        if (!changed && !snapshot) rebuild(layout);
        let r = changed
          ? await checkedAllocation(() =>
              prepareGeometry(
                layout,
                width,
                height,
                geometrySignature !== signature
              )
            )
          : uploadDirty || !resources?.capacity
            ? await checkedAllocation(() =>
                ensure(layout, width, height, geometrySignature !== signature)
              )
            : resources;
        if (changed) {
          const start = performance.now();
          for (;;) {
            let encoder = gpu.device.createCommandEncoder();
            clearPages(encoder, r.work, 16, 4);
            const jobs = geometryJobs(layout);
            for (let command = 0; command < jobs.commands.length; command++) {
              const batch = jobs.commands[command];
              encoder.copyBufferToBuffer(
                r.commands,
                command * 8,
                r.work.buffers[0],
                0,
                8
              );
              dispatch('mvGeometry', encoder, Math.ceil(batch.count / 64));
              if (
                (command + 1) % 4 === 0 &&
                command + 1 < jobs.commands.length
              ) {
                gpu.device.queue.submit([encoder.finish()]);
                encoder = gpu.device.createCommandEncoder();
              }
            }
            gpu.device.queue.submit([encoder.finish()]);
            const count = (await read(r.work, 16, 4, 'geometryCount'))[0];
            if (count > r.geometryCapacity) {
              const previous = resources!;
              r = await checkedAllocation(() => {
                resources = allocate(
                  r.capacity,
                  Math.ceil(count * 1.25),
                  previous.index.size / 4,
                  layout,
                  width,
                  height
                );
                setGeneration(generation() + 1);
                retired.add(previous);
                uploadGeometryParameters(resources, layout);
                return resources;
              });
              continue;
            }
            const raw = count
                ? await read(
                    r.work,
                    r.workOffsets[10] * 4,
                    count * 40,
                    'geometryPayload'
                  )
                : new Uint32Array(0),
              f = new Float32Array(raw.buffer);
            geometry = Array.from({ length: count }, (_, i) => {
              const at = i * 10,
                xy = raw[at + 1];
              return {
                dataset: raw[at],
                x: xy & 65535,
                y: xy >>> 16,
                position: [f[at + 2], f[at + 3], f[at + 4]] as V3,
                normal: [f[at + 5], f[at + 6], f[at + 7]] as V3,
                face: raw[at + 8],
                object: raw[at + 9],
              };
            });
            statistics.geometryRays = jobs.traversals;
            profile.count('cache.geometryDispatches', jobs.commands.length);
            profile.count('cache.geometryTraversals', jobs.traversals);
            break;
          }
          statistics.geometryMs = performance.now() - start;
          rebuild(layout);
          r = await checkedAllocation(() => ensure(layout, width, height));
          geometrySignature = signature;
          pose = Array.from(inverse);
        }
        for (const old of retired) if (old !== resources) destroy(old);
        retired.clear();
        lastGoodSettings = JSON.parse(JSON.stringify(state.store.multiview));
        uploadDirty = false;
        previousPolicy = state.store.gBuffer.policy;
        statistics.retained = snapshot?.records.length ?? 0;
        statistics.bytes = r.bytes;
        publish();
        return true;
      } catch (error) {
        // Nothing using a proposed layout reaches the viewport submission.
        for (const b of owned)
          if (!backup.owned.has(b)) {
            b.destroy();
            owned.delete(b);
          }
        resources = backup.resources;
        snapshot = backup.snapshot;
        geometry = backup.geometry;
        pose = backup.pose;
        matrix = backup.matrix;
        geometrySignature = backup.geometrySignature;
        radianceSignature = backup.radianceSignature;
        latestFrame = backup.latestFrame;
        previousPolicy = backup.previousPolicy;
        knownGeometry = backup.knownGeometry;
        geometryMemo = backup.geometryMemo;
        retired.clear();
        uploadDirty = true;
        setGeneration(generation() + 1);
        const message =
          'Multiview layout could not be applied: ' +
          String(error) +
          '. The previous configuration was retained.';
        state.setRuntime('error', message);
        statistics.reason = message;
        publish();
        state.setSettings({
          multiview: lastGoodSettings ?? {
            ...JSON.parse(JSON.stringify(state.store.multiview)),
            enabled: false,
          },
        });
        return undefined;
      }
    },
    encodeBegin(encoder: GPUCommandEncoder, dispatch: Dispatch) {
      const r = resources!;
      clearPages(encoder, r.work, 8, 8);
      for (const [index, size] of [
        [0, state.runtime.view[0] * state.runtime.view[1]],
        [2, state.runtime.view[0] * state.runtime.view[1]],
        [
          4,
          state.runtime.view[0] *
            state.runtime.view[1] *
            state.store.gBuffer.layers *
            state.store.gBuffer.samples,
        ],
        [5, r.capacity],
        [6, r.capacity * 5],
        [7, r.capacity],
        [
          12,
          state.runtime.view[0] *
            state.runtime.view[1] *
            state.store.gBuffer.layers *
            4,
        ],
      ] as const)
        clearPages(encoder, r.work, r.workOffsets[index] * 4, size * 4);
      dispatch(
        'mvCountPixels',
        encoder,
        Math.ceil((snapshot?.records.length ?? 0) / 64)
      );
      dispatch(
        'mvScanPixels',
        encoder,
        Math.ceil((state.runtime.view[0] * state.runtime.view[1]) / 256)
      );
      dispatch('mvScanBlocks', encoder, 1);
      dispatch(
        'mvAddPixelBlocks',
        encoder,
        Math.ceil((state.runtime.view[0] * state.runtime.view[1]) / 64)
      );
      dispatch(
        'mvScatterPixels',
        encoder,
        Math.ceil((snapshot?.records.length ?? 0) / 64)
      );
    },
    encodeCompose(encoder: GPUCommandEncoder, dispatch: Dispatch) {
      dispatch(
        'mvCompose',
        encoder,
        Math.ceil(
          (state.runtime.view[0] *
            state.runtime.view[1] *
            state.store.gBuffer.layers) /
            64
        )
      );
    },
    encodeExport(encoder: GPUCommandEncoder, dispatch: Dispatch) {
      // mvFresh already exports every ordinary path observation. Only GI can
      // change an existing node after tracing and therefore needs this pass.
      if (!usesLegacyGI(state.store)) return;
      dispatch(
        'mvExport',
        encoder,
        Math.ceil(
          (resources!.capacity +
            state.runtime.view[0] *
              state.runtime.view[1] *
              state.store.gBuffer.layers *
              state.store.gBuffer.samples) /
            64
        )
      );
    },
    async finish() {
      if (disposed || !resources || !snapshot) return;
      if (
        state.store.pixelRenderProbability === 0 &&
        !usesLegacyGI(state.store)
      ) {
        publish();
        return;
      }
      const r = resources,
        count = (await read(r.work, 8, 4, 'exportCount'))[0];
      if (count > r.exportCapacity)
        throw Error('Multiview observation worklist overflow');
      if (!count) {
        publish();
        return;
      }
      const raw = await read(
          r.work,
          r.workOffsets[8] * 4,
          count * r.exportStride * 4,
          'exportPayload'
        ),
        records = snapshot.records.slice(),
        oldCount = records.length;
      const keys = new Map(
        records.map((s, i) => [
          referenceKey(
            s,
            usesLegacyGI(state.store),
            state.store.camera.circleOfConfusion > 0
          ),
          i,
        ])
      );
      const mainSlots = new Map<number, number>(),
        sources: number[] = [];
      const seeds = new Map<
        number,
        { sum: [number, number, number]; count: number }
      >();
      for (let i = 0; i < count; i++) {
        const at = i * r.exportStride,
          source = raw[at],
          s = decodeRecord(raw, at + 1),
          key = referenceKey(
            s,
            usesLegacyGI(state.store),
            state.store.camera.circleOfConfusion > 0
          );
        let index = keys.get(key);
        if (index === undefined) {
          index = records.length;
          records.push(s);
          keys.set(key, index);
        } else if (
          usesLegacyGI(state.store) ||
          !seeds.has(index) ||
          (source & MV_MAIN_FLAG) !== 0
        )
          records[index] = s;
        if (index >= oldCount && (source & MV_MAIN_FLAG) !== 0) {
          const group = seeds.get(index) ?? {
            sum: [0, 0, 0] as [number, number, number],
            count: 0,
          };
          for (let c = 0; c < 3; c++) group.sum[c] += s.radiance[c];
          group.count++;
          s.radiance = group.sum.map((v) => v / group.count) as [
            number,
            number,
            number,
          ];
          seeds.set(index, group);
        }
        sources.push(index);
        if ((source & (MV_FLAG | MV_MAIN_FLAG)) === 0)
          mainSlots.set(source, index);
      }
      const edges = new Uint32Array(records.length * r.neighborCount * 2);
      edges.set(snapshot.neighbors);
      for (let i = 0; i < count; i++)
        for (let n = 0; n < r.neighborCount; n++) {
          const at = i * r.exportStride + 1 + TRANSFER_WORDS + n * 2,
            target = raw[at],
            valid = raw[at + 1];
          const mapped =
            target & MV_FLAG ? target & 0x7fffffff : mainSlots.get(target);
          if (valid && mapped !== undefined && mapped < records.length) {
            edges[(sources[i] * r.neighborCount + n) * 2] = mapped;
            edges[(sources[i] * r.neighborCount + n) * 2 + 1] = 1;
          }
        }
      if (usesLegacyGI(state.store)) {
        const fields = new Map<string, CacheRecord>();
        for (const s of records) {
          const key = surfaceKey(s),
            old = fields.get(key);
          if (!old || s.lastUpdate > old.lastUpdate || s.updates > old.updates)
            fields.set(key, s);
        }
        for (const s of records) {
          const v = fields.get(surfaceKey(s))!;
          s.radiance = v.radiance;
          s.updates = v.updates;
          s.lastUpdate = v.lastUpdate;
        }
      }
      if (records.length === oldCount) {
        snapshot.records = records;
        snapshot.neighbors = edges;
      } else rebuild(snapshot.layout, records, edges, oldCount);
      uploadDirty = true;
      publish();
    },
    invalidate() {
      snapshot = undefined;
      geometrySignature = '';
      knownGeometry = new Map();
      geometryMemo = createGeometryMemo();
    },
    inspect(view: number, plane: number, layer: number, x: number, y: number) {
      const d = snapshot?.layout.layers.find(
        (d) => d.view === view && d.plane === plane && d.layer === layer
      );
      if (!d) return { samples: [], capacity: 0 };
      const f = snapshot!.fragments.find(
        (f) => f.dataset === d.index && f.x === x && f.y === y
      );
      return {
        capacity: d.capacity,
        reprojectionCapacity:
          d.capacity * snapshot!.layout.settings.reprojectionCapacityScale,
        interval: f ? [f.min, f.max] : undefined,
        samples: f?.samples.map((i) => snapshot!.records[i]) ?? [],
      };
    },
    get snapshot() {
      // Geometry-only probes allow diagnostic replay of retention rules without
      // launching new lighting paths or changing the active cache settings.
      if (!snapshot) return undefined;
      const triangles = new Map<
        string,
        {
          object: number;
          face: number;
          vertices: ReturnType<NonNullable<SurfaceLookup>>;
        }
      >();
      if (surfaces)
        for (const g of geometry) {
          const key = g.object + ':' + g.face;
          if (!triangles.has(key))
            triangles.set(key, {
              object: g.object,
              face: g.face,
              vertices: surfaces(g.object, g.face),
            });
        }
      return {
        ...snapshot,
        geometrySources: geometry,
        surfaceTriangles: [...triangles.values()],
      };
    },
    dispose() {
      disposed = true;
      for (const b of owned) b.destroy();
      owned.clear();
      readbacks.clear();
    },
  };
  function publish() {
    return profile.sync('cache.publish', publishImpl);
  }
  function publishImpl() {
    if (snapshot) {
      statistics.bytes = resources?.bytes ?? 0;
      statistics.allocatedSamples = resources?.capacity ?? 0;
      statistics.geometryCapacity = resources?.geometryCapacity ?? 0;
      statistics.capacityDropped = snapshot.capacityDropped;
      statistics.separationDropped = snapshot.separationDropped;
      statistics.outside = snapshot.outside;
      statistics.invalid = snapshot.invalid;
      statistics.retained = snapshot.records.length;
      if (!state.store.debugCacheStatistics) {
        statistics.layers = [];
        state.setRuntime('multiview', statistics as MultiviewMetrics);
        return;
      }
      statistics.layers = snapshot.layout.layers.map((d) => ({
        view: d.view,
        plane: d.plane,
        layer: d.layer,
        width: d.width,
        height: d.height,
        capacity: d.capacity,
        geometry: 0,
        samples: 0,
        allocated: 0,
        bytes:
          (d.layer === 0
            ? d.width * d.height
            : Math.ceil(d.width / 8) * Math.ceil(d.height / 8) * 3) * 4,
      }));
      const stride =
        36 +
        (usesLegacyGI(state.store) ? 16 + neighborCapacity() * 8 : 0) +
        (state.store.gBuffer.policy === 1 ? 4 : 0) +
        (state.store.camera.circleOfConfusion > 0 ? 8 : 0);
      for (const f of snapshot.fragments) {
        const l = statistics.layers[f.dataset];
        l.geometry++;
        l.samples += f.samples.length;
        l.allocated += f.samples.length;
        l.bytes +=
          32 +
          f.samples.length * (stride + 4) +
          (snapshot.layout.layers[f.dataset].layer > 0 ? 4 : 0);
      }
    }
    state.setRuntime('multiview', statistics as MultiviewMetrics);
  }
}
