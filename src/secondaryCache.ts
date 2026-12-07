import { cacheGIDescriptors } from './shaders/cacheGIAddress';
import { cacheGIShader } from './shaders/cacheGI';
import { type SparseHistoryLayout } from './sparseHistory';
import { createEffect, createMemo, createSignal, onCleanup } from 'solid-js';
import type { GPUContext, PipelineBuilder } from './gpu';
import {
  ProjectionType,
  SampleRetention,
  ShadingModel,
  usesLegacyGI,
  cacheRecordWords,
  usesTransportHistory,
  viewportSampleCapacity,
  usesSixViewRescue,
  type AppState,
} from './store';
import secondaryShader from './shaders/secondaryCache';
import { rescueViewLayout } from './cacheViews';
import { emptyMultiviewMetrics } from './multiview/types';
import type {
  CacheSnapshot,
  CacheRecord,
  Fragment,
} from './multiview/inspection';
import { trianglePlane, type SurfaceLookup } from './multiview/surfaces';
import {
  createSparseHistory,
  sparseHistoryAddress,
  sparseHistoryLayoutFromHeader,
  sparseHistoryWGSL,
  validateSparseHistoryAllocation,
} from './sparseHistory';

export function secondaryCacheActive(s: AppState['store']) {
  return (
    (s.reprojection.secondaryPlanes || usesSixViewRescue(s)) &&
    s.reprojection.enabled &&
    s.shadingModel === ShadingModel.Diffuse &&
    !usesTransportHistory(s) &&
    s.camera.projectionType === ProjectionType.Perspective &&
    s.camera.circleOfConfusion === 0
  );
}
/** Reject impossible layouts before settings replace the usable allocation. */
export function validateSecondaryAllocation(
  s: AppState['store'],
  width: number,
  height: number,
  limits: GPUSupportedLimits
) {
  if (!secondaryCacheActive(s)) return;
  const bindings = usesLegacyGI(s) ? 13 : 12;
  if (limits.maxStorageBuffersPerShaderStage < bindings)
    throw Error(
      `Secondary rescue planes require ${bindings} storage-buffer bindings with these settings.`
    );
  const depth = s.reprojection.secondaryDepthResolution,
    layers = s.gBuffer.layers,
    retainedCapacity = viewportSampleCapacity(s);
  if (
    Math.max(width, height, depth) > limits.maxTextureDimension2D ||
    layers * 4 > limits.maxTextureArrayLayers
  )
    throw Error('Secondary geometry maps exceed this GPU’s texture limits.');
  const grids = usesSixViewRescue(s)
    ? rescueViewLayout(s, width, height).planes
    : [width, width, height, height].map((w, i) => ({
        width: w,
        height: depth,
        layers,
        key: `0/${i + 1}`,
      }));
  const cells = grids.reduce((n, g) => n + g.width * g.height * g.layers, 0),
    slots = cells * retainedCapacity,
    primary = width * height * layers * viewportSampleCapacity(s),
    pixels = width * height,
    fresh =
      pixels *
      layers *
      s.gi.samplesPerBounce *
      (usesLegacyGI(s) ? 1 + Math.max(1, s.gi.bouncesDepth) : 1),
    sources = primary + slots + fresh;
  const aux = validateSparseHistoryAllocation(
    grids,
    retainedCapacity,
    limits,
    cacheRecordWords(s)
  );
  if (usesLegacyGI(s)) {
    const main = validateSparseHistoryAllocation(
      [{ width, height, layers }],
      retainedCapacity,
      limits,
      cacheRecordWords(s)
    );
    const slots =
      (main.layout.dense + main.reserve + aux.layout.dense + aux.reserve) *
      retainedCapacity;
    if (
      Math.ceil((33 + 12 + grids.length * 4 + 11 * slots) / 4) * 16 >
      Math.min(limits.maxBufferSize, limits.maxStorageBufferBindingSize)
    )
      throw Error(
        'Shared cache GI workset exceeds the GPU buffer limit. Reduce view resolution, depth layers or sample quotas.'
      );
  }
  const limit = Math.min(
    limits.maxBufferSize,
    limits.maxStorageBufferBindingSize
  );
  if (
    ![cells, slots, primary].every(Number.isSafeInteger) ||
    slots >= 0xffffffff ||
    sources >= 0x3fffffff ||
    // Header, counters and conservative WGSL array-alignment padding.
    (24 +
      2 * sources +
      fresh * cacheRecordWords(s) +
      primary +
      5 * (pixels * layers + cells) +
      primary +
      slots) *
      4 >
      limit
  )
    throw Error(
      'Secondary rescue storage exceeds this GPU’s buffer limits. Reduce secondary depth resolution, peels, or samples.'
    );
}
type Dispatch = (
  entry: string,
  encoder: GPUCommandEncoder,
  groups: number | { buffer: GPUBuffer; offset: number }
) => void;

/** Four auxiliary stores supplement ordinary viewport history. Only geometry is
 * rasterized here; lighting still comes exclusively from the existing tracer.
 * Placement reads immutable previous payloads across all planes and layers.
 * Payloads
 * stay on the GPU; allocator feedback joins the existing frame completion wait.
 */
export function createSecondaryCache(
  gpu: GPUContext,
  state: AppState,
  primary?: () => GPUBuffer | undefined,
  surface?: SurfaceLookup,
  primaryStorage?: () => { bytes: number; layout: SparseHistoryLayout }
) {
  const { device } = gpu;
  createEffect(() => {
    if (!usesSixViewRescue(state.store))
      state.setRuntime('multiview', emptyMultiviewMetrics());
  });
  // Explicit development capture; no counters or snapshot storage in ordinary frames.
  const diagnostics =
    import.meta.env.DEV &&
    new URLSearchParams(location.search).has('rescueDiagnostics');
  const independentOwners =
    import.meta.env.DEV &&
    new URLSearchParams(location.search).get('rescueOwners') === 'independent';
  const backwardOnly =
    import.meta.env.DEV &&
    new URLSearchParams(location.search).get('rescueOwners') === 'backward';
  const inlineVisibility =
    import.meta.env.DEV &&
    new URLSearchParams(location.search).get('rescuePresentation') === 'inline';
  const retentionDiagnostics =
    import.meta.env.DEV &&
    new URLSearchParams(location.search).has('rescueRetentionDiagnostics');
  const owned = new Set<GPUBuffer | GPUTexture>();
  const tag = <T extends GPUBuffer | GPUTexture>(r: T): T => {
    owned.add(r);
    return gpu.tagResource(r, 'multiview');
  };
  const buffer = (words: number, label: string, usage: number) => {
    if (
      words * 4 >
      Math.min(
        device.limits.maxBufferSize,
        device.limits.maxStorageBufferBindingSize
      )
    )
      throw Error(
        `${label} exceeds this GPU's buffer limit. Reduce secondary depth resolution, peels, or samples.`
      );
    return tag(
      device.createBuffer({ size: Math.max(16, words * 4), label, usage })
    );
  };
  const [bank, setBank] = createSignal(0);
  const sparse = createSparseHistory(gpu, () =>
    secondaryCacheActive(state.store)
      ? {
          grids: usesSixViewRescue(state.store)
            ? rescueViewLayout(
                state.store,
                state.runtime.view[0],
                state.runtime.view[1]
              ).planes
            : [
                state.runtime.view[0],
                state.runtime.view[0],
                state.runtime.view[1],
                state.runtime.view[1],
              ].map((width, i) => ({
                key: `0/${i + 1}`,
                width,
                height: state.store.reprojection.secondaryDepthResolution,
                layers: state.store.gBuffer.layers,
              })),
          capacity: viewportSampleCapacity(state.store),
          recordWords: cacheRecordWords(state.store),
          label: 'Secondary samples',
          category: 'multiview',
        }
      : undefined
  );
  let committed = false;
  let retainedHistories: GPUBuffer[] | undefined;
  let retainedGrid: number[] = [];
  let previousConfig: Uint32Array | undefined;
  let previousFootprint: number | undefined;
  let published: unknown;
  const data = createMemo(() => {
    if (!secondaryCacheActive(state.store)) return;
    if (
      device.limits.maxStorageBuffersPerShaderStage <
      (usesLegacyGI(state.store) ? 13 : 12)
    )
      throw Error(
        'Secondary rescue planes require 12 storage-buffer bindings.'
      );
    const width = state.runtime.view[0],
      height = state.runtime.view[1],
      depth = state.store.reprojection.secondaryDepthResolution;
    const layers = state.store.gBuffer.layers,
      capacity = viewportSampleCapacity(state.store);
    const nativeLayout = usesSixViewRescue(state.store)
      ? rescueViewLayout(state.store, width, height)
      : undefined;
    let a = Math.tan(state.store.camera.fov / 2),
      b = (a * height) / width;
    if (state.store.camera.fovOrientation === 1) {
      b = a;
      a *= width / height;
    }
    if (state.store.camera.fovOrientation === 2) {
      const length = Math.hypot(width, height);
      a *= width / length;
      b = (a * height) / width;
    }
    const near = state.store.camera.near,
      far = state.store.camera.far;
    const linear = state.store.multiview.linearRange,
      logRange = Math.log1p((far - near) / (linear + near));
    const grids = sparse()!.layout.planes;
    const planeWidths = grids.map((g) => g.width);
    const starts: number[] = [];
    let cells = 0;
    grids.forEach((g) => {
      starts.push(cells);
      cells += g.width * g.height * g.layers;
    });
    const slots = cells * capacity,
      primarySlots =
        width * height * layers * viewportSampleCapacity(state.store);
    // Scratch phases reuse owner IDs and accepted flags for presentation.
    // Geometry stays in raster maps; inverse maps primary slots back to
    // their immutable sources so tracing can release records it replaces. After
    // tracing that column holds display counts, then the displayed source IDs
    // consumed by reconstruction; storage-cell geometry is not display geometry.
    const primaryFresh =
      width * height * layers * state.store.gi.samplesPerBounce;
    const queueSlots = usesLegacyGI(state.store)
      ? primaryFresh * Math.max(1, state.store.gi.bouncesDepth)
      : 0;
    const recordWords = cacheRecordWords(state.store);
    const freshSlots = primaryFresh + queueSlots;
    const sourceSlots = primarySlots + slots + freshSlots;
    const ownerWords = 4 + sourceSlots * 2;
    const inverseWord = Math.ceil(ownerWords / 4) * 4;
    const countCells = width * height * layers + cells;
    const countWord = inverseWord + primarySlots;
    const offerWord = countWord + countCells * 2;
    const offerCountWord = offerWord + primarySlots + slots;
    const intervalBase =
      offerCountWord + countCells + (independentOwners ? countCells : 0);
    const intervalWord = Math.ceil(intervalBase / 2) * 2;
    const freshWord = intervalWord + countCells * 2;
    const metadataWords = freshWord + freshSlots * recordWords;
    const statsWord = Math.ceil(metadataWords / 4) * 4;
    const inputWords = statsWord + 12;
    const diagnosticCapacity = diagnostics ? primarySlots : 0;
    const diagnosticCounters = inputWords;
    const diagnosticRecords = inputWords + 32;
    const diagnosticOccupancy = diagnosticRecords + diagnosticCapacity * 32;
    const allocation = new Set<GPUBuffer | GPUTexture>();
    const before = new Set(owned);
    try {
      const sparseLayout = sparse()!.layout;
      const input = buffer(
        diagnostics
          ? diagnosticOccupancy + width * height * layers
          : inputWords,
        'Cell admission and presentation scratch',
        GPUBufferUsage.STORAGE |
          GPUBufferUsage.COPY_DST |
          GPUBufferUsage.COPY_SRC
      );
      const parameters = buffer(
        32,
        'Secondary plane descriptors',
        GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST
      );
      const previousParameters = buffer(
        32,
        'Previous secondary plane descriptors',
        GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST
      );
      const parametersData = new Uint32Array(32),
        floats = new Float32Array(parametersData.buffer);
      parametersData[15] = grids.length + 1;
      floats.set([
        a,
        b,
        near,
        far,
        linear,
        logRange,
        state.store.reprojection.pointAccuracy,
        state.store.reprojection.cellFootprint,
      ]);
      parametersData.set([width, height, depth, layers], 8);
      planeWidths
        .slice(0, 4)
        .forEach((w, i) =>
          parametersData.set([w, starts[i], 0, 0], 16 + i * 4)
        );
      device.queue.writeBuffer(parameters, 0, parametersData);
      // Keep per-cell addressing valid when capacity changes. Backward lookup
      // cannot recover a population copied linearly with the old cell stride.
      const preserved =
        !!retainedHistories &&
        retainedGrid.every((v, i) => v === [width, height, depth, layers][i]);
      for (const r of owned) if (!before.has(r)) allocation.add(r);
      return {
        get histories() {
          return sparse()!.buffers();
        },
        sparseLayout,
        nativeLayout,
        grids,
        input,
        parameters,
        previousParameters,
        parametersData,
        width,
        height,
        depth,
        layers,
        capacity,
        starts,
        planeWidths,
        cells,
        slots,
        primarySlots,
        inputWords,
        freshSlots,
        primaryFresh,
        queueSlots,
        recordWords,
        sourceSlots,
        freshWord,
        intervalWord,
        intervalBase,
        ownerWords,
        inverseWord,
        countWord,
        countCells,
        offerWord,
        offerCountWord,
        metadataWords,
        statsWord,
        independentOwners,
        backwardOnly,
        neighborCapacity: state.store.gBuffer.neighborSamples,
        graceCapacity: state.store.gBuffer.graceSamples,
        inlineVisibility: inlineVisibility && !usesLegacyGI(state.store),
        retentionDiagnostics,
        rebuildCounts: preserved,
        rebuildIntervals: true,
        diagnosticCapacity,
        diagnosticCounters,
        diagnosticRecords,
        diagnosticOccupancy,
        dispose() {
          for (const r of allocation) {
            r.destroy();
            owned.delete(r);
          }
        },
      };
    } catch (error) {
      for (const r of owned)
        if (!before.has(r)) {
          r.destroy();
          owned.delete(r);
        }
      throw error;
    }
  });
  // Solid owns each allocation epoch. Camera movement never changes this layout.
  let previous: ReturnType<typeof data>;
  const resources = createMemo(() => {
    const next = data();
    if (previous !== next) committed = false;
    if (previous && previous !== next) previous.dispose();
    previous = next;
    retainedHistories = next?.histories;
    retainedGrid = next
      ? [next.width, next.height, next.depth, next.layers]
      : [];
    return next;
  });
  const giResources = createMemo(() => {
    const r = resources();
    if (!r || !usesLegacyGI(state.store)) return;
    const main = primaryStorage!();
    const primaryPhysicalSlots = Math.floor(
      (main.bytes / 4 - main.layout.payload) / r.recordWords
    );
    const physicalSlots =
      primaryPhysicalSlots +
      Math.floor(
        (Math.max(...r.histories.map((b) => b.size)) / 4 -
          r.sparseLayout.payload) /
          r.recordWords
      );
    const metadata = cacheGIDescriptors(main.layout, r.sparseLayout, {
      total: physicalSlots,
      primary: primaryPhysicalSlots,
    });
    const gi = buffer(
      Math.ceil(
        (32 +
          metadata.length +
          (physicalSlots * 2 + 1) +
          physicalSlots +
          physicalSlots * 8) /
          4
      ) * 4,
      'Shared cache GI workset',
      GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC
    );
    device.queue.writeBuffer(gi, 128, metadata);
    onCleanup(() => {
      gi.destroy();
      owned.delete(gi);
    });
    return {
      buffer: gi,
      physicalSlots,
      primaryPhysicalSlots,
      primarySlots: r.primarySlots,
      metadataBytes: metadata.byteLength,
      recordWords: r.recordWords,
      primaryFresh: r.primaryFresh,
      queueSlots: r.queueSlots,
    };
  });
  const read = async (
    buffer: GPUBuffer,
    offset = 0,
    bytes = buffer.size - offset
  ) => {
    const staging = device.createBuffer({
      size: bytes,
      usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST,
    });
    try {
      const encoder = device.createCommandEncoder();
      encoder.copyBufferToBuffer(buffer, offset, staging, 0, bytes);
      device.queue.submit([encoder.finish()]);
      await staging.mapAsync(GPUMapMode.READ);
      const result = staging.getMappedRange().slice(0);
      staging.unmap();
      return result;
    } finally {
      staging.destroy();
    }
  };
  /** Explicit inspection only: the normal frame never reads sample payloads. */
  const snapshot = async (): Promise<CacheSnapshot | undefined> => {
    const r = resources(),
      main = primary?.();
    if (!r?.nativeLayout || !main || !committed) return;
    const [mainBytes, auxBytes, countsBytes, intervalBytes] = await Promise.all(
      [
        read(main),
        read(r.histories[bank()]),
        read(
          r.input,
          (r.countWord + bank() * r.countCells) * 4,
          r.countCells * 4
        ),
        read(r.input, r.intervalWord * 4, r.countCells * 8),
      ]
    );
    const inputCounts = new Uint32Array(countsBytes),
      intervals = new Float32Array(intervalBytes);
    const mainWords = new Uint32Array(mainBytes),
      auxWords = new Uint32Array(auxBytes);
    const mainLayout = sparseHistoryLayoutFromHeader(mainWords)!;
    const records: CacheRecord[] = [],
      fragments: Fragment[] = [];
    const planes = [
      {
        view: 0,
        kind: 0,
        width: r.width,
        height: r.height,
        layers: r.layers,
        first: 0,
      },
      ...r.nativeLayout.planes,
    ];
    const layers: CacheSnapshot['layout']['layers'] = [],
      normalCache = new Map<string, CacheRecord['normal']>();
    const normal = (object: number, face: number) => {
      const key = object + '/' + face;
      if (!normalCache.has(key)) {
        const triangle = surface?.(object, face);
        normalCache.set(
          key,
          triangle ? (trianglePlane(triangle)?.normal ?? [0, 0, 0]) : [0, 0, 0]
        );
      }
      return normalCache.get(key)!;
    };
    for (let group = 0; group < planes.length; group++) {
      const p = planes[group];
      for (let layer = 0; layer < p.layers; layer++) {
        const dataset = layers.length;
        layers.push({
          index: dataset,
          view: p.view,
          plane: p.kind,
          layer,
          width: p.width,
          height: p.height,
          capacity: r.capacity,
          occupancy: 1,
          lod: 0,
        });
        for (let pixel = 0; pixel < p.width * p.height; pixel++) {
          const local = p.first + pixel + layer * p.width * p.height,
            cell = group === 0 ? local : r.width * r.height * r.layers + local;
          const c = inputCounts[cell],
            count = (c & 255) + ((c >>> 8) & 255) + ((c >>> 16) & 255);
          if (!count) continue;
          const words = group === 0 ? mainWords : auxWords,
            fl = new Float32Array(words.buffer),
            layout = group === 0 ? mainLayout : r.sparseLayout,
            samples: number[] = [];
          for (let k = 0; k < count; k++) {
            const at = sparseHistoryAddress(
              layout,
              words,
              local * r.capacity + k
            );
            if (at < 0 || !words[at + 8]) continue;
            const packed = words[at + 7],
              object = packed & 0x7fffffff,
              face = words[at + 3];
            samples.push(records.length);
            records.push({
              position: [fl[at], fl[at + 1], fl[at + 2]],
              normal: normal(object, face),
              radiance: [fl[at + 4], fl[at + 5], fl[at + 6]],
              face,
              object,
              side: packed >>> 31,
              birth: words[at + 8],
              priority: words[at + 9],
            });
          }
          if (samples.length) {
            const first = records[samples[0]];
            fragments.push({
              dataset,
              x: pixel % p.width,
              y: Math.floor(pixel / p.width),
              position: first.position,
              normal: first.normal,
              face: first.face,
              object: first.object,
              min: intervals[cell * 2],
              max: intervals[cell * 2 + 1],
              samples,
            });
          }
        }
      }
    }
    const result: CacheSnapshot = {
      layout: {
        ...r.nativeLayout.cache,
        layers,
        settings: JSON.parse(JSON.stringify(state.store.multiview)),
      },
      records,
      fragments,
    };
    const bytes = gpu.memoryReport.categories
      .filter((c) => c.id === 'history' || c.id === 'multiview')
      .reduce((n, c) => n + c.bytes, 0);
    state.setRuntime('multiview', {
      ...state.runtime.multiview,
      active: true,
      retained: records.length,
      bytes,
      allocatedSamples:
        (main.size -
          mainLayout.payload * 4 +
          (r.histories[bank()].size - r.sparseLayout.payload * 4)) /
        40,
      layers: layers.map((d) => {
        const cells = fragments.filter((f) => f.dataset === d.index);
        return {
          view: d.view,
          plane: d.plane,
          layer: d.layer,
          width: d.width,
          height: d.height,
          capacity: r.capacity,
          geometry: cells.length,
          samples: cells.reduce((n, c) => n + c.samples.length, 0),
          allocated: cells.length * r.capacity,
          bytes: cells.length * r.capacity * 40,
        };
      }),
    });
    return result;
  };
  onCleanup(() => {
    previous?.dispose();
    owned.forEach((r) => r.destroy());
    owned.clear();
  });
  const retainFresh = (encoder: GPUCommandEncoder, dispatch: Dispatch) => {
    const r = resources();
    if (!r) return;
    // Assign pending fresh observations and retry displaced records after tracing.
    // Own-footprint counts, not temporary reservations, protect nominal slots.
    if (
      state.store.pixelRenderProbability > 0 &&
      !state.store.reprojection.debug
    ) {
      for (let round = 0; round < Math.min(4, Math.max(2, r.layers)); round++) {
        if (round === 0)
          encoder.clearBuffer(
            r.input,
            r.offerWord * 4,
            (r.primarySlots + r.slots + r.countCells) * 4
          );
        dispatch('rescueSelectFresh', encoder, Math.ceil(r.freshSlots / 64));
        dispatch('rescueGatherOffers', encoder, Math.ceil(r.countCells / 64));
      }
    }
  };
  return {
    active: () => !!resources(),
    snapshot,
    presentationGeometry(x: PipelineBuilder) {
      const r = resources();
      if (!r) return '';
      return /*wgsl*/ `
        ${x.bindVarBuffer('read-only-storage', 'presentedCacheWords:array<u32>', r.input)}
        struct PresentedAuxiliary{values:array<u32>}
        ${x.bindVarBuffer('read-only-storage', 'presentedAuxiliaryWords:PresentedAuxiliary', r.histories[1 - bank()])}
        ${sparseHistoryWGSL('presentAux', r.sparseLayout, 'presentedAuxiliaryWords', 'presentedAuxiliaryWords', false)}
        fn loadPresentedGeometry(pixel:u32)->HistorySample {
          let source=presentedCacheWords[${r.inverseWord}u+pixel];
          var s:HistorySample;if source==0xffffffffu{return s;}
          if source<${r.primarySlots}u{return loadCurrentGeometry(source);}
          if source>=${r.primarySlots + r.slots}u{
            let at=${r.freshWord}u+(source-${r.primarySlots + r.slots}u)*${r.recordWords}u;
            s.position=bitcast<vec3f>(vec3u(presentedCacheWords[at],presentedCacheWords[at+1u],presentedCacheWords[at+2u]));s.faceIdx=presentedCacheWords[at+3u];
            let object=presentedCacheWords[at+7u];s.objectIdx=select(object&0x7fffffffu,MISS_OBJECT,object==MISS_OBJECT);s.frontFace=select(object>>31u,0u,object==MISS_OBJECT);s.birth=presentedCacheWords[at+8u];return s;
          }
          let at=presentAuxCurrentAddress(source-${r.primarySlots}u);if at==0xffffffffu{return s;}
          s.position=bitcast<vec3f>(vec3u(presentedAuxiliaryWords.values[at],presentedAuxiliaryWords.values[at+1u],presentedAuxiliaryWords.values[at+2u]));
          s.faceIdx=presentedAuxiliaryWords.values[at+3u];let object=presentedAuxiliaryWords.values[at+7u];
          s.objectIdx=select(object&0x7fffffffu,object,object==0xffffffffu);
          s.frontFace=select(object>>31u,0u,object==0xffffffffu);s.birth=presentedAuxiliaryWords.values[at+8u];s.weight=1.;return s;
        }
      `;
    },
    giBuffer: () => giResources()?.buffer,
    shader(x: PipelineBuilder, presentationOnly = false) {
      const r = resources();
      if (!r) return '';
      const gi = giResources();
      return /*wgsl*/ `
        struct RescueWords{values:array<u32>}
        struct RescueAtomicWords{values:array<atomic<u32>>}
        struct RescuePayload{allocation:array<atomic<u32>,${r.sparseLayout.lookup}>,values:array<u32>}
        struct RescueConfig{bounds:vec4f,map:vec4f,dims:vec4u,pad:vec4u,planes:array<vec4u,4>}
        ${x.bindVarBuffer('read-only-storage', 'rescuePrevious:RescueWords', r.histories[bank()])}
        ${x.bindVarBuffer('storage', 'rescueCurrent:RescuePayload', r.histories[1 - bank()])}
        ${sparseHistoryWGSL('auxSparse', r.sparseLayout, 'rescueCurrent', 'rescuePrevious', true, false, [true, false])}
        struct CacheAnchor{point:vec4u,normal:vec4f}
        struct RescueInput{values:array<u32,${4 + r.sourceSlots}>,owners:array<atomic<u32>,${r.sourceSlots}>,${r.inverseWord - r.ownerWords ? `padding:array<u32,${r.inverseWord - r.ownerWords}>,` : ''}inverse:array<atomic<u32>,${r.primarySlots}>,cellCounts:array<u32,${r.countCells * 2}>,offers:array<atomic<u32>,${r.primarySlots + r.slots}>,offerCounts:array<atomic<u32>,${r.countCells}>,${r.independentOwners ? `roundCounts:array<u32,${r.width * r.height * r.layers + r.cells}>,` : ''}${r.intervalWord - r.intervalBase ? `intervalPadding:array<u32,${r.intervalWord - r.intervalBase}>,` : ''}intervals:array<vec2f,${r.countCells}>,fresh:array<u32,${r.freshSlots * r.recordWords}>,${r.statsWord - r.metadataWords ? `tailPadding:array<u32,${r.statsWord - r.metadataWords}>,` : ''}stats:array<atomic<u32>,12>,${r.diagnosticCapacity ? `counters:array<atomic<u32>,32>,records:array<vec4u,${r.diagnosticCapacity * 8}>,occupancy:array<u32,${r.width * r.height * r.layers}>` : ''}}
        ${x.bindVarBuffer('storage', 'rescueInput:RescueInput', r.input)}
        ${x.bindVarBuffer('uniform', 'rescueConfig:RescueConfig', r.parameters)}
        ${x.bindVarBuffer('uniform', 'rescuePreviousConfig:RescueConfig', r.previousParameters)}
        ${secondaryShader(state.store, r, device.limits.maxComputeWorkgroupsPerDimension, presentationOnly)}
        ${gi ? `struct CacheGIWork{metrics:array<atomic<u32>,32>,payloads:vec4u,dimensions:vec4u,capacities:vec4u,planes:array<vec4u,${r.grids.length}>,values:array<atomic<u32>>} ${x.bindVarBuffer('storage', 'cacheGI:CacheGIWork', gi.buffer)} ${cacheGIShader(state.store, gi)}` : ''}
      `;
    },
    begin(encoder: GPUCommandEncoder, dispatch: Dispatch, changed: boolean) {
      const r = resources();
      if (!r) return;
      encoder.clearBuffer(r.input, r.statsWord * 4, 48);
      if (giResources()) {
        const gi = giResources()!;
        encoder.clearBuffer(gi.buffer, 0, 128);
        encoder.clearBuffer(gi.buffer, 128 + gi.metadataBytes);
      }
      if (r.diagnosticCapacity)
        encoder.clearBuffer(r.input, r.diagnosticCounters * 4, 32 * 4);
      sparse()!.begin(encoder, 1 - bank(), state.runtime.counter <= 1);
      device.queue.writeBuffer(
        r.previousParameters,
        0,
        previousConfig ?? r.parametersData
      );
      r.parametersData[12] =
        (previousConfig &&
          previousConfig
            .subarray(0, 12)
            .some((v, i) => v !== r.parametersData[i])) ||
        (previousFootprint !== undefined &&
          previousFootprint !== state.store.reprojection.cellFootprint)
          ? 1
          : 0;
      // Bank selection is uniform data: embedding it in WGSL would rebuild
      // every compute pipeline each time the histories swap.
      r.parametersData[13] = bank();
      r.parametersData[14] = Number(r.rebuildIntervals || changed);
      r.rebuildIntervals = false;
      device.queue.writeBuffer(r.parameters, 0, r.parametersData);
      if (r.rebuildCounts) {
        dispatch('rescueRebuildCounts', encoder, Math.ceil(r.countCells / 64));
        r.rebuildCounts = false;
      }
      dispatch('rescueInitialize', encoder, Math.ceil(r.sourceSlots / 64));
      dispatch('rescueAllocateCells', encoder, Math.ceil(r.countCells / 64));
      dispatch('rescueCopyStatic', encoder, Math.ceil(r.countCells / 64));
      const offers =
        state.store.gBuffer.policy === SampleRetention.KeepFirst &&
        !r.independentOwners &&
        !r.backwardOnly;
      for (
        let round = 0;
        round <
        (changed || r.parametersData[12]
          ? offers
            ? Math.min(16, Math.max(4, r.layers * 2))
            : 3
          : 1);
        round++
      ) {
        if (offers && round === 0)
          encoder.clearBuffer(
            r.input,
            r.offerWord * 4,
            (r.primarySlots + r.slots + r.countCells) * 4
          );
        if (r.independentOwners)
          dispatch(
            'rescueSnapshotCounts',
            encoder,
            Math.ceil((r.width * r.height * r.layers + r.cells) / 64)
          );
        else
          dispatch(
            'rescueSelectOwners',
            encoder,
            Math.ceil(r.sourceSlots / 64)
          );
        dispatch(
          offers ? 'rescueGatherOffers' : 'rescueGatherCells',
          encoder,
          Math.ceil(r.countCells / 64)
        );
      }
    },
    entryPoints() {
      const r = resources();
      if (!r) return [];
      const offers =
        state.store.gBuffer.policy === SampleRetention.KeepFirst &&
        !r.independentOwners &&
        !r.backwardOnly;
      return [
        'rescueInitialize',
        'rescueAllocateCells',
        'rescueCopyStatic',
        'rescueRebuildCounts',
        r.independentOwners ? 'rescueSnapshotCounts' : 'rescueSelectOwners',
        offers ? 'rescueGatherOffers' : 'rescueGatherCells',
        ...(state.store.pixelRenderProbability > 0 &&
        !state.store.reprojection.debug
          ? ['rescueSelectFresh']
          : []),
        ...(r.diagnosticCapacity
          ? ['rescueDiagnose', 'rescueDiagnoseOccupancy']
          : []),
        ...(usesLegacyGI(state.store)
          ? [
              'cacheGICountCandidates',
              'cacheGISeedCandidates',
              'cacheGIClearCandidates',
              'cacheGIIndex',
              'cacheGIResolve',
              ...(state.store.gi.progressive
                ? ['cacheGISeedPriors', 'cacheGIApplyPriors']
                : []),
              'cacheGIInitialize',
              'cacheGIWalk',
              'cacheGIUpdate',
              'cacheGICommit',
              'cacheGIFinish',
              ...(state.store.gi.progressive ? ['cacheGIShadeUnretained'] : []),
            ]
          : []),
        'rescueGatherOffers',
        'rescueClassifyPresentation',
        ...(usesLegacyGI(state.store) ? ['rescueClassifyFresh'] : []),
        'rescueCompose',
      ];
    },
    end(encoder: GPUCommandEncoder, dispatch: Dispatch) {
      const r = resources();
      if (!r) return;
      if (giResources())
        dispatch(
          'cacheGISeedCandidates',
          encoder,
          Math.ceil(r.queueSlots / 64)
        );
      retainFresh(encoder, dispatch);
      if (giResources())
        dispatch(
          'cacheGICountCandidates',
          encoder,
          Math.ceil(r.queueSlots / 64)
        );
      const gi = giResources();
      if (gi) {
        dispatch(
          'cacheGIClearCandidates',
          encoder,
          Math.ceil(r.queueSlots / 64)
        );
        encoder.clearBuffer(gi.buffer, 15 * 4, 4);
        for (const entry of [
          'cacheGIIndex',
          'cacheGIResolve',
          ...(state.store.gi.progressive && state.store.gi.warmStart
            ? ['cacheGISeedPriors', 'cacheGIApplyPriors']
            : []),
          'cacheGIInitialize',
          'cacheGIWalk',
          'cacheGIUpdate',
          'cacheGICommit',
          'cacheGIFinish',
        ]) {
          dispatch(
            entry,
            encoder,
            Math.ceil(
              (entry === 'cacheGIIndex' ? r.countCells : gi.physicalSlots) / 64
            )
          );
        }
        dispatch(
          'cacheGISeedCandidates',
          encoder,
          Math.ceil(r.queueSlots / 64)
        );
        retainFresh(encoder, dispatch);
        dispatch(
          'cacheGICountCandidates',
          encoder,
          Math.ceil(r.queueSlots / 64)
        );
      }
      if (r.diagnosticCapacity) {
        dispatch('rescueDiagnose', encoder, Math.ceil(r.sourceSlots / 64));
        dispatch(
          'rescueDiagnoseOccupancy',
          encoder,
          Math.ceil(r.countCells / 64)
        );
      }
      if (!r.inlineVisibility)
        encoder.clearBuffer(
          r.input,
          r.offerCountWord * 4,
          (r.width * r.height + r.sparseLayout.dense) * 4
        );
      if (gi)
        encoder.clearBuffer(
          r.input,
          r.offerWord * 4,
          r.width * r.height * r.layers * 4
        );
      if (!r.inlineVisibility)
        encoder.clearBuffer(
          r.input,
          r.inverseWord * 4,
          r.width * r.height * r.layers * 4
        );
      dispatch(
        'rescueClassifyPresentation',
        encoder,
        Math.ceil(r.sourceSlots / 64)
      );
      if (gi)
        dispatch('rescueClassifyFresh', encoder, Math.ceil(r.freshSlots / 64));
      if (
        gi &&
        state.store.gi.progressive &&
        state.store.pixelRenderProbability > 0
      )
        dispatch(
          'cacheGIShadeUnretained',
          encoder,
          Math.ceil(r.primaryFresh / 64)
        );
      dispatch('rescueCompose', encoder, Math.ceil((r.width * r.height) / 64));
    },
    finish() {
      if (resources()) {
        setBank(1 - bank());
        committed = true;
        previousConfig = resources()!.parametersData.slice();
        previousFootprint = state.store.reprojection.cellFootprint;
        const r = resources()!;
        if (r.nativeLayout && published !== r) {
          published = r;
          state.setRuntime('multiview', {
            ...emptyMultiviewMetrics(),
            active: true,
            reason:
              'GPU raster/rescue views; detailed statistics are refreshed on inspection.',
            bytes: r.input.size + r.histories.reduce((n, b) => n + b.size, 0),
            allocatedSamples:
              (r.histories[bank()].size - r.sparseLayout.payload * 4) /
              (r.recordWords * 4),
          });
        }
      }
    },
    encodeStatus(encoder: GPUCommandEncoder) {
      sparse()?.encodeStatus(encoder, 1 - bank());
    },
    mapStatus() {
      sparse()?.mapStatus();
    },
    async checkAllocation() {
      const ok = await sparse()?.finish(1 - bank());
      return ok !== false;
    },
    async metrics() {
      const r = resources();
      if (!r || !committed) return null;
      const read = device.createBuffer({
        size: 64,
        usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
      });
      try {
        const encoder = device.createCommandEncoder();
        encoder.copyBufferToBuffer(r.input, r.statsWord * 4, read, 0, 16);
        encoder.copyBufferToBuffer(r.input, r.statsWord * 4, read, 16, 48);
        device.queue.submit([encoder.finish()]);
        await read.mapAsync(GPUMapMode.READ);
        const u = new Uint32Array(read.getMappedRange());
        const result = { capacity: r.slots, retained: u[0], dropped: u[1] };
        const unmatched = {
          inDomain: u[6],
          outOfDomain: u[7],
          retiredByPolicy: u[8],
          inDomainFinite: u[9],
          inDomainBackground: u[10],
        };
        const placement = r.retentionDiagnostics
          ? {
              noCapacity: u[11],
              unreachable: u[12],
              competition: u[13],
              noDepthRange: u[14],
            }
          : undefined;
        const freshUnretained = u[15];
        read.unmap();
        return { ...result, unmatched, placement, freshUnretained };
      } finally {
        read.destroy();
      }
    },
    async failures() {
      const r = resources();
      if (!r || !committed || !r.diagnosticCapacity) return null;
      const read = device.createBuffer({
        size:
          (32 + r.diagnosticCapacity * 32 + r.width * r.height * r.layers) * 4,
        usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
      });
      try {
        const encoder = device.createCommandEncoder();
        encoder.copyBufferToBuffer(
          r.input,
          r.diagnosticCounters * 4,
          read,
          0,
          read.size
        );
        device.queue.submit([encoder.finish()]);
        await read.mapAsync(GPUMapMode.READ);
        const words = new Uint32Array(read.getMappedRange());
        const count = Math.min(words[14], r.diagnosticCapacity);
        const result = {
          width: r.width,
          height: r.height,
          depth: r.depth,
          layers: r.layers,
          capacity: r.capacity,
          planeWidths: r.planeWidths,
          starts: r.starts,
          counters: Array.from(words.subarray(0, 32)),
          recordWords: 32,
          searchRadius: state.store.reprojection.searchRadius,
          records: words.slice(32, 32 + count * 32),
          occupancy: words.slice(32 + r.diagnosticCapacity * 32),
        };
        read.unmap();
        return result;
      } finally {
        read.destroy();
      }
    },
    async inspect() {
      const r = resources();
      if (!r) return [];
      const read = device.createBuffer({
        size: r.histories[bank()].size + r.countCells * 4,
        usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
      });
      try {
        const encoder = device.createCommandEncoder();
        const historyBytes = r.histories[bank()].size;
        encoder.copyBufferToBuffer(
          r.histories[bank()],
          0,
          read,
          0,
          historyBytes
        );
        encoder.copyBufferToBuffer(
          r.input,
          (r.countWord + bank() * r.countCells) * 4,
          read,
          historyBytes,
          r.countCells * 4
        );
        device.queue.submit([encoder.finish()]);
        await read.mapAsync(GPUMapMode.READ);
        const u = new Uint32Array(read.getMappedRange()),
          f = new Float32Array(u.buffer);
        const result: {
          position: number[];
          radiance: number[];
          face: number;
          object: number;
          side: number;
          birth: number;
          plane: number;
          layer: number;
          x: number;
          y: number;
          group: 'own' | 'neighbor' | 'grace';
          view: number;
          gi?: {
            updates: number;
            lastUpdate: number;
            primary: boolean;
            nodeSlot: number;
          };
        }[] = [];
        for (let slot = 0; slot < r.slots; slot++) {
          const at = sparseHistoryAddress(r.sparseLayout, u, slot);
          if (at < 0) continue;
          if (!u[at + 8]) continue;
          const cell = Math.floor(slot / r.capacity);
          let plane = r.starts.length - 1;
          while (cell < r.starts[plane]) plane--;
          const local = cell - r.starts[plane],
            width = r.planeWidths[plane];
          result.push({
            position: Array.from(f.subarray(at, at + 3)),
            radiance: Array.from(f.subarray(at + 4, at + 7)),
            face: u[at + 3],
            object:
              u[at + 7] === 0xffffffff ? 0xffffffff : u[at + 7] & 0x7fffffff,
            side: u[at + 7] === 0xffffffff ? 0 : u[at + 7] >>> 31,
            birth: u[at + 8],
            ...(usesLegacyGI(state.store)
              ? {
                  gi: {
                    updates: u[at + 10],
                    lastUpdate: u[at + 11],
                    primary: (u[at + 13] & 1) === 0,
                    nodeSlot: u[at + 12]
                      ? u[at + 12] - 1
                      : slot + r.primarySlots,
                  },
                }
              : {}),
            view: r.nativeLayout?.planes[plane].view ?? 0,
            plane: r.nativeLayout?.planes[plane].kind ?? plane + 1,
            layer: Math.floor(local / (width * r.grids[plane].height)),
            x: local % width,
            y: Math.floor(local / width) % r.grids[plane].height,
            group:
              slot % r.capacity <
              (u[historyBytes / 4 + r.width * r.height * r.layers + cell] & 255)
                ? 'own'
                : slot % r.capacity <
                    (u[
                      historyBytes / 4 + r.width * r.height * r.layers + cell
                    ] &
                      255) +
                      ((u[
                        historyBytes / 4 + r.width * r.height * r.layers + cell
                      ] >>>
                        8) &
                        255)
                  ? 'neighbor'
                  : 'grace',
          });
        }
        read.unmap();
        return result;
      } finally {
        read.destroy();
      }
    },
  };
}
