import { MigrationPeriod } from './migrationPeriod';
import type { PointPool } from './pointPool';
import {
  rayBatchCapacity,
  raySchedulerActive,
  rayCacheAdmissionFrozen,
} from './rays/settings';
import { cacheGIShader } from './shaders/cacheGI';
import { radianceGradientShader } from './shaders/radianceGradient';
import { cacheReconstructionShader } from './shaders/cacheReconstruction';
import { cacheCellSignaturesEnabled } from './shaders/cacheCellSignature';
import { cachePresentationLayout } from './shaders/cachePresentation';
import { type SparseHistoryLayout } from './sparseHistory';
import {
  createEffect,
  createMemo,
  createSignal,
  onCleanup,
  untrack,
} from 'solid-js';
import type { GPUContext, PipelineBuilder } from './gpu';
import {
  usesLayeredCache,
  usesSharedGI,
  rayLightingDepth,
  cacheRecordWords,
  viewportSampleCapacity,
  usesSixViewRescue,
  type AppState,
} from './store';
import secondaryShader, {
  usesCompactedCoverage,
  usesLinearPointClassification,
} from './shaders/secondaryCache';
import { cacheLayerResolutionScale, rescueViewLayout } from './cacheViews';
import { emptyMultiviewMetrics } from './multiview/types';
import {
  type CacheSnapshot,
  type CacheRecord,
  type Fragment,
  type RadianceDerivatives,
  readRadianceDerivatives,
} from './multiview/inspection';
import { trianglePlane, type SurfaceLookup } from './multiview/surfaces';
import {
  createSparseHistory,
  sparseGridCells,
  sparseHistoryAddress,
  sparseRecordFields,
  sparseHistoryLayoutFromHeader,
  sparseHistoryWGSL,
  validateSparseHistoryAllocation,
} from './sparseHistory';

export const secondaryCacheActive = usesLayeredCache;
// The legacy forward layout assumes four auxiliary planes. The descriptor
// layout also supports a single camera plane with no extra grids.
function usePlaneDescriptors(s: AppState['store']) {
  return usesSixViewRescue(s) || !s.reprojection.secondaryPlanes;
}
// Development-only legacy gather comparisons keep their original layered output.
export function singleDisplay(s: AppState['store']) {
  if (!raySchedulerActive(s)) return false;
  if (import.meta.env.DEV && typeof location !== 'undefined') {
    const params = new URLSearchParams(location.search);
    if (
      params.get('rescuePresentation') === 'inline' ||
      ['independent', 'backward'].includes(params.get('rescueOwners') ?? '')
    )
      return false;
  }
  return true;
}
function filmWords(s: AppState['store'], pixels: number) {
  return singleDisplay(s) && s.rayBudget.integrateFilm ? 4 * pixels : 0;
}
export function displayLayers(s: AppState['store']) {
  return singleDisplay(s) ? 1 : s.gBuffer.layers;
}
/** Reject impossible layouts before settings replace the usable allocation. */
export function validateSecondaryAllocation(
  s: AppState['store'],
  width: number,
  height: number,
  limits: GPUSupportedLimits
) {
  if (!secondaryCacheActive(s)) return;
  const bindings =
    (usesSharedGI(s) ? 13 : 12) + (raySchedulerActive(s) ? 2 : 0);
  if (limits.maxStorageBuffersPerShaderStage < bindings)
    throw Error(
      `The layered cache requires ${bindings} storage-buffer bindings with these settings.`
    );
  const depth = s.reprojection.secondaryDepthResolution,
    layers = s.gBuffer.layers,
    retainedCapacity = viewportSampleCapacity(s);
  if (
    Math.max(
      width,
      height,
      s.reprojection.secondaryPlanes || usesSixViewRescue(s) ? depth : 0
    ) > limits.maxTextureDimension2D ||
    layers * (s.reprojection.secondaryPlanes ? 4 : 1) >
      limits.maxTextureArrayLayers
  )
    throw Error('Secondary geometry maps exceed this GPU’s texture limits.');
  const grids = usePlaneDescriptors(s)
    ? rescueViewLayout(s, width, height).planes
    : [width, width, height, height].map((w, i) => ({
        width: w,
        height: depth,
        layers,
        layerScale: cacheLayerResolutionScale(s),
        key: `0/${i + 1}`,
      }));
  const cells = grids.reduce((n, g) => n + sparseGridCells(g), 0),
    slots = cells * retainedCapacity,
    primary =
      sparseGridCells({
        width,
        height,
        layers,
        layerScale: cacheLayerResolutionScale(s),
      }) * viewportSampleCapacity(s),
    pixels = width * height,
    fresh = raySchedulerActive(s)
      ? rayBatchCapacity(pixels, s, limits) *
        (rayLightingDepth(s) + Number(usesSharedGI(s)))
      : pixels * layers,
    sources = primary + slots + fresh;
  const aux = validateSparseHistoryAllocation(
    grids,
    retainedCapacity,
    limits,
    cacheRecordWords(s)
  );
  const main = validateSparseHistoryAllocation(
    [{ width, height, layers, layerScale: cacheLayerResolutionScale(s) }],
    retainedCapacity,
    limits,
    cacheRecordWords(s)
  );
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
      2 * (1 + main.sampleReserve + aux.sampleReserve + fresh) +
      fresh * cacheRecordWords(s) +
      filmWords(s, pixels) +
      (raySchedulerActive(s) ? pixels * displayLayers(s) : primary) +
      4 * (main.layout.cells + cells) +
      Math.max(
        main.layout.cells + cells,
        raySchedulerActive(s) ? pixels * displayLayers(s) : 0
      ) +
      Math.max(
        main.layout.cells,
        (main.layout.dense + main.reserve) * retainedCapacity
      ) +
      (aux.layout.dense + aux.reserve) * retainedCapacity) *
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
  groups: number | { buffer: GPUBuffer; offset: number },
  label?: string,
  spread?: number
) => void;

const gatherTrial = import.meta.env.DEV
  ? (import.meta.env.VITE_GATHER_TRIAL ?? 'auto')
  : 'auto';
const gatherVariants = ['original', 'checked', 'split', 'split4', 'split16'];
const spatialVariants = ['original', 'tiled', 'tiledSplit', 'split'];
function canFilterBuckets(s: AppState['store'], words: number) {
  const fields = sparseRecordFields(words);
  return (
    gatherTrial !== 'original' &&
    'gaussian' in fields &&
    fields.gaussian &&
    fields.gi &&
    usesSharedGI(s) &&
    s.camera.circleOfConfusion === 0
  );
}

/** Four auxiliary stores supplement ordinary viewport history. Only geometry is
 * rasterized here; lighting still comes exclusively from the existing tracer.
 * Placement reads immutable previous payloads across all planes and layers.
 * Payloads stay on the GPU; the scheduler consumes allocator feedback
 * asynchronously, while compatibility rendering retains its guarded retry.
 */
export function createSecondaryCache(
  gpu: GPUContext,
  state: AppState,
  primary?: () => GPUBuffer | undefined,
  surface?: SurfaceLookup,
  primaryStorage?: () => {
    bytes: number;
    samples: number;
    cells: number;
    layout: SparseHistoryLayout;
  },
  pointPool?: () => PointPool | undefined,
  largeScene = false
) {
  const { device } = gpu;
  const prepareFilter = (words: number) =>
    (largeScene || gatherTrial !== 'auto') &&
    canFilterBuckets(state.store, words);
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
  const classifiedControl =
    import.meta.env.DEV &&
    new URLSearchParams(location.search).get('rescuePresentation') ===
      'classified';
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
          grids: usePlaneDescriptors(state.store)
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
                layerScale: cacheLayerResolutionScale(state.store),
              })),
          capacity: viewportSampleCapacity(state.store),
          recordWords: cacheRecordWords(state.store),
          label: 'Secondary samples',
          shared: !!pointPool?.(),
          category: 'multiview',
        }
      : undefined
  );
  let committed = false;
  // Once predictions exist, real observations may replace them under Keep first.
  // Keep full classification until this history is reset, including after the
  // fill toggle is turned off; the append-only shortcut is no longer valid.
  let retainedHistories: GPUBuffer[] | undefined;
  let retainedGrid: number[] = [];
  let previousConfig: Uint32Array | undefined;
  const migration = new MigrationPeriod();
  let previousFootprint: number | undefined;
  let published: unknown;
  // Reuse completed-result scratch across interactive allowance edits. There
  // are no pending paths; only dispatch width follows the current allowance.
  const rayCapacity = createMemo<number>((previous) => {
    if (!raySchedulerActive(state.store)) return 0;
    const pixels = state.runtime.view[0] * state.runtime.view[1];
    return Math.min(
      rayBatchCapacity(pixels, state.store, device.limits, Infinity),
      Math.max(previous, rayBatchCapacity(pixels, state.store, device.limits))
    );
  }, 0);
  const data = createMemo(() => {
    if (!secondaryCacheActive(state.store)) return;
    if (
      device.limits.maxStorageBuffersPerShaderStage <
      (usesSharedGI(state.store) ? 13 : 12)
    )
      throw Error('The layered cache requires 12 storage-buffer bindings.');
    const width = state.runtime.view[0],
      height = state.runtime.view[1],
      depth = state.store.reprojection.secondaryDepthResolution;
    const layers = state.store.gBuffer.layers,
      capacity = viewportSampleCapacity(state.store);
    const nativeLayout = usePlaneDescriptors(state.store)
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
      cells += sparseGridCells(g);
    });
    const slots = cells * capacity,
      primarySlots = primaryStorage!().layout.cells * capacity;
    // Scratch phases reuse owner IDs and accepted flags for presentation.
    // Geometry stays in raster maps; inverse maps primary slots back to
    // their immutable sources so tracing can release records it replaces. After
    // tracing it stores display list heads (counts in the classifier control),
    // then the representative used by reconstruction.
    const scheduled = raySchedulerActive(state.store);
    const displayPixels = width * height * displayLayers(state.store);
    const presentation =
      scheduled &&
      primaryStorage!().layout.shared &&
      !(inlineVisibility && !usesSharedGI(state.store))
        ? cachePresentationLayout(displayPixels)
        : undefined;
    const fusedPresentation =
      !!presentation &&
      singleDisplay(state.store) &&
      !classifiedControl &&
      !diagnostics &&
      !retentionDiagnostics &&
      !state.store.reprojection.debug &&
      (usesSharedGI(state.store) ||
        primaryStorage!().layout.cells + cells >= 4);
    const primaryFresh = scheduled ? rayCapacity() : width * height * layers;
    const recordWords = cacheRecordWords(state.store);
    const freshSlots = scheduled
      ? primaryFresh *
        (rayLightingDepth(state.store) + Number(usesSharedGI(state.store)))
      : primaryFresh;
    const sourceSlots = primarySlots + slots + freshSlots;
    const sharedMetadata =
      primaryStorage!().layout.shared && !independentOwners && !backwardOnly;
    // Plain point metadata lives in the pool, not this scratch allocation.
    // Its capacity changes only the runtime header; retaining this dependency
    // would rebuild hundreds of MiB of unchanged cell/lighting scratch.
    const pool = pointPool?.();
    const metadataPrimary = pool
      ? sharedMetadata
        ? untrack(() => pool.capacity)
        : pool.capacity
      : primaryStorage!().samples;
    const metadataAuxiliary = pointPool?.() ? 0 : sparse()!.sampleReservation;
    const metadataSlots = 1 + metadataPrimary + metadataAuxiliary + freshSlots;
    const inverseSlots = scheduled ? displayPixels : primarySlots;
    const inverseWord = 4;
    const countCells = primaryStorage!().layout.cells + cells;
    const countWord = inverseWord + inverseSlots;
    const offerCountWord = countWord + countCells * 2;
    // Admission addresses cache cells; presentation reuses the same column for
    // full-resolution display pixels/peels, even when cache layers are smaller.
    const offerCountCapacity = Math.max(
      countCells,
      scheduled ? inverseSlots : 0
    );
    const offerPrimary = Math.max(
      usesSharedGI(state.store) &&
        (!presentation || independentOwners || backwardOnly)
        ? width * height * layers
        : primaryStorage!().layout.cells,
      (primaryStorage!().layout.dense + primaryStorage!().cells) * capacity
    );
    const offerSlots =
      offerPrimary +
      (sparse()!.layout.dense + sparse()!.reservation) * capacity;
    const intervalBase =
      offerCountWord +
      offerCountCapacity +
      (independentOwners ? countCells : 0);
    const intervalWord = Math.ceil(intervalBase / 2) * 2;
    const freshWord = intervalWord + countCells * 2;
    const metadataWords = freshWord + freshSlots * recordWords;
    const statsWord = Math.ceil(metadataWords / 4) * 4;
    const diagnosticCapacity = diagnostics ? primarySlots : 0;
    const diagnosticCounters = statsWord + 16;
    const diagnosticRecords = diagnosticCounters + 32;
    const diagnosticOccupancy = diagnosticRecords + diagnosticCapacity * 32;
    const filmWord = diagnostics
      ? diagnosticOccupancy + width * height * layers
      : statsWord + 16;
    const filmSize = filmWords(state.store, width * height);
    const transientWord = filmWord + filmSize;
    // Plain per-point metadata lives in the runtime-sized point pool. Growing
    // that pool must not change RescueInput's fixed WGSL type.
    const metadataInPool =
      primaryStorage!().layout.shared && !independentOwners && !backwardOnly;
    const ownerWord = transientWord + 4 + (metadataInPool ? 0 : metadataSlots);
    const offerWord = ownerWord + (metadataInPool ? 0 : metadataSlots);
    const inputWords = offerWord + offerSlots;
    const allocation = new Set<GPUBuffer | GPUTexture>();
    const before = new Set(owned);
    try {
      const sparseLayout = sparse()!.layout;
      const input = buffer(
        inputWords,
        'Cell admission and presentation scratch',
        GPUBufferUsage.STORAGE |
          GPUBufferUsage.COPY_DST |
          GPUBufferUsage.COPY_SRC
      );
      if (filmSize)
        gpu.tagResource(input, 'multiview', [
          {
            name: 'Admission and presentation',
            offset: 0,
            bytes: filmWord * 4,
          },
          {
            name: 'Camera footprint means',
            offset: filmWord * 4,
            bytes: filmSize * 4,
            count: width * height,
            stride: 16,
          },
          {
            name: 'Transient ownership and offers',
            offset: transientWord * 4,
            bytes: (inputWords - transientWord) * 4,
          },
        ]);
      const presentationScratch =
        presentation && !fusedPresentation
          ? buffer(
              presentation.words,
              'Classified presentation prefix sums',
              GPUBufferUsage.STORAGE
            )
          : undefined;
      device.queue.writeBuffer(
        input,
        0,
        new Uint32Array([
          metadataPrimary,
          metadataAuxiliary,
          metadataSlots,
          offerPrimary,
        ])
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
        retainedGrid.every(
          (v, i) =>
            v ===
            [
              width,
              height,
              depth,
              layers,
              cacheLayerResolutionScale(state.store),
            ][i]
        );
      for (const r of owned) if (!before.has(r)) allocation.add(r);
      return {
        get histories() {
          return sparse()!.buffers();
        },
        sparseLayout,
        nativeLayout,
        grids,
        input,
        singleDisplay: singleDisplay(state.store),
        presentation,
        fusedPresentation,
        presentationScratch,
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
        inverseSlots,
        inputWords,
        freshSlots,
        primaryFresh,
        recordWords,
        sourceSlots,
        primaryLayout: primaryStorage!().layout,
        metadataPrimary,
        metadataAuxiliary,
        metadataSlots,
        metadataInPool,
        freshWord,
        intervalWord,
        intervalBase,
        filmWord,
        filmSize,
        transientWord,
        ownerWord,
        inverseWord,
        countWord,
        countCells,
        offerWord,
        offerPrimary,
        offerSlots,
        offerCountWord,
        offerCountCapacity,
        metadataWords,
        statsWord,
        independentOwners,
        backwardOnly,
        neighborCapacity: state.store.gBuffer.neighborSamples,
        graceCapacity: state.store.gBuffer.graceSamples,
        inlineVisibility: inlineVisibility && !usesSharedGI(state.store),
        retentionDiagnostics,
        rebuildCounts: preserved,
        rebuildIntervals: true,
        resetClassification: false,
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
  let previousPoolBuffers: readonly GPUBuffer[] = [];
  const resources = createMemo(() => {
    const next = data();
    const pool = pointPool?.();
    const poolBuffers = pool?.buffers() ?? [];
    if (
      next?.metadataInPool &&
      (poolBuffers.length !== previousPoolBuffers.length ||
        poolBuffers.some((buffer, i) => buffer !== previousPoolBuffers[i]))
    )
      next.resetClassification = true;
    previousPoolBuffers = poolBuffers;
    if (
      next?.metadataInPool &&
      pool &&
      next.metadataPrimary !== pool.capacity
    ) {
      next.metadataPrimary = pool.capacity;
      // Growth relocates frame metadata while preserving point marks. The
      // destinations were deliberately not copied; refresh them once.
      next.resetClassification = true;
      next.metadataSlots =
        1 + pool.capacity + next.metadataAuxiliary + next.freshSlots;
      device.queue.writeBuffer(
        next.input,
        0,
        new Uint32Array([
          next.metadataPrimary,
          next.metadataAuxiliary,
          next.metadataSlots,
          next.offerPrimary,
        ])
      );
    }
    if (previous !== next) committed = false;
    if (previous && previous !== next) previous.dispose();
    previous = next;
    retainedHistories = next?.histories;
    retainedGrid = next
      ? [
          next.width,
          next.height,
          next.depth,
          next.layers,
          cacheLayerResolutionScale(state.store),
        ]
      : [];
    return next;
  });
  const giResources = createMemo(() => {
    const r = resources();
    if (!r || !usesSharedGI(state.store)) return;
    const physicalSlots = pointPool!()!.capacity;
    return {
      primarySlots: r.primarySlots,
      physicalSlots,
      recordWords: r.recordWords,
      primaryFresh: r.primaryFresh,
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
    const [mainBytes, auxBytes, countsBytes, intervalBytes, poolBytes] =
      await Promise.all([
        read(main),
        read(r.histories[bank()]),
        read(
          r.input,
          (r.countWord + bank() * r.countCells) * 4,
          r.countCells * 4
        ),
        read(r.input, r.intervalWord * 4, r.countCells * 8),
        pointPool?.()
          ? pointPool()!.readRecords(0, pointPool()!.capacity)
          : Promise.resolve(undefined),
      ]);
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
        layerScale: cacheLayerResolutionScale(state.store),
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
          width: (group === 0 ? mainLayout : r.sparseLayout).planes[
            group === 0 ? 0 : group - 1
          ].levels[layer].width,
          height: (group === 0 ? mainLayout : r.sparseLayout).planes[
            group === 0 ? 0 : group - 1
          ].levels[layer].height,
          capacity: r.capacity,
          occupancy: 1,
          lod: 0,
        });
        const level = (group === 0 ? mainLayout : r.sparseLayout).planes[
          group === 0 ? 0 : group - 1
        ].levels[layer];
        for (let pixel = 0; pixel < level.width * level.height; pixel++) {
          const local = level.first + pixel,
            cell = group === 0 ? local : mainLayout.cells + local;
          const c = inputCounts[cell],
            count = (c & 255) + ((c >>> 8) & 255) + ((c >>> 16) & 255);
          if (!count) continue;
          const indices = group === 0 ? mainWords : auxWords,
            words = poolBytes ? new Uint32Array(poolBytes) : indices,
            fl = new Float32Array(words.buffer),
            layout = group === 0 ? mainLayout : r.sparseLayout,
            samples: number[] = [];
          for (let k = 0; k < count; k++) {
            const at = sparseHistoryAddress(
              layout,
              indices,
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
              ...readRadianceDerivatives(
                fl,
                at,
                sparseRecordFields(r.recordWords)
              ),
              face,
              object,
              side: packed >>> 31,
              birth: words[at + 8],
              priority: sparseRecordFields(r.recordWords).priority
                ? words[at + 9]
                : 0,
            });
          }
          if (samples.length) {
            const first = records[samples[0]];
            fragments.push({
              dataset,
              x: pixel % level.width,
              y: Math.floor(pixel / level.width),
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
      allocatedSamples: pointPool?.()?.capacity ?? mainWords[15] + auxWords[15],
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
      (raySchedulerActive(state.store) ||
        state.store.pixelRenderProbability > 0) &&
      !state.store.reprojection.debug
    ) {
      for (let round = 0; round < Math.min(4, Math.max(2, r.layers)); round++) {
        if (round === 0)
          encoder.clearBuffer(r.input, r.offerWord * 4, r.offerSlots * 4);
        if (round === 0)
          encoder.clearBuffer(r.input, r.offerCountWord * 4, r.countCells * 4);
        dispatch('rescueSelectFresh', encoder, Math.ceil(r.freshSlots / 64));
        dispatch('rescueAllocateOffers', encoder, Math.ceil(r.countCells / 64));
        dispatch(
          'rescueScatterFreshOffers',
          encoder,
          Math.ceil(r.freshSlots / 64)
        );
        dispatch(
          r.primaryLayout.shared
            ? 'rescueGatherFreshOffers'
            : 'rescueGatherOffers',
          encoder,
          Math.ceil(r.countCells / 64),
          'Fresh sample admission'
        );
      }
    }
  };
  return {
    active: () => !!resources(),
    pipelineLayoutKey() {
      const r = resources();
      return r
        ? [r.metadataSlots, r.offerSlots, giResources()?.physicalSlots]
        : [];
    },
    rayBindingResources() {
      const r = resources();
      return r
        ? [
            ...r.histories,
            r.input,
            r.parameters,
            r.previousParameters,
            ...(pointPool?.()?.buffers() ?? []),
          ]
        : [];
    },
    canRefreshLighting() {
      return false;
    },
    rayLayout() {
      const r = resources();
      if (!r) return;
      return {
        capacity: r.primaryFresh,
        cells: r.countCells,
        refinement:
          giResources()?.physicalSlots ??
          (sparseRecordFields(r.recordWords).physical
            ? (pointPool?.()?.capacity ?? 1)
            : 1),
        freshSlots: r.freshSlots,
        recordWords: r.recordWords,
        native: !!r.nativeLayout,
        metadataInPool: r.metadataInPool,
        singleDisplay: r.singleDisplay,
        fusedPresentation: r.fusedPresentation,
        classifiedPresentation:
          !!r.presentation && !r.independentOwners && !r.backwardOnly,
        pressureArguments: { buffer: r.input, offset: r.transientWord * 4 },
      };
    },
    visibilityGrids() {
      const r = resources();
      if (!r) return [];
      return [r.primaryLayout, r.sparseLayout].flatMap((layout, bank) =>
        layout.planes.flatMap((plane, index) =>
          plane.levels.map((level, layer) => ({
            plane: bank ? index + 1 : index,
            layer,
            width: level.width,
            height: level.height,
            first: level.first + (bank ? r.primaryLayout.cells : 0),
          }))
        )
      );
    },
    visibilityPlanes() {
      const r = resources();
      return [
        { view: 0, kind: 0 },
        ...(r?.nativeLayout
          ? r.nativeLayout.planes.map((p) => ({ view: p.view, kind: p.kind }))
          : Array.from(
              { length: r?.sparseLayout.planes.length ?? 0 },
              (_, i) => ({ view: 0, kind: i + 1 })
            )),
      ];
    },
    rayResetPressure(encoder: GPUCommandEncoder) {
      const r = resources()!;
      encoder.clearBuffer(r.input, r.inverseWord * 4, r.inverseSlots * 4);
    },
    rayBeginBatch(encoder: GPUCommandEncoder) {
      const r = resources();
      if (!r) return;
      encoder.clearBuffer(
        r.input,
        r.freshWord * 4,
        r.freshSlots * r.recordWords * 4
      );
      const pool = pointPool?.();
      if (r.metadataInPool)
        pool!.clearBytes(
          encoder,
          pool!.metadataByteOffset +
            (r.metadataSlots + 1 + r.metadataPrimary) * 4,
          r.freshSlots * 4
        );
      else
        encoder.clearBuffer(
          r.input,
          (r.ownerWord + 1 + r.metadataPrimary + r.metadataAuxiliary) * 4,
          r.freshSlots * 4
        );
    },
    rayCommitBatch(encoder: GPUCommandEncoder, dispatch: Dispatch) {
      // The cell writer merges the entire joint distribution at admission.
      if (!rayCacheAdmissionFrozen()) retainFresh(encoder, dispatch);
    },
    prepareDisplay(encoder: GPUCommandEncoder, dispatch: Dispatch) {
      const r = resources();
      if (!r) return;
      if (r.fusedPresentation) {
        // A zero head denotes an empty candidate list. Each point has one
        // destination and owns one link in the retired admission metadata.
        encoder.clearBuffer(r.input, r.inverseWord * 4, r.inverseSlots * 4);
        const size =
          usesSharedGI(state.store) && cacheCellSignaturesEnabled()
            ? Math.max(
                r.countCells,
                r.parametersData[14] >> 8 ? pointPool!()!.capacity : 0
              )
            : pointPool!()!.capacity;
        dispatch('rescueProjectCandidates', encoder, Math.ceil(size / 64));
        return;
      }
      const classifiedPresentation =
        !!r.presentation &&
        r.primaryLayout.shared &&
        !r.independentOwners &&
        !r.backwardOnly;
      if (!classifiedPresentation)
        encoder.clearBuffer(
          r.input,
          r.offerCountWord * 4,
          (r.width * r.height + r.sparseLayout.dense) * 4
        );
      encoder.clearBuffer(r.input, r.inverseWord * 4, r.inverseSlots * 4);
      if (!classifiedPresentation && giResources())
        encoder.clearBuffer(
          r.input,
          r.offerWord * 4,
          r.width * r.height * r.layers * 4
        );
      const linearPoints = usesLinearPointClassification(state.store, r);
      if (usesCompactedCoverage(state.store, r)) {
        // Between admission and presentation the offer counters are idle.
        // Reuse four words for dispatch X/Y/Z and the number of packed points.
        const args = { buffer: r.input, offset: r.offerCountWord * 4 };
        encoder.clearBuffer(r.input, args.offset, 16);
        dispatch(
          'rescueCompactCoverage',
          encoder,
          Math.ceil(r.countCells / 64)
        );
        dispatch('rescueTraceCoverage', encoder, args);
        return;
      }
      dispatch(
        linearPoints ? 'rescueClassifyPoints' : 'rescueClassifyCoverage',
        encoder,
        Math.ceil((linearPoints ? pointPool!()!.capacity : r.countCells) / 64)
      );
    },
    snapshot,
    resetFilm(encoder: GPUCommandEncoder) {
      const r = resources();
      if (r?.filmSize)
        encoder.clearBuffer(r.input, r.filmWord * 4, r.filmSize * 4);
    },
    presentedPointBinding(x: PipelineBuilder) {
      const r = resources();
      return r?.fusedPresentation
        ? x.bindVarBuffer(
            'read-only-storage',
            'presentedCacheWords:array<u32>',
            r.input
          )
        : '';
    },
    presentedPointOffset() {
      const r = resources();
      return r?.fusedPresentation ? r.inverseWord : undefined;
    },
    presentationGeometry(
      x: PipelineBuilder,
      fallback?: (x: PipelineBuilder) => string
    ) {
      const r = resources();
      if (!r) return '';
      if (r.fusedPresentation)
        return /*wgsl*/ `
        ${fallback?.(x) ?? ''}
        ${x.bindVarBuffer('read-only-storage', 'presentedCacheWords:array<u32>', r.input)}
        fn loadPresentedGeometry(pixel:u32)->HistorySample {
          let point=presentedCacheWords[${r.inverseWord}u+pixel];
          var s:HistorySample;
          if point>=0xfffffffeu{return ${fallback ? 'rayPresentedSample(pixel)' : 's'};}
          s.position=bitcast<vec3f>(vec3u(pointPoolRecordWord(point,0u),pointPoolRecordWord(point,1u),pointPoolRecordWord(point,2u)));
          s.faceIdx=pointPoolRecordWord(point,3u);let object=pointPoolRecordWord(point,7u);
          s.objectIdx=object&0x7fffffffu;s.frontFace=object>>31u;
          s.birth=pointPoolRecordWord(point,8u);s.weight=1.;return s;
        }
      `;
      return /*wgsl*/ `
        ${fallback?.(x) ?? ''}
        ${x.bindVarBuffer('read-only-storage', 'presentedCacheWords:array<u32>', r.input)}
        struct PresentedAuxiliary{values:array<u32>}
        ${x.bindVarBuffer('read-only-storage', 'presentedAuxiliaryWords:PresentedAuxiliary', r.histories[1 - bank()])}
        ${sparseHistoryWGSL('presentAux', r.sparseLayout, 'presentedAuxiliaryWords', 'presentedAuxiliaryWords', false)}
        fn loadPresentedGeometry(pixel:u32)->HistorySample {
          let source=presentedCacheWords[${r.inverseWord}u+pixel];
          var s:HistorySample;if source>=0xfffffffeu{return ${fallback ? 'rayPresentedSample(pixel)' : 's'};}
          if source<${r.primarySlots}u{return loadCurrentGeometry(source);}
          if source>=${r.primarySlots + r.slots}u{
            let at=${r.freshWord}u+(source-${r.primarySlots + r.slots}u)*${r.recordWords}u;
            s.position=bitcast<vec3f>(vec3u(presentedCacheWords[at],presentedCacheWords[at+1u],presentedCacheWords[at+2u]));s.faceIdx=presentedCacheWords[at+3u];
            let object=presentedCacheWords[at+7u];s.objectIdx=select(object&0x7fffffffu,MISS_OBJECT,object==MISS_OBJECT);s.frontFace=select(object>>31u,0u,object==MISS_OBJECT);s.birth=presentedCacheWords[at+8u];return s;
          }
          let at=presentAuxCurrentAddress(source-${r.primarySlots}u);if at==0xffffffffu{return s;}
          s.position=bitcast<vec3f>(vec3u(presentAuxCurrentAt(at,0u),presentAuxCurrentAt(at,1u),presentAuxCurrentAt(at,2u)));
          s.faceIdx=presentAuxCurrentAt(at,3u);let object=presentAuxCurrentAt(at,7u);
          s.objectIdx=select(object&0x7fffffffu,object,object==0xffffffffu);
          s.frontFace=select(object>>31u,0u,object==0xffffffffu);s.birth=presentAuxCurrentAt(at,8u);s.weight=1.;return s;
        }
      `;
    },
    shader(x: PipelineBuilder, presentationOnly = false, residuals = false) {
      const r = resources();
      if (!r) return '';
      const gi = giResources();
      // Unique source writers communicate through pass boundaries. Preserve the
      // byte layout while retaining atomics for contested offers and debug paths.
      const plainMetadata =
        r.primaryLayout.shared && !r.independentOwners && !r.backwardOnly;
      return /*wgsl*/ `
        struct RescueWords{values:array<u32>}
        struct RescueAtomicWords{values:array<atomic<u32>>}
        struct RescuePayload{allocation:array<atomic<u32>,${r.sparseLayout.lookup}>,values:array<u32>}
        struct RescueConfig{bounds:vec4f,map:vec4f,dims:vec4u,pad:vec4u,planes:array<vec4u,4>}
        ${x.bindVarBuffer('read-only-storage', 'rescuePrevious:RescueWords', r.histories[bank()])}
        ${x.bindVarBuffer('storage', 'rescueCurrent:RescuePayload', r.histories[1 - bank()])}
        ${sparseHistoryWGSL('auxSparse', r.sparseLayout, 'rescueCurrent', 'rescuePrevious', true, false, [true, false])}
        struct CacheAnchor{point:vec4u,normal:vec4f}
        struct RescueInput{metadata:vec4u,inverse:array<atomic<u32>,${r.inverseSlots}>,cellCounts:array<u32,${r.countCells * 2}>,offerCounts:array<atomic<u32>,${r.offerCountCapacity}>,${r.independentOwners ? `roundCounts:array<u32,${r.countCells}>,` : ''}${r.intervalWord - r.intervalBase ? `intervalPadding:array<u32,${r.intervalWord - r.intervalBase}>,` : ''}intervals:array<vec2f,${r.countCells}>,fresh:array<u32,${r.freshSlots * r.recordWords}>,${r.statsWord - r.metadataWords ? `tailPadding:array<u32,${r.statsWord - r.metadataWords}>,` : ''}stats:array<atomic<u32>,16>,${r.diagnosticCapacity ? `counters:array<atomic<u32>,32>,records:array<vec4u,${r.diagnosticCapacity * 8}>,occupancy:array<u32,${r.width * r.height * r.layers}>,` : ''}${r.filmSize ? `film:array<f32,${r.filmSize}>,` : ''}${plainMetadata ? 'transientControl:array<u32,4>,' : ''}transient:array<atomic<u32>>}

        ${x.bindVarBuffer('storage', 'rescueInput:RescueInput', r.input)}
        ${r.presentationScratch ? x.bindVarBuffer('storage', 'presentationScratch:array<u32>', r.presentationScratch) : ''}
        fn rescueOwnerIndex(i:u32)->u32{return 4u+rescueInput.metadata.z+i;}
        ${
          plainMetadata
            ? `fn rescueOfferIndex(i:u32)->u32{return i;}
        fn cacheMetadataBase()->u32{return pointPool.capacity*${r.recordWords + 2}u;}
        fn rescueValue(i:u32)->u32{return pointPoolLoad(cacheMetadataBase()+i-4u);}
        fn rescueSetValue(i:u32,value:u32){pointPoolStore(cacheMetadataBase()+i-4u,value);}
        fn cacheOwnerWord(metadata:u32)->u32{return cacheMetadataBase()+rescueInput.metadata.z+metadata;}
        fn cacheOwnerPacked(metadata:u32)->u32{return pointPoolLoad(cacheOwnerWord(metadata));}
        fn cacheSetOwnerPacked(metadata:u32,value:u32){pointPoolStore(cacheOwnerWord(metadata),value);}
        fn cacheSetFreshExactMiss(metadata:u32){let word=cacheOwnerWord(metadata);pointPoolStore(word,pointPoolLoad(word)|(CACHE_FRESH_EXACT_MISS));}
        fn cacheConsumeFreshExactMiss(metadata:u32)->bool{let word=cacheOwnerWord(metadata);let checked=pointPoolLoad(word);pointPoolStore(word,checked&~CACHE_FRESH_EXACT_MISS);return (checked&CACHE_FRESH_EXACT_MISS)!=0u;}`
            : `fn rescueOfferIndex(i:u32)->u32{return 4u+rescueInput.metadata.z*2u+i;}
        fn rescueValue(i:u32)->u32{return atomicLoad(&rescueInput.transient[i]);}
        fn rescueSetValue(i:u32,value:u32){atomicStore(&rescueInput.transient[i],value);}
        fn cacheOwnerPacked(metadata:u32)->u32{return atomicLoad(&rescueInput.transient[rescueOwnerIndex(metadata)]);}
        fn cacheSetOwnerPacked(metadata:u32,value:u32){atomicStore(&rescueInput.transient[rescueOwnerIndex(metadata)],value);}
        fn cacheSetFreshExactMiss(metadata:u32){atomicOr(&rescueInput.transient[rescueOwnerIndex(metadata)],CACHE_FRESH_EXACT_MISS);}
        fn cacheConsumeFreshExactMiss(metadata:u32)->bool{return (atomicAnd(&rescueInput.transient[rescueOwnerIndex(metadata)],~CACHE_FRESH_EXACT_MISS)&CACHE_FRESH_EXACT_MISS)!=0u;}`
        }

        ${x.bindVarBuffer('uniform', 'rescueConfig:RescueConfig', r.parameters)}
        ${x.bindVarBuffer('uniform', 'rescuePreviousConfig:RescueConfig', r.previousParameters)}
        ${secondaryShader(state.store, r, Math.min(256, device.limits.maxComputeWorkgroupsPerDimension), presentationOnly, 'frame.presentationStopProbability', residuals)}
        ${gi ? `  ${cacheGIShader(state.store, gi, plainMetadata)}` : ''}
        ${raySchedulerActive(state.store) ? radianceGradientShader(r.recordWords, true, !!r.nativeLayout) : ''}
        ${raySchedulerActive(state.store) && state.store.reconstructionOptions.cacheFill ? cacheReconstructionShader(r.recordWords, !!r.nativeLayout, !(usesSharedGI(state.store) && sparseRecordFields(r.recordWords).derivatives)) : ''}
      `;
    },
    begin(
      encoder: GPUCommandEncoder,
      dispatch: Dispatch,
      changed: boolean,
      bounds?: Float32Array,
      period = state.store.reprojection.migrationFrames
    ) {
      const r = resources();
      if (!r) return;
      // Word 10 marks finished collection for the last batch's fresh fallback.
      // The two world boxes occupy spare scratch words. Word 11 signals
      // admission failures and word 12 stores the near-plane proof.
      if (bounds) {
        device.queue.writeBuffer(r.input, r.statsWord * 4, bounds.slice(0, 9));
        device.queue.writeBuffer(
          r.input,
          (r.statsWord + 13) * 4,
          bounds.slice(9, 12)
        );
      }
      encoder.clearBuffer(r.input, (r.statsWord + 10) * 4, 8);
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
      // Bit 0 rebuilds geometric intervals; bit 1 only invalidates cached
      // classification after point-pool metadata relocation.
      const cohort = migration.advance(
        r.fusedPresentation &&
          raySchedulerActive(state.store) &&
          !r.independentOwners &&
          !r.backwardOnly
          ? period
          : 1,
        changed || !!r.parametersData[12],
        state.runtime.counter <= 1
      );
      r.parametersData[14] =
        Number(r.rebuildIntervals || changed) |
        (r.resetClassification ? 2 : 0) |
        cohort;
      r.rebuildIntervals = false;
      r.resetClassification = false;
      device.queue.writeBuffer(r.parameters, 0, r.parametersData);
      if (r.rebuildCounts) {
        dispatch('rescueRebuildCounts', encoder, Math.ceil(r.countCells / 64));
        r.rebuildCounts = false;
      }
      const initializeRetainedOnly =
        !!r.presentation &&
        r.primaryLayout.shared &&
        !r.independentOwners &&
        !r.backwardOnly &&
        !r.diagnosticCapacity &&
        !r.retentionDiagnostics &&
        !state.store.reprojection.debug;
      // Only this mode leaves the preceding pixel -> point map intact.
      // Static copying carries both the reference groups and their GI
      // signatures forward. A scratch rebuild must first republish them.
      const canKeepDisplay =
        r.fusedPresentation &&
        initializeRetainedOnly &&
        usesSharedGI(state.store) &&
        !r.parametersData[12] &&
        !r.parametersData[14] &&
        !changed;
      dispatch(
        'rescueInitialize',
        encoder,
        Math.ceil(
          (initializeRetainedOnly
            ? Math.max(r.countCells, r.metadataSlots - r.freshSlots)
            : Math.max(
                r.countCells,
                r.metadataSlots,
                r.freshSlots,
                r.inverseSlots
              )) / 64
        )
      );
      dispatch('rescueAllocateCells', encoder, Math.ceil(r.countCells / 64));
      dispatch('rescueCopyStatic', encoder, Math.ceil(r.countCells / 64));
      const offers = !r.independentOwners && !r.backwardOnly;
      // Copying unchanged cells above already preserves every retained point.
      // Retry ownership only after camera, geometry, or cache layout changes.
      const compactMigration =
        !!pointPool?.() && !r.independentOwners && !r.backwardOnly;
      const placementChanged =
        (changed || r.parametersData[12] || cohort) &&
        (!compactMigration || state.runtime.counter > 1);
      const migrationGroups = compactMigration
        ? { buffer: r.input, offset: r.transientWord * 4 }
        : Math.ceil(r.countCells / 64);
      if (compactMigration && placementChanged)
        dispatch('rescuePrepareMigration', encoder, 1);
      for (
        let round = 0;
        round <
        (placementChanged
          ? offers
            ? Math.min(16, Math.max(4, r.layers * 2))
            : 3
          : pointPool?.() && !r.independentOwners && !r.backwardOnly
            ? 0
            : 1);
        round++
      ) {
        if (offers && round === 0)
          encoder.clearBuffer(r.input, r.offerWord * 4, r.offerSlots * 4);
        if (offers && round === 0)
          encoder.clearBuffer(r.input, r.offerCountWord * 4, r.countCells * 4);
        if (r.independentOwners)
          dispatch(
            'rescueSnapshotCounts',
            encoder,
            Math.ceil(r.countCells / 64)
          );
        else dispatch('rescueSelectOwners', encoder, migrationGroups);
        if (offers) {
          dispatch(
            'rescueAllocateOffers',
            encoder,
            Math.ceil(r.countCells / 64)
          );
          dispatch('rescueScatterOffers', encoder, migrationGroups);
        }
        dispatch(
          offers ? 'rescueGatherOffers' : 'rescueGatherCells',
          encoder,
          Math.ceil(r.countCells / 64)
        );
      }
      if (
        raySchedulerActive(state.store) &&
        state.store.reconstructionOptions.cacheFill
      ) {
        dispatch(
          'cacheReconstructStage',
          encoder,
          Math.ceil(r.countCells / 64),
          'Reconstruct empty cache cells'
        );
        dispatch(
          'cacheReconstructCommit',
          encoder,
          Math.ceil(r.countCells / 64),
          'Publish reconstructed cache cells'
        );
      }
      return canKeepDisplay ? r.input : undefined;
    },
    entryPoints() {
      const r = resources();
      if (!r) return [];
      const offers = !r.independentOwners && !r.backwardOnly;
      return [
        ...(raySchedulerActive(state.store) &&
        state.store.reconstructionOptions.cacheFill
          ? ['cacheReconstructStage', 'cacheReconstructCommit']
          : []),
        ...(raySchedulerActive(state.store) &&
        state.store.reconstructionOptions.uvGradientFill &&
        !state.store.reconstructionOptions.cacheFill
          ? ['cacheFillGradientGaps']
          : []),
        ...(pointPool?.() && !r.independentOwners && !r.backwardOnly
          ? ['rescuePrepareMigration']
          : []),

        'rescueInitialize',
        'rescueAllocateOffers',
        'rescueScatterOffers',
        'rescueScatterFreshOffers',
        'rescueAllocateCells',
        'rescueCopyStatic',
        'rescueRebuildCounts',
        r.independentOwners ? 'rescueSnapshotCounts' : 'rescueSelectOwners',
        offers ? 'rescueGatherOffers' : 'rescueGatherCells',
        ...((raySchedulerActive(state.store) ||
          state.store.pixelRenderProbability > 0) &&
        !state.store.reprojection.debug
          ? ['rescueSelectFresh']
          : []),
        ...(r.diagnosticCapacity
          ? ['rescueDiagnose', 'rescueDiagnoseOccupancy']
          : []),
        ...(!offers && !r.primaryLayout.shared ? ['rescueGatherOffers'] : []),
        ...(r.primaryLayout.shared ? ['rescueGatherFreshOffers'] : []),
        ...(r.fusedPresentation
          ? ['rescueProjectCandidates']
          : !raySchedulerActive(state.store)
            ? ['rescueClassifyPresentation']
            : usesCompactedCoverage(state.store, r)
              ? ['rescueCompactCoverage', 'rescueTraceCoverage']
              : [
                  usesLinearPointClassification(state.store, r)
                    ? 'rescueClassifyPoints'
                    : 'rescueClassifyCoverage',
                ]),
        ...(r.fusedPresentation
          ? [
              'rescueIndexPixels',
              'rescueGatherPixel',
              ...(prepareFilter(r.recordWords)
                ? [
                    ...(gatherTrial === 'checked' || gatherTrial === 'sweep'
                      ? ['rescueGatherChecked']
                      : []),
                    'rescueIndexTile',
                    'rescueFilterPixel',
                    'rescueGatherVisible',
                  ]
                : []),
              ...(usesSharedGI(state.store) ? ['rescueKeepVisibility'] : []),
            ]
          : r.presentation
            ? [
                ...r.presentation.levels.map(
                  (_, i) => `rescuePresentationScan${i}`
                ),
                ...r.presentation.levels
                  .slice(0, -1)
                  .map((_, i) => `rescuePresentationOffset${i}`),
                'rescuePresentationScatter',
                'rescueComposeClassified',
              ]
            : ['rescueCompose']),
      ];
    },
    end(encoder: GPUCommandEncoder, dispatch: Dispatch, scheduled = false) {
      const r = resources();
      if (!r) return;
      if (!scheduled) retainFresh(encoder, dispatch);
      if (r.diagnosticCapacity) {
        dispatch('rescueDiagnose', encoder, Math.ceil(r.sourceSlots / 64));
        dispatch(
          'rescueDiagnoseOccupancy',
          encoder,
          Math.ceil(r.countCells / 64)
        );
      }
      if (!scheduled) {
        if (!r.inlineVisibility)
          encoder.clearBuffer(
            r.input,
            r.offerCountWord * 4,
            (r.width * r.height + r.sparseLayout.dense) * 4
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
      }
      if (scheduled && r.fusedPresentation) {
        const pixels = r.width * r.height;
        const points = pointPool!()!.capacity;
        // Match rescueGatherPixel's runtime threshold as the pool grows.
        const sparse = points <= pixels / 4;
        const groups = Math.ceil((sparse ? points : pixels) / 64);
        let variant = 'original';
        if (
          prepareFilter(r.recordWords) &&
          !state.store.reconstructionOptions.stochasticGather
        ) {
          if (gatherTrial === 'auto') {
            // Sparse lists benefit from adjacent visibility rays on large BVHs.
            if (sparse) variant = 'tiledSplit';
          } else if (gatherTrial === 'sweep' || gatherTrial === 'spatial') {
            const trials =
              gatherTrial === 'sweep' ? gatherVariants : spatialVariants;
            variant = trials[state.runtime.counter % trials.length];
          } else variant = gatherTrial;
        }
        if (sparse) {
          // At most one list per point. The spare word after the indices
          // holds the tile cursor until the gather consumes the list.
          const tiled = variant === 'tiled' || variant === 'tiledSplit';
          encoder.clearBuffer(
            r.input,
            r.offerCountWord * 4,
            (points + Number(tiled)) * 4
          );
          if (tiled) {
            dispatch(
              'rescueIndexTile',
              encoder,
              Math.ceil(r.width / 16) * Math.ceil(r.height / 16)
            );
            encoder.clearBuffer(r.input, (r.offerCountWord + points) * 4, 4);
          } else dispatch('rescueIndexPixels', encoder, Math.ceil(pixels / 64));
        }
        if (variant.startsWith('split') || variant === 'tiledSplit') {
          const spread =
            variant === 'split16' ? 16 : variant === 'split4' ? 4 : 1;
          dispatch(
            'rescueFilterPixel',
            encoder,
            groups,
            'rescueFilterPixel x' + spread,
            spread
          );
          dispatch('rescueGatherVisible', encoder, groups);
        } else
          dispatch(
            variant === 'checked' ? 'rescueGatherChecked' : 'rescueGatherPixel',
            encoder,
            groups
          );
      } else if (scheduled && r.presentation) {
        r.presentation.levels.forEach((level, i) =>
          dispatch(
            `rescuePresentationScan${i}`,
            encoder,
            Math.ceil(level.count / 256)
          )
        );
        for (let i = r.presentation.levels.length - 2; i >= 0; i--)
          dispatch(
            `rescuePresentationOffset${i}`,
            encoder,
            Math.ceil(r.presentation.levels[i].count / 64)
          );
        dispatch(
          'rescuePresentationScatter',
          encoder,
          Math.ceil(r.countCells / 64)
        );
        dispatch(
          'rescueComposeClassified',
          encoder,
          Math.ceil((r.width * r.height) / 64)
        );
      } else
        dispatch(
          'rescueCompose',
          encoder,
          Math.ceil((r.width * r.height) / 64)
        );
    },
    finish() {
      if (resources()) {
        setBank(1 - bank());
        committed = true;
        previousConfig = resources()!.parametersData.slice();
        previousFootprint = state.store.reprojection.cellFootprint;
        const r = resources()!;
        if (
          r.nativeLayout &&
          usesSixViewRescue(state.store) &&
          published !== r
        ) {
          published = r;
          state.setRuntime('multiview', {
            ...emptyMultiviewMetrics(),
            active: true,
            reason:
              'GPU raster/rescue views; detailed statistics are refreshed on inspection.',
            bytes: r.input.size + r.histories.reduce((n, b) => n + b.size, 0),
            allocatedSamples:
              pointPool?.()?.capacity ?? sparse()!.sampleReservation,
          });
        }
      }
    },
    encodeStatus(encoder: GPUCommandEncoder) {
      sparse()?.encodeStatus(encoder, 1 - bank());
    },
    allocationArena: () => sparse(),
    allocationIndex: () => 1 - bank(),
    mapStatus() {
      sparse()?.mapStatus();
    },
    async checkAllocation() {
      const ok = await sparse()?.finish(1 - bank());
      return ok !== false;
    },
    async metrics() {
      return null;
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
        const u = new Uint32Array(read.getMappedRange());
        const poolBytes = pointPool?.()
          ? await pointPool()!.readRecords(0, pointPool()!.capacity)
          : undefined;
        const payload = poolBytes ? new Uint32Array(poolBytes) : u,
          f = new Float32Array(payload.buffer, payload.byteOffset);
        const result: (RadianceDerivatives & {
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
        })[] = [];
        for (let slot = 0; slot < r.slots; slot++) {
          const at = sparseHistoryAddress(r.sparseLayout, u, slot);
          if (at < 0) continue;
          if (!payload[at + 8]) continue;
          const cell = Math.floor(slot / r.capacity);
          let plane = r.starts.length - 1;
          while (cell < r.starts[plane]) plane--;
          const levelIndex = r.sparseLayout.planes[plane].levels.findIndex(
            (l) => cell >= l.first && cell < l.first + l.width * l.height
          );
          const level = r.sparseLayout.planes[plane].levels[levelIndex],
            local = cell - level.first,
            width = level.width;
          result.push({
            position: Array.from(f.subarray(at, at + 3)),
            radiance: Array.from(f.subarray(at + 4, at + 7)),
            ...readRadianceDerivatives(
              f,
              at,
              sparseRecordFields(r.recordWords)
            ),
            face: payload[at + 3],
            object:
              payload[at + 7] === 0xffffffff
                ? 0xffffffff
                : payload[at + 7] & 0x7fffffff,
            side: payload[at + 7] === 0xffffffff ? 0 : payload[at + 7] >>> 31,
            birth: payload[at + 8],
            ...(usesSharedGI(state.store)
              ? {
                  gi: {
                    updates:
                      payload[at + sparseRecordFields(r.recordWords).state],
                    lastUpdate:
                      payload[at + sparseRecordFields(r.recordWords).state + 1],
                    primary:
                      (payload[at + sparseRecordFields(r.recordWords).flags] &
                        1) ===
                      0,
                    nodeSlot: slot + r.primarySlots,
                  },
                }
              : {}),
            view: r.nativeLayout?.planes[plane].view ?? 0,
            plane: r.nativeLayout?.planes[plane].kind ?? plane + 1,
            layer: levelIndex,
            x: local % width,
            y: Math.floor(local / width),
            group:
              slot % r.capacity <
              (u[historyBytes / 4 + r.primarySlots / r.capacity + cell] & 255)
                ? 'own'
                : slot % r.capacity <
                    (u[historyBytes / 4 + r.primarySlots / r.capacity + cell] &
                      255) +
                      ((u[
                        historyBytes / 4 + r.primarySlots / r.capacity + cell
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
