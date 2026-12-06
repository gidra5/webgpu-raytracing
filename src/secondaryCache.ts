import { createMemo, createSignal, onCleanup } from 'solid-js';
import type { GPUContext, PipelineBuilder } from './gpu';
import {
  ProjectionType,
  SampleRetention,
  ShadingModel,
  usesLegacyGI,
  usesTransportHistory,
  viewportSampleCapacity,
  type AppState,
} from './store';
import { createGpuBucketWorklist } from './multiview/gpuWorklist';
import secondaryShader from './shaders/secondaryCache';

export function secondaryCacheActive(s: AppState['store']) {
  return (
    s.reprojection.secondaryPlanes &&
    s.reprojection.enabled &&
    !s.multiview.enabled &&
    s.shadingModel === ShadingModel.Diffuse &&
    !usesLegacyGI(s) &&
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
  if (limits.maxStorageBuffersPerShaderStage < 16)
    throw Error('Secondary rescue planes require 16 storage-buffer bindings.');
  const depth = s.reprojection.secondaryDepthResolution,
    layers = s.gBuffer.layers,
    n = s.gBuffer.samples,
    retainedCapacity = n * s.multiview.reprojectionCapacityScale;
  if (
    Math.max(width, height, depth) > limits.maxTextureDimension2D ||
    layers * 4 > limits.maxTextureArrayLayers
  )
    throw Error('Secondary geometry maps exceed this GPU’s texture limits.');
  const cells = 2 * (width + height) * depth * layers,
    slots = cells * retainedCapacity,
    primary = width * height * layers * viewportSampleCapacity(s),
    pixels = width * height,
    fresh = pixels * layers * s.gi.samplesPerBounce,
    sources = primary + slots + fresh;
  const limit = Math.min(
    limits.maxBufferSize,
    limits.maxStorageBufferBindingSize
  );
  if (
    ![cells, slots, primary].every(Number.isSafeInteger) ||
    slots >= 0xffffffff ||
    sources >= 0x3fffffff ||
    Math.max(
      slots * 40 + Math.ceil(slots / 32) * 4,
      // Header, counters and conservative WGSL array-alignment padding.
      (24 +
        2 * sources +
        fresh * 10 +
        primary +
        5 * (pixels * layers + cells) +
        primary +
        slots) *
        4
    ) > limit ||
    Math.max(
      17 + sources + slots,
      9 + 3 * pixels + slots + 2 * Math.ceil(pixels / 256)
    ) *
      4 >
      limit * 2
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
 * Compact worklists preserve/index only unassigned fallback observations. No cache
 * payload or counters are read back in ordinary frames.
 */
export function createSecondaryCache(gpu: GPUContext, state: AppState) {
  const { device } = gpu;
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
  const sharedNeighbors =
    import.meta.env.DEV &&
    new URLSearchParams(location.search).get('rescueNeighbors') === 'shared';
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
  let committed = false;
  let retainedHistories: GPUBuffer[] | undefined;
  let retainedSlots = 0;
  let retainedCapacity = 0;
  let retainedGrid: number[] = [];
  let previousConfig: Uint32Array | undefined;
  let previousFootprint: number | undefined;
  let frameFallback = true;
  let committedFallback = true;
  const data = createMemo(() => {
    if (!secondaryCacheActive(state.store)) return;
    if (device.limits.maxStorageBuffersPerShaderStage < 16)
      throw Error(
        'Secondary rescue planes require 16 storage-buffer bindings.'
      );
    const width = state.runtime.view[0],
      height = state.runtime.view[1],
      depth = state.store.reprojection.secondaryDepthResolution;
    const layers = state.store.gBuffer.layers,
      capacity =
        state.store.gBuffer.samples *
        state.store.multiview.reprojectionCapacityScale;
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
    const planeWidths = [width, width, height, height];
    const starts: number[] = [];
    let cells = 0;
    planeWidths.forEach((w) => {
      starts.push(cells);
      cells += w * depth * layers;
    });
    const slots = cells * capacity,
      primarySlots =
        width * height * layers * viewportSampleCapacity(state.store);
    // Scratch phases reuse the same key/flag columns: fallback projection,
    // frozen owner IDs + accepted flags, then unmatched/free-slot compaction.
    // Geometry stays in raster maps; inverse maps primary slots back to
    // their immutable sources so tracing can release records it replaces. After
    // tracing that column holds display counts, then the displayed source IDs
    // consumed by reconstruction; storage-cell geometry is not display geometry.
    const freshSlots =
      width * height * layers * state.store.gi.samplesPerBounce;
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
    const metadataWords = freshWord + freshSlots * 10;
    const statsWord = Math.ceil(metadataWords / 4) * 4;
    const inputWords = statsWord + 12;
    const diagnosticCapacity = diagnostics ? primarySlots : 0;
    const diagnosticCounters = inputWords;
    const diagnosticRecords = inputWords + 32;
    const diagnosticOccupancy = diagnosticRecords + diagnosticCapacity * 32;
    const allocation = new Set<GPUBuffer | GPUTexture>();
    const before = new Set(owned);
    let migration: ReturnType<typeof createGpuBucketWorklist> | undefined,
      projection: ReturnType<typeof createGpuBucketWorklist> | undefined;
    try {
      const histories = [0, 1].map((i) =>
        buffer(
          slots * 10 + Math.ceil(slots / 32),
          `Secondary samples ${i}`,
          GPUBufferUsage.STORAGE |
            GPUBufferUsage.COPY_SRC |
            GPUBufferUsage.COPY_DST
        )
      );
      const input = buffer(
        diagnostics
          ? diagnosticOccupancy + width * height * layers
          : inputWords,
        'Secondary gather and fallback scratch',
        GPUBufferUsage.STORAGE |
          GPUBufferUsage.COPY_DST |
          GPUBufferUsage.COPY_SRC
      );
      const commands = buffer(
        12,
        'Secondary work counts',
        GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST
      );
      device.queue.writeBuffer(
        commands,
        0,
        new Uint32Array([
          slots,
          0,
          0,
          0,
          sourceSlots,
          0,
          0,
          0,
          sourceSlots + slots,
          0,
          0,
          0,
        ])
      );
      migration = createGpuBucketWorklist(
        device,
        // Only two classes remain: unmatched sources and vacant fallback slots.
        // Assigned cells use backward gather, not this count/scan/scatter index.
        2,
        sourceSlots + slots,
        {
          tag: (r) => gpu.tagResource(r, 'multiview'),
          indirect: true,
        }
      );
      projection = createGpuBucketWorklist(device, width * height, slots, {
        tag: (r) => gpu.tagResource(r, 'multiview'),
        indirect: true,
      });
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
      planeWidths.forEach((w, i) =>
        parametersData.set([w, starts[i], 0, 0], 16 + i * 4)
      );
      device.queue.writeBuffer(parameters, 0, parametersData);
      // Keep per-cell addressing valid when grace changes. Backward lookup
      // cannot recover a population copied linearly with the old cell stride.
      const preserved =
        !!retainedHistories &&
        retainedGrid.every((v, i) => v === [width, height, depth, layers][i]) &&
        retainedCapacity <= capacity;
      if (preserved) {
        const encoder = device.createCommandEncoder();
        const maxGroups = device.limits.maxComputeWorkgroupsPerDimension;
        const module = device.createShaderModule({
          code: `
          @group(0) @binding(0) var<storage,read> old:array<u32>;
          struct Payload{values:array<u32,${slots * 10}>,flags:array<atomic<u32>,${Math.ceil(slots / 32)}>}
          @group(0) @binding(1) var<storage,read_write> next:Payload;
          @compute @workgroup_size(64) fn copy(@builtin(global_invocation_id) id:vec3u){
            let i=id.x+id.y*${maxGroups}u*64u;if i>=${retainedSlots}u{return;}
            let destination=(i/${retainedCapacity}u)*${capacity}u+i%${retainedCapacity}u;
            for(var k=0u;k<10u;k++){next.values[destination*10u+k]=old[i*10u+k];}
            if (old[${retainedSlots * 10}u+i/32u]&(1u<<(i%32u)))!=0u{atomicOr(&next.flags[destination/32u],1u<<(destination%32u));}
          }`,
        });
        const pipeline = device.createComputePipeline({
          layout: 'auto',
          compute: { module, entryPoint: 'copy' },
        });
        retainedHistories!.forEach((source, i) => {
          const bind = device.createBindGroup({
            layout: pipeline.getBindGroupLayout(0),
            entries: [source, histories[i]].map((buffer, binding) => ({
              binding,
              resource: { buffer },
            })),
          });
          const pass = encoder.beginComputePass({
            label: 'Resize auxiliary cell capacity',
          });
          pass.setPipeline(pipeline);
          pass.setBindGroup(0, bind);
          const n = Math.ceil(retainedSlots / 64);
          pass.dispatchWorkgroups(
            Math.min(n, maxGroups),
            Math.ceil(n / maxGroups)
          );
          pass.end();
        });
        device.queue.submit([encoder.finish()]);
      }
      for (const r of owned) if (!before.has(r)) allocation.add(r);
      return {
        histories,
        input,
        commands,
        parameters,
        previousParameters,
        parametersData,
        migration,
        projection,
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
        neighborCapacity: sharedNeighbors
          ? capacity
          : capacity - state.store.gBuffer.samples,
        inlineVisibility,
        retentionDiagnostics,
        rebuildFallback: true,
        rebuildCounts: preserved,
        rebuildIntervals: true,
        diagnosticCapacity,
        diagnosticCounters,
        diagnosticRecords,
        diagnosticOccupancy,
        dispose() {
          migration!.dispose();
          projection!.dispose();
          for (const r of allocation) {
            r.destroy();
            owned.delete(r);
          }
        },
      };
    } catch (error) {
      migration?.dispose();
      projection?.dispose();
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
    retainedSlots = next?.slots ?? 0;
    retainedCapacity = next?.capacity ?? 0;
    retainedGrid = next
      ? [next.width, next.height, next.depth, next.layers]
      : [];
    return next;
  });
  onCleanup(() => {
    previous?.dispose();
    owned.forEach((r) => r.destroy());
    owned.clear();
  });
  return {
    active: () => !!resources(),
    presentationGeometry(x: PipelineBuilder) {
      const r = resources();
      if (!r) return '';
      return /*wgsl*/ `
        ${x.bindVarBuffer('read-only-storage', 'presentedCacheWords:array<u32>', r.input)}
        ${x.bindVarBuffer('read-only-storage', 'presentedAuxiliaryWords:array<u32>', r.histories[1 - bank()])}
        fn loadPresentedGeometry(pixel:u32)->HistorySample {
          let source=presentedCacheWords[${r.inverseWord}u+pixel];
          var s:HistorySample;if source==0xffffffffu{return s;}
          if source<${r.primarySlots}u{return loadCurrentGeometry(source);}
          if source>=${r.primarySlots + r.slots}u{
            let at=${r.freshWord}u+(source-${r.primarySlots + r.slots}u)*10u;
            s.position=bitcast<vec3f>(vec3u(presentedCacheWords[at],presentedCacheWords[at+1u],presentedCacheWords[at+2u]));s.faceIdx=presentedCacheWords[at+3u];
            let object=presentedCacheWords[at+7u];s.objectIdx=select(object&0x7fffffffu,MISS_OBJECT,object==MISS_OBJECT);s.frontFace=select(object>>31u,0u,object==MISS_OBJECT);s.birth=presentedCacheWords[at+8u];return s;
          }
          let at=(source-${r.primarySlots}u)*10u;
          s.position=bitcast<vec3f>(vec3u(presentedAuxiliaryWords[at],presentedAuxiliaryWords[at+1u],presentedAuxiliaryWords[at+2u]));
          s.faceIdx=presentedAuxiliaryWords[at+3u];let object=presentedAuxiliaryWords[at+7u];
          s.objectIdx=select(object&0x7fffffffu,object,object==0xffffffffu);
          s.frontFace=select(object>>31u,0u,object==0xffffffffu);s.birth=presentedAuxiliaryWords[at+8u];s.weight=1.;return s;
        }
      `;
    },
    shader(x: PipelineBuilder) {
      const r = resources();
      if (!r) return '';
      return /*wgsl*/ `
        struct RescueWords{values:array<u32>}
        struct RescueAtomicWords{values:array<atomic<u32>>}
        struct RescuePayload{values:array<u32,${r.slots * 10}>,flags:array<atomic<u32>,${Math.ceil(r.slots / 32)}>}
        struct RescueConfig{bounds:vec4f,map:vec4f,dims:vec4u,pad:vec4u,planes:array<vec4u,4>}
        ${x.bindVarBuffer('read-only-storage', 'rescuePrevious:RescueWords', r.histories[bank()])}
        ${x.bindVarBuffer('storage', 'rescueCurrent:RescuePayload', r.histories[1 - bank()])}
        struct CacheAnchor{point:vec4u,normal:vec4f}
        struct RescueInput{values:array<u32,${4 + r.sourceSlots}>,owners:array<atomic<u32>,${r.sourceSlots}>,${r.inverseWord - r.ownerWords ? `padding:array<u32,${r.inverseWord - r.ownerWords}>,` : ''}inverse:array<atomic<u32>,${r.primarySlots}>,cellCounts:array<u32,${r.countCells * 2}>,offers:array<atomic<u32>,${r.primarySlots + r.slots}>,offerCounts:array<atomic<u32>,${r.countCells}>,${r.independentOwners ? `roundCounts:array<u32,${r.width * r.height * r.layers + r.cells}>,` : ''}${r.intervalWord - r.intervalBase ? `intervalPadding:array<u32,${r.intervalWord - r.intervalBase}>,` : ''}intervals:array<vec2f,${r.countCells}>,fresh:array<u32,${r.freshSlots * 10}>,${r.statsWord - r.metadataWords ? `tailPadding:array<u32,${r.statsWord - r.metadataWords}>,` : ''}stats:array<atomic<u32>,12>,${r.diagnosticCapacity ? `counters:array<atomic<u32>,32>,records:array<vec4u,${r.diagnosticCapacity * 8}>,occupancy:array<u32,${r.width * r.height * r.layers}>` : ''}}
        ${x.bindVarBuffer('storage', 'rescueInput:RescueInput', r.input)}
        ${r.migration.pages.buffers.map((b, i) => x.bindVarBuffer('storage', `rescueMigration${i || ''}:RescueAtomicWords`, b)).join('\n')}
        ${r.projection.pages.buffers.map((b, i) => x.bindVarBuffer('storage', `rescueProjection${i || ''}:RescueAtomicWords`, b)).join('\n')}
        ${x.bindVarBuffer('uniform', 'rescueConfig:RescueConfig', r.parameters)}
        ${x.bindVarBuffer('uniform', 'rescuePreviousConfig:RescueConfig', r.previousParameters)}
        ${secondaryShader(state.store, r, device.limits.maxComputeWorkgroupsPerDimension)}
      `;
    },
    begin(encoder: GPUCommandEncoder, dispatch: Dispatch, changed: boolean) {
      const r = resources();
      if (!r) return;
      frameFallback = state.store.reprojection.preserveUnassigned;
      encoder.clearBuffer(r.input, r.statsWord * 4, 48);
      if (r.diagnosticCapacity)
        encoder.clearBuffer(r.input, r.diagnosticCounters * 4, 32 * 4);
      if (state.runtime.counter <= 1)
        r.histories.forEach((b) => encoder.clearBuffer(b));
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
      if (frameFallback) {
        if (r.rebuildFallback) {
          encoder.clearBuffer(r.projection.pages.buffers[0], 0, 32);
          dispatch(
            'rescueRebuildFallbackList',
            encoder,
            Math.ceil(r.slots / 64)
          );
          r.rebuildFallback = false;
        }
        dispatch('rescuePrepareFallback', encoder, 1);
        dispatch('rescueProjectPreviousFallback', encoder, {
          buffer: r.projection.pages.buffers[0],
          offset: 8,
        });
        r.projection.encode(encoder, r.input);
        dispatch('rescueFreezeFallback', encoder, {
          buffer: r.projection.pages.buffers[0],
          offset: 8,
        });
      } else r.rebuildFallback = true;
      if (r.rebuildCounts) {
        dispatch('rescueRebuildCounts', encoder, Math.ceil(r.countCells / 64));
        r.rebuildCounts = false;
      }
      dispatch('rescueInitialize', encoder, Math.ceil(r.sourceSlots / 64));
      encoder.clearBuffer(
        r.histories[1 - bank()],
        r.slots * 40,
        Math.ceil(r.slots / 32) * 4
      );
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
    end(encoder: GPUCommandEncoder, dispatch: Dispatch) {
      const r = resources();
      if (!r) return;
      // Assign pending fresh observations and retry displaced records after tracing.
      // Own-footprint counts, not temporary reservations, protect nominal slots.
      if (
        state.store.pixelRenderProbability > 0 &&
        !state.store.reprojection.debug
      ) {
        for (
          let round = 0;
          round < Math.min(4, Math.max(2, r.layers));
          round++
        ) {
          if (round === 0)
            encoder.clearBuffer(
              r.input,
              r.offerWord * 4,
              (r.primarySlots + r.slots + r.countCells) * 4
            );
          dispatch('rescueSelectFresh', encoder, Math.ceil(r.freshSlots / 64));
          dispatch(
            state.store.gBuffer.policy === SampleRetention.KeepFirst &&
              !r.independentOwners &&
              !r.backwardOnly
              ? 'rescueGatherOffers'
              : 'rescueGatherCells',
            encoder,
            Math.ceil(r.countCells / 64)
          );
        }
      }
      if (r.diagnosticCapacity) {
        dispatch('rescueDiagnose', encoder, Math.ceil(r.sourceSlots / 64));
        dispatch(
          'rescueDiagnoseOccupancy',
          encoder,
          Math.ceil(r.countCells / 64)
        );
      }
      // Cell assignment is an index, not permission to destroy an observation.
      // Reuse remaining slots for points temporarily outside/missing that index.
      // Accepted-source flags are read before their space becomes free-slot keys.
      if (frameFallback) {
        dispatch(
          'rescueOverflowCandidates',
          encoder,
          Math.ceil(r.sourceSlots / 64)
        );
        dispatch('rescueOverflowSlots', encoder, Math.ceil(r.slots / 64));
        encoder.copyBufferToBuffer(r.commands, 32, r.input, 0, 4);
        r.migration.encode(encoder, r.input);
        dispatch('rescuePreserveUnassigned', encoder, Math.ceil(r.slots / 64));
        dispatch('rescueProjectCurrentFallback', encoder, {
          buffer: r.migration.pages.buffers[0],
          offset: 8,
        });
        r.projection.encode(encoder, r.input);
        dispatch('rescueFreezeFallback', encoder, {
          buffer: r.projection.pages.buffers[0],
          offset: 8,
        });
      }
      if (!r.inlineVisibility)
        encoder.clearBuffer(
          r.input,
          r.inverseWord * 4,
          r.width * r.height * r.layers * 4
        );
      if (!r.inlineVisibility || !frameFallback)
        dispatch(
          'rescueClassifyPresentation',
          encoder,
          Math.ceil(r.sourceSlots / 64)
        );
      dispatch(
        'rescueCompose',
        encoder,
        Math.ceil((r.width * r.height * r.layers) / 64)
      );
      if (frameFallback)
        dispatch('rescueRestoreFallbackList', encoder, {
          buffer: r.migration.pages.buffers[0],
          offset: 8,
        });
    },
    finish() {
      if (resources()) {
        setBank(1 - bank());
        committed = true;
        previousConfig = resources()!.parametersData.slice();
        previousFootprint = state.store.reprojection.cellFootprint;
        committedFallback = frameFallback;
      }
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
        encoder.copyBufferToBuffer(
          r.input,
          committedFallback ? 0 : r.statsWord * 4,
          read,
          0,
          16
        );
        encoder.copyBufferToBuffer(r.input, r.statsWord * 4, read, 16, 48);
        device.queue.submit([encoder.finish()]);
        await read.mapAsync(GPUMapMode.READ);
        const u = new Uint32Array(read.getMappedRange()),
          pending = u[1],
          free = u[2],
          dropped = u[3];
        const result = committedFallback
          ? {
              capacity: r.slots,
              retained: r.slots - Math.max(0, free - pending),
              unassigned: pending - dropped,
              dropped,
            }
          : { capacity: r.slots, retained: u[0], unassigned: 0, dropped: u[1] };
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
        size: r.histories[bank()].size,
        usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
      });
      try {
        const encoder = device.createCommandEncoder();
        encoder.copyBufferToBuffer(r.histories[bank()], 0, read, 0, read.size);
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
          unassigned: boolean;
        }[] = [];
        for (let slot = 0; slot < r.slots; slot++) {
          const at = slot * 10;
          if (!u[at + 8]) continue;
          const cell = Math.floor(slot / r.capacity);
          let plane = 3;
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
            plane: plane + 1,
            layer: Math.floor(local / (width * r.depth)),
            x: local % width,
            y: Math.floor(local / width) % r.depth,
            unassigned:
              (u[r.slots * 10 + Math.floor(slot / 32)] & (1 << slot % 32)) !==
              0,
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
