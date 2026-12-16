import { createStackRaster } from './geometryRaster';
import {
  FrameBudget,
  MiB,
  poolBudget,
  pathTier,
  type Work,
} from './rays/budget';
import {
  createBudgetMeter,
  decodeBudget,
  feedbackBytes,
} from './rays/budgetMeter';
import { createPointPool, type PointPool } from './pointPool';
import { createVisibilityDiagnostics } from './visibility/diagnostics';
import {
  createVisibilityMips,
  type MipSegment,
  type MipOptions,
} from './visibility/mips';
import { visibilityGeometryWGSL } from './visibility/geometry';
import { rasterVisibilitySupported } from './visibility/rasterMaps';
import type { VisibilityQuery, VisibilityResult } from './visibility/types';
import {
  canReuseRotationVisibility,
  type RotationVisibilityFrame,
} from './visibilityReuse';
import { awaitAbortable } from './utils';
import {
  createGeometryMaps,
  primaryGeometryActive,
  validateGeometryMaps,
} from './geometryMaps';
import { createAdditionalViewMaps } from './additionalViewMaps';
import {
  createRenderSurface,
  type RenderSurface,
  type RenderCanvas,
  type RenderViewport,
} from './renderSurface';
import {
  diffuseTypes,
  diffusePrepareShader,
  diffuseComposeShader,
} from './shaders/reconstructionDiffuse';
import { mat4, vec2, vec3, quat } from 'gl-matrix';
import {
  createMotionExposure,
  shutterSamples,
  type CameraPose,
  type MotionExposure,
} from './motionExposure';
import { samplingHash } from './sampling/types';
import { motionShader } from './rays/motion';
import { lightingDeltaShader } from './rays/lightingDelta';
import { applyLightingEdit, type LightingEdit } from './scene/lightingEdit';
import {
  RESIDUAL_BYTES,
  residualMomentsWGSL,
  residualPointKey,
  residualPatchWGSL,
  residualTracer,
  patchResidualShader,
  imageResidualShader,
} from './rays/residuals';
import { RESIDENT_CLUSTER_BYTES } from './rays/pathClusters';
import { createPathJobs, pathStorageBytes } from './rays/pathCache';
import { createRayJobs, resolveRayAllowance } from './rays/jobs';
import { createRayPriorities } from './rays/targets';
import {
  completeJobIntegratorWGSL,
  rayObservationLayout,
  completeJobStepBound,
} from './rays/integrator';
import { jobSamplingModule } from './rays/sampling';
import { rayCacheWGSL } from './rays/cache';
import { raySchedulerActive } from './rays/settings';
import { sampleHistoryMemoryLayout } from './shaders/sampleHistoryMemory';
import { domainEdgeShader, poissonShader } from './shaders/gradientDomain';
import { gradientReconstructionShader } from './shaders/gradientReconstruction';
import {
  createSparseHistory,
  gatherSparseSamples,
  sparseRecordFields,
  validateSparseHistoryAllocation,
} from './sparseHistory';
import { createGPU, type GPUContext, type PipelineBuilder } from './gpu';
import {
  appState,
  type AppState,
  type RendererSettings,
  Tonemapping,
  ReconstructionFilter,
  emaNeedsGeometry,
  SkyboxType,
  BlitView,
  ShadingModel,
  ProjectionType,
  SampleRetention,
  MeshLightSampling,
  VisibilityMode,
  usesSharedGI,
  usesDirectionalPBR,
  supportsCacheShading,
  rayLightingDepth,
  cacheRecordWords,
  viewportSampleCapacity,
  validateCameraProjection,
} from './store';
import {
  batch,
  createEffect,
  createMemo,
  createSignal,
  createRoot,
  onCleanup,
  untrack,
} from 'solid-js';
import rng from './shaders/rng';
import { samplingModule } from './shaders/sampling';
import { createSamplingResources } from './sampling/resources';
import { createBloom } from './bloom';
import { createMotionBlur } from './motionBlur';
import { motionVectorShader } from './shaders/motionBlur';
import { motionTracingShader } from './shaders/motionTracing';
import { bloomReprojectionTypes } from './shaders/bloomReprojection';
import { createAperture } from './aperture';
import { bloomLayout } from './shaders/bloom';
import {
  type CacheSnapshot,
  type CacheCellInspection,
  type RadianceDerivatives,
  readRadianceDerivatives,
} from './multiview/inspection';
import tonemapping from './shaders/tonemapping';
import { loadSkybox } from './scene/environment';
import { createSceneUploader } from './scene/upload';
import { uploadTextures } from './scene/textures';
import { materialModule } from './shaders/materials';
import lightingWGSL, {
  visibilityOptions,
  effectiveMeshSampling,
} from './shaders/lighting';
import { createVisibilityCache } from './visibilityCache';
import { createLightingParameters } from './lightingParameters';
import type { SceneAsset } from './scene/gltf';
import intervals from './shaders/intervals';
import rayIntersect from './shaders/rayIntersect';
import bvh from './shaders/bvh';
import reproject from './shaders/reprojection';
import pathtracing from './shaders/pathtracing';
import {
  sampleHistoryLayout,
  copyHistoryCapacity,
  sampleHistoryTypes,
  validateSampleHistoryAllocation,
  GISampleFlags,
  sampleHistoryAccessors as rawSampleHistoryAccessors,
  unpackHistoryReadback,
} from './shaders/sampleHistory';
import sampleResolve, { displayPeelWGSL } from './shaders/sampleResolve';
import {
  createSecondaryCache,
  secondaryCacheActive,
  singleDisplay,
  displayLayers,
  validateSecondaryAllocation,
} from './secondaryCache';
import {
  emaShader,
  anchorShader,
  gradientShader,
  reconstructionTypes,
  reconstructionSteps,
  holeFillingSteps,
  reconstructionOutputIndex,
  temporalShader,
  spatialShader,
} from './shaders/reconstruction';
import pixelSampling from './shaders/pixelSampling';
import utils from './shaders/utils';
import constants from './shaders/constants';
import raygen from './shaders/raygen';
import structs from './shaders/structs';
import face from './shaders/face';
import { facesBVH } from './bv';
export type CapturedFrame = {
  width: number;
  height: number;
  pixels: Uint8Array;
};
/** Linear RGB and retained count in alpha, before exposure/tone mapping. */
export type CapturedLinearFrame = {
  width: number;
  height: number;
  pixels: Float32Array;
};
export type RetainedSample = RadianceDerivatives & {
  lens?: number[];
  position: number[];
  contribution: number[];
  faceIdx: number;
  objectIdx: number;
  birth: number;
  identity?: number;
  priority?: number;
  weight: number;
  frontFace: number;
  gi?: {
    updates: number;
    lastUpdate: number;
    primary: boolean;
    nodeSlot: number;
  };
};
export type SampleInspection = {
  capacity: number;
  samples: RetainedSample[];
  weightSum: number;
  mean: number[];
  luminanceVariance: number;
  effectiveSampleSize: number;
};
function validateFrameSize(
  gpu: GPUContext,
  canvas: RenderSurface,
  settings: RendererSettings
) {
  const scale = canvas.pixelRatio * settings.resolutionScale;
  const width = Math.max(1, Math.round(canvas.clientWidth * scale));
  const height = Math.max(1, Math.round(canvas.clientHeight * scale));
  validateCameraProjection(settings.camera, width, height);
  if (settings.bloom.enabled) {
    const limit = Math.min(
      gpu.device.limits.maxBufferSize,
      gpu.device.limits.maxStorageBufferBindingSize
    );
    if (bloomLayout(width, height, displayLayers(settings)).bytes > limit)
      throw new Error(
        'Bloom luminance pyramid exceeds the GPU buffer limit. Reduce resolution or depth layers.'
      );
  }
  validateSampleHistoryAllocation(
    width,
    height,
    secondaryCacheActive(settings) ? 1 : settings.gBuffer.layers,
    viewportSampleCapacity(settings),
    gpu.device.limits,
    settings.camera.circleOfConfusion > 0,
    settings.gBuffer.policy === SampleRetention.UniformReservoir
  );
  validateSecondaryAllocation(settings, width, height, gpu.device.limits);
  if (secondaryCacheActive(settings))
    validateSparseHistoryAllocation(
      [
        {
          width,
          height,
          layers: settings.gBuffer.layers,
          layerScale: raySchedulerActive(settings)
            ? settings.reprojection.layerResolutionScale
            : 1,
        },
      ],
      viewportSampleCapacity(settings),
      gpu.device.limits,
      cacheRecordWords(settings)
    );
  validateGeometryMaps(
    settings,
    width,
    height,
    gpu.device.limits,
    secondaryCacheActive(settings)
  );
  if (
    settings.reconstruction !== ReconstructionFilter.None ||
    settings.reconstructionOptions.fillHoles ||
    settings.reconstructionOptions.emaEnabled
  ) {
    const bytes = width * height * displayLayers(settings) * 64;
    if (
      bytes >
      Math.min(
        gpu.device.limits.maxBufferSize,
        gpu.device.limits.maxStorageBufferBindingSize
      )
    )
      throw new Error(
        'Reconstruction history exceeds the GPU per-buffer limit. Reduce resolution or depth layers.'
      );
  }
  return { width, height };
}
function createFramePipeline(
  gpu: GPUContext,
  canvas: RenderSurface,
  context: GPUCanvasContext,
  state: AppState,
  sceneGPU: Awaited<
    ReturnType<ReturnType<typeof createSceneUploader>['loadModelsToBuffers']>
  > &
    Awaited<
      ReturnType<
        ReturnType<typeof createSceneUploader>['loadMaterialsToBuffers']
      >
    > & {
      materialTextures: GPUTexture[];
      rasterTextures: GPUTexture[];
      hasMaterialTextures: boolean;
      environmentURL?: string;
    }
) {
  const {
    computePass,
    createStorageBuffer,
    createTexture,
    createUniformBuffer,
    getTimestampHandler,
    reactiveComputePipeline,
    reactiveUniformBuffer,
    renderBundlePass,
    renderPass,
    renderPipeline,
    writeUint32Buffer,
    device,
  } = gpu;
  const {
    store,
    runtime,
    setRuntime,
    incrementCounter,
    setRenderGPUTime,
    setRenderJSTime,
    setView,
    viewMatrix,
    viewProjectionMatrix,
    viewInvMatrix,
  } = state;
  const sampling = createSamplingResources(gpu, state);
  const lightingParameters = createLightingParameters(gpu, store);
  const visibilityCache = createVisibilityCache(gpu, store, true);
  const aperture = createAperture(gpu, store, state.resetCounter);
  let frameTiles:
    | (() => {
        buffer: GPUBuffer;
        data: Uint32Array;
        count: number;
        batches: number;
        stride: number;
      })
    | undefined;
  const materialSampler = device.createSampler({
    minFilter: 'linear',
    magFilter: 'linear',
    mipmapFilter: 'linear',
  });
  const textureSampler = device.createSampler();
  const resize = () => {
    const { width, height } = validateFrameSize(gpu, canvas, store);
    canvas.width = width;
    canvas.height = height;
    setView(vec2.fromValues(canvas.width, canvas.height));
  };
  resize();
  const [poolGeneration, resetPool] = createSignal(0);
  const budgetMeter = createMemo(() => {
    if (!store.performanceBudget.enabled || !singleDisplay(store)) return;
    const meter = createBudgetMeter(gpu);
    onCleanup(() => meter.dispose());
    return { meter, controller: new FrameBudget() };
  });
  const [pathLimit, setPathLimit] = createSignal(Infinity);
  const pathSlots = () =>
    store.pathCache.percent
      ? Math.min(
          store.pathCache.capacity,
          budgetMeter() ? pathLimit() : Infinity
        )
      : 0;
  const pointPool = createPointPool(
    gpu,
    () =>
      raySchedulerActive(store) && secondaryCacheActive(store)
        ? cacheRecordWords(store)
        : undefined,
    {
      generation: poolGeneration,
      maxBytes: () => store.reprojection.pointPoolMiB * 1048576,
      reservePageBinding: () => true,
      splitOptical: false,
    }
  );
  const residualBuffer = (
    count: number,
    label: string,
    sections: [string, number][] = [[label, count]]
  ) => {
    const size = count * RESIDUAL_BYTES;
    if (
      size >
      Math.min(
        device.limits.maxStorageBufferBindingSize,
        device.limits.maxBufferSize
      )
    )
      throw Error(label + ' exceeds the device storage buffer limit.');
    let offset = 0;
    return gpu.tagResource(
      createStorageBuffer(
        size,
        label,
        GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST
      ),
      'history',
      sections
        .filter(([, n]) => n > 0)
        .map(([name, n]) => {
          const bytes = n * RESIDUAL_BYTES;
          const part = {
            name,
            offset,
            bytes,
            count: n,
            stride: RESIDUAL_BYTES,
          };
          offset += bytes;
          return part;
        })
    );
  };
  type ResidualStorage = {
    buffer: GPUBuffer;
    points: number;
    paths: number;
    clusters: number;
    depth: number;
  };
  const graphStorage = createMemo<ResidualStorage | undefined>((previous) => {
    if (
      !singleDisplay(store) ||
      !store.residuals.graphPercent ||
      !pointPool()
    ) {
      previous?.buffer.destroy();
      return;
    }
    const depth = store.residuals.bounces;
    const points = pointPool()!.capacity;
    const paths = pathSlots();
    const clusters =
      paths && store.pathCache.clustering
        ? Math.min(store.pathCache.clusterCapacity, Math.floor(paths / 2))
        : 0;
    if (
      previous &&
      previous.points === points &&
      previous.paths === paths &&
      previous.clusters === clusters &&
      previous.depth === depth
    )
      return previous;
    const buffer = residualBuffer(
      points + paths + 2 * clusters,
      'Graph residual statistics',
      [
        ['Patches', points],
        ['Connections', paths],
        ['Clusters', clusters],
        ['Previous clusters', clusters],
      ]
    );
    // Handles survive point-pool growth. Rebase the path and cluster ranges
    // as well, but never transfer slots into a different connection cache.
    if (previous && previous.depth === depth) {
      const cmd = device.createCommandEncoder();
      cmd.copyBufferToBuffer(
        previous.buffer,
        0,
        buffer,
        0,
        Math.min(points, previous.points) * RESIDUAL_BYTES
      );
      if (paths && previous.paths === paths) {
        cmd.copyBufferToBuffer(
          previous.buffer,
          previous.points * RESIDUAL_BYTES,
          buffer,
          points * RESIDUAL_BYTES,
          (paths + Math.min(clusters, previous.clusters)) * RESIDUAL_BYTES
        );
      }
      device.queue.submit([cmd.finish()]);
    }
    previous?.buffer.destroy();
    return { buffer, points, paths, clusters, depth };
  });
  const graphResidual = () => graphStorage()?.buffer;
  onCleanup(() => graphResidual()?.destroy());
  const imageResidual = createMemo(() => {
    if (!singleDisplay(store) || !store.residuals.imagePercent) return;
    const [width, height] = runtime.view;
    // A different reference depth changes the quantity being estimated.
    void store.residuals.bounces;
    const stats = residualBuffer(width * height, 'Image residual statistics');
    const output = gpu.tagResource(
      createTexture(
        { width, height, depthOrArrayLayers: 1 },
        {
          label: 'Residual corrected HDR',
          usage: GPUTextureUsage.STORAGE_BINDING | GPUTextureUsage.COPY_SRC,
        }
      ),
      'frameImages'
    );
    onCleanup(() => {
      stats.destroy();
      output.destroy();
    });
    return { stats, output };
  });
  const budgetReduction = createMemo(() => {
    const active = budgetMeter();
    if (!active || (!graphResidual() && !imageResidual())) return;
    return active.meter.pipeline(graphResidual(), imageResidual()?.stats);
  });
  const residualBinding = (x: PipelineBuilder, write = false) =>
    graphResidual()
      ? x.bindVarBuffer(
          write ? 'storage' : 'read-only-storage',
          'graphResidual:array<Residual>',
          graphResidual()!
        ) +
        residualMomentsWGSL +
        residualPointKey(cacheRecordWords(store))
      : '';
  const sparsePrimary = createSparseHistory(gpu, () =>
    secondaryCacheActive(store)
      ? {
          grids: [
            {
              width: runtime.view[0],
              height: runtime.view[1],
              layers: store.gBuffer.layers,
              layerScale: raySchedulerActive(store)
                ? store.reprojection.layerResolutionScale
                : 1,
            },
          ],
          capacity: viewportSampleCapacity(store),
          label: 'Sample history',
          shared: !!pointPool(),
          recordWords: cacheRecordWords(store),
        }
      : undefined
  );
  const sampleHistorySource = (
    ...args: Parameters<typeof rawSampleHistoryAccessors>
  ) =>
    rawSampleHistoryAccessors(
      args[0],
      args[1],
      args[2],
      sparsePrimary()?.layout
    );
  const sampleHistoryAccessors = (
    x: PipelineBuilder,
    ...args: Parameters<typeof rawSampleHistoryAccessors>
  ) => (pointPool()?.shader(x) ?? '') + sampleHistorySource(...args);
  createEffect(() => {
    store.resolutionScale;
    resize();
  });
  type GeometryData = {
    imageTexture: GPUTexture;
    historyBuffer: GPUBuffer;
    sparse: boolean;
  };
  let previousHistoryLayout: ReturnType<typeof sampleHistoryLayout> | undefined;
  const geometryData = createMemo<GeometryData[]>((prev) => {
    const width = runtime.view[0];
    const height = runtime.view[1];
    const depthOrArrayLayers = store.gBuffer.layers;
    const options = {
      width,
      height,
      depthOrArrayLayers: displayLayers(store),
    };
    const layout = sampleHistoryLayout(
      width * height * depthOrArrayLayers,
      viewportSampleCapacity(store),
      store.camera.circleOfConfusion > 0,
      store.gBuffer.policy === SampleRetention.UniformReservoir
    );
    const allocationLayout = sampleHistoryMemoryLayout(
      layout.pixels,
      layout.capacity,
      layout.lens,
      true,
      layout.reservoir
    );
    const sparse = !!sparsePrimary();
    const next = Array.from({ length: 2 }, (_, index) => {
      const imageTexture = gpu.tagResource(
        createTexture(options, {
          label: 'Frame radiance ' + index,
          dimension: '2d',
          usage: GPUTextureUsage.STORAGE_BINDING | GPUTextureUsage.COPY_SRC,
        }),
        'frameImages'
      );
      const denseHistory = !sparse
        ? gpu.tagResource(
            createStorageBuffer(
              layout.bytes,
              'Sample history ' + index,
              GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST
            ),
            'history',
            allocationLayout
          )
        : undefined;
      // Keep images and frame identity stable when only a payload arena grows.
      // Spreading an object with a getter would evaluate it inside this memo.
      return {
        sparse,
        imageTexture,
        get historyBuffer() {
          return sparse ? sparsePrimary()!.buffers()[index] : denseHistory!;
        },
      };
    });
    if (
      prev &&
      !sparse &&
      !prev[0].sparse &&
      previousHistoryLayout &&
      untrack(() => runtime.counter) > 0 &&
      previousHistoryLayout.pixels === layout.pixels &&
      previousHistoryLayout.lens === layout.lens &&
      previousHistoryLayout.reservoir === layout.reservoir
    ) {
      const encoder = device.createCommandEncoder();
      copyHistoryCapacity(
        device,
        encoder,
        prev.map((d) => d.historyBuffer),
        next.map((d) => d.historyBuffer),
        previousHistoryLayout,
        layout
      );
      device.queue.submit([encoder.finish()]);
    }
    previousHistoryLayout = layout;
    if (prev)
      for (const data of prev) {
        data.imageTexture.destroy();
        if (!data.sparse) data.historyBuffer.destroy();
      }
    return next;
  });
  const gradientDomain = () =>
    store.reconstruction === ReconstructionFilter.GradientDomain;
  // The raw image is already the immutable Poisson anchor. Only downstream
  // effects that consume surface history need the two 64-byte geometry maps.
  const standaloneDomain = () =>
    gradientDomain() &&
    !store.reconstructionOptions.emaEnabled &&
    !store.reconstructionOptions.fillHoles &&
    !store.bloom.enabled &&
    !store.motionBlur.enabled;
  const diffuseActive = () =>
    !gradientDomain() &&
    store.shadingModel === ShadingModel.Diffuse &&
    store.reconstruction >= ReconstructionFilter.Bilateral &&
    store.reconstructionOptions.diffuseLighting;
  const reconstructionResetKey = createMemo(() =>
    JSON.stringify({
      ...store.reconstructionOptions,
      emaRate: undefined,
      uvGradientFill: undefined,
      cacheFill: undefined,
      stochasticGather: undefined,
      gatherStopProbability: undefined,
    })
  );
  const reconstructionData = createMemo(
    (
      previous:
        | {
            buffers: GPUBuffer[];
            images: GPUTexture[];
            probes: GPUTexture[];
            domain: GPUBuffer[];
            ema: GPUTexture[];
            diffuseGuides: GPUBuffer[];
            indirectBuffers: GPUBuffer[];
            indirectImages: GPUTexture[];
            signals: GPUTexture[];
          }
        | undefined
    ) => {
      // Parameter edits reset reconstruction history while retaining raw samples.
      reconstructionResetKey();
      if (previous)
        for (const list of Object.values(previous))
          for (const resource of list) resource.destroy();
      if (
        store.reconstruction === ReconstructionFilter.None &&
        !store.reconstructionOptions.fillHoles &&
        !store.reconstructionOptions.emaEnabled
      )
        return undefined;
      const width = runtime.view[0],
        height = runtime.view[1],
        depthOrArrayLayers = displayLayers(store);
      return {
        domain: gradientDomain()
          ? [
              gpu.tagResource(
                createStorageBuffer(
                  width * height * depthOrArrayLayers * 16,
                  'Reconstruction gradient field',
                  GPUBufferUsage.COPY_SRC
                ),
                'frameImages'
              ),
            ]
          : [],
        buffers: Array.from({ length: standaloneDomain() ? 0 : 2 }, (_, i) =>
          gpu.tagResource(
            createStorageBuffer(
              width * height * depthOrArrayLayers * 64,
              'Reconstruction history ' + i,
              GPUBufferUsage.COPY_SRC
            ),
            'frameImages'
          )
        ),
        images: Array.from({ length: 2 }, (_, i) =>
          gpu.tagResource(
            createTexture(
              { width, height, depthOrArrayLayers },
              {
                label: 'Reconstruction scratch ' + i,
                usage: GPUTextureUsage.STORAGE_BINDING,
              }
            ),
            'frameImages'
          )
        ),
        diffuseGuides: diffuseActive()
          ? Array.from({ length: 2 }, (_, i) =>
              gpu.tagResource(
                createStorageBuffer(
                  width * height * depthOrArrayLayers * 64,
                  'Diffuse material guides ' + i
                ),
                'frameImages'
              )
            )
          : [],
        indirectBuffers: diffuseActive()
          ? Array.from({ length: 2 }, (_, i) =>
              gpu.tagResource(
                createStorageBuffer(
                  width * height * depthOrArrayLayers * 64,
                  'Diffuse indirect history ' + i
                ),
                'frameImages'
              )
            )
          : [],
        indirectImages: diffuseActive()
          ? Array.from({ length: 2 }, (_, i) =>
              gpu.tagResource(
                createTexture(
                  { width, height, depthOrArrayLayers },
                  {
                    label: 'Diffuse indirect scratch ' + i,
                    usage: GPUTextureUsage.STORAGE_BINDING,
                  }
                ),
                'frameImages'
              )
            )
          : [],
        signals: diffuseActive()
          ? Array.from({ length: 2 }, (_, i) =>
              gpu.tagResource(
                createTexture(
                  { width, height, depthOrArrayLayers },
                  {
                    label: 'Diffuse source signal ' + i,
                    usage: GPUTextureUsage.STORAGE_BINDING,
                  }
                ),
                'frameImages'
              )
            )
          : [],
        ema: store.reconstructionOptions.emaEnabled
          ? Array.from({ length: 2 }, (_, i) =>
              gpu.tagResource(
                createTexture(
                  { width, height, depthOrArrayLayers },
                  {
                    label: 'Reconstruction EMA history ' + i,
                    usage: GPUTextureUsage.STORAGE_BINDING,
                  }
                ),
                'frameImages'
              )
            )
          : [],
        probes:
          store.reconstruction === ReconstructionFilter.ASVGF
            ? Array.from({ length: 2 }, (_, i) =>
                gpu.tagResource(
                  createTexture(
                    {
                      width: Math.ceil(
                        width / store.reconstructionOptions.gradientTileSize
                      ),
                      height: Math.ceil(
                        height / store.reconstructionOptions.gradientTileSize
                      ),
                      depthOrArrayLayers: depthOrArrayLayers * 5,
                    },
                    {
                      label: 'A-SVGF shading probes ' + i,
                      usage: GPUTextureUsage.STORAGE_BINDING,
                    }
                  ),
                  'frameImages'
                )
              )
            : [],
      };
    }
  );
  const [historyIndex, setHistoryIndex] = createSignal(0);
  const prevHistoryIndex = () => (historyIndex() + 1) % 2;
  const incrementHistoryIndex = () => setHistoryIndex((historyIndex() + 1) % 2);
  const currentGeometryData = () => geometryData()[historyIndex() % 2];
  const prevGeometryData = () => geometryData()[prevHistoryIndex()];
  const imageTextureArray = () => currentGeometryData().imageTexture;
  const geometryBuffer = () => currentGeometryData().historyBuffer;
  const prevImageTextureArray = () => prevGeometryData().imageTexture;
  const prevGeometryBuffer = () => prevGeometryData().historyBuffer;
  const historyLayout = () =>
    sampleHistoryLayout(
      runtime.view[0] * runtime.view[1] * store.gBuffer.layers,
      viewportSampleCapacity(store),
      store.camera.circleOfConfusion > 0,
      store.gBuffer.policy === SampleRetention.UniformReservoir
    );
  const historyTypes = (readOnly = false) =>
    sampleHistoryTypes(
      historyLayout().pixels,
      viewportSampleCapacity(store),
      store.camera.circleOfConfusion > 0,
      readOnly,
      store.gBuffer.policy === SampleRetention.UniformReservoir,
      sparsePrimary()?.layout
    );
  const [blitRenderBundle, setBlitRenderBundle] =
    createSignal<GPURenderBundle>();
  const [debugBVHRenderBundle, setDebugBVHRenderBundle] =
    createSignal<GPURenderBundle>();
  const [prevView, setPrevView] = createSignal<mat4>(mat4.create(), {
    equals: (a, b) => a && mat4.exactEquals(a, b),
  });
  let previousFov: number | undefined, previousOrientation: number | undefined;
  let previousVisibilityFrame: RotationVisibilityFrame | undefined;
  const viewInvBuffer = reactiveUniformBuffer(
    16,
    viewInvMatrix,
    0,
    'Camera inverse view'
  );
  const previousViewInvBuffer = reactiveUniformBuffer(
    16,
    () => mat4.invert(mat4.create(), prevView()),
    0,
    'Previous inverse view'
  );
  const previousCameraBuffer = reactiveUniformBuffer(
    4,
    () => [...Array.from(prevView()).slice(12, 15), 0],
    0,
    'Previous camera position'
  );
  const viewBuffer = reactiveUniformBuffer(
    16,
    viewMatrix,
    GPUBufferUsage.COPY_SRC,
    'Camera world'
  );
  const viewProjBuffer = reactiveUniformBuffer(
    16,
    viewProjectionMatrix,
    0,
    'Camera view projection'
  );
  const {
    materialsBuffer,
    facesBuffer,
    bvhBuffer,
    bvhFacesBuffer,
    bvhCount,
    modelsBuffer,
    triangleCount,
    normalsBuffer,
    uvsBuffer,
  } = sceneGPU;
  const geometryRaster = createStackRaster();
  const rasterScene = {
    ...sceneGPU,
    materialTextures: sceneGPU.rasterTextures,
    scaledStack:
      sceneGPU.materialTextures.length + 12 <=
      device.limits.maxSampledTexturesPerShaderStage,
  };
  const geometryMaps = createGeometryMaps(
    gpu,
    state,
    rasterScene,
    viewInvBuffer,
    () => secondaryCacheActive(store) && store.reprojection.secondaryPlanes,
    undefined,
    geometryRaster
  );
  const secondaryCache = createSecondaryCache(
    gpu,
    state,
    () => lastHistory?.historyBuffer,
    sceneGPU.surfaceTriangle,
    () => ({
      bytes: Math.max(
        ...sparsePrimary()!
          .buffers()
          .map((b) => b.size)
      ),
      layout: sparsePrimary()!.layout,
      samples: sparsePrimary()!.sampleReservation,
      cells: sparsePrimary()!.reservation,
    }),
    pointPool
  );
  const additionalViewMaps = createAdditionalViewMaps(
    gpu,
    state,
    rasterScene,
    viewInvBuffer,
    undefined,
    geometryRaster
  );
  const secondaryEnabled = () => secondaryCacheActive(store);
  const controlInput = () => {
    const reconstruction = reconstructionData();
    return {
      texture: reconstruction
        ? reconstruction.images[
            reconstructionOutputIndex(
              store.reconstruction,
              store.reconstructionOptions,
              diffuseActive()
            )
          ]
        : imageTextureArray(),
      normalized: !!reconstruction,
    };
  };
  const postprocessInput = () =>
    imageResidual()
      ? { texture: imageResidual()!.output, normalized: true }
      : controlInput();
  // Shared retained surfaces and reconstruction anchors for screen-space effects.
  const screenGeometry = {
    shader: (x: PipelineBuilder) => {
      const reconstruction = reconstructionData();
      const fullSample = usesSharedGI(store);
      const lens = store.camera.circleOfConfusion > 0;
      return `
          ${structs}
          ${historyTypes(true)}
          ${x.bindVarBuffer('read-only-storage', 'currentHistory:SampleHistory', geometryBuffer())}
          ${x.bindVarBuffer('read-only-storage', 'previousHistory:SampleHistory', prevGeometryBuffer())}
          ${sampleHistoryAccessors(x, lens, false, store.gBuffer.policy === SampleRetention.UniformReservoir)}
          ${x.bindVarBuffer('read-only-storage', 'faces:array<Face>', facesBuffer)}
          ${x.bindVarBuffer('read-only-storage', 'models:array<Model>', modelsBuffer)}
          ${x.bindVarBuffer('uniform', 'viewMatrix:mat4x4f', viewBuffer)}
          ${x.bindVarBuffer('uniform', 'viewInvMatrix:mat4x4f', viewInvBuffer)}
          ${x.bindVarBuffer('uniform', 'previousViewInvMatrix:mat4x4f', previousViewInvBuffer)}
          ${
            reconstruction?.buffers.length && !lens
              ? `
            ${reconstructionTypes}
            ${x.bindVarBuffer('read-only-storage', 'bloomCurrentGeometry:array<ReconstructionPixel>', reconstruction.buffers[historyIndex()])}
            ${x.bindVarBuffer('read-only-storage', 'bloomPreviousGeometry:array<ReconstructionPixel>', reconstruction.buffers[prevHistoryIndex()])}
          `
              : ''
          }
          fn bloomSurface(pixel:vec2i,layer:u32,previous:bool)->BloomSurface {
            let displayBucket=u32(pixel.x)+u32(pixel.y)*${runtime.view[0]}u+layer*${runtime.view[0] * runtime.view[1]}u;
            ${sparsePrimary() ? `let size=primarySparseLayerSize(0u,layer);let xy=(vec2u(pixel)*2u+1u)*size/(vec2u(${runtime.view[0]}u,${runtime.view[1]}u)*2u);let bucket=primarySparseLayerCell(0u,xy,layer);` : 'let bucket=displayBucket;'}
            for(var i=0u;i<SAMPLE_CAPACITY;i++) {
              var s:HistorySample;
              if previous{s=loadPrevious${fullSample ? 'Sample' : 'Geometry'}(bucket*SAMPLE_CAPACITY+i);}
              else{s=loadCurrent${fullSample ? 'Sample' : 'Geometry'}(bucket*SAMPLE_CAPACITY+i);}
              if s.birth==0u${usesSharedGI(store) ? '||(s.gi.flags&1u)!=0u' : ''}{continue;}
              var normal=vec3f(0);
              if s.objectIdx!=MISS_OBJECT {
                let m=models[s.objectIdx].inverseWorld;
                normal=normalize(transpose(mat3x3f(m[0].xyz,m[1].xyz,m[2].xyz))*faces[s.faceIdx].plane.xyz)*select(-1.0,1.0,s.frontFace!=0u);
              }
              return BloomSurface(s.position,s.objectIdx,normal,1u,${lens ? 's.lens' : 'vec2f(0)'});
            }
            ${
              reconstruction?.buffers.length && !lens
                ? `
              var g:ReconstructionPixel;
              if previous{g=bloomPreviousGeometry[displayBucket];}else{g=bloomCurrentGeometry[displayBucket];}
              if g.moments.w>0.0{return BloomSurface(g.position.xyz,bitcast<u32>(g.position.w),g.normal.xyz,1u,vec2f(0));}
            `
                : ''
            }
            var empty:BloomSurface;return empty;
          }
          fn bloomCurrentSurface(p:vec2i,layer:u32)->BloomSurface{return bloomSurface(p,layer,false);}
          fn bloomPreviousSurface(p:vec2i,layer:u32)->BloomSurface{return bloomSurface(p,layer,true);}
        `;
    },
  };
  const motionBlur = createMotionBlur(
    gpu,
    store,
    postprocessInput,
    {
      models: modelsBuffer,
      shader: (x, previousModels) => `
      ${bloomReprojectionTypes}
      ${screenGeometry.shader(x)}
      ${x.bindVarBuffer('read-only-storage', 'motionPreviousModels:array<Model>', previousModels)}
      ${motionVectorShader(store)}
    `,
    },
    trueMotionShader
  );
  const bloom = createBloom(
    gpu,
    store,
    () =>
      store.motionBlur.enabled
        ? { texture: motionBlur.output(), normalized: true }
        : postprocessInput(),
    historyIndex,
    aperture,
    screenGeometry
  );
  type SkyboxData = {
    scale: number;
    texture: GPUTexture;
    importanceSampleTexture: GPUTexture;
    backgroundTexture: GPUTexture;
  };
  let disposed = false;
  onCleanup(() => {
    disposed = true;
    for (const frame of geometryData()) {
      frame.imageTexture.destroy();
      if (!frame.sparse) frame.historyBuffer.destroy();
    }
    const reconstruction = reconstructionData();
    if (reconstruction)
      for (const list of Object.values(reconstruction))
        for (const resource of list) resource.destroy();
    frameTiles?.().buffer.destroy();
    skybox()?.texture.destroy();
    skybox()?.backgroundTexture.destroy();
    skybox()?.importanceSampleTexture.destroy();
  });
  const [skybox, setSkybox] = createSignal<SkyboxData>();
  const [enabled, setEnabled] = createSignal(false);
  let environmentLoading = false;
  let environmentPromise: Promise<void> | undefined;
  let environmentFailure: unknown;
  createEffect(() => {
    if (
      enabled() &&
      store.skybox === SkyboxType.Exr &&
      !skybox() &&
      !environmentLoading
    ) {
      environmentLoading = true;
      environmentPromise = (async () => {
        const data = await loadSkybox(gpu, sceneGPU.environmentURL);
        if (disposed) {
          data.texture.destroy();
          data.backgroundTexture.destroy();
          data.importanceSampleTexture.destroy();
        } else {
          setSkybox(data);
          state.resetCounter();
        }
      })()
        .catch((error) => {
          environmentFailure = error;
          if (!disposed) setRuntime('error', String(error));
        })
        .finally(() => {
          environmentLoading = false;
        });
    }
  });
  let previousBlit: GPURenderPipeline | undefined;
  const seedUniformBuffer = gpu.tagResource(
    createUniformBuffer(4, 'Random seed'),
    'uniforms',
    [{ name: 'Seed', type: 'u32', offset: 0, bytes: 4 }]
  );
  const giParametersBuffer = createUniformBuffer(
    32,
    'GI accumulation parameters'
  );
  gpu.tagResource(
    giParametersBuffer,
    'uniforms',
    [
      'gain',
      'offset',
      'exponent',
      'paused',
      'warmStart',
      'errorRate',
      'padding1',
      'padding2',
    ].map((name, i) => ({
      name,
      type: i < 3 || i === 5 ? 'f32' : 'u32',
      offset: i * 4,
      bytes: 4,
    }))
  );
  createEffect(() => {
    const data = new ArrayBuffer(32),
      values = new Float32Array(data),
      words = new Uint32Array(data);
    values.set([store.gi.gain, store.gi.offset, store.gi.exponent]);
    words[3] = Number(store.gi.paused);
    words[4] = Number(store.gi.warmStart);
    values[5] = store.gi.errorRate;
    gpu.writeBuffer(giParametersBuffer, 0, data);
  });
  createEffect(() => {
    const { pipeline, bindGroups } = renderPipeline(
      {
        vertexShader: () => /* wgsl */ `
      // xy pos + uv
      const FULLSCREEN_TRIANGLE = array<vec4<f32>, 3>(
        vec4(-1, 3, 0, 2),
        vec4(-1, -1, 0, 0),
        vec4(3, -1, 2, 0),
      );

      struct VertexOutput {
        @builtin(position) Position: vec4f,
        @location(0) uv: vec2f,
      }

      @vertex
      fn main(@builtin(vertex_index) VertexIndex: u32) -> VertexOutput {
        var output: VertexOutput;
        output.Position = vec4<f32>(FULLSCREEN_TRIANGLE[VertexIndex].xy, 0.0, 1.0);
        output.uv = FULLSCREEN_TRIANGLE[VertexIndex].zw;
        return output;
      }
    `,
        fragmentShader: (x) => /* wgsl */ `
      ${tonemapping}
      ${utils}
      ${constants}
      ${lightingParameters.bindings(x)}

      ${x.bindStorageTexture('imageTexture', 'read-only', imageTextureArray(), true)}
      ${x.bindStorageTexture('prevImageTexture', 'read-only', prevImageTextureArray(), true)}
      ${imageResidual() ? x.bindStorageTexture('residualImage', 'read-only', imageResidual()!.output, true) : ''}
      ${store.bloom.enabled ? x.bindStorageTexture('bloomImage', 'read-only', bloom.output(), true) : ''}
      ${store.motionBlur.enabled ? x.bindStorageTexture('motionBlurImage', 'read-only', motionBlur.output(), true) : ''}
      ${!store.motionBlur.enabled && (store.reconstruction !== ReconstructionFilter.None || store.reconstructionOptions.fillHoles || store.reconstructionOptions.emaEnabled) ? x.bindStorageTexture('reconstructedImage', 'read-only', reconstructionData().images[reconstructionOutputIndex(store.reconstruction, store.reconstructionOptions, diffuseActive())], true) : ''}
      ${structs}
      ${historyTypes(true)}
      ${x.bindVarBuffer('read-only-storage', 'currentHistory:SampleHistory', geometryBuffer())}
      ${x.bindVarBuffer('read-only-storage', 'previousHistory:SampleHistory', prevGeometryBuffer())}
      ${x.bindVarBuffer('uniform', 'viewMatrix:mat4x4f', viewBuffer)}
      ${x.bindVarBuffer('uniform', 'previousCamera:vec4f', previousCameraBuffer)}
      ${sampleHistoryAccessors(x, store.camera.circleOfConfusion > 0, false, store.gBuffer.policy === SampleRetention.UniformReservoir)}
      ${x.bindVarBuffer('read-only-storage', 'faces: array<Face>', facesBuffer)}
      ${x.bindVarBuffer('read-only-storage', 'models: array<Model>', modelsBuffer)}
      ${x.bindVarBuffer('read-only-storage', 'normals: array<vec3f>', normalsBuffer)}
      ${singleDisplay(store) ? displayPeelWGSL(store.gBuffer.layers, 'displayMaterials') : ''}
      ${primaryGeometryActive(store) ? x.bindVarBuffer('read-only-storage', 'displayMaterials:array<Material>', materialsBuffer) + geometryMaps.shader(x) : ''}
      fn depthColor(g:Geometry)->vec3f {
        if g.depth>=1e8 {return vec3f(0);}
        return vec3f(1.0/(1.0+max(0.0,g.depth)));
      }
      fn diagnosticBucket(bucket:u32)->u32 {
        ${sparsePrimary() ? `let layer=bucket/(viewport.x*viewport.y);let size=primarySparseLayerSize(0u,layer);let xy=(vec2u(bucket%viewport.x,(bucket/viewport.x)%viewport.y)*2u+1u)*size/(viewport*2u);return primarySparseLayerCell(0u,xy,layer);` : 'return bucket;'}
      }
      fn diagnosticGeometry(displayBucket:u32,previous:bool)->Geometry {
        let bucket=diagnosticBucket(displayBucket);
        for(var i=0u;i<SAMPLE_CAPACITY;i++) {
          var s:HistorySample;
          if previous{s=${false ? 'loadPreviousSample' : 'loadPreviousGeometry'}(bucket*SAMPLE_CAPACITY+i);}else{s=${false ? 'loadCurrentSample' : 'loadCurrentGeometry'}(bucket*SAMPLE_CAPACITY+i);}
          if s.birth!=0u&&s.objectIdx!=MISS_OBJECT {
            let camera=select(viewMatrix[3].xyz,previousCamera.xyz,previous);
            return Geometry(s.position,distance(s.position,camera),s.faceIdx,s.objectIdx);
          }
        }
        return Geometry(vec3f(0),1e8,0u,0u);
      }

      const viewport = vec2u(${runtime.view[0]}, ${runtime.view[1]});
      const viewportf = vec2f(viewport);

      fn imageColor(color: vec3f) -> vec3f {
        let tonemapped = tonemap(max(color,vec3f(0)));
        return linear_to_srgb(tonemapped);
      }

      fn getColor(idx: u32, pos: vec2f) -> vec3f {
        let exposure = lightingParameters.shading.w;
        let upos = vec2u(pos);
        let clampedLayer = clamp(${store.depthLayer}, 0, max(${store.gBuffer.layers} - 1, 0));
        var layer = u32(clampedLayer);


        ${
          singleDisplay(store)
            ? `
        // Inspect the actual primary bucket, including neighbor/grace records.
        // Never gather other views or reject an observation by visibility.
        if ${
          store.blitView === BlitView.CacheLayer ||
          store.blitView === BlitView.HistorySamples ||
          (store.depthLayer > 0 &&
            (store.blitView === BlitView.Image ||
              store.blitView === BlitView.PrevImage))
        } {
          let base=diagnosticBucket(idx+layer*viewport.x*viewport.y)*SAMPLE_CAPACITY;
          var sum=vec3f(0);var count=0u;
          for(var j=0u;j<SAMPLE_CAPACITY;j++){
            let s=${store.blitView === BlitView.PrevImage ? 'loadPreviousSample' : 'loadCurrentSample'}(base+j);
            if s.birth==0u{continue;}
            sum+=s.contribution;count++;
          }
          if ${store.blitView === BlitView.HistorySamples}{return vec3f(f32(count)/f32(SAMPLE_CAPACITY));}
          return imageColor(sum*exposure/max(1.,f32(count)));
        }`
            : ''
        }
        if ${singleDisplay(store) && (store.blitView === BlitView.Image || store.blitView === BlitView.PrevImage)}{layer=0u;}
        if ${store.blitView == BlitView.Image} {
          ${
            primaryGeometryActive(store) && !singleDisplay(store)
              ? `// Geometry/cache peels retain both orientations. A culled back
          // is transparent to the displayed camera: continue to the next peel
          // instead of drawing an opaque black replacement. Select by geometry,
          // not sample count; an unsampled front surface still occludes deeper ones.
          loop {
            let surface=primaryRasterSurface(upos,layer);
            if surface.object==MISS_OBJECT{break;}
            let back=displayMaterials[faces[surface.face].materialIdx].doubleSided==0u&&dot(surface.normal,surface.position-viewMatrix[3].xyz)>=0.0;
            if !back{break;}
            layer++;
            if layer>=${store.gBuffer.layers}u{return vec3f(0);}
          }`
              : ''
          }
          ${
            secondaryEnabled() && !imageResidual()
              ? `// Reconstruction must not fill an analytic sky pixel with neighboring surfaces.
          let raw=textureLoad(imageTexture,upos,layer);
          ${singleDisplay(store) ? 'let peel=displayPeel(upos);if peel==0xffffffffu{return vec3f(0);}' : ''}
          if raw.w==0.&&primaryRasterSurface(upos,${singleDisplay(store) ? 'peel' : 'layer'}).object==MISS_OBJECT{
            return imageColor((raw.rgb${store.bloom.enabled ? '+textureLoad(bloomImage,upos,layer).rgb*' + Number(store.bloom.strength).toExponential() : ''})*exposure);
          }`
              : ''
          }
          let value = ${store.motionBlur.enabled ? 'textureLoad(motionBlurImage, upos, layer)' : imageResidual() ? 'textureLoad(residualImage,upos,layer)' : store.reconstruction === ReconstructionFilter.None && !store.reconstructionOptions.fillHoles && !store.reconstructionOptions.emaEnabled ? 'textureLoad(imageTexture, upos, layer)' : 'vec4f(textureLoad(reconstructedImage, upos, layer).rgb, 1)'};
          let color = (value.rgb / max(value.w, 1.0) ${store.bloom.enabled ? `+ textureLoad(bloomImage, upos, layer).rgb * ${Number(store.bloom.strength).toExponential()}` : ''}) * exposure;
          if is_nan3(color) {
            return vec3f(1, 0, 0);
          }
          return imageColor(color);
        } else if ${store.blitView == BlitView.PrevImage} {
          let value = textureLoad(prevImageTexture, upos, layer);
          let color = value.rgb / max(value.w, 1.0) * exposure;
          return imageColor(color);
        } else if ${store.blitView == BlitView.Normals} {
          let g=diagnosticGeometry(idx+layer*viewport.x*viewport.y,false);
          if g.depth>=1e8 {return vec3f(0);}
          let f=faces[g.faceIdx];let m=models[g.objectIdx];
          let point=(m.inverseWorld*vec4f(g.position,1)).xyz;
          let dp=point-f.p0;
          let aa=dot(f.e1,f.e1);let ab=dot(f.e1,f.e2);let bb=dot(f.e2,f.e2);
          let denominator=aa*bb-ab*ab;
          let u=(dot(dp,f.e1)*bb-dot(dp,f.e2)*ab)/denominator;
          let v=(dot(dp,f.e2)*aa-dot(dp,f.e1)*ab)/denominator;
          var n=f.plane.xyz;
          if u32(lightingParameters.shading.y)==1 {n=normals[f.points[0].normal]*(1-u-v)+normals[f.points[1].normal]*u+normals[f.points[2].normal]*v;}
          return normalize(transpose(mat3x3f(m.inverseWorld[0].xyz,m.inverseWorld[1].xyz,m.inverseWorld[2].xyz))*n)*0.5+0.5;
        } else if ${store.blitView == BlitView.HistorySamples} {
          let count=textureLoad(imageTexture,upos,layer).w;
          return vec3f(count / ${viewportSampleCapacity(store)}.0);
        } else if ${store.blitView == BlitView.SampleVariance} {
          var count=0.0;var mean=0.0;var m2=0.0;
          for(var j=0u;j<SAMPLE_CAPACITY;j++){let sample=loadCurrentSample(diagnosticBucket(idx+layer*viewport.x*viewport.y)*SAMPLE_CAPACITY+j);if sample.birth==0u{continue;}let luminance=dot(sample.contribution*sample.weight,vec3f(0.2126,0.7152,0.0722));count+=1.0;let delta=luminance-mean;mean+=delta/count;m2+=delta*(luminance-mean);}
          let variance=m2/max(1.0,count-1.0)*exposure*exposure;return vec3f(variance/(1.0+variance));
        } else if ${store.blitView == BlitView.Depth} {
          return depthColor(diagnosticGeometry(idx+layer*viewport.x*viewport.y,false));
        } else if ${store.blitView == BlitView.PrevDepth} {
          return depthColor(diagnosticGeometry(idx+layer*viewport.x*viewport.y,true));
        } else if ${store.blitView == BlitView.DepthDelta} {
          let delta=abs(depthColor(diagnosticGeometry(idx+layer*viewport.x*viewport.y,false))-depthColor(diagnosticGeometry(idx+layer*viewport.x*viewport.y,true)));
          return delta*10.0;
        }
        return vec3f(0);
      }
      fn tonemap(c: vec3f) -> vec3f {
        if ${store.tonemapping} == ${Tonemapping.Reinhard} {
          return reinhard(c);
        } else if ${store.tonemapping} == ${Tonemapping.Filmic} {
          return filmic(c);
        } else if ${store.tonemapping} == ${Tonemapping.Aces} {
          return aces(c);
        } else if ${store.tonemapping} == ${Tonemapping.Lottes} {
          return lottes(c);
        } else {
          return c;
        }
      }

      @fragment
      fn main(@location(0) uv: vec2f) -> @location(0) vec4f {
        let pos = uv * viewportf;
        let upos = vec2u(pos);
        let idx = upos.y * viewport.x + upos.x;
        return vec4f(getColor(idx, pos),1);
      }
    `,
        primitive: {
          topology: 'triangle-list',
          cullMode: 'back',
        },
      },
      previousBlit
    );
    previousBlit = pipeline;
    const bundle = renderBundlePass({}, (renderPass) => {
      renderPass.setPipeline(pipeline);
      bindGroups.forEach((bindGroup, i) =>
        renderPass.setBindGroup(i, bindGroup)
      );
      renderPass.draw(3);
    });
    setBlitRenderBundle(bundle);
  });
  const scene = () => /* wgsl */ `

  fn sceneAnyHit(ray: Ray, maxDist: f32) -> bool {

    return rayIntersectBVHAnyHit(ray, maxDist);
  }

  fn scene(ray: Ray, i: Interval) -> BVHIntersectionResult {

    return ${primaryGeometryActive(store) ? 'rayGeometryIntersectBVH' : 'rayIntersectBVH'}(ray, i);
  }

  fn primaryCameraInterval(ray:Ray)->Interval{
    ${primaryGeometryActive(store) ? `let forward=-(viewInvMatrix*vec4f(ray.dir,0)).z;return Interval(${store.camera.near}/max(forward,1e-20),${store.camera.far}/max(forward,1e-20));` : `return Interval(${store.camera.near},${store.camera.far});`}
  }
  fn primaryScene(ray:Ray,i:Interval)->BVHIntersectionResult{return ${primaryGeometryActive(store) ? 'rayGeometryIntersectBVH' : 'rayIntersectBVH'}(ray,i);}

  fn sceneBackface(ray: Ray, i: Interval) -> BVHIntersectionResult {

    return rayBackfaceIntersectBVH(ray, i);
  }

`;
  const skyboxModule = (x: PipelineBuilder) => {
    if (store.skybox === SkyboxType.Exr && skybox()) {
      return /* wgsl */ `
      ${x.bindTexture('skyboxImportanceSampleTexture', 'unfilterable-float', skybox().importanceSampleTexture)}
      ${x.bindTexture('skyboxTexture', 'unfilterable-float', skybox().texture)}
      ${x.bindTexture('skyboxBackground', 'unfilterable-float', skybox().backgroundTexture)}

      // Full-resolution background, independently filtered from the bounded lighting proposal.
      fn backgroundTexel(p:vec2i)->vec3f {
        let size=vec2i(textureDimensions(skyboxBackground));
        let x=((p.x%size.x)+size.x)%size.x;
        return textureLoad(skyboxBackground,vec2i(x,clamp(p.y,0,size.y-1)),0).rgb*f32(${skybox().scale});
      }
      fn sampleSkyboxBackground(direction:vec3f)->vec3f {
        let uv=vec2f((atan2(direction.z,direction.x)*INV_PI+1.0)*0.5,acos(clamp(direction.y,-1.0,1.0))*INV_PI);
        let position=uv*vec2f(textureDimensions(skyboxBackground))-0.5;
        let base=vec2i(floor(position));let fraction=fract(position);
        let a=mix(backgroundTexel(base),backgroundTexel(base+vec2i(1,0)),fraction.x);
        let b=mix(backgroundTexel(base+vec2i(0,1)),backgroundTexel(base+vec2i(1,1)),fraction.x);
        return mix(a,b,fraction.y)*lightingParameters.shading.x;
      }


      // Function to sample the skybox
      fn sampleSkyboxTexture(uv: vec2f) -> vec3f {
        let color = textureSampleLevel(skyboxTexture, textureSampler, uv, 0);
        return color.xyz * lightingParameters.shading.x * f32(${skybox().scale});
      }

      // Function to sample the skybox
      fn sampleSkybox(dir: vec3f) -> vec3f {
        let u = (atan2(dir.z, dir.x) * INV_PI + 1) * 0.5;
        let v = acos(clamp(dir.y,-1.0,1.0)) * INV_PI;
        let uv = vec2<f32>(u, v);

        return sampleSkyboxTexture(uv);
      }

      fn environmentPDF(direction:vec3f)->f32 {
        let uv=vec2f((atan2(direction.z,direction.x)*INV_PI+1.0)*0.5,acos(clamp(direction.y,-1.0,1.0))*INV_PI);
        let height=f32(textureDimensions(skyboxImportanceSampleTexture).y);
        let center=(min(floor(uv.y*height),height-1.0)+0.5)/height;
        return textureSampleLevel(skyboxImportanceSampleTexture,textureSampler,uv,0).b*sin(center*PI)/max(sin(uv.y*PI),1e-10);
      }
      fn importanceSampleSkybox(random: vec2f) -> vec3f {
        let size=textureDimensions(skyboxImportanceSampleTexture);
        let choice=min(random,vec2f(0.99999994));
        var low=0u;var high=size.y-1u;
        while low<high {let middle=(low+high)/2u;if textureLoad(skyboxImportanceSampleTexture,vec2i(0,i32(middle)),0).g<=choice.y {low=middle+1u;}else{high=middle;}}
        let row=low;
        let rowEnd=textureLoad(skyboxImportanceSampleTexture,vec2i(0,i32(row)),0).g;
        var rowStart=0.0;if row>0u {rowStart=textureLoad(skyboxImportanceSampleTexture,vec2i(0,i32(row-1u)),0).g;}
        low=0u;high=size.x-1u;
        while low<high {let middle=(low+high)/2u;if textureLoad(skyboxImportanceSampleTexture,vec2i(i32(middle),i32(row)),0).r<=choice.x {low=middle+1u;}else{high=middle;}}
        let column=low;let cell=textureLoad(skyboxImportanceSampleTexture,vec2i(i32(column),i32(row)),0);
        var columnStart=0.0;if column>0u {columnStart=textureLoad(skyboxImportanceSampleTexture,vec2i(i32(column-1u),i32(row)),0).r;}
        let fraction=vec2f((choice.x-columnStart)/max(cell.r-columnStart,1e-20),(choice.y-rowStart)/max(rowEnd-rowStart,1e-20));
        let uv=(vec2f(f32(column),f32(row))+clamp(fraction,vec2f(1e-6),vec2f(0.999999)))/vec2f(size);
        let density=cell.b*sin((f32(row)+0.5)/f32(size.y)*PI)/max(sin(uv.y*PI),1e-10);
        return vec3f(uv,density);
      }

      // Function to convert UV coordinates to a 3D direction vector
      fn uv_to_direction(uv: vec2<f32>) -> vec3<f32> {
        // Inverse of the equirectangular projection
        let phi = (uv.x * 2 - 1) * PI;
        let theta = uv.y * PI;

        let sinTheta = sin(theta);
        let cosTheta = cos(theta);
        let sinPhi = sin(phi);
        let cosPhi = cos(phi);

        // Standard spherical coordinates to Cartesian (assuming Y-up)
        let x = sinTheta * cosPhi;
        let y = cosTheta;
        let z = sinTheta * sinPhi;
        return normalize(vec3<f32>(x, y, z));
      }
    `;
    }
    return /* wgsl */ `
    fn sampleSkyboxBackground(dir:vec3f)->vec3f { return sampleSkybox(dir); }
    // Function to sample the skybox
    fn sampleSkybox(dir: vec3f) -> vec3f {
      return vec3f(${store.skybox === SkyboxType.None ? '0.' : '0.2*lightingParameters.shading.x'});
    }
  `;
  };
  const COMPUTE_WORKGROUP_SIZE_X = 16;
  const boundedSubmissions =
    triangleCount > 500000 && sceneGPU.instanceCount > 256;
  const tileGroups = () => (boundedSubmissions ? 2 : 8);
  frameTiles = createMemo(
    (
      previous:
        | {
            buffer: GPUBuffer;
            data: Uint32Array;
            count: number;
            batches: number;
            stride: number;
          }
        | undefined
    ) => {
      previous?.buffer.destroy();
      const width = runtime.view[0],
        height = runtime.view[1],
        tileSize = tileGroups() * COMPUTE_WORKGROUP_SIZE_X;
      const count = Math.ceil(width / tileSize) * Math.ceil(height / tileSize);
      const stride = device.limits.minUniformBufferOffsetAlignment;
      const batches = 1;
      const data = new Uint32Array((count * stride * batches) / 4);
      let tile = 0;
      for (let y = 0; y < height; y += tileSize)
        for (let x = 0; x < width; x += tileSize) {
          data[(tile * stride) / 4 + 2] = x;
          data[(tile * stride) / 4 + 3] = y;
          tile++;
        }
      return {
        buffer: gpu.tagResource(
          createUniformBuffer(data.byteLength, 'Frame tile parameters'),
          'uniforms',
          [
            {
              name: 'Tile / sample batch parameters',
              offset: 0,
              bytes: data.byteLength,
              count: count * batches,
              stride,
              fields: [
                ...[
                  'counter',
                  'motion',
                  'offset.x',
                  'offset.y',
                  'paused',
                  'retainedOnly',
                  'sampleOffset',
                  'renderProbability',
                  'rotationVisibilityReuse',
                  'presentationStopProbability',
                  'sceneTime',
                ].map((name, i) => ({
                  name,
                  type: i === 7 || i >= 9 ? 'f32' : 'u32',
                  offset: i * 4,
                  bytes: 4,
                })),
                ...(stride > 44
                  ? [
                      {
                        name: 'Dynamic uniform alignment padding',
                        offset: 44,
                        bytes: stride - 44,
                      },
                    ]
                  : []),
              ],
            },
          ]
        ),
        data,
        count,
        batches,
        stride,
      };
    }
  );
  const projectionBindings = (x: PipelineBuilder) => /* wgsl */ `
    ${x.bindVarBuffer('uniform', 'viewInvMatrix: mat4x4f', viewInvBuffer)}
    const viewport = vec2u(${runtime.view[0]},${runtime.view[1]});
    const viewportf = vec2f(viewport);
    const jitter = vec2f(0);
  `;
  const computeShader = (
    x: PipelineBuilder,
    presentationOnly = false,
    scheduled = false,
    poolReadOnly = false,
    textures = sceneGPU.materialTextures,
    lightingEdit = false
  ) => /* wgsl */ `
    ${structs}
    ${historyTypes()}
    ${x.bindStorageTexture('imageTexture', 'write-only', imageTextureArray(), true)}
    ${x.bindVarBuffer('storage', 'currentHistory:SampleHistory', geometryBuffer())}
    ${x.bindVarBuffer('storage', 'previousHistory:SampleHistory', prevGeometryBuffer())}
    ${pointPool()?.shader(x, poolReadOnly) ?? ''}
    ${sampleHistorySource(store.camera.circleOfConfusion > 0, true, store.gBuffer.policy === SampleRetention.UniformReservoir)}
    ${geometryMaps.shader(x)}
    ${additionalViewMaps.shader(x)}
    ${secondaryCache.shader(x, presentationOnly, presentationOnly && !!graphResidual())}
    ${presentationOnly && graphResidual() ? residualBinding(x) + residualPatchWGSL : ''}
    ${x.bindVarBuffer('uniform', 'viewMatrix:mat4x4f', viewBuffer)}
    ${x.bindVarBuffer('uniform', 'previousViewInvMatrix:mat4x4f', previousViewInvBuffer)}
    ${projectionBindings(x)}
    ${x.bindVarBuffer('read-only-storage', 'faces:array<Face>', facesBuffer)}
    ${x.bindVarBuffer('read-only-storage', 'normals:array<vec3f>', normalsBuffer)}
    ${x.bindVarBuffer('read-only-storage', 'uvs:array<vec2f>', uvsBuffer)}
    ${x.bindVarBuffer('read-only-storage', 'materials:array<Material>', materialsBuffer)}
    ${x.bindVarBuffer('read-only-storage', 'models:array<Model>', modelsBuffer)}
    ${x.bindVarBuffer('read-only-storage', 'bvh:array<BoundingVolume>', bvhBuffer)}
    ${x.bindVarBuffer('read-only-storage', 'bvhFaces:array<u32>', bvhFacesBuffer)}
    ${x.bindVarBuffer('uniform', 'seed:u32', seedUniformBuffer)}
    ${x.bindVarBuffer('uniform', 'sampling:SamplingParameters', sampling.uniform)}
    ${x.bindTexture('samplingMasks', 'uint', sampling.texture(), true)}
    ${scheduled ? jobSamplingModule(sampling.method()) : samplingModule(sampling.method())}
    ${aperture.sampling(x)}
    ${textures.map((texture, i) => x.bindTexture(i ? 'materialTextures' + i : 'materialTextures', 'float', texture, true)).join('\n')}
    ${x.bindSampler('materialSampler', 'filtering', materialSampler)}
    ${x.bindSampler('textureSampler', 'non-filtering', textureSampler)}
    ${visibilityCache.bindings(x)}
    ${lightingParameters.bindings(x)}
    ${usesSharedGI(store) ? x.bindVarBuffer('uniform', 'giParameters:GIParameters', giParametersBuffer) : ''}
    struct FrameParameters {counter:u32,motion:u32,offset:vec2u,paused:u32,retainedOnly:u32,sampleOffset:u32,renderProbability:f32,padding:u32,presentationStopProbability:f32,sceneTime:f32}
    ${x.bindGroup()}
    ${x.bindVarBuffer('uniform', 'frame:FrameParameters', frameTiles().buffer, { size: 48, dynamic: !scheduled })}
    var<private> counter:u32;
    var<private> layer:u32;
    ${pixelSampling}
    ${skyboxModule(x)}
    fn primaryBackgroundRadiance(direction:vec3f)->vec3f{return sampleSkyboxBackground(direction);}
    ${tonemapping}
    ${rng}
    ${intervals}
    ${bvh(sceneGPU.tlasOffset, sceneGPU.meshStackDepth, sceneGPU.instanceStackDepth)}
    ${rayIntersect}
    ${scene()}
    ${face(store, true)}
    ${materialModule(textures.length, true, sceneGPU.hasMaterialTextures)}
    ${lightingWGSL(sceneGPU.materialCount, sceneGPU.lightCount, sceneGPU.emitterOffset, sceneGPU.emitterCount, true, effectiveMeshSampling(store), ...visibilityOptions(store, true), lightingEdit)}
    ${raygen(store, true, true)}
    ${reproject(store)}
    ${pathtracing(store, sceneGPU.emitterCount, store.skybox === SkyboxType.Exr && !!skybox(), true)}
    ${utils}
    ${sampleResolve(store, secondaryEnabled(), geometryMaps.active(), singleDisplay(store))}
  `;
  const computePipeline = reactiveComputePipeline({
    shader: computeShader,
    entryPoint: 'main',
  });
  const visibilityGeometry = (
    x: Parameters<typeof computeShader>[0],
    raster = false
  ) =>
    computeShader(x, false, true, true) +
    visibilityGeometryWGSL(!!secondaryCache.rayLayout()?.native, raster);
  const visibilityMips = createVisibilityMips(
    gpu,
    visibilityGeometry,
    sceneGPU.rasterDraws
  );
  const hierarchyVisibility = createVisibilityDiagnostics(
    gpu,
    visibilityGeometry
  );
  const localVisibility = createVisibilityDiagnostics(
    gpu,
    (x) => visibilityGeometry(x, true),
    'local',
    {
      sources: () => [
        ...geometryMaps.visibilitySources(),
        ...additionalViewMaps.visibilitySources(),
      ],
      planes: () => secondaryCache.visibilityPlanes(),
      supported: () =>
        rasterVisibilitySupported(gpu) &&
        geometryMaps.visibilitySources().length > 0,
    }
  );
  const visibility = new Proxy(hierarchyVisibility, {
    get(_target, key: keyof typeof hierarchyVisibility) {
      if (key === 'clear')
        return () => {
          hierarchyVisibility.clear();
          localVisibility.clear();
        };
      if (key === 'dispose')
        return () => {
          hierarchyVisibility.dispose();
          localVisibility.dispose();
        };
      return (
        store.debugVisibilityLocal ? localVisibility : hierarchyVisibility
      )[key];
    },
  });
  const visibilityKey = () =>
    JSON.stringify([
      runtime.historyRevision,
      Array.from(viewInvMatrix()),
      secondaryCache.visibilityGrids(),
      store.reprojection.pointAccuracy,
      store.debugVisibilityLocal,
    ]);
  const updateVisibility = async () => {
    if (!store.debugVisibility) return;
    const grids = geometryMaps.active() ? secondaryCache.visibilityGrids() : [];
    const key = visibilityKey();
    const report = await visibility.update(grids, key);
    if (key !== visibilityKey()) {
      visibility.clear();
      setRuntime('visibility', {
        ...visibility.report(),
        reason: 'Geometry changed during rebuild; waiting for the next frame.',
      });
    } else setRuntime('visibility', report);
  };
  createEffect(() => {
    (store.debugVisibilityLocal
      ? hierarchyVisibility
      : localVisibility
    ).clear();
    if (!store.debugVisibility) {
      visibility.clear();
      setRuntime('visibility', visibility.report());
    }
  });
  onCleanup(() => {
    visibility.dispose();
    visibilityMips.release();
    setRuntime('visibility', visibility.report());
  });
  let rayJobs: ReturnType<typeof createRayJobs> | undefined;
  let rayPriorities: ReturnType<typeof createRayPriorities> | undefined;
  let rayJobsKey = '',
    rayPriorityKey = '';
  const [rayResourceVersion, setRayResourceVersion] = createSignal(0);
  const rayExtraPipelines = new Map<
    string,
    Awaited<ReturnType<GPUContext['computePipelineAsync']>>
  >();
  const rayExtraVariants = new Map<string, typeof rayExtraPipelines>();
  const rayBufferIds = new WeakMap<object, number>();
  let rayBufferId = 0;
  let motionPipeline: GPUComputePipeline | undefined;
  let motionParams: GPUBuffer | undefined;
  let lastSceneTime = runtime.animation.time;
  let pendingAnimation:
    | { dt: number; moved: boolean; deformed: boolean; bounds?: Float32Array }
    | undefined;
  onCleanup(() => motionParams?.destroy());
  let previousMaterials: GPUBuffer | undefined;
  let editPipeline: GPUComputePipeline | undefined;
  function queueLightingEdit() {
    bloomInvalid = true;
    if (
      !runtime.counter ||
      !raySchedulerActive(store) ||
      !pointPool() ||
      previousVisibilityFrame?.historyRevision !== runtime.historyRevision
    ) {
      state.resetCounter();
      return;
    }
    // Batch any edits before the next frame against one immutable snapshot.
    if (previousMaterials) return;
    previousMaterials = createStorageBuffer(
      materialsBuffer.size,
      'Previous lighting',
      GPUBufferUsage.COPY_DST
    );
    const copy = device.createCommandEncoder();
    copy.copyBufferToBuffer(
      materialsBuffer,
      0,
      previousMaterials,
      0,
      materialsBuffer.size
    );
    device.queue.submit([copy.finish()]);
  }
  onCleanup(() => previousMaterials?.destroy());
  let pathJobs: ReturnType<typeof createPathJobs> | undefined;
  let rayEpoch = -1;
  type RayArena = NonNullable<ReturnType<typeof sparsePrimary>>;
  const rayFeedback = Array.from({ length: 3 }, () => ({
    buffer: undefined as GPUBuffer | undefined,
    pending: undefined as Promise<void> | undefined,
    serial: 0,
  }));
  let allocationArenas: RayArena[] = [],
    allocationRequest = [0, 0],
    allocationPopulation = [0, 0],
    allocationSerial = 0,
    measuredSerial = 0;
  const allocationOutstanding = new Map<number, number[]>();
  let allocationError: unknown;
  let poolFailedAt = 0;
  let allocationFailedAt = [0, 0],
    allocationExcessFrames = 0;
  let poolCeiling = Infinity;
  let budgetResets = 0;
  let lastShrink = -100;
  const rayAllowance = () =>
    store.reprojection.debug || (usesSharedGI(store) && store.gi.paused)
      ? 0
      : resolveRayAllowance(
          store.rayBudget.unit,
          store.rayBudget.scaling,
          store.rayBudget.perPixel,
          store.rayBudget.fixed,
          runtime.view[0] * runtime.view[1]
        );
  const prepareRayAllocation = async (check = () => {}) => {
    check();
    if (!raySchedulerActive(store)) return;
    if (allocationError) throw allocationError;
    const arenas = [sparsePrimary()!, secondaryCache.allocationArena()!];
    const changed = arenas.some((a, i) => a !== allocationArenas[i]);
    if (changed) {
      await Promise.all(rayFeedback.map((f) => f.pending));
      check();
      allocationPopulation = arenas.map((a) =>
        runtime.counter === 0 || !lastHistory ? 0 : a.sampleReservation
      );
      allocationOutstanding.clear();
      allocationArenas = arenas;
      allocationRequest = [0, 0];
      allocationFailedAt = [0, 0];
      poolFailedAt = 0;
      allocationExcessFrames = 0;
    }
    const r = secondaryCache.rayLayout()!;
    const vertices = rayObservationLayout(
      rayLightingDepth(store),
      usesSharedGI(store),
      usesDirectionalPBR(store)
    ).vertices;
    const bound = arenas.map((_, i) =>
      Math.max(
        allocationPopulation[i],
        ...Array.from(allocationOutstanding.values(), (v) => v[i])
      )
    );
    const measured = budgetMeter();
    poolCeiling = Infinity;
    if (!measured) setPathLimit(Infinity);
    if (measured && pointPool()) {
      const pool = pointPool()!;
      const fresh = pool.metadataFreshReservation;
      const extra = r.metadataInPool
        ? 8 *
          (fresh === undefined
            ? 1 + pool.capacity + r.freshSlots
            : Math.max(0, r.freshSlots - fresh))
        : 0;
      const target = store.performanceBudget.memoryMiB * MiB;
      const clusterSlots = store.pathCache.clustering
        ? store.pathCache.clusterCapacity
        : 0;
      const pathBytes = (n: number) => pathStorageBytes(n, clusterSlots);
      const existing = pathJobs
        ? pathStorageBytes(
            pathJobs.capacity,
            pathJobs.clustering
              ? (pathJobs.residentClusters?.size ?? 0) / RESIDENT_CLUSTER_BYTES
              : 0
          )
        : 0;
      const remaining = target - gpu.memoryBytes - extra + existing;
      const maxPaths = store.pathCache.percent ? store.pathCache.capacity : 0;
      const tier = pathTier(maxPaths, pathSlots(), remaining, pathBytes);
      setPathLimit(tier === maxPaths ? Infinity : tier);
      // Account for any pending change to path buffers before granting pool growth.
      const memory = poolBudget(
        target,
        gpu.memoryBytes - existing + pathBytes(tier),
        pool.capacity,
        cacheRecordWords(store),
        !!graphResidual(),
        r.metadataInPool,
        extra
      );
      poolCeiling = measured.controller.growthPaused
        ? Math.min(memory.limit, pool.capacity)
        : memory.limit;
      // Stable handles can live anywhere in the pool. Never truncate them.
      // Drain both frame slots before a pressure-induced cold restart.
      if (memory.shrink && allocationSerial - lastShrink >= 60) {
        await Promise.all(rayFeedback.map((f) => f.pending));
        check();
        lastShrink = allocationSerial;
        budgetResets++;
        state.resetCounter();
        resetPool((v) => v + 1);
        allocationRequest = [0, 0];
        poolFailedAt = 0;
      }
    }
    const growth = Math.min(r.capacity, rayAllowance(), poolCeiling) * vertices;
    if (pointPool()) {
      // Admission requests actual point growth asynchronously. A dispatch's
      // worst-case vertex count is not a reservation of retained points.
      const required = Math.max(
        allocationRequest[0],
        changed && runtime.counter === 0
          ? Math.min(runtime.view[0] * runtime.view[1], rayAllowance())
          : 1
      );
      if (
        !poolFailedAt ||
        required < poolFailedAt ||
        (r.metadataInPool &&
          (pointPool()!.metadataFreshReservation ?? -1) < r.freshSlots)
      ) {
        try {
          const pool = pointPool()!;
          await pool.ensure(
            required,
            r.metadataInPool ? r.freshSlots : undefined,
            poolCeiling
          );
          check();
          poolFailedAt = 0;
        } catch (error) {
          check();
          if (
            r.metadataInPool &&
            (pointPool()!.metadataFreshReservation ?? -1) < r.freshSlots
          )
            throw error;
          poolFailedAt = required;
          setRuntime('loadingTitle', String(error));
        }
      }
    }
    // Query frames grow only after the GPU requests room. Unknown in-flight
    // work is bounded by existing reservations, not allowance × path length.
    const needed = arenas.map((_, i) =>
      Math.max(
        pointPool()?.capacity ?? allocationRequest[i],
        changed ? bound[i] + growth : 0,
        1
      )
    );
    for (const [i, arena] of arenas.entries()) {
      if (allocationFailedAt[i] && needed[i] >= allocationFailedAt[i]) continue;
      try {
        await arena.ensure(needed[i]);
        check();
        allocationFailedAt[i] = 0;
      } catch (error) {
        check();
        allocationFailedAt[i] = needed[i];
        setRuntime('loadingTitle', String(error));
      }
    }
    // Shrink only after sustained excess and fully drained feedback. Both bank
    // high-water marks must fit: point IDs and deep handles stay immutable.
    const target = arenas.map((a, i) =>
      Math.max(
        needed[i],
        allocationPopulation[i] + growth,
        ...a.observations.map((o) =>
          Math.max(o.samples, Math.ceil(o.cells / 2))
        )
      )
    );
    if (arenas.some((a, i) => a.sampleReservation > target[i] * 4))
      allocationExcessFrames++;
    else allocationExcessFrames = 0;
    if (
      allocationExcessFrames >= 120 &&
      allocationOutstanding.size === 0 &&
      arenas.every((a) => a.observations.every((o) => o.serial > 0))
    ) {
      try {
        for (const [i, arena] of arenas.entries())
          await arena.repack(Math.ceil(target[i] * 1.5));
      } catch (error) {
        setRuntime('loadingTitle', String(error));
      }
      allocationExcessFrames = 0;
    }
    allocationRequest = [0, 0];
  };
  const rayProgram = (x: PipelineBuilder, poolReadOnly = false) => {
    const r = secondaryCache.rayLayout()!;
    const vertices = rayObservationLayout(
      rayLightingDepth(store),
      usesSharedGI(store),
      usesDirectionalPBR(store)
    ).vertices;
    const options = visibilityOptions(store, true);
    return `${computeShader(x, false, true, poolReadOnly)}${usesSharedGI(store) && graphResidual() ? residualBinding(x) + residualPatchWGSL : ''}${rayPriorities!.shader}${rayPriorities!.bindings(x)}
      ${completeJobIntegratorWGSL({ bounces: rayLightingDepth(store), progressive: usesSharedGI(store), lightCount: sceneGPU.lightCount, emitterCount: sceneGPU.emitterCount, environment: store.skybox === SkyboxType.Exr && !!skybox(), skybox: store.skybox, visibilityMode: options[1], coherent: usesSharedGI(store) && store.gi.coherentSampling, physicalDirectional: true, diffuse: !usesDirectionalPBR(store) })}
      ${rayCacheWGSL(store, r.capacity, vertices, r.native, sceneGPU.emitterCount, r.classifiedPresentation, r.singleDisplay, !!graphResidual())}
      ${
        pointPool()
          ? ''
          : `@compute @workgroup_size(1) fn waveCheckAllocation(){
        let growth=min(${r.capacity}u,rayDispatch.remaining)*${vertices}u;
        let primaryRequired=atomicLoad(&currentHistory.allocation[14])+growth;
        let auxiliaryRequired=atomicLoad(&rescueCurrent.allocation[14])+growth;
        let primaryLimit=min(primaryRequired,${sparsePrimary()!.layout.cells * sparsePrimary()!.layout.capacity}u);
        let auxiliaryLimit=min(auxiliaryRequired,${secondaryCache.allocationArena()!.layout.cells * secondaryCache.allocationArena()!.layout.capacity}u);
        let allowed=atomicLoad(&currentHistory.allocation[15])>=primaryLimit&&atomicLoad(&rescueCurrent.allocation[15])>=auxiliaryLimit;
        rayDispatch.allocationAllowed=select(0u,1u,allowed);
        if !allowed{atomicMax(&rayDispatch.primaryRequired,primaryRequired);atomicMax(&rayDispatch.auxiliaryRequired,auxiliaryRequired);}
      }`
      }`;
  };
  const prepareRays = async (check = () => {}, signal?: AbortSignal) => {
    check();
    const pathCapacity = raySchedulerActive(store) ? pathSlots() : 0;
    if (
      pathJobs &&
      (pathJobs.capacity !== pathCapacity ||
        pathJobs.words !== cacheRecordWords(store) ||
        pathJobs.residuals !== !!graphResidual())
    ) {
      pathJobs.dispose();
      pathJobs = undefined;
    }
    if (!raySchedulerActive(store)) {
      rayJobs?.dispose();
      rayJobs = undefined;
      rayPriorities?.dispose();
      rayPriorities = undefined;
      rayJobsKey = rayPriorityKey = '';
      rayExtraPipelines.clear();
      setRuntime('rays', 'active', false);
      return;
    }
    const r = secondaryCache.rayLayout()!;
    const pixels = runtime.view[0] * runtime.view[1];
    const layout = rayObservationLayout(
      rayLightingDepth(store),
      usesSharedGI(store),
      usesDirectionalPBR(store)
    );
    const key = JSON.stringify([
      pixels,
      r.refinement,
      usesDirectionalPBR(store),
      r.cells,
      store.gBuffer.samples,
      store.gBuffer.policy,
    ]);
    if (key !== rayPriorityKey) {
      const previous = rayPriorities;
      rayPriorities = createRayPriorities(
        gpu,
        {
          pixels,
          refinement: r.refinement,
          pointRefinement: usesDirectionalPBR(store),
          discovery: r.cells,
          samples: store.gBuffer.samples,
        },
        (x) => {
          return `${computeShader(x, false, true, usesDirectionalPBR(store) && !usesSharedGI(store))}${rayCacheWGSL(store, r.capacity, layout.vertices, r.native, sceneGPU.emitterCount, r.classifiedPresentation, r.singleDisplay)}`;
        }
      );
      if (previous && rayPriorityKey.split(',')[0] === key.split(',')[0]) {
        const copy = device.createCommandEncoder();
        copy.copyBufferToBuffer(
          previous.buffer,
          previous.layout.controlWord * 4,
          rayPriorities.buffer,
          rayPriorities.layout.controlWord * 4,
          (4 + pixels) * 4
        );
        device.queue.submit([copy.finish()]);
      }
      previous?.dispose();
      rayPriorityKey = key;
      setRayResourceVersion((v) => v + 1);
    }
    const jobOptions = {
      bounces: rayLightingDepth(store),
      progressive: usesSharedGI(store),
      lightCount: sceneGPU.lightCount,
      emitterCount: sceneGPU.emitterCount,
      environment: store.skybox === SkyboxType.Exr && !!skybox(),
      skybox: store.skybox,
    };
    const maximumSteps = completeJobStepBound(jobOptions);
    const queueKey = JSON.stringify([r.capacity, layout.words, maximumSteps]);
    if (queueKey !== rayJobsKey) {
      const previous = rayJobs;
      rayJobs = createRayJobs(gpu, {
        capacity: r.capacity,
        payloadWords: layout.words,
        payloadType: 'WaveObservation',
        maximumSteps,
        allocationGuard: !pointPool(),
        shader: (x) =>
          rayProgram(x, usesDirectionalPBR(store) && !usesSharedGI(store)),
      });
      if (previous) {
        // Only the sampling serial and counters persist. There is no per-job
        // payload to migrate when the completed-result batch changes size.
        const copy = device.createCommandEncoder();
        copy.copyBufferToBuffer(previous.control, 0, rayJobs.control, 0, 128);
        device.queue.submit([copy.finish()]);
      }
      previous?.dispose();
      rayJobsKey = queueKey;
    }
    const bindingKey = JSON.stringify([
      {
        ...store,
        debugVisibility: undefined,
        debugVisibilityLocal: undefined,
        rayBudget: undefined,
        performanceBudget: undefined,
        pathCache: undefined,
        pixelRenderProbability: undefined,
        gi: store.gi,
      },
      Array.from(runtime.view),
      [
        geometryBuffer(),
        prevGeometryBuffer(),
        ...secondaryCache.rayBindingResources(),
        graphResidual(),
        ...geometryMaps.bindingResources(),
        ...additionalViewMaps.bindingResources(),
      ].map((b) => {
        if (!b) return 0;
        let id = rayBufferIds.get(b);
        if (!id) {
          id = ++rayBufferId;
          rayBufferIds.set(b, id);
        }
        return id;
      }),
      rayResourceVersion(),
    ]);
    const previousTitle = runtime.loadingTitle;
    let compileTitle: string | undefined;
    const reportCompile = (entry: string) => {
      check();
      compileTitle = `Preparing ray scheduler: ${entry}…`;
      setRuntime('loadingTitle', compileTitle);
    };
    try {
      await rayPriorities.prepare(bindingKey, reportCompile, signal);
      check();
      await rayJobs!.prepare(bindingKey, reportCompile, signal);
      if (pathCapacity) {
        check();
        pathJobs ??= createPathJobs(
          gpu,
          pathCapacity,
          (x) => computeShader(x, false, true) + residualBinding(x, true),
          cacheRecordWords(store),
          store.pathCache.clustering,
          store.pathCache.clusterCapacity,
          !!graphResidual()
        );
        pathJobs.setClusterCapacity(
          store.pathCache.clustering ? store.pathCache.clusterCapacity : 0
        );
        await pathJobs.prepare(bindingKey, reportCompile, signal);
      }
      check();
      if (rayExtraVariants.has(bindingKey)) {
        rayExtraPipelines.clear();
        for (const [entry, p] of rayExtraVariants.get(bindingKey)!)
          rayExtraPipelines.set(entry, p);
        setRuntime('rays', 'active', true);
        return;
      }
      for (const entryPoint of [
        ...(usesDirectionalPBR(store) &&
        store.gBuffer.policy !== SampleRetention.KeepFirst
          ? [
              'rayPreparePressure',
              'rayCountPressure',
              'rayReleasePressure',
              'rayReleaseSurplus',
            ]
          : []),
        'rayAccumulateFresh',
        'rayComposeFresh',
      ]) {
        check();
        rayExtraPipelines.set(
          entryPoint,
          await gpu.computePipelineAsync(
            {
              shader: (x) =>
                rayProgram(x) +
                (entryPoint === 'rayPreparePressure'
                  ? x.bindVarBuffer(
                      'uniform',
                      'pressureBudget:vec4u',
                      rayJobs!.parameters
                    )
                  : ''),
              entryPoint,
            },
            rayExtraPipelines.get(entryPoint)?.pipeline,
            () => reportCompile(entryPoint),
            signal
          )
        );
      }
      rayExtraVariants.set(bindingKey, new Map(rayExtraPipelines));
      if (rayExtraVariants.size > 4)
        rayExtraVariants.delete(rayExtraVariants.keys().next().value);
      setRuntime('rays', 'active', true);
    } finally {
      if (compileTitle && runtime.loadingTitle === compileTitle)
        setRuntime('loadingTitle', previousTitle);
    }
  };
  const dispatchRayExtra = (
    encoder: GPUCommandEncoder,
    entry: string,
    count: number | { buffer: GPUBuffer; offset: number }
  ) => {
    const p = rayExtraPipelines.get(entry)!;
    const indirect =
      typeof count !== 'number'
        ? prepareCacheIndirect(encoder, count)
        : undefined;
    const pass = encoder.beginComputePass({ label: entry });
    pass.setPipeline(p.pipeline);
    p.bindGroups.forEach((g, i) => pass.setBindGroup(i, g));
    if (typeof count !== 'number') {
      pass.dispatchWorkgroupsIndirect(indirect!, 0);
      pass.end();
      return;
    }
    const groups = Math.ceil(count / 64);
    const maximum = Math.min(
      256,
      device.limits.maxComputeWorkgroupsPerDimension
    );
    pass.dispatchWorkgroups(
      Math.min(groups, maximum),
      Math.ceil(groups / maximum)
    );
    pass.end();
  };
  const rayPresentationGeometry = (x: PipelineBuilder) => {
    rayResourceVersion();
    const p = rayPriorities;
    if (!p)
      return 'fn rayPresentedSample(pixel:u32)->HistorySample{var s:HistorySample;return s;}';
    return `${x.bindVarBuffer('read-only-storage', 'rayPresentedWords:array<u32>', p.buffer)}
      fn rayPresentedSample(pixel:u32)->HistorySample{
        var s:HistorySample;let at=${p.layout.outputWord}u+pixel*10u;
        if rayPresentedWords[at+3u]==0u||rayPresentedWords[at+9u]==0u{return s;}
        s.position=bitcast<vec3f>(vec3u(rayPresentedWords[at+4u],rayPresentedWords[at+5u],rayPresentedWords[at+6u]));
        s.faceIdx=rayPresentedWords[at+7u];let identity=rayPresentedWords[at+8u];s.objectIdx=select(identity&0x7fffffffu,MISS_OBJECT,identity==MISS_OBJECT);s.frontFace=identity>>31u;s.birth=1u;s.weight=1.;return s;
      }`;
  };
  onCleanup(() => {
    pathJobs?.dispose();
    rayJobs?.dispose();
    rayPriorities?.dispose();
    rayFeedback.forEach((f) => f.buffer?.destroy());
  });
  const prepareTracingPipeline = async (
    check = () => {},
    signal?: AbortSignal
  ) => {
    check();
    const previousTitle = runtime.loadingTitle;
    let preparing = false;
    const title = 'Preparing tracing shader…';
    try {
      await computePipeline.prepare(() => {
        check();
        preparing = true;
        state.setRuntime('loadingTitle', title);
      }, signal);
      check();
    } finally {
      if (preparing && runtime.loadingTitle === title)
        state.setRuntime('loadingTitle', previousTitle);
    }
  };
  const rescuePipelines = new Map<
    string,
    ReturnType<GPUContext['computePipeline']>
  >();
  const rescueBindingVariants = new Map<string, typeof rescuePipelines>();
  const gradientVisiblePeelOnly = () =>
    singleDisplay(store) ||
    (!store.bloom.enabled && store.blitView === BlitView.Image);
  // Presentation never admits observations. Make this a shader constant so
  // native compilers can remove retention-only code before optimizing gathers.
  const rescueShader = (entry: string) => (x: PipelineBuilder) => {
    if (entry === 'cacheFillGradientGaps') {
      const output = controlInput().texture;
      const rawOutput = output === imageTextureArray();
      return (
        computeShader(x, false, true) +
        (rawOutput
          ? ''
          : x.bindStorageTexture(
              'gradientOutput',
              'write-only',
              output,
              true
            )) +
        `fn gradientPixelHasObservation(pixel:u32,depth:u32)->bool{return atomicLoad(&rescueInput.inverse[pixel+depth*viewport.x*viewport.y])!=CACHE_NONE;}` +
        gradientReconstructionShader(
          !rawOutput,
          gradientVisiblePeelOnly()
            ? {
                firstLayer: singleDisplay(store) ? 0 : store.depthLayer,
                layerCount: store.gBuffer.layers,
                singleDisplay: singleDisplay(store),
              }
            : undefined
        )
      );
    }
    return computeShader(
      x,
      entry === 'rescueCompose' ||
        entry === 'rescueComposeClassified' ||
        entry === 'rescueGatherPixel',
      false,
      usesDirectionalPBR(store) &&
        !usesSharedGI(store) &&
        (entry === 'rescueComposeClassified' ||
          entry === 'rescuePresentationScatter'),
      // Diffuse classification only samples base color for alpha rejection.
      // Directional PBR paths can also need the material at the target.
      (entry === 'rescueClassifyCoverage' ||
        entry === 'rescueTraceCoverage' ||
        entry === 'rescueCompactCoverage') &&
        !usesDirectionalPBR(store) &&
        sceneGPU.rasterTextures.length
        ? sceneGPU.rasterTextures
        : sceneGPU.materialTextures
    );
  };
  const prepareCachePipelines = async (
    check = () => {},
    signal?: AbortSignal
  ) => {
    check();
    if (!secondaryEnabled()) return;
    const scheduled = raySchedulerActive(store);
    const pipelineSettings = {
      ...store,
      performanceBudget: undefined,
      debugVisibility: undefined,
      debugVisibilityLocal: undefined,
      reconstructionOptions: {
        ...store.reconstructionOptions,
        // Presentation sampling is read from the existing frame uniform.
        stochasticGather: undefined,
        gatherStopProbability: undefined,
      },
    };
    const key = JSON.stringify([
      scheduled
        ? {
            ...pipelineSettings,
            rayBudget: true,
            pixelRenderProbability: undefined,
            gi: store.gi,
          }
        : pipelineSettings,
      runtime.view,
      secondaryCache.pipelineLayoutKey(),
    ]);
    const bindingsKey = JSON.stringify([
      key,
      [
        geometryBuffer(),
        prevGeometryBuffer(),
        ...secondaryCache.rayBindingResources(),
        graphResidual(),
        ...geometryMaps.bindingResources(),
        ...additionalViewMaps.bindingResources(),
        ...(store.reconstructionOptions.uvGradientFill
          ? [controlInput().texture]
          : []),
      ].map((b) => {
        if (!b) return 0;
        let id = rayBufferIds.get(b);
        if (!id) {
          id = ++rayBufferId;
          rayBufferIds.set(b, id);
        }
        return id;
      }),
    ]);
    const cached = rescueBindingVariants.get(bindingsKey);
    if (cached) {
      rescuePipelines.clear();
      for (const [entry, p] of cached) rescuePipelines.set(entry, p);
      return;
    }
    const previousTitle = runtime.loadingTitle;
    const entries = secondaryCache.entryPoints();
    let title: string | undefined;
    try {
      for (const [index, entryPoint] of entries.entries()) {
        check();
        if (disposed) return;
        const diagnostics =
          import.meta.env.DEV &&
          new URLSearchParams(location.search).has('gpu-stages');
        let compiling = false;
        const next = await gpu.computePipelineAsync(
          { shader: rescueShader(entryPoint), entryPoint },
          rescuePipelines.get(entryPoint)?.pipeline,
          () => {
            compiling = true;
            title = `Preparing cache shaders (${index + 1}/${entries.length})…`;
            state.setRuntime('loadingTitle', title);
            if (diagnostics) console.log('[capture] Compiling ' + entryPoint);
          },
          signal
        );
        check();
        if (diagnostics && compiling)
          console.log('[capture] Compiled ' + entryPoint);
        rescuePipelines.set(entryPoint, next);
      }
      check();
      rescueBindingVariants.set(bindingsKey, new Map(rescuePipelines));
      if (rescueBindingVariants.size > 4)
        rescueBindingVariants.delete(rescueBindingVariants.keys().next().value);
    } finally {
      if (runtime.loadingTitle === title)
        state.setRuntime('loadingTitle', previousTitle);
    }
  };
  let cacheIndirectArguments: GPUBuffer | undefined;
  onCleanup(() => cacheIndirectArguments?.destroy());
  function prepareCacheIndirect(
    encoder: GPUCommandEncoder,
    source: { buffer: GPUBuffer; offset: number }
  ) {
    cacheIndirectArguments ??= gpu.tagResource(
      device.createBuffer({
        label: 'Cache indirect dispatch arguments',
        size: 16,
        usage: GPUBufferUsage.INDIRECT | GPUBufferUsage.COPY_DST,
      }),
      'multiview'
    );
    encoder.copyBufferToBuffer(
      source.buffer,
      source.offset,
      cacheIndirectArguments,
      0,
      12
    );
    return cacheIndirectArguments;
  }
  createEffect(() => {
    if (!secondaryEnabled()) {
      cacheIndirectArguments?.destroy();
      cacheIndirectArguments = undefined;
    }
  });
  const dispatchRescue = (
    entryPoint: string,
    encoder: GPUCommandEncoder,
    groups: number | { buffer: GPUBuffer; offset: number },
    label = entryPoint
  ) => {
    if (!groups) return;
    const endBindings = gpu.profiling.scope('cache.pipelineBindings');
    const next = rescuePipelines.get(entryPoint);
    if (!next) throw Error('Unprepared cache pass: ' + entryPoint);
    endBindings();
    if (typeof groups !== 'number') {
      prepareCacheIndirect(encoder, groups);
    }
    computePass(encoder, { label }, (pass) => {
      pass.setPipeline(next.pipeline);
      pass.setBindGroup(0, next.bindGroups[0]);
      pass.setBindGroup(1, next.bindGroups[1], [0]);
      if (typeof groups === 'number') {
        const x = Math.min(
          groups,
          Math.min(256, device.limits.maxComputeWorkgroupsPerDimension)
        );
        pass.dispatchWorkgroups(x, Math.ceil(groups / x));
      } else pass.dispatchWorkgroupsIndirect(cacheIndirectArguments!, 0);
    });
  };
  type ComputeStage = {
    pipeline: GPUComputePipeline;
    bindGroups: GPUBindGroup[];
  };
  function trueMotionShader(x: PipelineBuilder) {
    return motionTracingShader(
      store,
      {
        textures: sceneGPU.materialTextures.length,
        materials: sceneGPU.materialCount,
        lights: sceneGPU.lightCount,
        emitterOffset: sceneGPU.emitterOffset,
        emitters: sceneGPU.emitterCount,
      },
      {
        bindings: `
      ${x.bindVarBuffer('read-only-storage', 'faces:array<Face>', facesBuffer)}
      ${x.bindVarBuffer('read-only-storage', 'normals:array<vec3f>', normalsBuffer)}
      ${x.bindVarBuffer('read-only-storage', 'uvs:array<vec2f>', uvsBuffer)}
      ${x.bindVarBuffer('read-only-storage', 'materials:array<Material>', materialsBuffer)}
      ${x.bindVarBuffer('read-only-storage', 'models:array<Model>', modelsBuffer)}
      ${x.bindVarBuffer('read-only-storage', 'bvh:array<BoundingVolume>', bvhBuffer)}
      ${x.bindVarBuffer('read-only-storage', 'bvhFaces:array<u32>', bvhFacesBuffer)}
      ${sceneGPU.materialTextures.map((texture, i) => x.bindTexture(i ? 'materialTextures' + i : 'materialTextures', 'float', texture, true)).join('\n')}
      ${x.bindSampler('materialSampler', 'filtering', materialSampler)}
      ${x.bindSampler('textureSampler', 'non-filtering', textureSampler)}
      ${visibilityCache.bindings(x)}
      ${lightingParameters.bindings(x)}
      `,
        traversal: bvh(
          sceneGPU.tlasOffset,
          sceneGPU.meshStackDepth,
          sceneGPU.instanceStackDepth
        ),
        scene: scene(),
        skybox: skyboxModule(x),
        aperture: aperture.sampling(x),
        environment: store.skybox === SkyboxType.Exr && !!skybox(),
        runtimeParameters: true,
      }
    );
  }

  // Geometry/reference reconstruction needs no sample-history writes, sampling
  // tables or aperture CDF. The base layout fits 10-storage-buffer adapters;
  // rescue presentation adds two read-only bindings on its 16-binding adapters.
  const reconstructionReferenceShader = (
    x: PipelineBuilder,
    reference = false
  ) => `
    ${structs}
    ${
      reference
        ? pointPool()!.shader(x)
        : `
    ${historyTypes(true)}
    ${x.bindVarBuffer('read-only-storage', 'currentHistory:SampleHistory', geometryBuffer())}
    ${sampleHistoryAccessors(x, store.camera.circleOfConfusion > 0, false, store.gBuffer.policy === SampleRetention.UniformReservoir).replaceAll('previousHistory', 'currentHistory')}
      ${secondaryEnabled() ? secondaryCache.presentationGeometry(x, raySchedulerActive(store) ? rayPresentationGeometry : undefined) : ''}
    ${geometryMaps.shader(x)}`
    }
    ${x.bindVarBuffer('uniform', 'viewInvMatrix:mat4x4f', viewInvBuffer)}
    ${x.bindVarBuffer('uniform', 'viewMatrix:mat4x4f', viewBuffer)}
    ${x.bindVarBuffer('read-only-storage', 'faces:array<Face>', facesBuffer)}
    ${x.bindVarBuffer('read-only-storage', 'normals:array<vec3f>', normalsBuffer)}
    ${x.bindVarBuffer('read-only-storage', 'uvs:array<vec2f>', uvsBuffer)}
    ${x.bindVarBuffer('read-only-storage', 'materials:array<Material>', materialsBuffer)}
    ${x.bindVarBuffer('read-only-storage', 'models:array<Model>', modelsBuffer)}
    ${x.bindVarBuffer('read-only-storage', 'bvh:array<BoundingVolume>', bvhBuffer)}
    ${x.bindVarBuffer('read-only-storage', 'bvhFaces:array<u32>', bvhFacesBuffer)}
    ${sceneGPU.materialTextures.map((texture, i) => x.bindTexture(i ? 'materialTextures' + i : 'materialTextures', 'float', texture, true)).join('\n')}
    ${x.bindSampler('materialSampler', 'filtering', materialSampler)}
    ${x.bindSampler('textureSampler', 'non-filtering', textureSampler)}
    ${x.bindVarBuffer('uniform', 'seed:u32', seedUniformBuffer)}
    ${visibilityCache.bindings(x)}
    ${lightingParameters.bindings(x)}
    const viewport=vec2u(${runtime.view[0]},${runtime.view[1]});const viewportf=vec2f(viewport);const jitter=vec2f(0);
    var<private> counter:u32;var<private> layer:u32;
    ${skyboxModule(x)}
    ${tonemapping}
    ${rng}
    ${intervals}
    ${bvh(sceneGPU.tlasOffset, sceneGPU.meshStackDepth, sceneGPU.instanceStackDepth)}
    ${rayIntersect}
    ${scene()}
    ${face(store, true)}
    ${materialModule(sceneGPU.materialTextures.length, false, sceneGPU.hasMaterialTextures)}
    ${lightingWGSL(sceneGPU.materialCount, sceneGPU.lightCount, sceneGPU.emitterOffset, sceneGPU.emitterCount, false, reference ? MeshLightSampling.Area : effectiveMeshSampling(store), ...(reference ? ([1, VisibilityMode.Off] as const) : visibilityOptions(store, true)))}
    ${aperture.sampling(x)}
    ${raygen(store, false, true)}
    ${utils}
    ${
      reference
        ? ''
        : `struct ReconstructionReferenceFrame{counter:u32,motion:u32,offset:vec2u}
    ${x.bindGroup()}
    ${x.bindVarBuffer('uniform', 'frame:ReconstructionReferenceFrame', frameTiles().buffer, { size: 16, dynamic: true })}`
    }
  `;
  const referenceTracing = (x: PipelineBuilder) =>
    reconstructionReferenceShader(x, true) +
    residualTracer(store, cacheRecordWords(store)) +
    pathtracing(
      { ...store, gi: { ...store.gi, enabled: false } },
      sceneGPU.emitterCount,
      store.skybox === SkyboxType.Exr && !!skybox(),
      true,
      store.residuals.bounces
    );
  const patchProbes = createMemo(() =>
    graphResidual()
      ? gpu.computePipeline({
          entryPoint: 'probePatches',
          shader: (x) =>
            referenceTracing(x) +
            residualBinding(x, true) +
            (budgetMeter()?.meter.bind(x) ?? '') +
            patchResidualShader(
              cacheRecordWords(store),
              store.residuals.graphPercent,
              !!budgetMeter()
            ),
        })
      : undefined
  );
  const imageProbes = createMemo(() => {
    const image = imageResidual();
    if (!image) return;
    const control = controlInput();
    return gpu.computePipeline({
      entryPoint: 'probeImage',
      shader: (x) =>
        referenceTracing(x) +
        residualMomentsWGSL +
        (budgetMeter()?.meter.bind(x) ?? '') +
        secondaryCache.presentedPointBinding(x) +
        x.bindVarBuffer(
          'storage',
          'pixelResidual:array<Residual>',
          image.stats
        ) +
        x.bindStorageTexture(
          'controlImage',
          'read-only',
          control.texture,
          true
        ) +
        x.bindStorageTexture(
          'correctedImage',
          'write-only',
          image.output,
          true
        ) +
        imageResidualShader(
          store,
          control.normalized,
          secondaryCache.presentedPointOffset(),
          !!budgetMeter()
        ),
    });
  });
  function probe(
    encoder: GPUCommandEncoder,
    p: ComputeStage,
    label: string,
    x: number,
    y: number
  ) {
    computePass(encoder, { label }, (pass) => {
      pass.setPipeline(p.pipeline);
      p.bindGroups.forEach((g, i) => pass.setBindGroup(i, g));
      pass.dispatchWorkgroups(x, y);
    });
  }
  const anchorPipeline = createMemo<ComputeStage | undefined>((previous) => {
    if (
      !store.reconstructionOptions.fillHoles &&
      !emaNeedsGeometry(store.reconstructionOptions)
    )
      return undefined;
    return gpu.computePipeline(
      {
        shader: (x) => `
      ${reconstructionReferenceShader(x)}
      ${reconstructionTypes}
      ${x.bindVarBuffer('storage', 'anchorRecords:array<ReconstructionPixel>', reconstructionData().buffers[historyIndex()])}
      const anchorNear=f32(${store.camera.near});const anchorFar=f32(${store.camera.far});
      ${singleDisplay(store) ? displayPeelWGSL(store.gBuffer.layers) : ''}
      ${anchorShader(store.reconstructionOptions, usesSharedGI(store), secondaryEnabled(), geometryMaps.active(), singleDisplay(store))}
    `,
        entryPoint: 'reconstructionAnchors',
      },
      previous?.pipeline
    );
  });
  const gradientPipeline = createMemo<ComputeStage | undefined>((previous) => {
    if (store.reconstruction !== ReconstructionFilter.ASVGF) return undefined;
    return gpu.computePipeline(
      {
        shader: (x) => `
      ${computeShader(x)}
      ${x.bindStorageTexture('previousProbes', 'read-only', reconstructionData().probes[prevHistoryIndex()], true)}
      ${x.bindStorageTexture('currentProbes', 'write-only', reconstructionData().probes[historyIndex()], true)}
      ${reconstructionTypes}
      ${pathtracing({ ...store, gi: { ...store.gi, enabled: false } }, sceneGPU.emitterCount, store.skybox === SkyboxType.Exr && !!skybox(), true).replace('fn tracePath(', 'fn traceReconstructionPath(')}
      ${gradientShader(store.camera.circleOfConfusion > 0, store.reconstructionOptions)}

    `,
        entryPoint: 'reconstructionGradient',
      },
      previous?.pipeline
    );
  });
  const diffusePipeline = createMemo<ComputeStage | undefined>((previous) => {
    if (!diffuseActive()) return undefined;
    return gpu.computePipeline(
      {
        shader: (x) => `
      ${reconstructionReferenceShader(x)}
      ${x.bindVarBuffer('read-only-storage', 'previousDiffuseGuides:array<DiffuseGuide>', reconstructionData().diffuseGuides[prevHistoryIndex()])}
      ${x.bindVarBuffer('storage', 'currentDiffuseGuides:array<DiffuseGuide>', reconstructionData().diffuseGuides[historyIndex()])}
      ${x.bindStorageTexture('directSignal', 'write-only', reconstructionData().signals[0], true)}
      ${x.bindStorageTexture('indirectSignal', 'write-only', reconstructionData().signals[1], true)}

      ${singleDisplay(store) ? x.bindStorageTexture('presentedSignal', 'read-only', imageTextureArray(), true) : ''}
      ${diffusePrepareShader(store, store.skybox === SkyboxType.Exr && !!skybox(), true, singleDisplay(store))}
    `,
        entryPoint: 'prepareDiffuse',
      },
      previous?.pipeline
    );
  });
  const reconstructionShader = (x: PipelineBuilder, low = false) => `
      ${structs}
      ${historyTypes(true)}
      ${x.bindVarBuffer('read-only-storage', 'currentHistory:SampleHistory', geometryBuffer())}
      ${x.bindVarBuffer('read-only-storage', 'previousHistory:SampleHistory', prevGeometryBuffer())}
      ${sampleHistoryAccessors(x, store.camera.circleOfConfusion > 0, false, store.gBuffer.policy === SampleRetention.UniformReservoir)}
      ${secondaryEnabled() ? secondaryCache.presentationGeometry(x, singleDisplay(store) ? rayPresentationGeometry : undefined) : ''}
      ${x.bindVarBuffer('read-only-storage', 'faces:array<Face>', facesBuffer)}
      ${x.bindVarBuffer('read-only-storage', 'models:array<Model>', modelsBuffer)}
      ${standaloneDomain() ? '' : x.bindVarBuffer('read-only-storage', 'previousReconstruction:array<ReconstructionPixel>', low ? reconstructionData().indirectBuffers[prevHistoryIndex()] : reconstructionData().buffers[prevHistoryIndex()])}
      ${standaloneDomain() ? '' : x.bindVarBuffer('storage', 'currentReconstruction:array<ReconstructionPixel>', low ? reconstructionData().indirectBuffers[historyIndex()] : reconstructionData().buffers[historyIndex()])}
      ${x.bindStorageTexture('rawImage', 'read-only', diffuseActive() ? reconstructionData().signals[low ? 1 : 0] : imageTextureArray(), true)}
      ${x.bindStorageTexture('outputImage', 'write-only', low ? reconstructionData().indirectImages[0] : reconstructionData().images[0], true)}
      ${!low && store.reconstruction === ReconstructionFilter.ASVGF ? x.bindStorageTexture('probes', 'read-only', reconstructionData().probes[historyIndex()], true) : ''}
      ${x.bindVarBuffer('uniform', 'viewMatrix:mat4x4f', viewBuffer)}
      ${x.bindVarBuffer('uniform', 'previousViewInvMatrix:mat4x4f', previousViewInvBuffer)}
      ${x.bindVarBuffer('uniform', 'viewInvMatrix:mat4x4f', viewInvBuffer)}
      struct ReconstructionFrame {counter:u32,motion:u32,offset:vec2u}
      ${x.bindVarBuffer('uniform', 'frame:ReconstructionFrame', frameTiles().buffer, { size: 16 })}
      const viewport=vec2u(${runtime.view[0]},${runtime.view[1]});
      const viewportf=vec2f(viewport);const jitter=vec2f(0);
      ${reproject(store)}
      ${low ? x.bindVarBuffer('read-only-storage', 'geometryAnchors:array<ReconstructionPixel>', reconstructionData().buffers[historyIndex()]) : ''}
      ${diffuseActive() && !low ? x.bindVarBuffer('read-only-storage', 'diffuseGuides:array<DiffuseGuide>', reconstructionData().diffuseGuides[historyIndex()]) + '\n' + diffuseTypes : ''}
      ${gradientDomain() && !low ? x.bindVarBuffer('storage', 'domainField:array<vec4u>', reconstructionData().domain[0]) + domainEdgeShader(store.reconstructionOptions, cacheRecordWords(store), secondaryEnabled() && raySchedulerActive(store) ? secondaryCache.presentedPointOffset() : undefined) : ''}
      ${temporalShader(low ? ReconstructionFilter.SVGF : store.reconstruction, !usesSharedGI(store) && !diffuseActive() && !secondaryEnabled(), store.reconstructionOptions.fillHoles || emaNeedsGeometry(store.reconstructionOptions), store.reconstructionOptions, usesSharedGI(store) ? (diffuseActive() && !low ? 'directGI' : 'gi') : 'mc', low ? 'geometryAnchors' : 'currentReconstruction', diffuseActive() && !low, secondaryEnabled(), !standaloneDomain())}
    `;
  const reconstructionPipeline = createMemo<ComputeStage | undefined>(
    (previous) => {
      if (
        store.reconstruction === ReconstructionFilter.None &&
        !store.reconstructionOptions.fillHoles &&
        !store.reconstructionOptions.emaEnabled
      )
        return undefined;
      return gpu.computePipeline(
        { shader: (x) => reconstructionShader(x) },
        previous?.pipeline
      );
    }
  );
  const indirectPipeline = createMemo<ComputeStage | undefined>((previous) =>
    diffuseActive()
      ? gpu.computePipeline(
          { shader: (x) => reconstructionShader(x, true) },
          previous?.pipeline
        )
      : undefined
  );
  const spatialPipelines = createMemo<ComputeStage[]>((previous) => {
    if (
      store.reconstruction === ReconstructionFilter.None &&
      !store.reconstructionOptions.fillHoles &&
      !store.reconstructionOptions.emaEnabled
    )
      return [];
    type Pass = {
      kind: 'direct' | 'indirect' | 'compose' | 'ema' | 'hole';
      input: number;
      output: number;
      step: number;
    };
    const passes: Pass[] = [];
    const directSteps = reconstructionSteps(
      store.reconstruction,
      store.reconstructionOptions
    );
    directSteps.forEach((step, i) =>
      passes.push({ kind: 'direct', input: i % 2, output: (i + 1) % 2, step })
    );
    let cursor = directSteps.length % 2;
    const indirectSteps = Array.from(
      { length: store.reconstructionOptions.indirectIterations },
      (_, i) =>
        store.reconstructionOptions.indirectFirstStep *
        store.reconstructionOptions.indirectStepScale ** i
    );
    if (diffuseActive()) {
      indirectSteps.forEach((step, i) =>
        passes.push({
          kind: 'indirect',
          input: i % 2,
          output: (i + 1) % 2,
          step,
        })
      );
      passes.push({
        kind: 'compose',
        input: cursor,
        output: 1 - cursor,
        step: indirectSteps.length % 2,
      });
      cursor = 1 - cursor;
    }
    if (store.reconstructionOptions.emaEnabled) {
      passes.push({ kind: 'ema', input: cursor, output: 1 - cursor, step: 1 });
      cursor = 1 - cursor;
    }
    holeFillingSteps(store.reconstructionOptions).forEach((step) => {
      passes.push({ kind: 'hole', input: cursor, output: 1 - cursor, step });
      cursor = 1 - cursor;
    });
    return passes.map(({ kind, input, output, step }, i) =>
      gpu.computePipeline(
        {
          shader: (x) => {
            if (kind === 'compose')
              return `
        ${x.bindStorageTexture('directImage', 'read-only', reconstructionData().images[input], true)}
        ${x.bindStorageTexture('indirectImage', 'read-only', reconstructionData().indirectImages[step], true)}
        ${x.bindStorageTexture('outputImage', 'write-only', reconstructionData().images[output], true)}
        ${x.bindVarBuffer('read-only-storage', 'guides:array<DiffuseGuide>', reconstructionData().diffuseGuides[historyIndex()])}
        ${diffuseComposeShader}
      `;
            if (kind === 'direct' && gradientDomain())
              return `
              ${x.bindStorageTexture('inputImage', 'read-only', reconstructionData().images[input], true)}
              ${x.bindStorageTexture('outputImage', 'write-only', reconstructionData().images[output], true)}
              ${x.bindStorageTexture('rawImage', 'read-only', imageTextureArray(), true)}
              ${x.bindVarBuffer('read-only-storage', 'domainField:array<vec4u>', reconstructionData().domain[0])}
              ${poissonShader(store.reconstructionOptions.poissonScreen)}
            `;
            const low = kind === 'indirect',
              hole = kind === 'hole';
            return `
        ${x.bindStorageTexture('inputImage', 'read-only', (low ? reconstructionData().indirectImages : reconstructionData().images)[input], true)}
        ${x.bindStorageTexture('outputImage', 'write-only', (low ? reconstructionData().indirectImages : reconstructionData().images)[output], true)}
        ${
          kind === 'ema'
            ? `
          ${x.bindStorageTexture('previousEMA', 'read-only', reconstructionData().ema[prevHistoryIndex()], true)}
          ${x.bindStorageTexture('currentEMA', 'write-only', reconstructionData().ema[historyIndex()], true)}
          struct EMAFrame{counter:u32,motion:u32,offset:vec2u,paused:u32,retainedOnly:u32,sampleOffset:u32,renderProbability:f32}
          ${x.bindVarBuffer('uniform', 'frame:EMAFrame', frameTiles().buffer, { size: 32 })}
          ${x.bindVarBuffer('read-only-storage', 'currentReconstruction:array<ReconstructionPixel>', reconstructionData().buffers[historyIndex()])}
          ${x.bindVarBuffer('read-only-storage', 'previousReconstruction:array<ReconstructionPixel>', reconstructionData().buffers[prevHistoryIndex()])}
          ${x.bindVarBuffer('uniform', 'viewMatrix:mat4x4f', viewBuffer)}
          ${x.bindVarBuffer('uniform', 'viewInvMatrix:mat4x4f', viewInvBuffer)}
          ${x.bindVarBuffer('uniform', 'previousViewInvMatrix:mat4x4f', previousViewInvBuffer)}
          struct HistorySample{position:vec3f,objectIdx:u32,lens:vec2f}
          const MISS_OBJECT=0xffffffffu;const viewport=vec2u(${runtime.view[0]},${runtime.view[1]});const viewportf=vec2f(viewport);const jitter=vec2f(0);
          ${reproject(store)}
          ${emaShader(store.reconstructionOptions.emaRate, store.reconstructionOptions)}
        `
            : `
          ${x.bindVarBuffer('read-only-storage', 'currentReconstruction:array<ReconstructionPixel>', (low ? reconstructionData().indirectBuffers : reconstructionData().buffers)[historyIndex()])}
          ${x.bindVarBuffer('uniform', 'filterView:mat4x4f', viewBuffer)}
          ${spatialShader(low || hole ? ReconstructionFilter.Atrous : store.reconstruction, step, { ...store.reconstructionOptions, fillHoles: hole, waveletRadius: hole ? store.reconstructionOptions.holeRadius : low ? store.reconstructionOptions.indirectRadius : store.reconstructionOptions.waveletRadius }, hole, low)}
        `
        }
      `;
          },
        },
        previous?.[i]?.pipeline
      )
    );
  });
  const { canTimestamp, querySet, submit } = getTimestampHandler((times) => {
    setRenderGPUTime(Number(times[1] - times[0]));
  });
  createEffect(() => {
    const { pipeline: debugBVHPipeline, bindGroups: debugBVHBindGroup } =
      renderPipeline({
        vertexShader: (x) => /* wgsl */ `
        ${structs}

        ${x.bindVarBuffer('read-only-storage', 'bvh: array<BoundingVolume>', bvhBuffer)}
        ${x.bindVarBuffer('uniform', 'viewProjMatrix: mat4x4f', viewProjBuffer)}

        const EDGES_PER_CUBE = 12u;

        @vertex
        fn main(
          @builtin(instance_index) instanceIndex: u32,
          @builtin(vertex_index) vertexIndex: u32
        ) -> @builtin(position) vec4f {
          let lineInstanceIdx = instanceIndex % EDGES_PER_CUBE;
          let aabbInstanceIdx = instanceIndex / EDGES_PER_CUBE + ${sceneGPU.tlasOffset}u;
          let a = bvh[aabbInstanceIdx];
          let aMin = a.min;
          let aMax = a.max;
          // let aMin = vec3f(0, 0, 0);
          // let aMax = vec3f(1, 1, 1);
          var pos: vec3f;
          let fVertexIndex = f32(vertexIndex);

            //      a7 _______________ a6
            //       / |             /|
            //      /  |            / |
            //  a4 /   |       a5  /  |
            //    /____|__________/   |
            //    |    |__________|___|
            //    |   / a3        |   / a2
            //    |  /            |  /
            //    | /             | /
            //    |/______________|/
            //    a0              a1

          let dx = aMax.x - aMin.x;
          let dy = aMax.y - aMin.y;
          let dz = aMax.z - aMin.z;

          let a0 = aMin;
          let a1 = vec3f(aMin.x + dx, aMin.y,      aMin.z     );
          let a2 = vec3f(aMin.x + dx, aMin.y,      aMin.z + dz);
          let a3 = vec3f(aMin.x,      aMin.y,      aMin.z + dz);
          let a4 = vec3f(aMin.x,      aMin.y + dy, aMin.z     );
          let a5 = vec3f(aMin.x + dx, aMin.y + dy, aMin.z     );
          let a6 = aMax;
          let a7 = vec3f(aMin.x,      aMin.y + dy, aMin.z + dz);

          if (lineInstanceIdx == 0) {
            pos = mix(a0, a1, fVertexIndex);
          } else if (lineInstanceIdx == 1) {
            pos = mix(a1, a2, fVertexIndex);
          } else if (lineInstanceIdx == 2) {
            pos = mix(a2, a3, fVertexIndex);
          } else if (lineInstanceIdx == 3) {
            pos = mix(a0, a3, fVertexIndex);
          } else if (lineInstanceIdx == 4) {
            pos = mix(a0, a4, fVertexIndex);
          } else if (lineInstanceIdx == 5) {
            pos = mix(a1, a5, fVertexIndex);
          } else if (lineInstanceIdx == 6) {
            pos = mix(a2, a6, fVertexIndex);
          } else if (lineInstanceIdx == 7) {
            pos = mix(a3, a7, fVertexIndex);
          } else if (lineInstanceIdx == 8) {
            pos = mix(a4, a5, fVertexIndex);
          } else if (lineInstanceIdx == 9) {
            pos = mix(a5, a6, fVertexIndex);
          } else if (lineInstanceIdx == 10) {
            pos = mix(a6, a7, fVertexIndex);
          } else if (lineInstanceIdx == 11) {
            pos = mix(a7, a4, fVertexIndex);
          }
          return viewProjMatrix * vec4(pos, 1);
        }
        `,
        fragmentShader: () => /* wgsl */ `
        @fragment
        fn main() -> @location(0) vec4f {
          return vec4f(0.01);
          // return vec4f(0.2);
          // return vec4f(1);
        }
      `,
        fragmentPresentationFormatTarget: {
          blend: {
            color: {
              operation: 'add',
              srcFactor: 'one',
              dstFactor: 'one-minus-src-alpha',
            },
            alpha: {
              operation: 'add',
              srcFactor: 'one',
              dstFactor: 'one-minus-src-alpha',
            },
          },
        },
        primitive: {
          topology: 'line-list',
        },
      });
    setDebugBVHRenderBundle(
      renderBundlePass({}, (renderPass) => {
        renderPass.setPipeline(debugBVHPipeline);
        debugBVHBindGroup.forEach((bindGroup, i) =>
          renderPass.setBindGroup(i, bindGroup)
        );
        renderPass.draw(2, (bvhCount - sceneGPU.tlasOffset) * 12);
      })
    );
  });
  let lastHistory: GeometryData | undefined;
  let lastVisibilityFrameKey = '';
  let bloomInvalid = true;
  async function renderFrame(
    now: number,
    capture = false,
    exposure?: MotionExposure
  ): Promise<CapturedFrame | void> {
    return gpu.profiling.frame(() => renderFrameImpl(now, capture, exposure));
  }
  async function renderFrameImpl(
    now: number,
    capture = false,
    exposure?: MotionExposure,
    retryGeometry = false
  ): Promise<CapturedFrame | void> {
    setEnabled(true);
    await environmentPromise;
    await sampling.ready();
    await aperture.ready();
    await visibilityCache.prepare();
    if (disposed || !gpu.isCurrent) return;
    motionBlur.prepareTrace();
    let lastFreshSlots = 0;
    const scheduled = raySchedulerActive(store);
    if (scheduled) {
      const pending = rayFeedback.filter((f) => f.pending);
      if (pending.length >= 2)
        await pending.reduce((a, b) => (a.serial < b.serial ? a : b)).pending;
      await prepareRayAllocation();
    }
    if (!scheduled) await prepareTracingPipeline();
    await prepareCachePipelines();
    await gpu.profiling.async('rays.prepare', prepareRays);
    const view = viewMatrix();
    const motion =
      !!pendingAnimation?.moved ||
      !mat4.exactEquals(view, prevView()) ||
      (previousFov !== undefined &&
        (previousFov !== store.camera.fov ||
          previousOrientation !== store.camera.fovOrientation));
    const canReproject =
      store.reprojection.enabled && supportsCacheShading(store);
    if (motion && !canReproject && runtime.counter > 0) state.resetCounter();
    const visibilityFrame: RotationVisibilityFrame = {
      view: new Float32Array(view),
      counter: runtime.counter,
      historyRevision: runtime.historyRevision,
      near: store.camera.near,
      far: store.camera.far,
      perspective: store.camera.projectionType === ProjectionType.Perspective,
      lensRadius: store.camera.circleOfConfusion,
      primaryGeometry: scheduled && primaryGeometryActive(store),
    };
    const rotationVisibilityReuse = canReuseRotationVisibility(
      previousVisibilityFrame,
      visibilityFrame
    );
    const resetBloom = bloomInvalid || (runtime.counter === 0 && !motion);
    sampling.update();
    const endEncode = gpu.profiling.scope('render.encode');
    writeUint32Buffer(
      seedUniformBuffer,
      (sampling.clock.resolvedSeed +
        Math.imul(sampling.clock.frame, 747796405)) >>>
        0
    );
    const tiles = frameTiles();
    const tileFloats = new Float32Array(tiles.data.buffer);
    for (let tile = 0; tile < tiles.count * tiles.batches; tile++) {
      tileFloats[(tile * tiles.stride) / 4 + 10] = runtime.animation.time;
      tileFloats[(tile * tiles.stride) / 4 + 7] = store.pixelRenderProbability;
      tileFloats[(tile * tiles.stride) / 4 + 9] = store.reconstructionOptions
        .stochasticGather
        ? store.reconstructionOptions.gatherStopProbability
        : 0;

      tiles.data[(tile * tiles.stride) / 4] = runtime.counter;
      tiles.data[(tile * tiles.stride) / 4 + 1] = motion ? 1 : 0;
      tiles.data[(tile * tiles.stride) / 4 + 5] = store.reprojection.debug
        ? 1
        : 0;
      tiles.data[(tile * tiles.stride) / 4 + 8] = Number(
        rotationVisibilityReuse
      );
    }
    gpu.writeBuffer(tiles.buffer, 0, tiles.data);
    const governor = scheduled ? budgetMeter() : undefined;
    const meter = governor?.meter;
    const controller = governor?.controller;
    let plan: Work | undefined;
    const timingStart = performance.now();
    let updatesStarted = false;
    if (controller && meter) {
      const pixels = runtime.view[0] * runtime.view[1];
      const points = pointPool()!.capacity;
      controller.configure(
        {
          jobs: rayAllowance(),
          connectionPercent: store.pathCache.percent,
          paths: pathJobs?.capacity ?? 0,
          patches: graphResidual() ? store.residuals.graphPercent / 100 : 0,
          image: imageResidual() ? store.residuals.imagePercent / 100 : 0,
        },
        store.performanceBudget.targetFPS,
        store.performanceBudget.memoryMiB * MiB,
        pixels,
        points
      );
      plan = controller.plan();
      meter.upload(plan.patches, plan.image, points, allocationSerial + 1);
    } else if (runtime.rays.budget) setRuntime('rays', 'budget', null);
    const markUpdates = (encoder: GPUCommandEncoder) => {
      if (!updatesStarted) meter?.mark(encoder, 'updates');
      updatesStarted = true;
    };
    const invalidateResiduals =
      !!previousMaterials ||
      !!pendingAnimation ||
      runtime.counter === 0 ||
      rayEpoch !== runtime.historyRevision;
    if (previousMaterials) {
      if (
        scheduled &&
        runtime.counter &&
        rayEpoch === runtime.historyRevision &&
        pointPool()
      ) {
        const previous = previousMaterials;
        const update = await gpu.computePipelineAsync(
          {
            entryPoint: 'updatePatchLighting',
            shader: (x) =>
              computeShader(
                x,
                false,
                true,
                false,
                sceneGPU.materialTextures,
                true
              ) +
              x.bindVarBuffer(
                'read-only-storage',
                'previousMaterials:array<Material>',
                previous
              ) +
              lightingDeltaShader(
                cacheRecordWords(store),
                sceneGPU.materialCount,
                sceneGPU.lightCount,
                sceneGPU.emitterCount > 0,
                store.skybox === SkyboxType.Plain
              ),
          },
          editPipeline
        );
        editPipeline = update.pipeline;
        const edit = device.createCommandEncoder();
        markUpdates(edit);
        const local = () => {
          const pass = edit.beginComputePass({
            label: 'Cached lighting changes',
          });
          pass.setPipeline(update.pipeline);
          update.bindGroups.forEach((group, i) => pass.setBindGroup(i, group));
          const count = Math.ceil(pointPool()!.capacity / 64);
          pass.dispatchWorkgroups(
            Math.min(count, 65535),
            Math.ceil(count / 65535)
          );
          pass.end();
        };
        if (pathJobs)
          pathJobs.encode(
            edit,
            0,
            false,
            store.pathCache.maxClusterSize,
            store.pathCache.maxConnectionSize,
            local
          );
        else local();
        // Submit before the normal path pass reuses its stage uniforms.
        device.queue.submit([edit.finish()]);
      }
      previousMaterials.destroy();
      previousMaterials = undefined;
    }
    const animation = pendingAnimation;
    if (animation) {
      const upload = () => {
        if (animation.moved) sceneGPU.updateGeometry(animation.deformed);
        sceneGPU.updateLights();
      };
      if (
        scheduled &&
        pointPool() &&
        runtime.counter &&
        rayEpoch === runtime.historyRevision
      ) {
        const uniform = (motionParams ??= createUniformBuffer(
          16,
          'Patch motion parameters'
        ));
        const update = await gpu.computePipelineAsync(
          {
            entryPoint: 'movePatch',
            shader: (x) =>
              computeShader(x, false, true) +
              x.bindVarBuffer('uniform', 'motionParams:vec4f', uniform) +
              motionShader(
                cacheRecordWords(store),
                sceneGPU.emitterCount > 0,
                store.skybox === SkyboxType.Plain
              ),
          },
          motionPipeline
        );
        motionPipeline = update.pipeline;
        // Queue order preserves the old pose until the first dispatch has
        // read it and isolates the graph solve from ordinary job uniforms.
        for (const after of [false, true]) {
          if (after) upload();
          device.queue.writeBuffer(
            uniform,
            0,
            new Float32Array([
              animation.dt,
              Number(animation.moved),
              Number(after),
              0,
            ])
          );
          const edit = device.createCommandEncoder();
          markUpdates(edit);
          const pass = edit.beginComputePass({
            label: after ? 'Predict moved patches' : 'Capture patch anchors',
          });
          pass.setPipeline(update.pipeline);
          update.bindGroups.forEach((group, i) => pass.setBindGroup(i, group));
          const count = Math.ceil(pointPool()!.capacity / 64);
          pass.dispatchWorkgroups(
            Math.min(count, 65535),
            Math.ceil(count / 65535)
          );
          pass.end();
          if (after)
            pathJobs?.encode(
              edit,
              0,
              false,
              store.pathCache.maxClusterSize,
              store.pathCache.maxConnectionSize,
              undefined,
              false,
              animation
            );
          device.queue.submit([edit.finish()]);
        }
      } else upload();
      pendingAnimation = undefined;
    }
    lastSceneTime = runtime.animation.time;
    incrementCounter();
    const submittedHistory = currentGeometryData();
    const submittedIndex = historyIndex();
    let encoder = device.createCommandEncoder();
    markUpdates(encoder);
    if (invalidateResiduals && graphResidual())
      encoder.clearBuffer(graphResidual()!);
    if ((invalidateResiduals || motion) && imageResidual())
      encoder.clearBuffer(imageResidual()!.stats);
    visibilityCache.begin(
      encoder,
      runtime.historyRevision,
      sampling.clock.frame
    );
    pointPool()?.begin(encoder, runtime.counter <= 1);
    sparsePrimary()?.begin(encoder, submittedIndex, runtime.counter <= 1);
    const waitForStages = !!pointPool()?.requiresPageFences;
    const stageDiagnostics =
      import.meta.env.DEV &&
      new URLSearchParams(location.search).has('gpu-stages');
    const submitIntermediate = async (waitForGPU = true) => {
      device.queue.submit([encoder.finish()]);
      if (waitForGPU)
        await gpu.profiling.async('render.intermediateWait', () =>
          device.queue.onSubmittedWorkDone()
        );
      if (gpu.lostReason)
        throw new Error(
          'GPU device lost: ' +
            gpu.lostReason +
            ' Reduce resolution or select Reduced preview, then reload the renderer.'
        );
      encoder = device.createCommandEncoder();
    };
    const finishStage = async (label: string) => {
      if (!stageDiagnostics && !waitForStages) return;
      if (stageDiagnostics) console.log('[capture] Submitting ' + label);
      await submitIntermediate();
      if (stageDiagnostics) console.log('[capture] Completed ' + label);
    };
    // Assigned ordinary/rescue records gather from the previous cache arrays.
    const diagnosticFrameKey = store.debugVisibility ? visibilityKey() : '';
    meter?.mark(encoder, 'geometry');
    const primaryGeometryChanged = geometryMaps.encode(encoder);
    const otherGeometryChanged = additionalViewMaps.encode(encoder);
    const geometryChanged =
      primaryGeometryChanged || otherGeometryChanged || retryGeometry;
    if (
      geometryChanged ||
      motion ||
      previousVisibilityFrame?.historyRevision !== runtime.historyRevision
    )
      visibilityMips.invalidate();
    meter?.mark(encoder, 'migration');
    if (secondaryEnabled())
      secondaryCache.begin(encoder, dispatchRescue, geometryChanged);
    if (!scheduled) {
      // Bound expensive jobs by estimated path segments across pass boundaries.
      // Ordinary scenes share a submission until that budget is reached. City
      // batches have a much smaller budget and still wait for each submission.
      const raySegmentBudget = boundedSubmissions ? 16384 : 1048576;
      const segmentsPerTile = (paths: number) =>
        (tileGroups() * COMPUTE_WORKGROUP_SIZE_X) ** 2 *
        store.gBuffer.layers *
        rayLightingDepth(store) *
        paths;
      const [rayPipeline, rayBindings] = computePipeline();
      const rayBatchSize = (pathsPerPixel: number) => {
        if (!boundedSubmissions) return tiles.count;
        return Math.max(
          1,
          Math.min(
            tiles.count,
            32,
            Math.floor(raySegmentBudget / segmentsPerTile(pathsPerPixel))
          )
        );
      };
      const batchSize = rayBatchSize(1);
      for (let first = 0; first < tiles.count; first += batchSize) {
        computePass(
          encoder,
          canTimestamp && first === 0
            ? { timestampWrites: { querySet, beginningOfPassWriteIndex: 0 } }
            : {},
          (pass) => {
            pass.setPipeline(rayPipeline);
            pass.setBindGroup(0, rayBindings[0]);
            for (
              let tile = first;
              tile < Math.min(first + batchSize, tiles.count);
              tile++
            ) {
              pass.setBindGroup(1, rayBindings[1], [tile * tiles.stride]);
              pass.dispatchWorkgroups(
                tileGroups(),
                tileGroups(),
                store.gBuffer.layers
              );
            }
          }
        );
        if (boundedSubmissions) {
          await submitIntermediate();
          if (disposed || !gpu.isCurrent) return;
          if (stageDiagnostics && first % 8 === 0)
            console.log(
              '[capture] Ray tile ' + (first + 1) + '/' + tiles.count
            );
        }
      }
      await finishStage('path tracing');
    } else {
      // Migration has finished reading previous owners and marking the current
      // ones. Recycle its discarded points before jobs need slots for newly
      // revealed cells, rather than leaving that space unavailable until the
      // following frame. Later admission retirements are reclaimed next frame.
      pointPool()?.reclaim(encoder);
      if (stageDiagnostics || waitForStages)
        await finishStage('cache geometry and reprojection');
      const splitRaySubmissions =
        scheduled && !waitForStages && !stageDiagnostics;
      // Other single-buffer optical workloads can queue these stages asynchronously.
      if (splitRaySubmissions) await submitIntermediate(false);
      meter?.mark(encoder, 'jobs');
      const rayEncodeEnd = gpu.profiling.scope('rays.encode');
      if (canTimestamp && !meter)
        computePass(
          encoder,
          {
            label: 'Ray scheduling begin',
            timestampWrites: { querySet, beginningOfPassWriteIndex: 0 },
          },
          () => {}
        );
      const r = secondaryCache.rayLayout()!;
      const q = rayJobs!,
        p = rayPriorities!;
      const pixels = runtime.view[0] * runtime.view[1];
      const allowance = plan?.jobs ?? rayAllowance();
      setRuntime('rays', 'allowance', allowance);
      const resetPaths =
        rayEpoch !== runtime.historyRevision || runtime.counter <= 1;
      const connections =
        plan?.connections ??
        (pathJobs
          ? Math.min(
              pathJobs.capacity,
              Math.floor((allowance * store.pathCache.percent) / 100)
            )
          : 0);
      const traceAllowance = allowance - connections;
      if (rayEpoch !== runtime.historyRevision) {
        p.reset(encoder);

        rayEpoch = runtime.historyRevision;
      }
      encoder.clearBuffer(p.buffer, p.layout.outputWord * 4, pixels * 40);
      if (stageDiagnostics || waitForStages) await finishStage('ray job setup');
      q.begin(
        encoder,
        traceAllowance,
        store.rayBudget.unit,
        runtime.historyRevision,
        sampling.clock.frame
      );
      const batches = Math.ceil(traceAllowance / r.capacity);
      for (let batch = 0; batch < batches; batch++) {
        secondaryCache.rayBeginBatch(encoder);
        p.encode(encoder);
        if (
          batch === 0 &&
          pointPool()?.atLimit &&
          usesDirectionalPBR(store) &&
          store.gBuffer.policy !== SampleRetention.KeepFirst
        ) {
          dispatchRayExtra(encoder, 'rayPreparePressure', 1);
          secondaryCache.rayResetPressure(encoder);
          dispatchRayExtra(encoder, 'rayCountPressure', r.pressureArguments);
          dispatchRayExtra(encoder, 'rayReleasePressure', r.pressureArguments);
          dispatchRayExtra(encoder, 'rayReleaseSurplus', r.pressureArguments);
        }
        q.encode(encoder);
        if (stageDiagnostics || waitForStages)
          await finishStage('ray tracing batch ' + batch);
        else if (splitRaySubmissions) await submitIntermediate(false);
        secondaryCache.rayCommitBatch(encoder, dispatchRescue);
        if (stageDiagnostics || waitForStages)
          await finishStage('sample admission batch ' + batch);
        if (r.fusedPresentation && batch + 1 === batches)
          lastFreshSlots = r.freshSlots;
        else dispatchRayExtra(encoder, 'rayAccumulateFresh', r.freshSlots);
        if (splitRaySubmissions) await submitIntermediate(false);
      }
      // Only observe canonical points after admission has finished for every batch.
      meter?.mark(encoder, 'patches');
      const patches = patchProbes();
      if (patches) {
        const groups = Math.ceil(pointPool()!.capacity / 64);
        const x = Math.min(65535, groups);
        if (x)
          probe(encoder, patches, 'Patch residuals', x, Math.ceil(groups / x));
      }
      meter?.mark(encoder, 'propagation');
      pathJobs?.encode(
        encoder,
        connections,
        resetPaths,
        store.pathCache.maxClusterSize,
        store.pathCache.maxConnectionSize,
        undefined,
        traceAllowance > 0 || motion || geometryChanged
      );
      gpu.profiling.count('rays.batches', batches);
      gpu.profiling.count('rays.allowance', allowance);
      rayEncodeEnd();
    }
    if (disposed || !gpu.isCurrent) return;
    meter?.mark(encoder, 'presentation');
    if (scheduled) secondaryCache.prepareDisplay(encoder, dispatchRescue);
    if (secondaryEnabled())
      secondaryCache.end(encoder, dispatchRescue, scheduled);
    if (lastFreshSlots)
      dispatchRayExtra(encoder, 'rayAccumulateFresh', lastFreshSlots);
    if (scheduled)
      dispatchRayExtra(
        encoder,
        'rayComposeFresh',
        runtime.view[0] * runtime.view[1]
      );
    await finishStage('cache retention and presentation');
    meter?.mark(encoder, 'reconstruction');
    const anchors = anchorPipeline();
    if (anchors)
      computePass(encoder, {}, (pass) => {
        pass.setPipeline(anchors.pipeline);
        pass.setBindGroup(0, anchors.bindGroups[0]);
        pass.setBindGroup(1, anchors.bindGroups[1], [0]);
        pass.dispatchWorkgroups(
          Math.ceil(runtime.view[0] / 8),
          Math.ceil(runtime.view[1] / 8),
          displayLayers(store)
        );
      });
    const diffuse = diffusePipeline();
    if (diffuse)
      computePass(encoder, {}, (pass) => {
        pass.setPipeline(diffuse.pipeline);
        pass.setBindGroup(0, diffuse.bindGroups[0]);
        pass.setBindGroup(1, diffuse.bindGroups[1], [0]);
        pass.dispatchWorkgroups(
          Math.ceil(runtime.view[0] / 8),
          Math.ceil(runtime.view[1] / 8),
          displayLayers(store)
        );
      });
    const gradient = gradientPipeline();
    if (gradient)
      computePass(encoder, {}, (pass) => {
        pass.setPipeline(gradient.pipeline);
        pass.setBindGroup(0, gradient.bindGroups[0]);
        pass.setBindGroup(1, gradient.bindGroups[1], [0]);
        pass.dispatchWorkgroups(
          Math.ceil(
            Math.ceil(
              runtime.view[0] / store.reconstructionOptions.gradientTileSize
            ) / 8
          ),
          Math.ceil(
            Math.ceil(
              runtime.view[1] / store.reconstructionOptions.gradientTileSize
            ) / 8
          ),
          displayLayers(store)
        );
      });
    for (const pipeline of [
      reconstructionPipeline(),
      indirectPipeline(),
      ...spatialPipelines(),
    ]) {
      if (!pipeline) continue;
      computePass(encoder, {}, (pass) => {
        pass.setPipeline(pipeline.pipeline);
        pass.setBindGroup(0, pipeline.bindGroups[0]);
        pass.dispatchWorkgroups(
          Math.ceil(runtime.view[0] / 8),
          Math.ceil(runtime.view[1] / 8),
          displayLayers(store)
        );
      });
    }
    await finishStage('reconstruction');
    if (
      raySchedulerActive(store) &&
      store.reconstructionOptions.uvGradientFill &&
      !store.reconstructionOptions.cacheFill
    ) {
      const gapFill = rescuePipelines.get('cacheFillGradientGaps')!;
      computePass(
        encoder,
        { label: 'UV-gradient gap reconstruction' },
        (pass) => {
          pass.setPipeline(gapFill.pipeline);
          gapFill.bindGroups.forEach((group, i) => pass.setBindGroup(i, group));
          pass.dispatchWorkgroups(
            Math.ceil(runtime.view[0] / 8),
            Math.ceil(runtime.view[1] / 8),
            gradientVisiblePeelOnly() ? 1 : displayLayers(store)
          );
        }
      );
    }
    meter?.mark(encoder, 'image');
    const imageProbe = imageProbes();
    if (imageProbe)
      probe(
        encoder,
        imageProbe,
        'Image residuals',
        Math.ceil(runtime.view[0] / 8),
        Math.ceil(runtime.view[1] / 8)
      );
    meter?.mark(encoder, 'effects');
    motionBlur.encode(encoder, exposure?.vectorScale ?? 1);
    if (store.motionBlur.enabled && store.motionBlur.sampleTrue) {
      // Finish the center frame before changing shared geometry/lighting buffers.
      await submitIntermediate();
      const count = store.motionBlur.trueSamples;
      const seed = samplingHash(
        sampling.clock.resolvedSeed ^
          Math.imul(sampling.clock.frame + 1, 0x85ebca6b)
      );
      const times = shutterSamples(count, seed);
      const duration =
        store.motionBlur.shutterAngle / (360 * store.motionBlur.frameRate);
      try {
        for (let i = 0; i < count; i++) {
          const time = times[i];
          const sampleView = exposure?.at((time - 0.5) * duration) ?? view;
          motionBlur.encodeTrace(
            encoder,
            time,
            sampleView,
            samplingHash(seed ^ Math.imul(i + 1, 0x02e5be93))
          );
          motionBlur.encodeSample(encoder, time, i);
          // Queue writes for the next time must follow this time's path dispatch.
          await submitIntermediate();
        }
      } finally {
        exposure?.restore();
      }
    }
    bloom.encode(
      encoder,
      (sampling.clock.resolvedSeed +
        Math.imul(sampling.clock.frame, 747796405)) >>>
        0,
      resetBloom,
      motion
    );
    await finishStage('camera effects and bloom');
    const presentation = context.getCurrentTexture();
    renderPass(
      encoder,
      {
        ...(canTimestamp && !meter
          ? { timestampWrites: { querySet, endOfPassWriteIndex: 1 } }
          : {}),
        colorAttachments: [
          {
            view: presentation.createView(),
            clearValue: [0, 0, 0, 1],
            loadOp: 'clear',
            storeOp: 'store',
          },
        ],
      },
      (pass) => {
        pass.executeBundles([blitRenderBundle()]);
        if (store.debugBVH) {
          pass.executeBundles([debugBVHRenderBundle()]);
        }
      }
    );
    if (!scheduled) {
      sparsePrimary()?.encodeStatus(encoder, submittedIndex);
      secondaryCache.encodeStatus(encoder);
    }
    if (store.debugVisibility && visibility.current(visibilityKey()))
      visibility.overlay(
        encoder,
        presentation,
        store.depthLayer,
        state.viewProjectionMatrix()
      );
    const bytesPerRow = Math.ceil((canvas.width * 4) / 256) * 256;
    const readback = capture
      ? device.createBuffer({
          size: bytesPerRow * canvas.height,
          usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
        })
      : undefined;
    if (readback)
      encoder.copyTextureToBuffer(
        { texture: presentation },
        { buffer: readback, bytesPerRow },
        [canvas.width, canvas.height, 1]
      );
    endEncode();
    if (scheduled) {
      const feedback = rayFeedback.find((f) => !f.pending)!;
      const size = meter ? feedbackBytes : 40;
      if (feedback.buffer && feedback.buffer.size !== size) {
        feedback.buffer.destroy();
        feedback.buffer = undefined;
      }
      feedback.buffer ??= device.createBuffer({
        size,
        usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
        label: 'Asynchronous ray frame feedback',
      });
      const buffer = feedback.buffer,
        arenas = [sparsePrimary()!, secondaryCache.allocationArena()!];
      const indices = [submittedIndex, secondaryCache.allocationIndex()];
      const serial = ++allocationSerial;
      feedback.serial = serial;
      allocationOutstanding.set(
        serial,
        arenas.map((a) => a.sampleReservation)
      );
      encoder.copyBufferToBuffer(rayJobs!.control, 92, buffer, 0, 8);
      encoder.copyBufferToBuffer(rayJobs!.control, 104, buffer, 8, 4);
      if (pointPool())
        encoder.copyBufferToBuffer(pointPool()!.buffer(), 12, buffer, 12, 4);
      arenas.forEach((arena, i) => {
        encoder.copyBufferToBuffer(
          arena.buffers()[indices[i]],
          0,
          buffer,
          16 + i * 12,
          8
        );
        encoder.copyBufferToBuffer(
          arena.buffers()[indices[i]],
          56,
          buffer,
          24 + i * 12,
          4
        );
      });
      const epoch = controller?.epoch ?? 0;
      const reduction = budgetReduction();
      meter?.finish(encoder, buffer, pointPool()!.buffer(), reduction);
      const measuredBytes = meter ? gpu.memoryBytes : 0;
      const capacity = pointPool()?.capacity ?? 0;
      const pointLimit = poolCeiling;
      const paths = pathJobs?.capacity ?? 0;
      const growthPaused = controller?.growthPaused ?? false;
      const send = () => {
        device.queue.submit([encoder.finish()]);
        feedback.pending = buffer
          .mapAsync(GPUMapMode.READ)
          .then(() => {
            const words = new Uint32Array(buffer.getMappedRange()).slice();
            buffer.unmap();
            if (arenas.some((a, i) => a !== allocationArenas[i])) return;
            if (!disposed && controller && governor === budgetMeter() && plan) {
              const stats = decodeBudget(words, canTimestamp, !!reduction);
              const cost = controller.observe(
                epoch,
                serial,
                plan,
                stats.times,
                performance.now() - timingStart,
                motion || geometryChanged,
                measuredBytes,
                stats.graph,
                stats.image
              );
              if (cost) {
                if (cost.gpu) setRenderGPUTime(cost.ms * 1e6);
                setRuntime('rays', 'budget', {
                  ...cost,
                  ...stats,
                  frame: serial,
                  bytes: measuredBytes,
                  capacity,
                  pointLimit,
                  paths,
                  growthPaused,
                  work: plan,
                  resets: budgetResets,
                });
              }
            }
            const statuses = [
              [words[4], words[5], 0, 0, words[6]],
              [words[7], words[8], 0, 0, words[9]],
            ].map((s) => new Uint32Array(s));
            arenas.forEach((arena, i) =>
              arena.observe(indices[i], statuses[i], serial)
            );
            // Cache reconstruction can request growth without publishing an
            // out-of-range point or sparse cell. The high bit marks that
            // recoverable request; ordinary allocation failures remain errors.
            if (statuses.some((s) => (s[1] & 0x7fffffff) !== 0))
              throw Error('Ray cache exceeded its guarded allocation.');
            if ((words[3] & 0x80000000) !== 0)
              allocationRequest[0] = Math.max(
                allocationRequest[0],
                words[3] & 0x7fffffff
              );
            else if (words[3])
              throw Error(
                'Stable cache point pool exceeded its guarded allocation.'
              );
            if (words[2])
              throw Error(
                'A complete lighting job exceeded its execution bound.'
              );
            if (serial > measuredSerial) {
              measuredSerial = serial;
              allocationPopulation = statuses.map((s) => s[4]);
              for (const key of allocationOutstanding.keys())
                if (key <= serial) allocationOutstanding.delete(key);
            }
            allocationRequest = allocationRequest.map((request, i) =>
              Math.max(request, words[i])
            );
          })
          .catch((error) => {
            if (!disposed && gpu.isCurrent) allocationError = error;
          })
          .finally(() => {
            feedback.pending = undefined;
          });
      };
      if (meter) send();
      else await submit(encoder, send, false);
    } else {
      await gpu.profiling.async('render.submitAndWait', async () => {
        await submit(encoder, () => {
          device.queue.submit([encoder.finish()]);
          sparsePrimary()?.mapStatus();
          secondaryCache.mapStatus();
        });
        await device.queue.onSubmittedWorkDone();
      });
      let primaryFits: boolean | undefined,
        secondaryFits: boolean | undefined,
        failedAllocation: unknown;
      try {
        primaryFits = await sparsePrimary()?.finish(submittedIndex);
      } catch (error) {
        failedAllocation = error;
      }
      try {
        secondaryFits = await secondaryCache.checkAllocation();
      } catch (error) {
        failedAllocation ??= error;
      }
      if (failedAllocation) {
        readback?.destroy();
        setRuntime('counter', runtime.counter - 1);
        throw failedAllocation;
      }
      if (primaryFits === false || !secondaryFits) {
        readback?.destroy();
        setRuntime('counter', runtime.counter - 1);
        return renderFrameImpl(now, capture, exposure, geometryChanged);
      }
    }
    incrementHistoryIndex();
    if (secondaryEnabled()) secondaryCache.finish();
    setRenderJSTime(performance.now() - now);
    setPrevView(view);
    previousVisibilityFrame = visibilityFrame;
    previousFov = store.camera.fov;
    previousOrientation = store.camera.fovOrientation;
    lastHistory = submittedHistory;
    lastVisibilityFrameKey = diagnosticFrameKey;
    if (store.debugVisibility) await updateVisibility();
    bloomInvalid = false;
    sampling.clock.advance(scheduled ? 1 : 1);
    if (readback) {
      try {
        await readback.mapAsync(GPUMapMode.READ);
        const source = new Uint8Array(readback.getMappedRange()),
          pixels = new Uint8Array(canvas.width * canvas.height * 4);
        for (let y = 0; y < canvas.height; y++)
          pixels.set(
            source.subarray(
              y * bytesPerRow,
              y * bytesPerRow + canvas.width * 4
            ),
            y * canvas.width * 4
          );
        if (presentation.format.startsWith('bgra'))
          for (let i = 0; i < pixels.length; i += 4) {
            const r = pixels[i];
            pixels[i] = pixels[i + 2];
            pixels[i + 2] = r;
          }
        readback.unmap();
        return { width: canvas.width, height: canvas.height, pixels };
      } finally {
        readback.destroy();
      }
    }
  }
  return {
    renderFrame,
    resize,
    get debugPointPool() {
      return import.meta.env.DEV ? pointPool() : undefined;
    },
    readPointPool: (offset = 0, size?: number) =>
      pointPool()?.readBytes(offset, size),
    queryVisibilityMips: (
      queries: readonly MipSegment[],
      options?: MipOptions
    ) => {
      if (
        !lastHistory ||
        !geometryMaps.active() ||
        !secondaryEnabled() ||
        previousVisibilityFrame?.historyRevision !== runtime.historyRevision ||
        !mat4.exactEquals(viewMatrix(), prevView()) ||
        previousFov !== store.camera.fov ||
        previousOrientation !== store.camera.fovOrientation ||
        !runtime.counter
      )
        throw Error(
          'Render current multilayer geometry before querying visibility mipmaps.'
        );
      return visibilityMips.query(
        secondaryCache.visibilityGrids(),
        !!secondaryCache.rayLayout()?.native,
        queries,
        options
      );
    },
    releaseVisibilityMips: visibilityMips.release,
    queryVisibility: async (
      queries: readonly VisibilityQuery[],
      reference = false
    ) => {
      if (!store.debugVisibility || !lastHistory)
        throw Error('Enable visibility diagnostics and render a frame first.');
      if (lastVisibilityFrameKey !== visibilityKey())
        throw Error(
          'Render a frame after changing geometry or the camera before querying visibility.'
        );
      await updateVisibility();
      const result = await visibility.query(queries, reference);
      setRuntime('visibility', visibility.report());
      return result;
    },
    visibilitySnapshot: async () => {
      if (!store.debugVisibility || !lastHistory)
        throw Error('Enable visibility diagnostics and render a frame first.');
      if (lastVisibilityFrameKey !== visibilityKey())
        throw Error(
          'Render a frame after changing geometry or the camera before inspecting visibility.'
        );
      await updateVisibility();
      return visibility.snapshot();
    },
    inspectCache: async (view = 0, plane = 0, layer = 0, x = 0, y = 0) => {
      const s = await secondaryCache.snapshot();
      if (!s) return { capacity: 0, reprojectionCapacity: 0, samples: [] };
      const d = s.layout.layers.find(
        (d) => d.view === view && d.plane === plane && d.layer === layer
      );
      const f = s.fragments.find(
        (f) => f.dataset === d?.index && f.x === x && f.y === y
      );
      return {
        capacity: d?.capacity ?? 0,
        reprojectionCapacity: d?.capacity ?? 0,
        interval: f ? [f.min, f.max] : undefined,
        samples: f?.samples.map((i) => s.records[i]) ?? [],
      };
    },
    cacheSnapshot: () => secondaryCache.snapshot(),
    inspectSecondary: () => secondaryCache.inspect(),
    inspectSecondaryMetrics: () => secondaryCache.metrics(),
    inspectSecondaryFailures: () => secondaryCache.failures(),
    queueLightingEdit,
    queueAnimation: (
      kind: 'geometry' | 'transforms' | 'lights',
      bounds?: Float32Array
    ) => {
      bloomInvalid = true;
      const moved = kind !== 'lights',
        deformed = kind === 'geometry';
      const dt = runtime.animation.time - lastSceneTime;
      if (
        !runtime.counter ||
        !raySchedulerActive(store) ||
        !pointPool() ||
        previousVisibilityFrame?.historyRevision !== runtime.historyRevision ||
        (moved && (!store.reprojection.enabled || dt === 0))
      ) {
        if (moved) sceneGPU.updateGeometry(deformed);
        sceneGPU.updateLights();
        state.resetCounter();
        return;
      }
      pendingAnimation = { dt: dt || -1, moved, deformed, bounds };
      if (moved) {
        // Rebuild raster maps for the new pose without clearing the graph.
        if (rayEpoch === runtime.historyRevision) rayEpoch++;
        setRuntime('historyRevision', (v) => v + 1);
      }
    },
    async captureLinear(layer = 0): Promise<CapturedLinearFrame> {
      if (!lastHistory || !geometryData().includes(lastHistory))
        throw new Error('Render a frame before capturing linear radiance.');
      if (
        !Number.isInteger(layer) ||
        layer < 0 ||
        layer >= lastHistory.imageTexture.depthOrArrayLayers
      )
        throw new Error('Invalid capture depth layer.');
      const width = runtime.view[0],
        height = runtime.view[1],
        bytesPerRow = Math.ceil((width * 16) / 256) * 256;
      const buffer = device.createBuffer({
        size: bytesPerRow * height,
        usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
      });
      try {
        const encoder = device.createCommandEncoder();
        encoder.copyTextureToBuffer(
          { texture: lastHistory.imageTexture, origin: [0, 0, layer] },
          { buffer, bytesPerRow },
          [width, height, 1]
        );
        device.queue.submit([encoder.finish()]);
        await buffer.mapAsync(GPUMapMode.READ);
        const raw = new Float32Array(buffer.getMappedRange()),
          pixels = new Float32Array(width * height * 4);
        for (let y = 0; y < height; y++)
          for (let x = 0; x < width; x++) {
            const from = (y * bytesPerRow) / 4 + x * 4,
              to = (y * width + x) * 4,
              n = raw[from + 3];
            for (let c = 0; c < 3; c++)
              pixels[to + c] = raw[from + c] / Math.max(1, n);
            pixels[to + 3] = n;
          }
        buffer.unmap();
        return { width, height, pixels };
      } finally {
        buffer.destroy();
      }
    },
    async inspectSamples(
      x: number,
      y: number,
      layer = 0
    ): Promise<SampleInspection> {
      if (
        !Number.isInteger(x) ||
        !Number.isInteger(y) ||
        !Number.isInteger(layer) ||
        x < 0 ||
        y < 0 ||
        layer < 0 ||
        x >= runtime.view[0] ||
        y >= runtime.view[1] ||
        layer >= store.gBuffer.layers
      )
        throw new Error('Sample coordinates are outside the history buffer.');
      const capacity = viewportSampleCapacity(store);
      const samples: RetainedSample[] = [];
      const derivativeReadback: RadianceDerivatives[] = [];
      if (lastHistory && geometryData().includes(lastHistory)) {
        const sparseLayout = sparsePrimary()?.layout;
        const level = sparseLayout?.planes[0].levels[layer];
        const index = level
          ? level.first +
            Math.min(
              level.width - 1,
              Math.floor(((x + 0.5) * level.width) / runtime.view[0])
            ) +
            Math.min(
              level.height - 1,
              Math.floor(((y + 0.5) * level.height) / runtime.view[1])
            ) *
              level.width
          : x + y * runtime.view[0] + layer * runtime.view[0] * runtime.view[1];
        const layout = historyLayout();
        const sampleBytes =
          sparseLayout && usesSharedGI(store) ? 64 : layout.logicalSampleBytes;
        const bytes = capacity * layout.sampleBytes;
        const readback = device.createBuffer({
          size: sparseLayout ? capacity * sparseLayout.recordWords * 4 : bytes,
          usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
        });
        let cleanupSparseRead: (() => void) | undefined;
        try {
          const encoder = device.createCommandEncoder();
          if (sparseLayout)
            cleanupSparseRead = gatherSparseSamples(
              gpu,
              encoder,
              lastHistory.historyBuffer,
              sparseLayout,
              index * capacity,
              capacity,
              readback,
              pointPool()
            );
          else {
            let destination = 0;
            for (const field of layout.sampleArrays) {
              const size = capacity * field.stride;
              encoder.copyBufferToBuffer(
                lastHistory.historyBuffer,
                field.offset + index * size,
                readback,
                destination,
                size
              );
              destination += size;
            }
          }
          device.queue.submit([encoder.finish()]);
          await readback.mapAsync(GPUMapMode.READ);
          const data = sparseLayout
            ? (() => {
                const raw = new Uint32Array(readback.getMappedRange());
                const result = new Uint32Array(
                  capacity * (usesSharedGI(store) ? 16 : 12)
                );
                for (let i = 0; i < capacity; i++) {
                  const at = i * sparseLayout.recordWords;
                  const start = i * (usesSharedGI(store) ? 16 : 12);
                  const fields = sparseRecordFields(sparseLayout.recordWords);
                  derivativeReadback[i] = readRadianceDerivatives(
                    new Float32Array(raw.buffer, raw.byteOffset, raw.length),
                    at,
                    fields
                  );
                  result.set(raw.subarray(at, at + 9), start);
                  if (fields.priority) result[start + 9] = raw[at + 9];
                  if (fields.gi) {
                    result[start + 12] = raw[at + fields.state];
                    result[start + 13] = raw[at + fields.state + 1];
                    result[start + 15] = raw[at + fields.flags];
                  }
                  const object = result[start + 7];
                  result[start + 7] =
                    object === 0xffffffff ? object : object & 0x7fffffff;
                  result[start + 10] = 0x3f800000;
                  result[start + 11] =
                    object === 0xffffffff ? 0 : object >>> 31;
                }
                return result.buffer;
              })()
            : unpackHistoryReadback(
                readback.getMappedRange(),
                layout,
                capacity
              );
          const f = new Float32Array(data),
            u = new Uint32Array(data);
          for (let i = 0; i < capacity; i++) {
            const offset = (i * sampleBytes) / 4;
            if (!u[offset + 8]) continue;
            const sample: RetainedSample = {
              position: Array.from(f.slice(offset, offset + 3)),
              faceIdx: u[offset + 3],
              contribution: Array.from(f.slice(offset + 4, offset + 7)),
              objectIdx: u[offset + 7],
              birth: u[offset + 8],
              weight: f[offset + 10],
              frontFace: u[offset + 11],
            };
            if (derivativeReadback[i])
              Object.assign(sample, derivativeReadback[i]);
            if (layout.reservoir) sample.priority = u[offset + 9];
            if (usesSharedGI(store))
              sample.gi = {
                updates: u[offset + 12],
                lastUpdate: u[offset + 13],
                primary: (u[offset + 15] & GISampleFlags.Secondary) === 0,
                nodeSlot: u[offset + 14]
                  ? u[offset + 14] - 1
                  : index * capacity + i,
              };
            if (store.camera.circleOfConfusion > 0)
              sample.lens = Array.from(
                f.slice(
                  offset + sampleBytes / 4 - 4,
                  offset + sampleBytes / 4 - 2
                )
              );
            samples.push(sample);
          }
          readback.unmap();
        } finally {
          cleanupSparseRead?.();
          readback.destroy();
        }
      }
      const mean = [0, 0, 0];
      let luminanceMean = 0,
        m2 = 0,
        count = 0;
      const displaySamples = samples.filter((s) => !s.gi || s.gi.primary);
      const weightSum = displaySamples.reduce((sum, s) => sum + s.weight, 0);
      const normalization = Math.max(1, weightSum);
      for (const s of displaySamples) {
        s.contribution.forEach(
          (v, i) => (mean[i] += (v * s.weight) / normalization)
        );
        const luminance =
          s.contribution[0] * 0.2126 +
          s.contribution[1] * 0.7152 +
          s.contribution[2] * 0.0722;
        count++;
        const weightedLuminance = luminance;
        const delta = weightedLuminance - luminanceMean;
        luminanceMean += delta / count;
        m2 += delta * (weightedLuminance - luminanceMean);
      }
      return {
        capacity,
        samples,
        weightSum,
        mean,
        luminanceVariance: m2 / Math.max(1, count - 1),
        effectiveSampleSize:
          (weightSum * weightSum) /
          Math.max(
            1e-30,
            displaySamples.reduce((v, s) => v + s.weight * s.weight, 0)
          ),
      };
    },
    restartSampling: () => {
      bloomInvalid = true;
      sampling.clock.restart();
      state.resetCounter();
    },
    whenReady: async (check = () => {}, signal?: AbortSignal) => {
      check();
      setEnabled(true);
      await awaitAbortable(Promise.resolve(environmentPromise), signal);
      check();
      await awaitAbortable(Promise.resolve(sampling.ready()), signal);
      check();
      await awaitAbortable(Promise.resolve(aperture.ready()), signal);
      motionBlur.prepareTrace();
      if (environmentFailure) throw environmentFailure;
      check();
      if (!raySchedulerActive(store))
        await prepareTracingPipeline(check, signal);
      check();
      // Keep cold native compilation out of the first GPU submission.
      await prepareRayAllocation(check);
      await prepareCachePipelines(check, signal);
      await prepareRays(check, signal);
      check();
    },
  };
}
export type RenderScene = SceneAsset;
export async function createRenderer(
  canvas: RenderCanvas,
  state: AppState = appState,
  viewport?: () => RenderViewport
) {
  const surface = createRenderSurface(canvas, viewport);
  const context = canvas.getContext('webgpu');
  if (!context)
    throw new Error(
      'WebGPU is unavailable. Use a browser with WebGPU support.'
    );
  const gpu = await createGPU(context);
  const removeValidator = state.validateSettings((settings) =>
    validateFrameSize(gpu, surface, settings)
  );
  gpu.device.addEventListener('uncapturederror', (event) => {
    // Submission failures cascade from the first validation error. Preserve the
    // useful resource/pipeline diagnosis instead of replacing it with that echo.
    if (
      state.runtime.error &&
      event.error.message.includes('[Invalid CommandBuffer]')
    )
      return;
    state.setRuntime('error', event.error.message);
  });
  state.setRuntime({
    renderThread: typeof window === 'undefined' ? 'worker' : 'main',
    gpuDescription: [
      gpu.info.vendor,
      gpu.info.architecture,
      gpu.info.description,
    ]
      .filter(Boolean)
      .join(' · '),
    timestampSupported: gpu.device.features.has('timestamp-query'),
    historyBufferLimitBytes: Math.min(
      gpu.device.limits.maxStorageBufferBindingSize,
      gpu.device.limits.maxBufferSize
    ),
  });
  let publishedMemory: typeof gpu.memoryReport | undefined;
  const publishMemory = () => {
    const report = gpu.memoryReport;
    if (report === publishedMemory) return;
    publishedMemory = report;
    state.setRuntime({ memoryBytes: report.totalBytes, memory: report });
  };
  const stopMemoryReporting = gpu.onMemoryChange(publishMemory);
  publishMemory();
  let active:
    | {
        readonly debugPointPool: PointPool | undefined;
        queryVisibilityMips: (
          queries: readonly MipSegment[],
          options?: MipOptions
        ) => ReturnType<ReturnType<typeof createVisibilityMips>['query']>;
        releaseVisibilityMips: () => void;
        queryVisibility: (
          queries: readonly VisibilityQuery[],
          reference?: boolean
        ) => Promise<VisibilityResult[]>;
        visibilitySnapshot: ReturnType<
          typeof createVisibilityDiagnostics
        >['snapshot'];
        renderFrame: (
          now: number,
          capture?: boolean,
          exposure?: MotionExposure
        ) => Promise<CapturedFrame | void>;
        resize: () => void;
        captureLinear: (layer?: number) => Promise<CapturedLinearFrame>;
        whenReady: () => Promise<void>;
        restartSampling: () => void;
        readPointPool: (
          offset?: number,
          size?: number
        ) => Promise<ArrayBuffer> | undefined;
        inspectCache: (
          view?: number,
          plane?: number,
          layer?: number,
          x?: number,
          y?: number
        ) => Promise<CacheCellInspection>;
        cacheSnapshot: () => Promise<CacheSnapshot | undefined>;
        inspectSecondary: ReturnType<typeof createSecondaryCache>['inspect'];
        inspectSecondaryMetrics: ReturnType<
          typeof createSecondaryCache
        >['metrics'];
        inspectSecondaryFailures: ReturnType<
          typeof createSecondaryCache
        >['failures'];
        queueLightingEdit: () => void;
        queueAnimation: (
          kind: 'geometry' | 'transforms' | 'lights',
          bounds?: Float32Array
        ) => void;
        inspectSamples: (
          x: number,
          y: number,
          layer?: number
        ) => Promise<SampleInspection>;
        dispose: () => void;
        emitterWeights: readonly number[];
        input: RenderScene;
        updateGeometry: (deformed?: boolean) => void;
        updateLights: (materialsChanged?: boolean) => void;
      }
    | undefined;
  let previousMotionCamera: CameraPose | undefined;
  let accelerationRevision = state.runtime.accelerationRevision;
  let stopped = false,
    generation = 0;
  let pending: Promise<unknown> = Promise.resolve();
  let disposal: Promise<void> | undefined;
  void gpu.device.lost.then((info) => {
    if (!stopped) {
      const message = 'GPU device lost (' + info.reason + '): ' + info.message;
      stopped = true;
      generation++;
      state.setRuntime('error', message);
      console.error(message);
    }
  });
  const schedule = <T>(action: () => Promise<T>): Promise<T> => {
    const result = pending.then(action);
    pending = result.catch(() => {});
    return result;
  };
  const loadScene = async (
    input: RenderScene,
    token = generation,
    signal?: AbortSignal
  ) => {
    const check = () => {
      signal?.throwIfAborted();
      if (stopped || token !== generation)
        throw new DOMException('Scene loading was cancelled', 'AbortError');
      if (gpu.lostReason)
        throw new Error(
          'GPU device lost: ' +
            gpu.lostReason +
            '. Reload the renderer to recover.'
        );
    };
    check();
    await gpu.device.queue.onSubmittedWorkDone();
    check();
    const before = new Set(gpu.resources);
    let disposeRoot = () => {};
    let openScopes = 0;
    try {
      gpu.device.pushErrorScope('out-of-memory');
      openScopes++;
      gpu.device.pushErrorScope('validation');
      openScopes++;
      const uploader = createSceneUploader(gpu, check);
      state.setRuntime('loadingTitle', 'Uploading mesh and instance buffers…');
      const geometry = await uploader.loadModelsToBuffers(
        input.models,
        input.materials,
        true // spatial raster order
      );
      check();
      const textureData = await uploadTextures(
        gpu,
        input.textures,
        (message) => {
          check();
          state.setRuntime('loadingTitle', message);
          publishMemory();
        },
        signal,
        input.materials
      );
      check();
      const materials = await uploader.loadMaterialsToBuffers(
        input.materials,
        input.lights,
        textureData.addresses
      );
      state.setRuntime(
        'textureResolution',
        input.textures?.length ? textureData.resolution : 0
      );
      check();
      state.setRuntime('loadingTitle', 'Preparing rendering pipelines…');
      const pipeline = createRoot((dispose) => {
        disposeRoot = dispose;
        return createFramePipeline(gpu, surface, context, state, {
          ...geometry,
          ...materials,
          materialTextures: textureData.textures,
          rasterTextures: textureData.rasterTextures,
          // A receiver without textures can still sample a textured emitter.
          hasMaterialTextures: input.materials.some(
            (material) =>
              material.baseColorTexture ||
              material.normalTexture ||
              material.metallicRoughnessTexture ||
              material.emissiveTexture
          ),
          environmentURL: input.environmentURL,
        });
      });
      await pipeline.whenReady(check, signal);
      check();
      const owned = [...gpu.resources].filter((r) => !before.has(r));
      const validation = await gpu.device.popErrorScope();
      openScopes--;
      const allocationError = await gpu.device.popErrorScope();
      openScopes--;
      if (allocationError)
        throw new Error(
          'GPU allocation failed: ' +
            allocationError.message +
            ' Select Reduced preview or reduce render resolution, retained samples, or depth layers.'
        );
      if (validation) throw new Error(validation.message);
      check();
      if (input.cameras?.length) {
        const camera = input.cameras[0];
        state.setCamera(camera.position, camera.orientation);
      }
      const previous = active;
      active = {
        ...pipeline,
        input,
        emitterWeights: geometry.emitterWeights,
        updateGeometry: geometry.updateGeometry,
        updateLights: materials.updateLights,
        dispose() {
          disposeRoot();
          for (const r of owned) r.destroy();
        },
      };
      previous?.dispose();
      previousMotionCamera = undefined;
      state.setRuntime(
        'clips',
        input.clips?.map((c) => ({
          name: c.name,
          duration: c.duration,
          camera: c.camera,
        })) ?? []
      );
      state.setRuntime('animation', {
        clip: 0,
        time: 0,
        playing: false,
        followCamera: input.clips?.[0]?.camera ?? false,
        loop: true,
        speed: 1,
      });
      accelerationRevision = state.runtime.accelerationRevision;
      state.resetCounter();
      publishMemory();
      if (token === generation) state.setRuntime('loadingTitle', null);
    } catch (error) {
      const cancelled =
        signal?.aborted || (error as Error)?.name === 'AbortError';
      while (openScopes > 0) {
        openScopes--;
        try {
          const scope = gpu.device.popErrorScope();
          // Pop synchronously, but do not serialize the next scene behind an
          // abandoned native compilation still settling in the old scope.
          if (cancelled) void scope.catch(() => {});
          else await scope;
        } catch {
          // Device/instance loss can reject scope cleanup too. Still release the
          // scene's allocations and reactive scopes, and retain the original error.
        }
      }
      disposeRoot();
      for (const r of gpu.resources) if (!before.has(r)) r.destroy();
      publishMemory();
      if (token === generation) state.setRuntime('loadingTitle', null);
      throw error;
    }
  };
  return {
    get debugGPU() {
      return import.meta.env.DEV ? gpu : undefined;
    },
    get debugPointPool() {
      return import.meta.env.DEV ? active?.debugPointPool : undefined;
    },
    get deviceLostReason() {
      return gpu.lostReason;
    },
    loadScene: (input: RenderScene, signal?: AbortSignal) => {
      const token = ++generation;
      return schedule(() => loadScene(input, token, signal));
    },
    updateLighting: (change: LightingEdit) =>
      schedule(async () => {
        if (!active) throw Error('Load a scene before editing lighting');
        const edit = applyLightingEdit(
          active.input,
          change,
          active.emitterWeights
        );
        if (edit.reload) {
          await loadScene(edit.scene);
        } else if (edit.changed) {
          active.queueLightingEdit();
          edit.commit();
          active.updateLights(!!change.materials?.length);
        }
      }),
    unloadScene: () => {
      generation++;
      return schedule(async () => {
        try {
          await gpu.device.queue.onSubmittedWorkDone();
        } catch {
          /* A lost device still needs its CPU scopes and resources released. */
        }
        active?.dispose();
        active = undefined;
        state.setRuntime('clips', []);
        publishMemory();
        state.setRuntime('animation', 'playing', false);
        state.resetCounter();
      });
    },
    async readBuffer(label: string, offset = 0, size?: number) {
      return schedule(async () => {
        if (label === 'Stable cache point pool') {
          const read = active?.readPointPool(offset, size);
          if (read) return read;
        }
        const buffer = [...gpu.resources].find((r) => r.label === label) as
          | GPUBuffer
          | undefined;
        if (!buffer) throw new Error('No buffer: ' + label);
        if (!(buffer.usage & GPUBufferUsage.COPY_SRC))
          throw new Error(
            'Buffer does not support diagnostic readback: ' + label
          );
        const bytes = size ?? buffer.size - offset;
        if (
          !Number.isSafeInteger(offset) ||
          !Number.isSafeInteger(bytes) ||
          offset < 0 ||
          bytes <= 0 ||
          offset % 4 ||
          bytes % 4 ||
          offset + bytes > buffer.size
        )
          throw Error('Invalid diagnostic buffer range');
        const readback = gpu.device.createBuffer({
          size: bytes,
          usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
        });
        const encoder = gpu.device.createCommandEncoder();
        encoder.copyBufferToBuffer(buffer, offset, readback, 0, bytes);
        gpu.device.queue.submit([encoder.finish()]);
        try {
          await readback.mapAsync(GPUMapMode.READ);
          const data = readback.getMappedRange().slice(0);
          readback.unmap();
          return data;
        } finally {
          readback.destroy();
        }
      });
    },
    setSettings: state.setSettings,
    inspectCache: (view = 0, plane = 0, layer = 0, x = 0, y = 0) =>
      schedule(async () => active?.inspectCache(view, plane, layer, x, y)),
    cacheSnapshot: () => schedule(async () => active?.cacheSnapshot()),
    inspectSecondary: () =>
      schedule(async () => active?.inspectSecondary() ?? []),
    inspectSecondaryMetrics: () =>
      schedule(async () => active?.inspectSecondaryMetrics() ?? null),
    inspectSecondaryFailures: () =>
      schedule(async () => active?.inspectSecondaryFailures() ?? null),
    queryVisibilityMips: (
      queries: readonly MipSegment[],
      options?: MipOptions
    ) =>
      schedule(async () => {
        if (!active) throw Error('Load a scene before querying visibility.');
        return active.queryVisibilityMips(queries, options);
      }),
    releaseVisibilityMips: () =>
      schedule(async () => active?.releaseVisibilityMips()),
    queryVisibility: (queries: readonly VisibilityQuery[], reference = false) =>
      schedule(async () => {
        if (!active) throw Error('Load a scene before querying visibility.');
        return active.queryVisibility(queries, reference);
      }),
    visibilitySnapshot: () =>
      schedule(async () => {
        if (!active) throw Error('Load a scene before inspecting visibility.');
        return active.visibilitySnapshot();
      }),
    inspectSamples: (x: number, y: number, layer = 0) =>
      schedule(async () => {
        if (!active) throw new Error('Load a scene before inspecting samples.');
        return active.inspectSamples(x, y, layer);
      }),
    captureLinear: (layer = 0) =>
      schedule(async () => {
        if (!active) throw new Error('Load a scene before capturing radiance.');
        return active.captureLinear(layer);
      }),
    whenReady: () =>
      schedule(async () => {
        await active?.whenReady();
      }),
    restartSampling: () => schedule(async () => active?.restartSampling()),
    resize() {
      void schedule(async () => {
        try {
          active?.resize();
        } catch (error) {
          state.setRuntime('error', String(error));
        }
      });
    },
    renderFrame(now: number, capture = false) {
      return schedule(async () => {
        if (stopped) return;
        if (gpu.lostReason)
          throw new Error(
            'GPU device lost: ' +
              gpu.lostReason +
              ' Reload the renderer to recover.'
          );
        if (
          active &&
          state.runtime.accelerationRevision !== accelerationRevision
        ) {
          accelerationRevision = state.runtime.accelerationRevision;
          const input = active.input;
          for (const mesh of new Set(input.models.map((m) => m.source ?? m)))
            mesh.bvh = facesBVH(
              mesh.faces,
              mesh.vertices,
              [],
              0,
              state.store.bvh
            );
          await loadScene(input);
        }
        if (active?.input.evaluate) {
          const animation = state.runtime.animation;
          const duration = state.runtime.clips[animation.clip]?.duration ?? 0;
          if (animation.playing && duration > 0) {
            let next =
              animation.time + state.runtime.timings.dt * animation.speed;
            if (animation.loop) next %= duration;
            else if (next >= duration) {
              next = duration;
              state.setRuntime('animation', 'playing', false);
            }
            state.setRuntime('animation', 'time', next);
          }
          const changed = active.input.evaluate(
            animation.clip,
            state.runtime.animation.time,
            animation.loop
          );
          if (changed && changed !== 'camera') {
            active.queueAnimation(
              changed,
              active.input.connectionBounds ?? active.input.visibilityBounds
            );
          }
          if (animation.followCamera && active.input.cameras?.length) {
            const camera = active.input.cameras[0];
            const position = vec3.fromValues(
              ...(camera.position as [number, number, number])
            );
            const orientation = quat.fromValues(
              ...(camera.orientation as [number, number, number, number])
            );
            if (
              !vec3.exactEquals(position, state.runtime.position) ||
              !quat.exactEquals(orientation, state.runtime.orientation)
            ) {
              // A tour is camera movement, not a preset jump. Preserve sample
              // identities, GI counters and the sampling clock through reprojection.
              batch(() => {
                state.setRuntime('position', position);
                state.setRuntime('orientation', orientation);
                state.cameraMoved();
              });
            }
          }
        }
        const releaseSettings = state.holdSettings();
        try {
          const camera: CameraPose = {
            position: Array.from(state.runtime.position),
            orientation: Array.from(state.runtime.orientation),
          };
          const exposure =
            active &&
            state.store.motionBlur.enabled &&
            state.store.motionBlur.sampleTrue
              ? createMotionExposure(
                  active.input,
                  { ...state.runtime.animation },
                  camera,
                  previousMotionCamera,
                  state.runtime.timings.dt,
                  state.store.motionBlur.frameRate,
                  active.updateGeometry,
                  active.updateLights
                )
              : undefined;
          const result = await active?.renderFrame(now, capture, exposure);
          previousMotionCamera = camera;
          publishMemory();
          return result;
        } finally {
          releaseSettings();
        }
      });
    },
    get textureCompressionSupported() {
      return gpu.device.features.has('texture-compression-bc');
    },
    get memoryBytes() {
      return gpu.memoryBytes;
    },
    get memoryReport() {
      return gpu.memoryReport;
    },
    dispose() {
      stopped = true;
      generation++;
      return (disposal ??= schedule(async () => {
        try {
          await gpu.device.queue.onSubmittedWorkDone();
        } catch {
          /* Release resources after device loss too. */
        }
        active?.dispose();
        active = undefined;
        removeValidator();
        stopMemoryReporting();
        gpu.dispose();
        publishMemory();
      }));
    },
  };
}
