import { mat4, quat, vec2, vec3 } from 'gl-matrix';
import { batch, createRoot, createMemo, type Accessor } from 'solid-js';
import { createStore, reconcile } from 'solid-js/store';
import type { GPUMemoryReport } from './gpuMemory';
import { emptyVisibilityDiagnostics } from './visibility/types';
import { OPTICAL_PATH_WORDS } from './shaders/opticalPath';
import {
  defaultMultiviewSettings,
  validateMultiview,
  emptyMultiviewMetrics,
} from './multiview/types';
import { SamplingMethod, initialSamplingStatus } from './sampling/types';
export { SamplingMethod } from './sampling/types';
export enum NormalsType {
  Flat,
  Interpolated,
}
export enum ProjectionType {
  Fisheye,
  Panini,
  Perspective,
  Orthographic,
}
export enum FovOrientation {
  Horizontal,
  Vertical,
  Diagonal,
}
export enum LensShape {
  Circle,
  Square,
  Texture,
}
export enum Tonemapping {
  Reinhard,
  Filmic,
  Aces,
  Lottes,
  None,
}
export enum ReconstructionFilter {
  None,
  Box,
  Tent,
  Gaussian,
  Bilateral,
  Atrous,
  SVGF,
  ASVGF,
}
export enum EMAMotionMode {
  'Discard history',
  'Scale rate',
}
export const defaultReconstructionOptions = {
  radius: 1,
  gaussianSigma: 0.6,
  waveletRadius: 2,
  iterations: 4,
  firstStep: 1,
  stepScale: 2,
  normalPower: 32,
  depthSigma: 1,
  depthFloor: 0.0001,
  luminanceSigma: 4,
  luminanceFloor: 0.01,
  separateObjects: true,
  fillHoles: false,
  stochasticGather: false,
  gatherStopProbability: 0.5,
  uvGradientFill: false,
  cacheFill: false,
  storeJacobian: true,
  storeHessian: true,
  neighborAnchors: false,
  neighborMinimum: 5,
  neighborNormal: 0.95,
  neighborDepth: 0.5,
  holeIterations: 4,
  holeFirstStep: 1,
  holeStepScale: 2,
  holeRadius: 2,
  emaEnabled: false,
  emaReprojection: true,
  emaRate: 0.05,
  emaMotionMode: EMAMotionMode['Scale rate'],
  emaMotionPixels: 32,
  diffuseLighting: true,
  indirectIterations: 4,
  indirectFirstStep: 1,
  indirectStepScale: 2,
  indirectRadius: 2,
  varianceRadius: 1,
  varianceFloor: 1,
  temporalAlpha: 0.05,
  momentsAlpha: 0.2,
  maxHistory: 32,
  varianceWarmup: 4,
  historyNormal: 0.8,
  historyDepth: 2,
  backgroundAgreement: 0.99,
  gradientTileSize: 3,
  gradientRadius: 1,
  gradientSigma: 1,
  gradientScale: 1,
  gradientLuminanceFloor: 0.01,
  gradientDepth: 2,
  gradientBackgroundPower: 32,
  gradientFaceCheck: true,
};
export type ReconstructionOptions = typeof defaultReconstructionOptions;
export const emaNeedsGeometry = (o: ReconstructionOptions) =>
  o.emaEnabled &&
  (o.emaReprojection || o.emaMotionMode === EMAMotionMode['Scale rate']);
const basicFilters = [
  ReconstructionFilter.Box,
  ReconstructionFilter.Tent,
  ReconstructionFilter.Gaussian,
  ReconstructionFilter.Bilateral,
];
const guidedFilters = [
  ReconstructionFilter.Bilateral,
  ReconstructionFilter.Atrous,
  ReconstructionFilter.SVGF,
  ReconstructionFilter.ASVGF,
];
const waveletFilters = [
  ReconstructionFilter.Atrous,
  ReconstructionFilter.SVGF,
  ReconstructionFilter.ASVGF,
];
const temporalFilters = [ReconstructionFilter.SVGF, ReconstructionFilter.ASVGF];
const adaptiveFilters = [ReconstructionFilter.ASVGF];
const parameter = (
  key: keyof ReconstructionOptions,
  label: string,
  methods: ReconstructionFilter[],
  min?: number,
  max?: number,
  step?: number
) => ({ key, label, methods, min, max, step });
export const reconstructionParameters = [
  parameter('radius', 'Kernel radius (px)', basicFilters, 0, 8, 1),
  parameter(
    'gaussianSigma',
    'Spatial sigma (px)',
    [ReconstructionFilter.Gaussian, ReconstructionFilter.Bilateral],
    0.05,
    8,
    0.05
  ),
  parameter('waveletRadius', 'Wavelet radius (px)', waveletFilters, 1, 4, 1),
  parameter('iterations', 'Wavelet iterations', waveletFilters, 1, 6, 1),
  parameter('firstStep', 'First wavelet step (px)', waveletFilters, 1, 4, 1),
  parameter('stepScale', 'Wavelet step multiplier', waveletFilters, 1, 4, 1),
  parameter('normalPower', 'Normal edge sharpness', guidedFilters, 0, 128, 1),
  parameter('depthSigma', 'Depth tolerance', guidedFilters, 0.01, 10, 0.05),
  parameter(
    'depthFloor',
    'Minimum depth tolerance',
    guidedFilters,
    0.000001,
    0.1,
    0.0001
  ),
  parameter('luminanceSigma', 'Luminance sigma', guidedFilters, 0.01, 16, 0.1),
  parameter(
    'luminanceFloor',
    'Minimum luminance sigma',
    guidedFilters,
    0.000001,
    1,
    0.001
  ),
  parameter('separateObjects', 'Separate objects', guidedFilters),
  parameter('fillHoles', 'Fill unsampled pixels', []),
  parameter('stochasticGather', 'Stochastic presentation gather', []),
  parameter('gatherStopProbability', 'Gather stop probability', [], 0, 1, 0.01),
  parameter('uvGradientFill', 'UV-gradient gap reconstruction', []),
  parameter('cacheFill', 'Fill empty cache cells after reprojection', []),
  parameter('storeJacobian', 'Store radiance Jacobian', []),
  parameter('storeHessian', 'Store radiance Hessian', []),
  parameter('neighborAnchors', 'Infer geometry from immediate neighbors', []),
  parameter('neighborMinimum', 'Minimum agreeing neighbors', [], 3, 8, 1),
  parameter('neighborNormal', 'Neighbor normal agreement', [], 0, 1, 0.01),
  parameter('neighborDepth', 'Neighbor plane tolerance', [], 0.01, 4, 0.01),
  parameter('holeIterations', 'Hole-filling passes', [], 1, 8, 1),
  parameter('holeFirstStep', 'First hole-filling step (px)', [], 1, 8, 1),
  parameter('holeStepScale', 'Hole-filling step multiplier', [], 1, 4, 1),
  parameter('holeRadius', 'Hole-filling kernel radius (px)', [], 1, 4, 1),
  parameter('emaEnabled', 'Pixel color EMA', []),
  parameter('emaReprojection', 'Reproject EMA history', []),
  parameter('emaRate', 'EMA rate (new color weight)', [], 0, 1, 0.01),
  parameter('emaMotionMode', 'EMA during movement', [], 0, 1, 1),
  parameter(
    'emaMotionPixels',
    'Movement for full replacement (px)',
    [],
    0.1,
    1024,
    0.1
  ),
  parameter(
    'varianceRadius',
    'Variance neighborhood radius (px)',
    guidedFilters,
    1,
    4,
    1
  ),
  parameter(
    'varianceFloor',
    'Spatial variance floor multiplier',
    guidedFilters,
    0,
    4,
    0.05
  ),
  parameter(
    'temporalAlpha',
    'Minimum fresh-sample weight',
    temporalFilters,
    0.001,
    1,
    0.01
  ),
  parameter(
    'momentsAlpha',
    'Uncertainty update weight',
    temporalFilters,
    0.001,
    1,
    0.01
  ),
  parameter('maxHistory', 'Maximum history length', temporalFilters, 1, 256, 1),
  parameter(
    'varianceWarmup',
    'Variance warmup samples / updates',
    temporalFilters,
    1,
    32,
    1
  ),
  parameter(
    'historyNormal',
    'Surface normal agreement',
    guidedFilters,
    0,
    1,
    0.01
  ),
  parameter(
    'historyDepth',
    'Surface depth tolerance',
    guidedFilters,
    0.01,
    16,
    0.1
  ),
  parameter(
    'backgroundAgreement',
    'Background direction agreement',
    guidedFilters,
    0,
    1,
    0.001
  ),
  parameter(
    'gradientTileSize',
    'Gradient probe spacing (px)',
    adaptiveFilters,
    1,
    8,
    1
  ),
  parameter(
    'gradientRadius',
    'Gradient reconstruction radius',
    adaptiveFilters,
    0,
    4,
    1
  ),
  parameter(
    'gradientSigma',
    'Gradient spatial sigma',
    adaptiveFilters,
    0.05,
    4,
    0.05
  ),
  parameter('gradientScale', 'Gradient response', adaptiveFilters, 0, 8, 0.05),
  parameter(
    'gradientLuminanceFloor',
    'Gradient luminance floor',
    adaptiveFilters,
    0.000001,
    1,
    0.001
  ),
  parameter(
    'gradientDepth',
    'Gradient depth tolerance',
    adaptiveFilters,
    0.01,
    16,
    0.1
  ),
  parameter(
    'gradientBackgroundPower',
    'Gradient direction sharpness',
    adaptiveFilters,
    0,
    128,
    1
  ),
  parameter('gradientFaceCheck', 'Reject changed probe faces', adaptiveFilters),
];
export enum SkyboxType {
  None,
  Plain,
  Exr,
}
export enum MeshLightSampling {
  Area,
  AreaBRDFMixture,
  AnalyticDiffuse,
}
export enum VisibilityMode {
  Off,
  AssumeVisible,
  RatioRR,
  RatioScale,
}
export enum SampleRetention {
  ReplaceOldest,
  UniformReservoir,
  KeepFirst,
}
export enum ShadingModel {
  Diffuse,
  MetallicRoughness,
}
export enum TransportMethod {
  Off,
  ScoreMixture,
  Deterministic,
  Metropolis,
}
export enum TransportCorrectness {
  FiniteCorrect,
  Consistency,
}
export enum BlitView {
  Image,
  PrevImage,
  Depth,
  PrevDepth,
  DepthDelta,
  Normals,
  HistorySamples,
  // Keep serialized diagnostic IDs stable.
  SampleVariance = 8,
  TransportWeight,
  TransportResidual,
  TransportVerification,
  TransportDisplacement,
  TransportAcceptance,
  TransportCoverage,
}
export enum BloomEstimator {
  ReservoirPSF,
  AperturePair,
}
export const defaultSettings = {
  startPaused: true,
  motionBlur: {
    enabled: false,
    sampleTrue: true,
    trueSamples: 1,
    controlVariate: 1,
    frameRate: 60,
    shutterAngle: 180,
    maxRadius: 32,
    samples: 16,
    depthThreshold: 0.05,
  },
  bloom: {
    enabled: false,
    estimator: BloomEstimator.ReservoirPSF,
    apertureVarianceReduction: true,
    strength: 0.15,
    radius: 8,
    threshold: 1,
    samples: 8,
    spatialReuse: true,
    temporalReuse: true,
    reservoirHistoryFrames: 8,
    historyFrames: 32,
  },
  multiview: defaultMultiviewSettings(),
  sampling: {
    method: SamplingMethod.FAST,
    giBlueNoiseBase: false,
    visibilityMode: VisibilityMode.Off,
    visibilityCheckProbability: 0.25,
    visibilityCellSize: 0.1,
    visibilityWarmup: 4,
  },
  shadingModel: ShadingModel.Diffuse,
  directionalSamples: true,
  meshLightSampling: MeshLightSampling.Area,
  randomSeed: 0,
  exposure: 1,
  normalsType: NormalsType.Interpolated,
  tonemapping: Tonemapping.Aces,
  reconstruction: ReconstructionFilter.None,
  reconstructionOptions: { ...defaultReconstructionOptions },
  skybox: SkyboxType.Plain,
  environmentIntensity: 1,
  sunIntensity: 2,
  sunDirection: [1, 1, 1] as number[],
  reprojection: {
    enabled: true,
    pathReprojection: true,
    // Compact RGB-free optical records retain the former 3 GiB population.
    pointPoolMiB: 2328,
    secondaryPlanes: true,
    secondaryViews: true,
    secondaryDepthResolution: 128,
    layerResolutionScale: 0.75,
    cellFootprint: 2,
    visibilityCheck: false,
    searchRadius: 1,
    pointAccuracy: 1e-4,
    debug: false,
  },
  gBuffer: {
    layers: 2,
    samples: 1,
    neighborSamples: 1,
    graceSamples: 1,
    policy: SampleRetention.KeepFirst,
  },
  depthLayer: 0,
  resolutionScale: 1,
  pixelRenderProbability: 1,
  rayBudget: {
    enabled: true,
    // Compatibility with saved settings; dispatch budgets count jobs.
    unit: 'samples' as 'queries' | 'samples',
    scaling: 'fixed' as 'per-pixel' | 'fixed',
    perPixel: 1,
    fixed: 65536,
  },
  gi: {
    enabled: false,
    warmStart: true,
    coherentSampling: true,
    layerPairPropagation: false,
    gain: 1,
    offset: 1,
    exponent: 0.51,
    errorRate: 0.1,
    paused: false,
    bouncesDepth: 1,
    samplesPerBounce: 1,
  },
  transport: {
    method: TransportMethod.Off,
    correctness: TransportCorrectness.FiniteCorrect,
    spatial: true,
    step: 0.001,
    verification: 0.25,
    adaptiveVerification: true,
    guideBlend: 0.25,
    refinements: 1,
    paused: false,
  },
  bvh: { maxDepth: 32, leafSoftMaxSize: 4 },
  debugBVH: false,
  debugCacheStatistics: false,
  debugVisibility: false,
  debugVisibilityLocal: true,
  blitView: BlitView.Image,
  camera: {
    fov: Math.PI / 2,
    far: 1000,
    near: 0.01,
    fovOrientation: FovOrientation.Horizontal,
    focusDistance: 4,
    orthographicSize: 4,
    circleOfConfusion: 0,
    paniniDistance: 1,
    verticalCompression: 0,
    projectionType: ProjectionType.Perspective,
    lensShape: LensShape.Circle,
    apertureTexture: '',
    jitterStrength: 1,
    sensitivity: 0.003,
    speed: 2,
    runSpeed: 5,
  },
};
export type RendererSettings = typeof defaultSettings;
export type CameraSettings = RendererSettings['camera'];
/** Nonlinear projections must stay on a finite, invertible branch for sample reuse. */
export function validateCameraProjection(
  camera: CameraSettings,
  width: number,
  height: number
) {
  const sensor =
    camera.fovOrientation === FovOrientation.Vertical
      ? height
      : camera.fovOrientation === FovOrientation.Diagonal
        ? Math.hypot(width, height)
        : width;
  const horizontal = ((width / sensor) * camera.fov) / 2;
  const vertical = ((height / sensor) * camera.fov) / 2;
  if (
    camera.projectionType === ProjectionType.Fisheye &&
    (horizontal >= Math.PI / 2 ||
      vertical >= (camera.circleOfConfusion > 0 ? Math.PI / 2 : Math.PI))
  )
    throw new Error(
      'Fisheye projection folds at this field of view and aspect ratio. Reduce the field of view or use the diagonal field-of-view axis. Lens rays must face the focal plane.'
    );
  if (camera.projectionType === ProjectionType.Panini) {
    const half = camera.fov / 2;
    const scale = Math.atan2(
      Math.sin(half),
      Math.cos(half) + camera.paniniDistance
    );
    if (
      horizontal * scale >= Math.atan2(1, camera.paniniDistance) ||
      vertical * scale >= Math.PI / 2
    )
      throw new Error(
        'Panini projection leaves its finite forward branch at this field of view and aspect ratio. Reduce the field of view or use the diagonal field-of-view axis.'
      );
  }
}
/** Shared radiance records can be used with or without sample movement. */
export function usesSampleField(settings: RendererSettings) {
  return (
    settings.gi.enabled || settings.transport.method !== TransportMethod.Off
  );
}
export function usesTransportHistory(settings: RendererSettings) {
  return settings.transport.method !== TransportMethod.Off;
}
export function usesLegacyGI(settings: RendererSettings) {
  return (
    settings.gi.enabled &&
    !settings.directionalSamples &&
    !usesTransportHistory(settings)
  );
}
/** PBR uses the reprojection cache only with direction-resolved records. */
export const supportsCacheShading = (s: RendererSettings) =>
  s.shadingModel === ShadingModel.Diffuse || s.directionalSamples;
export const usesDirectionalPBR = (s: RendererSettings) =>
  usesDirectionalSamples(s) &&
  s.shadingModel === ShadingModel.MetallicRoughness;
/** Ordinary viewport history separates inherited capacity from fresh N.
 * Sparse caches use three quotas, including GI; legacy GI keeps its workset.
 */
export function viewportSampleCapacity(settings: RendererSettings) {
  return settings.reprojection.enabled &&
    supportsCacheShading(settings) &&
    !usesTransportHistory(settings)
    ? (settings.reprojection.secondaryPlanes || usesSixViewRescue(settings)) &&
      settings.camera.projectionType === ProjectionType.Perspective &&
      settings.camera.circleOfConfusion === 0
      ? settings.gBuffer.samples +
        settings.gBuffer.neighborSamples +
        settings.gBuffer.graceSamples
      : usesLegacyGI(settings)
        ? settings.gBuffer.samples
        : settings.gBuffer.samples *
          settings.multiview.reprojectionCapacityScale
    : settings.gBuffer.samples;
}

/** Native layered cache support, including diffuse GI; lens/custom projections use viewport history. */
export function usesSixViewRescue(s: RendererSettings) {
  return (
    s.reprojection.secondaryViews &&
    s.reprojection.enabled &&
    supportsSixViewRescue(s)
  );
}
export function supportsSixViewRescue(s: RendererSettings) {
  return (
    supportsCacheShading(s) &&
    s.camera.projectionType === ProjectionType.Perspective &&
    s.camera.circleOfConfusion === 0 &&
    !usesTransportHistory(s)
  );
}
export type SettingsPatch = {
  [K in keyof RendererSettings]?: RendererSettings[K] extends object
    ? Partial<RendererSettings[K]>
    : RendererSettings[K];
};
/** Gradient records belong to the adaptive diffuse cache. Compatibility
 * renderers retain their compact record layouts and camera behavior. */
export function usesAdaptiveCache(s: RendererSettings) {
  return (
    s.rayBudget.enabled &&
    s.reprojection.enabled &&
    (s.reprojection.secondaryPlanes || s.reprojection.secondaryViews) &&
    supportsCacheShading(s) &&
    !usesTransportHistory(s) &&
    s.camera.circleOfConfusion === 0 &&
    s.camera.projectionType === ProjectionType.Perspective &&
    !s.motionBlur.enabled
  );
}
// Preserve the requested derivatives while omitting their record payload when
// no rendering pass consumes them. Optical path gradients are separate data.
const hasRadianceDerivativeConsumer = (s: RendererSettings) =>
  usesLegacyGI(s) ||
  s.reconstructionOptions.cacheFill ||
  s.reconstructionOptions.uvGradientFill;
export const usesRadianceJacobian = (s: RendererSettings) =>
  usesAdaptiveCache(s) &&
  hasRadianceDerivativeConsumer(s) &&
  s.reconstructionOptions.storeJacobian;
export const usesRadianceHessian = (s: RendererSettings) =>
  usesAdaptiveCache(s) &&
  hasRadianceDerivativeConsumer(s) &&
  s.reconstructionOptions.storeHessian;
export const usesRadianceGradients = (s: RendererSettings) =>
  usesRadianceJacobian(s) || usesRadianceHessian(s);
export const usesRadianceDerivativeFit = (s: RendererSettings) =>
  usesRadianceGradients(s);
export const usesDirectionalSamples = (s: RendererSettings) =>
  s.directionalSamples && usesAdaptiveCache(s);
export const rayLightingDepth = (s: RendererSettings) =>
  Math.max(usesDirectionalSamples(s) ? 2 : 1, s.gi.bouncesDepth);
/** Geometry and GI-state offsets stay fixed. Optional RGB Jacobian and full
 * Hessian coefficients extend the canonical record without another point table. */
export function cacheRecordWords(s: RendererSettings) {
  return (
    9 +
    Number(s.gBuffer.policy === SampleRetention.UniformReservoir) +
    (usesLegacyGI(s) ? 4 : 0) +
    (usesDirectionalSamples(s) ? (usesDirectionalPBR(s) ? 31 : 8) : 0) +
    (usesRadianceJacobian(s) ? (usesDirectionalSamples(s) ? 12 : 6) : 0) +
    (usesRadianceHessian(s) ? (usesDirectionalSamples(s) ? 30 : 12) : 0) +
    (usesDirectionalPBR(s) && s.reprojection.pathReprojection
      ? OPTICAL_PATH_WORDS
      : 0)
  );
}
/** Accept old capture JSON at the boundary; application state only uses nested settings. */
export function migrateSettingsPatch(input: SettingsPatch): SettingsPatch {
  const next = { ...input } as Record<string, any>;
  // Old capture files may contain the retired application allocation caps.
  for (const name of ['textureMaxSize', 'textureBudgetMiB', 'historyBudgetMiB'])
    delete next[name];
  // Read older captures without retaining the removed multiview backend's controls.
  if (next.multiview) {
    const mv = { ...next.multiview };
    if ('enabled' in mv && !('secondaryViews' in (next.reprojection ?? {})))
      next.reprojection = { ...next.reprojection, secondaryViews: mv.enabled };
    for (const name of [
      'enabled',
      'selection',
      'worldThreshold',
      'cellThreshold',
      'views',
      'depthResolution',
      'limitDepthResolution',
    ])
      delete mv[name];
    next.multiview = mv;
  }
  // Retired capture-only flag: there is no unassigned population or fallback mode.
  if (next.reprojection && 'preserveUnassigned' in next.reprojection) {
    next.reprojection = { ...next.reprojection };
    delete next.reprojection.preserveUnassigned;
  }
  for (const [group, names] of Object.entries({
    camera: [
      'fov',
      'near',
      'far',
      'fovOrientation',
      'focusDistance',
      'orthographicSize',
      'circleOfConfusion',
      'paniniDistance',
      'verticalCompression',
      'projectionType',
      'lensShape',
      'jitterStrength',
      'speed',
      'runSpeed',
      'sensitivity',
    ],
    gi: ['bouncesDepth', 'samplesPerBounce'],
  })) {
    const legacy: Record<string, unknown> = {};
    for (const name of names)
      if (name in next) {
        legacy[name] = next[name];
        delete next[name];
      }
    if (Object.keys(legacy).length) next[group] = { ...legacy, ...next[group] };
  }
  if (next.gi) {
    next.gi = { ...next.gi };
    for (const name of [
      'progressive',
      'coverage',
      'layerProbability',
      'cacheSize',
      'walkDepth',
      'referencesPerPath',
      'coupling',
    ])
      delete next.gi[name];
  }
  return next as SettingsPatch;
}
export type SettingsEffect =
  | 'display'
  | 'controls'
  | 'history'
  | 'resources'
  | 'acceleration';
const ranges: Record<string, [number, number, boolean?]> = {
  'gi.bouncesDepth': [1, 16, true],
  'gi.samplesPerBounce': [1, 16, true],
  'gi.errorRate': [0.001, 1],
  randomSeed: [0, 0xffffffff, true],
  'sampling.visibilityCheckProbability': [0.01, 1],
  'sampling.visibilityCellSize': [0.001, 1000],
  'sampling.visibilityWarmup': [1, 64, true],
  'camera.fov': [Math.PI / 180, Math.PI * 0.99],
  'camera.near': [0.0001, 1000],
  'camera.far': [0.001, 1e7],
  'camera.focusDistance': [0.001, 1e6],
  'camera.orthographicSize': [0.001, 10000],
  'camera.circleOfConfusion': [0, 100],
  'camera.paniniDistance': [0, 10],
  'camera.verticalCompression': [0, 1],
  exposure: [0.00001, 10000],
  'motionBlur.shutterAngle': [0, 360],
  'motionBlur.trueSamples': [1, 16, true],
  'motionBlur.controlVariate': [0, 1],
  'motionBlur.frameRate': [1, 240],
  'motionBlur.maxRadius': [0, 256],
  'motionBlur.samples': [2, 64, true],
  'motionBlur.depthThreshold': [0, 1],
  'bloom.strength': [0, 5],
  'bloom.radius': [1, 256],
  'bloom.threshold': [0, 10000],
  'bloom.samples': [1, 64, true],
  'bloom.historyFrames': [1, 256, true],
  'bloom.reservoirHistoryFrames': [1, 32, true],
  environmentIntensity: [0, 10000],
  sunIntensity: [0, 10000],
  resolutionScale: [0.1, 2],
  pixelRenderProbability: [0, 1],
  'rayBudget.perPixel': [0, 64],
  'rayBudget.fixed': [0, 16777216, true],
  'camera.jitterStrength': [0, 1],
  'camera.sensitivity': [0.0001, 0.1],
  'camera.speed': [0.001, 10000],
  'camera.runSpeed': [1, 100],
  'reprojection.pointAccuracy': [1e-8, 1],
  'reprojection.pointPoolMiB': [64, 65536, true],
  'reprojection.searchRadius': [0, 4],
  'reprojection.secondaryDepthResolution': [4, 4096, true],
  'reprojection.layerResolutionScale': [0.01, 1],
  'reprojection.cellFootprint': [1, 2],
  'gBuffer.layers': [1, 16, true],
  'gBuffer.samples': [1, 64, true],
  'gBuffer.neighborSamples': [0, 64, true],
  'gBuffer.graceSamples': [0, 64, true],
  'gi.gain': [0.001, 1],
  'gi.offset': [1, 1000],
  'gi.exponent': [0.51, 1],
  'transport.step': [0.000001, 1 / 32],
  'transport.verification': [0, 1],
  'transport.guideBlend': [0, 1],
  'transport.refinements': [1, 64, true],
  depthLayer: [0, 3, true],
  'bvh.maxDepth': [2, 32, true],
  'bvh.leafSoftMaxSize': [1, 64, true],
};
for (const p of reconstructionParameters)
  if (p.min !== undefined)
    ranges['reconstructionOptions.' + p.key] = [p.min, p.max!, p.step === 1];
export function normalizeSettings(
  current: RendererSettings,
  patch: SettingsPatch
): RendererSettings {
  patch = migrateSettingsPatch(patch);
  const next = structuredClone(current);
  for (const [key, value] of Object.entries(patch)) {
    if (!(key in defaultSettings)) throw new Error('Unknown setting: ' + key);
    const values =
      typeof value === 'object' && !Array.isArray(value)
        ? Object.entries(value).map(([k, v]) => [key + '.' + k, v] as const)
        : [[key, value] as const];
    for (const [path, raw] of values) {
      let value = raw;
      if (
        path === 'reprojection.layerResolutionScale' &&
        (typeof value !== 'number' || value <= 0)
      )
        throw new Error(path + ' must be greater than zero');
      if (typeof value === 'number') {
        if (!Number.isFinite(value)) throw new Error(path + ' must be finite');
        const range = ranges[path];
        if (range) {
          value = Math.min(range[1], Math.max(range[0], value));
          if (range[2]) value = Math.round(value);
        }
      }
      const [a, b] = path.split('.');
      if (b) {
        if (!(b in next[a])) throw new Error('Unknown setting: ' + path);
        next[a][b] = value;
      } else next[a] = value;
    }
  }
  validateMultiview(next.multiview);
  if (typeof next.startPaused !== 'boolean')
    throw new Error('Invalid setting: startPaused');
  if (typeof next.gi.layerPairPropagation !== 'boolean')
    throw new Error('Invalid GI layer-pair propagation setting');
  if (
    typeof next.rayBudget.enabled !== 'boolean' ||
    !['queries', 'samples'].includes(next.rayBudget.unit) ||
    !['per-pixel', 'fixed'].includes(next.rayBudget.scaling) ||
    typeof next.rayBudget.perPixel !== 'number' ||
    typeof next.rayBudget.fixed !== 'number'
  )
    throw Error('Invalid ray budget');
  for (const key of ['neighborSamples', 'graceSamples'] as const) {
    if (
      typeof next.gBuffer[key] !== 'number' ||
      !Number.isInteger(next.gBuffer[key])
    )
      throw Error('Invalid gBuffer.' + key);
  }
  if (
    typeof next.reprojection.pathReprojection !== 'boolean' ||
    typeof next.reprojection.pointPoolMiB !== 'number' ||
    typeof next.reprojection.secondaryPlanes !== 'boolean' ||
    typeof next.reprojection.secondaryViews !== 'boolean' ||
    typeof next.reprojection.secondaryDepthResolution !== 'number' ||
    typeof next.reprojection.cellFootprint !== 'number'
  )
    throw Error('Invalid secondary rescue plane setting');
  if (typeof next.debugCacheStatistics !== 'boolean')
    throw Error('Cache statistics must be enabled or disabled.');
  if (typeof next.debugVisibility !== 'boolean')
    throw Error('Visibility diagnostics must be enabled or disabled.');
  if (typeof next.debugVisibilityLocal !== 'boolean')
    throw Error('Invalid local visibility mode.');
  if (typeof next.camera.apertureTexture !== 'string')
    throw new Error('Invalid aperture texture');
  for (const key of Object.keys(defaultSettings.motionBlur))
    if (typeof next.motionBlur[key] !== typeof defaultSettings.motionBlur[key])
      throw new Error('Invalid motion blur option: ' + key);
  for (const key of Object.keys(defaultSettings.bloom))
    if (typeof next.bloom[key] !== typeof defaultSettings.bloom[key])
      throw new Error('Invalid bloom option: ' + key);
  if (!Object.values(BloomEstimator).includes(next.bloom.estimator))
    throw new Error('Invalid bloom estimator');
  if (
    !Object.values(SamplingMethod).includes(next.sampling.method) ||
    typeof next.sampling.method !== 'number'
  )
    throw new Error('Invalid sampling method');
  if (typeof next.sampling.giBlueNoiseBase !== 'boolean')
    throw new Error('Invalid GI tile source');
  if (
    !Object.values(VisibilityMode).includes(next.sampling.visibilityMode) ||
    typeof next.sampling.visibilityMode !== 'number' ||
    typeof next.sampling.visibilityCheckProbability !== 'number' ||
    typeof next.sampling.visibilityCellSize !== 'number' ||
    typeof next.sampling.visibilityWarmup !== 'number'
  )
    throw new Error('Invalid visibility RR setting');
  for (const p of reconstructionParameters)
    if (
      typeof next.reconstructionOptions[p.key] !==
      typeof defaultReconstructionOptions[p.key]
    )
      throw new Error('Invalid reconstruction option: ' + p.key);
  if (next.camera.near >= next.camera.far)
    throw new Error('Near clipping distance must be less than far');
  if (
    next.sunDirection.length !== 3 ||
    !next.sunDirection.every(Number.isFinite) ||
    !next.sunDirection.some((v) => v !== 0)
  )
    throw new Error(
      'Sun direction must contain three finite values and cannot be zero.'
    );
  for (const [key, values] of Object.entries({
    normalsType: NormalsType,
    tonemapping: Tonemapping,
    reconstruction: ReconstructionFilter,
    skybox: SkyboxType,
    shadingModel: ShadingModel,
    meshLightSampling: MeshLightSampling,
    blitView: BlitView,
  }))
    if (!Object.values(values).includes(next[key]))
      throw new Error('Invalid setting: ' + key);
  for (const [key, values] of Object.entries({
    projectionType: ProjectionType,
    fovOrientation: FovOrientation,
    lensShape: LensShape,
  }))
    if (!Object.values(values).includes(next.camera[key]))
      throw new Error('Invalid camera setting: ' + key);
  if (!Object.values(SampleRetention).includes(next.gBuffer.policy))
    throw new Error('Invalid sample retention policy');
  for (const [key, enumeration] of Object.entries({
    method: TransportMethod,
    correctness: TransportCorrectness,
  }))
    if (!Object.values(enumeration).includes(next.transport[key]))
      throw new Error('Invalid transport ' + key);
  if (typeof next.directionalSamples !== 'boolean')
    throw new Error('Invalid directional samples toggle');
  if (next.directionalSamples) {
    next.gi.enabled = false;
    if (!current.directionalSamples && patch.gBuffer?.policy === undefined)
      next.gBuffer.policy = SampleRetention.ReplaceOldest;
    if (!usesAdaptiveCache(next))
      throw new Error(
        'Directional samples require adaptive ray scheduling and the directional reprojection cache.'
      );
  }
  if (usesSampleField(next)) {
    if (next.shadingModel !== ShadingModel.Diffuse)
      throw new Error(
        'GI accumulation and sample transport currently require diffuse shading.'
      );
    if (
      usesTransportHistory(next) &&
      (next.camera.circleOfConfusion !== 0 ||
        ![ProjectionType.Perspective, ProjectionType.Orthographic].includes(
          next.camera.projectionType
        ))
    )
      throw new Error(
        'Sample transport requires a pinhole perspective or orthographic camera; standalone GI supports the other camera modes.'
      );
    if (
      usesTransportHistory(next) &&
      next.transport.correctness === TransportCorrectness.FiniteCorrect &&
      next.transport.verification === 0
    )
      throw new Error(
        'Finite-correct transport needs a verification probability greater than zero.'
      );
  }
  next.depthLayer = Math.min(next.depthLayer, next.gBuffer.layers - 1);
  if (!usesTransportHistory(next) && next.blitView >= BlitView.TransportWeight)
    next.blitView = BlitView.Image;
  return next;
}
export function classifySettings(patch: SettingsPatch): SettingsEffect {
  patch = migrateSettingsPatch(patch);
  const keys = Object.keys(patch);
  if (keys.includes('bvh')) return 'acceleration';
  if (
    keys.includes('resolutionScale') ||
    (patch.reprojection && 'layerResolutionScale' in patch.reprojection) ||
    (patch.camera && 'circleOfConfusion' in patch.camera) ||
    (patch.gi && 'enabled' in patch.gi) ||
    (patch.transport && 'method' in patch.transport) ||
    (patch.gBuffer &&
      ('layers' in patch.gBuffer ||
        'samples' in patch.gBuffer ||
        'neighborSamples' in patch.gBuffer ||
        'graceSamples' in patch.gBuffer ||
        'policy' in patch.gBuffer))
  )
    return 'resources';
  const paths = Object.entries(patch).flatMap(([key, value]) =>
    typeof value === 'object' && !Array.isArray(value)
      ? Object.keys(value).map((name) => key + '.' + name)
      : [key]
  );
  const controls = ['camera.speed', 'camera.runSpeed', 'camera.sensitivity'];
  const preservesHistory = (path: string) =>
    path.startsWith('rayBudget.') ||
    controls.includes(path) ||
    path.startsWith('multiview.') ||
    path.startsWith('reconstructionOptions.') ||
    path.startsWith('bloom.') ||
    path.startsWith('motionBlur.') ||
    [
      'startPaused',
      'exposure',
      'tonemapping',
      'reconstruction',
      'blitView',
      'depthLayer',
      'debugBVH',
      'debugCacheStatistics',
      'debugVisibility',
      'debugVisibilityLocal',
      'pixelRenderProbability',
      'reprojection.debug',
      'reprojection.visibilityCheck',
      'reprojection.searchRadius',
      'reprojection.cellFootprint',
      'gi.paused',
      'gi.warmStart',
      'gi.coherentSampling',
      'gi.layerPairPropagation',
      'gi.gain',
      'gi.offset',
      'gi.exponent',
      'gi.errorRate',
      'gi.samplesPerBounce',
      'transport.paused',
      'transport.step',
      'transport.verification',
      'transport.adaptiveVerification',
      'transport.guideBlend',
      'transport.refinements',
    ].includes(path);
  if (!paths.every(preservesHistory)) return 'history';
  return paths.some((path) => controls.includes(path)) ? 'controls' : 'display';
}
export function createAppState() {
  return createRoot((disposeState) => {
    const [store, setStore] = createStore<RendererSettings>(
      structuredClone(defaultSettings)
    );
    const [runtime, setRuntime] = createStore({
      sampling: { ...initialSamplingStatus },
      rays: { active: false, allowance: 0 },
      multiview: emptyMultiviewMetrics(),
      visibility: emptyVisibilityDiagnostics(),
      position: vec3.fromValues(0, 0, 0),
      orientation: quat.create(),
      view: vec2.fromValues(1, 1),
      counter: 0,
      historyRevision: 0,
      cameraRevision: 0,
      accelerationRevision: 0,
      textureResolution: 0,
      sceneProfile: 'full' as 'full' | 'preview',
      loadingTitle: null as string | null,
      sceneId: 'reference',
      sceneTitle: 'Reference room',
      error: '',
      memoryBytes: 0,
      memory: null as GPUMemoryReport | null,
      historyBufferLimitBytes: 0,
      transportTarget: '',
      gpuDescription: '',
      renderThread: 'main' as 'main' | 'worker',
      timestampSupported: false,
      loadMs: 0,
      clips: [] as {
        name: string;
        duration: number;
        camera?: boolean;
      }[],
      animation: {
        clip: 0,
        playing: false,
        loop: true,
        speed: 1,
        time: 0,
        followCamera: false,
      },
      timings: { time: 0, dt: 0, render: { js: 0, gpu: 0 } },
      keyboard: [] as string[],
    });
    const resetCounter = () => {
      setRuntime('counter', 0);
      setRuntime('historyRevision', (v) => v + 1);
    };
    const validators = new Set<(settings: RendererSettings) => void>();
    const validateSettings = (
      validate: (settings: RendererSettings) => void
    ) => {
      validators.add(validate);
      return () => validators.delete(validate);
    };
    let settingsHeld = 0;
    let pendingSettings: RendererSettings | undefined;
    let pendingCamera:
      | {
          position: number[];
          orientation: number[];
        }
      | undefined;
    const setSettings = (patch: SettingsPatch) => {
      patch = migrateSettingsPatch(patch);
      const current = JSON.parse(JSON.stringify(pendingSettings ?? store));
      const next = normalizeSettings(current, patch);
      for (const validate of validators) validate(next);
      if (settingsHeld) {
        pendingSettings = next;
        return classifySettings(patch);
      }
      const changed = Object.fromEntries(
        Object.keys(patch)
          .filter(
            (key) => JSON.stringify(current[key]) !== JSON.stringify(next[key])
          )
          .map((key) => [key, patch[key]])
      );
      if (!Object.keys(changed).length) return 'display' as SettingsEffect;
      // Full settings snapshots also contain unchanged switches. Compare the
      // resolved record ABI so numeric budget edits preserve accumulation,
      // while entering/leaving the adaptive cache rebuilds its point records.
      const effect =
        cacheRecordWords(current) !== cacheRecordWords(next)
          ? 'resources'
          : classifySettings(changed);
      batch(() => {
        setStore(reconcile(next));
        if (effect === 'acceleration')
          setRuntime('accelerationRevision', (v) => v + 1);
        if (!['display', 'controls'].includes(effect)) resetCounter();
      });
      return effect;
    };
    const viewMatrix = createMemo(() =>
      mat4.fromRotationTranslation(
        mat4.create(),
        runtime.orientation,
        runtime.position
      )
    );
    const viewInvMatrix = createMemo(() =>
      mat4.invert(mat4.create(), viewMatrix())
    );
    const aspectRatio = createMemo(
      () => Math.max(1, runtime.view[0]) / Math.max(1, runtime.view[1])
    );
    const hFovX = createMemo(() =>
      store.camera.fovOrientation === FovOrientation.Vertical
        ? Math.atan(Math.tan(store.camera.fov / 2) * aspectRatio())
        : store.camera.fovOrientation === FovOrientation.Diagonal
          ? Math.atan(
              (Math.tan(store.camera.fov / 2) * aspectRatio()) /
                Math.hypot(aspectRatio(), 1)
            )
          : store.camera.fov / 2
    );
    const hFovY = createMemo(() =>
      Math.atan(Math.tan(hFovX()) / aspectRatio())
    );
    const projectionMatrix = createMemo(() =>
      mat4.perspectiveZO(
        mat4.create(),
        2 * hFovY(),
        aspectRatio(),
        store.camera.near,
        store.camera.far
      )
    );
    const viewProjectionMatrix = createMemo(() =>
      mat4.multiply(mat4.create(), projectionMatrix(), viewInvMatrix())
    );
    const invMat = (mat: Accessor<mat4 | undefined>) =>
      createMemo(() => mat4.invert(mat4.create(), mat() ?? mat4.create()));
    const setView = (view: vec2) => {
      if (vec2.exactEquals(view, runtime.view)) return;
      setRuntime('view', view);
      resetCounter();
    };
    const setCamera = (
      position: number[],
      orientation: number[] = [0, 0, 0, 1]
    ) => {
      if (settingsHeld) {
        pendingCamera = {
          position: [...position],
          orientation: [...orientation],
        };
        return;
      }
      batch(() => {
        setRuntime('cameraRevision', (v) => v + 1);
        setRuntime(
          'position',
          vec3.fromValues(position[0], position[1], position[2])
        );
        setRuntime(
          'orientation',
          quat.fromValues(...(orientation as [number, number, number, number]))
        );
        resetCounter();
      });
    };
    const cameraMoved = () => {
      if (!store.reprojection.enabled || !supportsCacheShading(store))
        resetCounter();
    };
    const setTime = (time: number) => {
      setRuntime(
        'timings',
        'dt',
        runtime.timings.time
          ? Math.max(0, (time - runtime.timings.time) / 1000)
          : 0
      );
      setRuntime('timings', 'time', time);
    };
    return {
      disposeState,
      store,
      setStore,
      runtime,
      setRuntime,
      setSettings,
      holdSettings() {
        settingsHeld++;
        return () => {
          if (--settingsHeld) return;
          const settings = pendingSettings,
            camera = pendingCamera;
          pendingSettings = undefined;
          pendingCamera = undefined;
          if (settings) setSettings(settings);
          if (camera) setCamera(camera.position, camera.orientation);
        };
      },
      validateSettings,
      resetCounter,
      setCamera,
      cameraMoved,
      setTime,
      setView,
      viewMatrix,
      viewInvMatrix,
      viewProjectionMatrix,
      invMat,
      incrementCounter: () => setRuntime('counter', (v) => v + 1),
      setRenderGPUTime: (t: number) =>
        setRuntime('timings', 'render', 'gpu', t),
      setRenderJSTime: (t: number) => setRuntime('timings', 'render', 'js', t),
    };
  });
}
export type AppState = ReturnType<typeof createAppState>;
export const appState = createAppState();
export const {
  store,
  runtime,
  setRuntime,
  setSettings,
  resetCounter,
  setCamera,
  setTime,
} = appState;
