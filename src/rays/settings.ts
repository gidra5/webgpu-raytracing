import {
  ProjectionType,
  usesSharedGI,
  cacheRecordWords,
  defaultSettings,
  viewportSampleCapacity,
  usesAdaptiveCache,
  usesDirectionalPBR,
  rayLightingDepth,
  type RendererSettings,
} from '../store';
import { rayObservationLayout } from './integrator';
import { resolveRayAllowance } from './jobs';

// Diagnostic sweeps keep topology fixed while still tracing/refining lighting.
// This is deliberately absent from the application settings and production flow.
let freezeAdmission = false;
export function setRayCacheAdmissionFrozen(frozen: boolean) {
  if (import.meta.env.DEV) freezeAdmission = frozen;
}
export const rayCacheAdmissionFrozen = () =>
  import.meta.env.DEV && freezeAdmission;

export function raySchedulerActive(s: RendererSettings) {
  return usesAdaptiveCache(s);
}

// A split pool resize keeps both generations of both buffers resident until
// the GPU has copied the records. On Windows this can push optical tracing
// into shared memory for seconds and trigger device removal. Reserve once
// when even the front grid's quotas could fill the pool. Never eagerly
// allocate an arbitrarily large user limit. ensure() applies the actual
// device, allocator and metadata limits to this upper bound.
export function opticalStartupPoints(
  settings: RendererSettings,
  pixels: number,
  windows: boolean
) {
  if (
    !windows ||
    !usesDirectionalPBR(settings) ||
    !settings.reprojection.pathReprojection
  )
    return 0;
  const bytes =
    Math.min(
      settings.reprojection.pointPoolMiB,
      defaultSettings.reprojection.pointPoolMiB
    ) * 1048576;
  const points = Math.ceil(bytes / (cacheRecordWords(settings) * 4));
  return pixels * viewportSampleCapacity(settings) >= points ? points : 0;
}
export const rayBatchSizes = [
  4096, 16384, 65536, 262144, 524288, 1048576, 2097152,
];
export const defaultRayBatchSize = 1048576;
type RayBatchLimits = Pick<
  GPUSupportedLimits,
  | 'maxBufferSize'
  | 'maxStorageBufferBindingSize'
  | 'maxComputeWorkgroupsPerDimension'
>;
export function resolveRayBatchCapacity(
  pixels: number,
  requested: number,
  payloadWords: number,
  limits?: RayBatchLimits,
  allowance = pixels
) {
  const batch = rayBatchSizes.includes(requested)
    ? requested
    : defaultRayBatchSize;
  let maximum = Infinity;
  if (limits) {
    maximum = Math.min(
      limits.maxComputeWorkgroupsPerDimension * 64,
      Math.floor(
        Math.min(limits.maxBufferSize, limits.maxStorageBufferBindingSize) /
          (payloadWords * 4) /
          64
      ) * 64
    );
    if (maximum < 64)
      throw Error('GPU buffer limits cannot hold a ray workgroup');
  }
  return Math.min(batch, Math.max(64, allowance), maximum);
}
export const rayBatchCapacity = (
  pixels: number,
  settings?: RendererSettings,
  limits?: RayBatchLimits,
  allowance?: number
) => {
  const requested =
    import.meta.env.DEV && typeof location !== 'undefined'
      ? Number(new URLSearchParams(location.search).get('ray-batch'))
      : 0;
  // Only completed suffix records and their admission flags occupy batch
  // storage. Materials, sampler state and partial paths remain shader-local.
  const words = settings
    ? rayObservationLayout(
        rayLightingDepth(settings),
        usesSharedGI(settings),
        usesDirectionalPBR(settings)
      ).vertices *
      (cacheRecordWords(settings) + 2)
    : 30;
  const budget =
    allowance ??
    (settings
      ? resolveRayAllowance(
          settings.rayBudget.unit,
          settings.rayBudget.scaling,
          settings.rayBudget.perPixel,
          settings.rayBudget.fixed,
          pixels
        )
      : pixels);
  const capacity = resolveRayBatchCapacity(
    pixels,
    requested,
    words,
    limits,
    budget
  );
  // Differentiate after tracing, so ordinary budgets fit in one batch without
  // rebuilding the importance index four times. Bound very large optical
  // batches to limit their fresh suffix reservation and individual submissions.
  return settings &&
    usesDirectionalPBR(settings) &&
    settings.reprojection.pathReprojection
    ? Math.min(capacity, 65536)
    : capacity;
};
export function raySchedulerInactiveReason(s: RendererSettings) {
  if (!s.rayBudget.enabled)
    return 'Adaptive ray scheduling is disabled; using pixel sampling.';
  if (s.camera.circleOfConfusion > 0)
    return 'Lens blur uses its compatibility renderer.';
  if (s.camera.projectionType !== ProjectionType.Perspective)
    return 'This projection uses its compatibility renderer.';
  if (s.motionBlur.enabled)
    return 'Motion blur uses its compatibility renderer.';
  if (!s.reprojection.enabled)
    return 'Enable cache reprojection to use ray scheduling.';
  return 'Enable secondary planes or views to use ray scheduling. The forward-only cache keeps its compatibility renderer.';
}
