import {
  MeshLightSampling,
  ProjectionType,
  usesSharedGI,
  cacheRecordWords,
  usesAdaptiveCache,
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
    ? rayObservationLayout(rayLightingDepth(settings), usesSharedGI(settings))
        .vertices *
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
  // Limit fresh patch staging and the length of individual GPU submissions.
  return settings && usesAdaptiveCache(settings)
    ? Math.min(
        capacity,
        settings.meshLightSampling === MeshLightSampling.Resampled ||
          rayLightingDepth(settings) >= 3
          ? 16384
          : 65536
      )
    : capacity;
};
export function raySchedulerInactiveReason(s: RendererSettings) {
  if (!s.rayBudget.enabled)
    return 'Adaptive ray scheduling is disabled; using pixel sampling.';
  if (s.camera.projectionType !== ProjectionType.Perspective)
    return 'This projection uses its compatibility renderer.';
  if (!s.reprojection.enabled)
    return 'Enable cache reprojection to use ray scheduling.';
  return '';
}
