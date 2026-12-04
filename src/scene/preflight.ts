export type BufferRequest = { label: string; bytes: number };

/** WebGPU exposes individual allocation limits, not an aggregate VRAM budget.
 * Validate every requested buffer before allocating CPU packing arrays or GPU
 * resources. The logical peak estimate includes the still-usable old scene. */
export function preflightBuffers(
  requests: readonly BufferRequest[],
  limits: Pick<
    GPUSupportedLimits,
    'maxBufferSize' | 'maxStorageBufferBindingSize'
  >,
  existingBytes = 0
) {
  const limit = Math.min(
    limits.maxBufferSize,
    limits.maxStorageBufferBindingSize
  );
  for (const r of requests) {
    if (!Number.isSafeInteger(r.bytes) || r.bytes < 0)
      throw new Error(
        `Invalid allocation size for ${r.label}. Prepare this scene again.`
      );
    if (Math.max(16, r.bytes) > limit)
      throw new Error(
        `${r.label} needs ${(r.bytes / 1048576).toFixed(1)} MiB; this GPU permits ${(limit / 1048576).toFixed(1)} MiB per storage buffer. Select a prepared preview or reduce the source geometry.`
      );
  }
  const bytes = requests.reduce((sum, r) => sum + Math.max(16, r.bytes), 0);
  return { bytes, logicalPeakBytes: existingBytes + bytes };
}
