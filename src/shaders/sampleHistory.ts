import { SampleRetention } from '../store';

export const SAMPLE_BYTES = 48;
export const GEOMETRY_BYTES = 32;

/** Two frames carry individual records; heads and links only index those records. */
export function sampleHistoryLayout(pixels: number, capacity: number) {
  const slots = pixels * capacity;
  // A separately bound sample range must start at a 256-byte-aligned offset.
  const geometryBytes = Math.ceil(pixels / 8) * 8 * GEOMETRY_BYTES;
  const samplesOffset = geometryBytes;
  const headsOffset = samplesOffset + slots * SAMPLE_BYTES;
  const linksOffset = headsOffset + pixels * 4;
  const bytes = Math.ceil((linksOffset + slots * 4) / 16) * 16;
  return {
    pixels,
    capacity,
    slots,
    geometryBytes,
    samplesOffset,
    headsOffset,
    linksOffset,
    bytes,
  };
}

/** Validate the configurable total budget independently of native buffer limits. */
export function validateSampleHistoryAllocation(
  width: number,
  height: number,
  layers: number,
  capacity: number,
  budgetMiB: number,
  limits: Pick<
    GPUSupportedLimits,
    'maxTextureDimension2D' | 'maxStorageBufferBindingSize' | 'maxBufferSize'
  >
) {
  const pixels = width * height * layers;
  const layout = sampleHistoryLayout(pixels, capacity);
  if (Math.max(width, height) > limits.maxTextureDimension2D)
    throw new Error(
      'Render resolution exceeds this GPU’s texture dimension limit. Reduce resolution scale.'
    );
  const bufferLimit = Math.min(
    limits.maxStorageBufferBindingSize,
    limits.maxBufferSize
  );
  if (layout.bytes > bufferLimit)
    throw new Error(
      `Each sample-history buffer needs ${(layout.bytes / 1048576).toFixed(0)} MiB, but this WebGPU device allows ${(bufferLimit / 1048576).toFixed(0)} MiB per buffer. Raising the history budget cannot increase that limit. Reduce retained samples, resolution scale, or depth layers.`
    );
  const totalBytes = 2 * (layout.bytes + pixels * 16);
  if (totalBytes > budgetMiB * 1048576)
    throw new Error(
      `Sample history needs ${(totalBytes / 1048576).toFixed(0)} MiB, exceeding the configured ${budgetMiB} MiB budget. Increase History budget under Render → Sample history, or reduce retained samples, resolution scale, or depth layers.`
    );
  return { ...layout, totalBytes };
}

export function sampleHistoryTypes(pixels: number, capacity: number) {
  return /* wgsl */ `
  // One Monte Carlo estimate. Path PDFs and throughput are already applied;
  // contribution is never a blended mean. All current normalization weights are 1.
  struct HistorySample {
    position: vec3f,
    faceIdx: u32,
    contribution: vec3f,
    objectIdx: u32,
    birth: u32,
    identity: u32,
    weight: f32,
    frontFace: u32,
  }

  struct SampleHistory {
    geometry: array<Geometry, ${Math.ceil(pixels / 8) * 8}>,
    samples: array<HistorySample, ${pixels * capacity}>,
    heads: array<atomic<u32>, ${pixels}>,
    links: array<u32, ${pixels * capacity}>,
  }

  const SAMPLE_CAPACITY = ${capacity}u;
  const HISTORY_PIXELS = ${pixels}u;
  const MISS_OBJECT = 0xffffffffu;
  `;
}

export function sampleRetentionWGSL(capacity: number, policy: SampleRetention) {
  return /* wgsl */ `
  // Stable random priorities make selection independent of atomic list order.
  // Keeping the N smallest keys is a uniform reservoir for a stationary bucket.
  fn samplePriority(s: HistorySample) -> u32 {
    var x = s.identity ^ (s.birth * 747796405u + 2891336453u);
    x = (x ^ (x >> 16u)) * 2246822519u;
    x = (x ^ (x >> 13u)) * 3266489917u;
    return x ^ (x >> 16u);
  }

  fn sampleBefore(a: HistorySample, b: HistorySample) -> bool {
    ${
      policy === SampleRetention.UniformReservoir
        ? `
    let pa = samplePriority(a);
    let pb = samplePriority(b);
    if pa != pb { return pa < pb; }
    `
        : ''
    }
    ${
      policy === SampleRetention.ReplaceOldest
        ? `
    if a.birth != b.birth { return a.birth > b.birth; }
    return a.identity > b.identity;`
        : `
    if a.birth != b.birth { return a.birth < b.birth; }
    return a.identity < b.identity;`
    }
  }

  fn retainSample(
    selected: ptr<function, array<HistorySample, ${capacity}>>,
    count: ptr<function, u32>,
    s: HistorySample
  ) {
    if s.birth == 0u || !(s.weight > 0.0) || !all(abs(s.position) < vec3f(3.402823e38)) ||
       !all(abs(s.contribution) < vec3f(3.402823e38)) {
      return;
    }
    var insertion = 0u;
    for (var i = 0u; i < *count; i++) {
      let previous = (*selected)[i];
      if previous.birth == s.birth && previous.identity == s.identity { return; }
      if sampleBefore(previous, s) { insertion++; }
    }
    if insertion >= ${capacity}u { return; }

    var i = min(*count, ${capacity - 1}u);
    while i > insertion {
      (*selected)[i] = (*selected)[i - 1u];
      i--;
    }
    (*selected)[insertion] = s;
    *count = min(*count + 1u, ${capacity}u);
  }
  `;
}
