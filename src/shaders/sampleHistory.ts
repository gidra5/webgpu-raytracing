import { SampleRetention } from '../store';

export const SAMPLE_BYTES = 48;
export const GEOMETRY_BYTES = 32;
export const TRANSPORT_BYTES = 272;
export const GUIDE_BYTES = 784;
export const LIGHT_FIELD_BYTES = 32;
export const GI_STATE_BYTES = 16;
export enum GISampleFlags {
  Secondary = 1,
  SunVisibilityKnown = 2,
  SunVisible = 4,
}
export type GIHistoryOptions = { cacheSize: number };
export const guideTileCount = (width: number, height: number, layers: number) =>
  Math.ceil(width / 8) * Math.ceil(height / 8) * layers;

/** Two frames carry individual records; heads and links only index those records. */
export function sampleHistoryLayout(
  pixels: number,
  capacity: number,
  transport = false,
  guides = 0,
  gi?: GIHistoryOptions,
  lens = false
) {
  gi = transport ? undefined : gi;
  const slots = pixels * capacity;
  const sampleBytes =
    SAMPLE_BYTES +
    (transport ? TRANSPORT_BYTES : gi ? GI_STATE_BYTES : 0) +
    (lens ? 16 : 0);
  // A separately bound sample range must start at a 256-byte-aligned offset.
  const geometryBytes = Math.ceil(pixels / 8) * 8 * GEOMETRY_BYTES;
  const samplesOffset = geometryBytes;
  const headsOffset = samplesOffset + slots * sampleBytes;
  const linksOffset = headsOffset + pixels * 4;
  const fieldOffset = Math.ceil((linksOffset + slots * 4) / 16) * 16;
  const guideOffset =
    fieldOffset + (transport ? pixels * LIGHT_FIELD_BYTES : 0);
  guides = transport ? Math.max(1, guides) : 0;
  const metricsOffset = guideOffset + guides * GUIDE_BYTES;
  const giAccumOffset = metricsOffset + (transport ? 64 : 0);
  const giNeighborOffset = giAccumOffset + (gi ? slots * 32 : 0);
  const giRemapOffset =
    giNeighborOffset + (gi ? slots * Math.max(1, gi.cacheSize) * 16 : 0);
  const giCandidateOffset =
    Math.ceil((giRemapOffset + (gi ? slots * 4 : 0)) / 16) * 16;
  const giCandidateBytes = 16 + sampleBytes;
  const giMetricsOffset =
    giCandidateOffset + (gi ? pixels * giCandidateBytes : 0);
  const bytes = gi ? giMetricsOffset + 128 : giAccumOffset;
  return {
    pixels,
    capacity,
    slots,
    sampleBytes,
    giCandidateBytes,
    fieldOffset,
    guideOffset,
    guides,
    metricsOffset,
    geometryBytes,
    samplesOffset,
    headsOffset,
    linksOffset,
    bytes,
    giAccumOffset,
    giNeighborOffset,
    giRemapOffset,
    giCandidateOffset,
    giMetricsOffset,
  };
}

/** Validate the complete history layout against the actual device limits. */
export function validateSampleHistoryAllocation(
  width: number,
  height: number,
  layers: number,
  capacity: number,
  limits: Pick<
    GPUSupportedLimits,
    'maxTextureDimension2D' | 'maxStorageBufferBindingSize' | 'maxBufferSize'
  >,
  transport = false,
  gi?: GIHistoryOptions,
  lens = false
) {
  const pixels = width * height * layers;
  const layout = sampleHistoryLayout(
    pixels,
    capacity,
    transport,
    guideTileCount(width, height, layers),
    gi,
    lens
  );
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
      `Each sample-history buffer needs ${(layout.bytes / 1048576).toFixed(0)} MiB, but this WebGPU device allows ${(bufferLimit / 1048576).toFixed(0)} MiB per buffer. Reduce retained samples, resolution scale, or depth layers.`
    );
  const totalBytes = 2 * (layout.bytes + pixels * 16);
  return { ...layout, totalBytes };
}

export function sampleHistoryTypes(
  pixels: number,
  capacity: number,
  transport = false,
  guides = 0,
  gi?: GIHistoryOptions,
  lens = false
) {
  gi = transport ? undefined : gi;
  return /* wgsl */ `
  // Baseline contributions are complete Monte Carlo observations.
  // GI contributions are updated local radiance; geometry positions are never averaged.
  ${
    transport
      ? `
  struct TransportState {
    u: array<f32,6>, base: array<f32,6>,
    geometric: vec3f, area: f32,
    normal: vec3f, mass: f32,
    prediction: vec3f, density: f32,
    observation: vec3f, targetDensity: f32,
    direct: vec3f, epoch: u32,
    gradient0: vec3f, uncertainty: f32,
    gradient1: vec3f, generation: u32,
    gradient2: vec3f, verified: f32,
    gradient3: vec3f, residualVariance: f32,
    score: vec4f,
    emission: vec3f, displacement: f32,
    unoccluded: vec3f, guideIndex: u32,
    // accepted, cache hits, light/connection identity, direct/indirect branch.
    diagnostics: vec4u,
    baseColor:vec3f,verificationProbability:f32,
  }
  struct LightField {reflected:vec3f,count:f32,direct:vec3f,_padding:f32}
  struct TransportGuide {
    density:array<f32,64>,means:array<f32,64>,counts:array<u32,64>,
    epoch:u32,_padding:array<u32,3>,
  }`
      : ''
  }
  ${gi ? 'struct GIState {updates:u32,lastUpdate:u32,origin:u32,flags:u32}' : ''}
  struct HistorySample {
    position: vec3f,
    faceIdx: u32,
    contribution: vec3f,
    objectIdx: u32,
    birth: u32,
    identity: u32,
    weight: f32,
    frontFace: u32,
    ${transport ? 'transport: TransportState,' : ''}
    ${gi ? 'gi:GIState,' : ''}
    ${lens ? 'lens:vec2f,' : ''}
  }
  ${
    gi
      ? `
    struct GIAccum {values:array<atomic<u32>,8>}
    struct GINeighbor {slot:u32,birth:u32,identity:u32,valid:u32}
    struct GICandidate {claimed:atomic<u32>,_padding:array<u32,3>,sample:HistorySample}
  `
      : ''
  }

  struct SampleHistory {
    geometry: array<Geometry, ${Math.ceil(pixels / 8) * 8}>,
    samples: array<HistorySample, ${pixels * capacity}>,
    heads: array<atomic<u32>, ${pixels}>,
    links: array<u32, ${pixels * capacity}>,
    ${
      transport
        ? `${(pixels + pixels * capacity) % 4 ? `_alignment:array<u32,${4 - ((pixels + pixels * capacity) % 4)}>,` : ''}
    fields:array<LightField,${pixels}>,
    guides:array<TransportGuide,${Math.max(1, guides)}>,`
        : ''
    }
    ${transport ? 'metrics:array<atomic<u32>,16>,' : ''}
    ${
      gi
        ? `
      ${(pixels + pixels * capacity) % 4 ? `_giPreAlign:array<u32,${4 - ((pixels + pixels * capacity) % 4)}>,` : ''}
      giAccum:array<GIAccum,${pixels * capacity}>,
      giNeighbors:array<GINeighbor,${pixels * capacity * Math.max(1, gi.cacheSize)}>,
      giRemap:array<u32,${pixels * capacity}>,
      ${(pixels * capacity) % 4 ? `_giAlign:array<u32,${4 - ((pixels * capacity) % 4)}>,` : ''}
      giCandidates:array<GICandidate,${pixels}>,
      giMetrics:array<atomic<u32>,32>,
    `
        : ''
    }
  }

  const SAMPLE_CAPACITY = ${capacity}u;
  const HISTORY_PIXELS = ${pixels}u;
  const MISS_OBJECT = 0xffffffffu;
  ${
    gi
      ? `
  const GI_SECONDARY=${GISampleFlags.Secondary}u;
  const GI_SUN_KNOWN=${GISampleFlags.SunVisibilityKnown}u;
  const GI_SUN_VISIBLE=${GISampleFlags.SunVisible}u;
  fn giPrimary(s:HistorySample)->bool{return (s.gi.flags&GI_SECONDARY)==0u;}
  `
      : ''
  }
  `;
}

export function sampleOrderWGSL(policy: SampleRetention) {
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

  `;
}
export function sampleRetentionWGSL(capacity: number, policy: SampleRetention) {
  return /* wgsl */ `${sampleOrderWGSL(policy)}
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
