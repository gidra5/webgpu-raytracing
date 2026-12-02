# Retained samples in depth layers

Each pixel in each depth layer now retains up to **N individual path samples** instead of carrying an accumulated color estimate into the next frame. Configure N, depth layers, and retention policy under **Render → Sample history**. Startup preferences are defined in `src/store.ts`.

This document describes the default renderer with GI accumulation and sample movement disabled. Optional [GI accumulation](gi-accumulation.md) extends original-path records to 64 bytes and separates primary reconstruction samples from secondary GI nodes. The separate [sample transport experiment](sample-transport.md) uses 320-byte records and integration measures. Insertion policy and refinement are separate in both modes.

## Records and reconstruction

Each 48-byte GPU record contains:

| Field                  | Meaning                                                                                                           |
| ---------------------- | ----------------------------------------------------------------------------------------------------------------- |
| `position`             | Unaveraged world-space first-hit position; a world-space ray direction for an environment miss                    |
| `objectIdx`, `faceIdx` | Surface identity; the miss sentinel and originating depth layer for background samples                            |
| `contribution`         | One linear RGB Monte Carlo path estimate, with the integrator's throughput, PDFs, and MIS factors already applied |
| `weight`               | Reconstruction normalization weight; currently 1 for every observation                                            |
| `birth`, `identity`    | Creation frame and original sample identity, preserved through reprojection and rebucketing                       |
| `frontFace`            | Which side of the surface was sampled, preventing reuse across a two-sided surface                                |

There is one record for each independently traced camera/path sample. `gi.samplesPerBounce` sets new samples per frame and is exposed under **Render → GI accumulation** alongside `gi.bouncesDepth`, even with shared GI disabled. Those paths are no longer averaged together before storage. Pixel jitter samples film locations within each pixel; it no longer moves the entire camera origin. A zero jitter strength samples the pixel center while retaining independent lighting/path samples. Camera configuration, including jitter, is grouped under `camera` in code.

With an open aperture, each record also retains its two-dimensional lens coordinate. Alignment adds 16 bytes per record: baseline 64 bytes, GI 80 bytes. The forward projection inverts the original thin-lens ray using that coordinate, rather than projecting every point through the lens center. Pinhole records retain the smaller layout.

The display is reconstructed as `sum(contribution * weight) / sum(weight)`. A temporary image contains the resulting sum and normalization for presentation, but is never used as temporal history. Exposure and tone mapping operate afterward and preserve the retained records. Sample count and luminance variance diagnostics are available under Debug. Variance is computed from the retained observations using Welford's method, rather than inferred from a blended color. It is sample variance, not a claim of independent-sample confidence intervals after temporal reuse.

The current record stores an already weighted path estimate, not an unweighted light endpoint or a complete replayable light path. Its normalization weight must not be mistaken for the path PDF or a ReSTIR reservoir weight. Future path reconnection/importance resampling would require additional path-domain data and weights.

## Retention policies

| Policy            | Behavior at capacity                                                                                                       |
| ----------------- | -------------------------------------------------------------------------------------------------------------------------- |
| Replace oldest    | Continues tracing, retains the newest N records, and replaces the oldest records individually                              |
| Uniform reservoir | Continues tracing; assigns stable pseudorandom priorities to observations and retains the N smallest priorities            |
| Keep first        | Retains the first N valid records and skips new path tracing for full lists; newly exposed or depleted lists fill normally |

Priorities and chronological tie-breaking make selection deterministic for a fixed seed/input, independent of concurrent GPU list insertion order. Duplicate identities cannot occupy multiple slots. For an unchanged pixel population, the priority policy is a uniform reservoir over its observation stream. After camera movement, it selects from the available retained observations and fresh samples: records already discarded elsewhere cannot be recovered to construct a globally uniform historical population.

All policies have a finite retained-sample budget. Noise reduction is therefore bounded by N; rendering arbitrarily many frames does not secretly retain an unbounded color average. Raise N when more stationary-image convergence is needed. A change of policy resets history so the new policy starts with a consistent population.

## Frame sequence and exact locations

1. Evaluate scene animation and apply geometry/light changes. Such changes invalidate history.
2. Clear the destination pixel-bin heads and forward-project every valid retained record into the current camera. This pass only writes indices/links; it does not interpolate positions or contributions.
3. Gather the records landing in a pixel. After movement, trace visibility toward each sample's actual location, check object/triangle identity and surface side, and determine its current depth layer. Records can move between depth layers when an occluder appears or disappears.
4. Apply the retention policy, trace fresh samples where required, and write the selected complete records into the other history buffer.
5. Reconstruct linear color, then apply exposure, tone mapping, and presentation.

An unchanged camera avoids redundant visibility queries. Two alternating GPU buffers prevent read/write races, and phase boundaries order linked-list construction before gathering. A sample is assigned to one projected pixel bucket rather than being copied into a spatial color-filter footprint. Records outside the viewport or beyond the allocated visibility layers are discarded; this is not a persistent offscreen world cache.

“Exact” here means that every projection uses the original stored sample location, within floating-point accuracy. It does not mean arbitrary-precision coordinates. Camera transforms and inverse projection use native WGSL `f32` vectors and matrices. Repeated camera round-trip tests check bit-for-bit preservation of record positions and contributions, including movement between depth layers. Diagnostics use an actual retained sample's geometry, not an averaged surface position.

## Diffuse assumption and invalidation

Diffuse transport is the default for this experiment, making surface radiance independent of the outgoing viewing direction. Base-color textures, normal maps, lighting, emission, and shadow queries remain active. The existing metallic/roughness integrator remains selectable, but clears history on camera movement rather than reusing view-dependent contributions.

Cross-view sample reuse supports perspective, orthographic, fisheye, and Panini projection, with pinhole or thin-lens rays. All projections use their inverse camera mapping with native `f32` arithmetic. Folded/nonfinite projection domains caused by extreme FOV/aspect combinations are rejected before allocation, with guidance to reduce FOV or choose the diagonal axis. Orthographic background directions have no unique film location and are discarded on movement; foreground samples still reproject.

Scene replacement, geometry/lighting animation, shading changes, projection/lens edits, path-depth changes, camera presets, resize, and capacity changes clear affected history. Display-only edits, samples-per-frame changes, and stochastic probability edits preserve it. Normal camera movement preserves diffuse history and continues sampling/updating wherever the retention policy allows.

`pixelRenderProbability` under **Render → Quality and sampling** is a per-pixel Bernoulli decision each frame, shared by all layers and seeded independently of path random draws. Selected pixels run normal sampling/refinement. Skipped pixels only retain, reproject, validate visibility, and reconstruct their existing records; they do not inject black observations or receive GI updates from other pixels. Probability zero is reprojection-only, so empty/newly exposed pixels remain empty. This reduces ray work, not allocated history memory or all frame overhead. Keep-first still skips new primary paths for full lists independently of this probability; enabled GI can continue updating their lighting.

Keeping positions does not by itself provide an unbiased estimator across arbitrary camera changes. Historical camera sampling densities, texture footprints, and the surviving sample population can differ after rebucketing. This implementation provides position-preserving, visibility-validated diffuse reconstruction, not a full change-of-measure/GRIS path-reuse estimator. It also cannot reuse lighting from a changed scene merely because a surface point survived.

## Settings, memory, and inspection

`gBuffer.samples` accepts integer capacities from 1 to 64. `gBuffer.layers` remains the geometric depth-layer count. `gBuffer.policy` selects `SampleRetention.ReplaceOldest`, `UniformReservoir`, or `KeepFirst`. `reprojection.enabled` controls cross-view reuse. The old buffered-frame count and color-filter/correction controls were removed; two buffer ownership slots are fixed, and there is no averaged geometry to correct. The older filter's regression reference remains in test support.

Both history buffers allocate capacity for all pixel/layer lists. Per pixel/layer, each ownership slot uses approximately `32 + 48*N + 4 + 4*N` bytes for representative geometry, records, heads, and links, plus 16 bytes for the reconstructed display image. Small alignment padding is additional. At 1280×720, two depth layers and N=4, these frame resources occupy about 914 MiB before scene data. History has no application byte budget. Actual GPU texture, storage-binding and per-buffer limits are checked before settings commit. Render → GPU memory shows the full resource breakdown, category shares, and per-resource usage against device limits. Total available VRAM is not exposed by WebGPU. See [GPU memory reporting](gpu-memory.md).

`renderer.inspectSamples(x, y, layer)` returns original records, normalization-weight sum, reconstructed mean, and luminance sample variance for one history pixel. Coordinates use the renderer's bottom-left film convention; image captures have top-left row order. Readback is explicit and is not part of ordinary rendering. Capture JSON now includes a center-pixel `retainedSampleProbe` alongside settings/camera/timings.

Implementation: [`sampleHistory.ts`](../src/shaders/sampleHistory.ts) defines layout and policies, [`reprojection.ts`](../src/shaders/reprojection.ts) projects records, [`sampleResolve.ts`](../src/shaders/sampleResolve.ts) validates/gathers/traces/reconstructs, and [`render.ts`](../src/render.ts) owns resources and pass ordering. GPU tests cover layout, retention/order independence, reservoir age distribution, reconstruction, capacities, invalidation, visibility/layer reassignment, and repeated camera round trips.
