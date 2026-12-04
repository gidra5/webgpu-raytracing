# Retained samples in depth layers

Each pixel in each depth layer retains individual path samples instead of carrying an accumulated color estimate into the next frame. **N** limits fresh population growth; ordinary diffuse reprojection can retain up to **N × grace** in primary and rescue cells. Configure N, depth layers, retention, grace and the shared linear depth range under **Render → Reprojection → Viewport observations and sample retention**. Startup preferences are defined in `src/store.ts`.

This document describes the default renderer with GI accumulation and sample movement disabled. Optional [GI accumulation](gi-accumulation.md) adds a separate 16-byte state column and separates primary reconstruction samples from secondary GI nodes. The separate [sample transport experiment](sample-transport.md) uses 320-byte records and integration measures. Insertion policy and refinement are separate in both modes.

## Records and reconstruction

Ordinary history uses separate arrays, totaling **36 bytes per sample** without GI, an open lens, or reservoir priorities. The 48-byte `HistorySample` struct is a convenient logical value in shader-local code and diagnostic readback, not the stored format. Its fields are:

| Field                  | Meaning                                                                                                           |
| ---------------------- | ----------------------------------------------------------------------------------------------------------------- |
| `position`             | Unaveraged world-space first-hit position; a world-space ray direction for an environment miss                    |
| `objectIdx`, `faceIdx` | Surface identity; the miss sentinel and originating depth layer for background samples                            |
| `contribution`         | One linear RGB Monte Carlo path estimate, with the integrator's throughput, PDFs, and MIS factors already applied |
| `weight`               | Implicit 1 in ordinary tracing/GI; stored only by the transport experiment                                        |
| `birth`                | Creation frame, preserved through reprojection for retention ordering                                             |
| `priority`             | Random retention priority, stored only for Uniform reservoir; not an observation identity                         |
| `frontFace`            | One bit packed into the instance ID; identifies the observed side of double-sided materials                       |

The columns are `births` (4 bytes), `surfaces` (triangle/packed instance-side, 8), `positions` (three floats, 12), and `radiance` (three floats, 12). Uniform reservoir adds a four-byte `priorities` column. Packed three-float storage structs avoid the 16-byte array stride of `vec3f`; column boundaries add alignment padding where necessary. Gathering reads geometry before loading radiance and GI state for accepted candidates. Instance IDs are checked against the 31-bit packed range; the background sentinel is preserved.

There is no observation identity in ordinary history or original-path GI. Birth retains its complete 32-bit range for chronological retention. GI references at the same exact position and oriented triangle share one node's radiance and update count, independent of their birth or lens coordinate. See [shared GI nodes](gi-accumulation.md#shared-nodes-and-camera-references). The separate transport experiment retains its existing path identities.

There is one record for each independently traced camera/path sample. `gi.samplesPerBounce` sets new samples per frame and is exposed under **Render → GI accumulation** alongside `gi.bouncesDepth`, even with shared GI disabled. Those paths are no longer averaged together before storage. Pixel jitter samples film locations within each pixel; it no longer moves the entire camera origin. A zero jitter strength samples the pixel center while retaining independent lighting/path samples. Camera configuration, including jitter, is grouped under `camera` in code.

With an open aperture, a separate two-float column retains the lens coordinate using eight bytes per sample: baseline 44 bytes, GI 60 bytes, plus four bytes if reservoir priorities are enabled. Projection inverts the original thin-lens ray using that coordinate, rather than projecting every point through the lens center. Pinhole records retain the smaller layout.

The display is reconstructed as `sum(contribution * weight) / sum(weight)`. A temporary image contains the resulting sum and normalization for presentation, but is never used as temporal history. Exposure and tone mapping operate afterward and preserve the retained records. Sample count and luminance variance diagnostics are available under Debug. Variance is computed from the retained observations using Welford's method, rather than inferred from a blended color. It is sample variance, not a claim of independent-sample confidence intervals after temporal reuse.

The current record stores an already weighted path estimate, not an unweighted light endpoint or a complete replayable light path. Its normalization weight must not be mistaken for the path PDF or a ReSTIR reservoir weight. Future path reconnection/importance resampling would require additional path-domain data and weights.

## Retention policies

| Policy            | Behavior at capacity                                                                                             |
| ----------------- | ---------------------------------------------------------------------------------------------------------------- |
| Replace oldest    | Continues tracing and replaces the oldest records; fresh observations do not grow an already overfull cell       |
| Uniform reservoir | Continues tracing and selects by stable random priority; fresh observations do not grow an already overfull cell |
| Keep first        | Fresh observations fill to N; inherited observations can use grace space, and full lists skip new primary paths  |

Chronological ties keep incoming order. Reservoir selection uses independently generated priorities, preserved through reprojection. For an unchanged pixel population, the priority policy approximates a uniform reservoir over its observation stream (subject to finite random-priority collisions). Ordinary path estimates remain independent records even at the same point. GI merges matching point/lens references within a bucket, while different lens references may share the same diffuse node. After camera movement, retention selects from available records and fresh samples; discarded observations cannot be recovered.

All policies have finite retained storage. Without inherited observations, stationary population growth stops at N. Grace accommodates inherited samples rather than raising the fresh-sampling target. Rendering arbitrarily many frames does not secretly retain an unbounded color average. A change of policy resets history so the new policy starts with a consistent population.

## Frame sequence and exact locations

1. Evaluate scene animation and apply geometry/light changes. Such changes invalidate history.
2. With an unchanged camera, read each pixel/layer's previous records directly. No projection or visibility rays are needed.
3. After movement, trace a camera sample for each pixel/depth layer using the configured jitter and lens, and project that surface anchor into the previous camera. Gather from previous pixel boxes overlapping the configured search radius, searching all old depth layers. Prefer the central bucket, then expand outward to fill vacancies. Candidates keep their original positions, lens coordinates, birth, radiance, and GI learning counters. A candidate is retained only by the destination pixel containing its current projected position, using half-open pixel bounds; enlarging the source search never spreads a point into neighboring destination pixels. The search remains approximate and may miss eligible records.
4. Apply the retention policy, trace fresh samples where required, and write the selected complete records into the other history buffer.
5. Reconstruct linear color, then apply exposure, tone mapping, and presentation.

**Render → Reprojection → Check cached sample visibility** defaults off. In that mode, candidates must match the current layer's instance and oriented surface: same-triangle samples match side; neighboring triangles use normal agreement and distance to the anchor plane, with an allowance for curvature. That allowance uses the candidate's camera ray intersected with the anchor's tangent plane, rather than its full world-space separation. Depth behind a grazing surface therefore cannot enlarge its own acceptance tolerance. Parallel and differently sloped surfaces at another depth are rejected even inside the same instance. This prevents a deeper-layer sample from being admitted to layer zero and then frozen there by the stationary fast path. This inexpensive geometric check is approximate and adds no per-sample visibility rays.

If approximate matching leaves a bucket empty, retry the same projected candidates with exact BVH layer checks. A pixel can contain multiple visible subpixel surfaces; one jittered anchor must not reject all the others. Only empty buckets take this fallback. It can recover existing samples even when pixel rendering probability is zero, without tracing a new path, duplicating a point into adjacent pixels, or importing a genuinely hidden layer. It does not create coverage where no stored point projects into the pixel. The rendering probability stays strict, so such genuine gaps refill gradually when sampling selects them.

Enable **Check cached sample visibility** to use BVH checks of every candidate's original point, side, triangle, and current depth layer, rather than just the empty-bucket retry. **Surface matching tolerance** applies to both methods. The current pixel's anchor ray is necessary in either mode. **Gather radius (pixels)** accepts fractional values from 0–4; its startup value is defined in `src/store.ts`. It controls the source search in the previous frame, independently of the fixed one-pixel destination footprint. Radius and visibility-toggle edits preserve history. The experimental transport path retains its separate forward-bin algorithm.

Two alternating GPU buffers prevent read/write races. The ordinary path neither constructs forward lists nor allocates their heads/links. Transport retains those arrays. No history mode stores a representative geometry array: normal/depth/previous-depth diagnostics derive it from retained samples and the corresponding camera position. This is a view-local cache, not persistent offscreen storage.

Every projection uses the original stored sample location, within floating-point accuracy; gathering never averages or snaps positions. Camera transforms and inverse projection use native WGSL `f32` vectors and matrices. Motion tests check retained-record provenance and coverage under approximate gathering, including movement between depth layers. They do not require exhaustive recovery or exact one-pixel assignment. Diagnostics use an actual retained sample's geometry, not an averaged surface position.

## Diffuse assumption and invalidation

Diffuse transport is the default for this experiment, making surface radiance independent of the outgoing viewing direction. Base-color textures, normal maps, lighting, emission, and shadow queries remain active. The existing metallic/roughness integrator remains selectable, but clears history on camera movement rather than reusing view-dependent contributions.

Cross-view sample reuse supports perspective, orthographic, fisheye, and Panini projection, with pinhole or thin-lens rays. All projections use their inverse camera mapping with native `f32` arithmetic. Folded/nonfinite projection domains caused by extreme FOV/aspect combinations are rejected before allocation, with guidance to reduce FOV or choose the diagonal axis. Orthographic background directions have no unique film location and are discarded on movement; foreground samples still reproject.

Scene replacement, geometry/lighting animation, shading changes, projection/lens edits, path-depth changes, camera presets, resize, and nominal capacity changes clear affected history. Compatible primary grace changes copy surviving columns on the GPU; increasing rescue reservations preserves their payloads for reassignment. Display-only edits, samples-per-frame changes, and stochastic probability edits preserve history. Normal camera movement preserves diffuse history and continues sampling/updating wherever the retention policy allows.

`pixelRenderProbability` under **Render → Quality and sampling** is a per-pixel Bernoulli decision each frame, shared by all layers and seeded independently of path random draws. Selected pixels run normal sampling/refinement. Skipped pixels retain/gather and reconstruct existing records, with optional visibility validation; they do not inject black observations. With GI enabled, another active reference can update their shared node. Probability zero runs history reuse only: uncovered pixels remain empty unless the neighborhood search finds a usable old sample. The anchor lookup during motion is independent of this probability. This reduces ray work, not allocated history memory or all frame overhead. Keep-first still skips new primary paths for full lists independently of this probability; enabled GI can continue updating their lighting.

Keeping positions does not by itself provide an unbiased estimator across arbitrary camera changes. Historical camera sampling densities, texture footprints, and the surviving sample population can differ after gathering. This implementation provides position-preserving, approximate diffuse reconstruction with optional visibility validation, not a full change-of-measure/GRIS path-reuse estimator. It also cannot reuse lighting from a changed scene merely because a surface point survived.

## Settings, memory, and inspection

`gBuffer.samples` accepts integer capacities from 1 to 64. `gBuffer.layers` remains the geometric depth-layer count. `gBuffer.policy` selects `SampleRetention.ReplaceOldest`, `UniformReservoir`, or `KeepFirst`. `reprojection.enabled` controls cross-view reuse. The old buffered-frame count and color-filter/correction controls were removed; two buffer ownership slots are fixed, and there is no averaged geometry to correct. The older filter's regression reference remains in test support.

Both history buffers allocate capacity for all pixel/layer lists. With GI, lens, and reservoir disabled, each ownership buffer uses `36*C` bytes per pixel/layer, plus column alignment, where `C=N*grace` for ordinary diffuse reprojection. For grace 1, two layers and N=4 use 506.25 MiB of history at 1280×720, or about 1.98 GiB at 2560×1440. GI/transport retain their existing viewport workset layouts; the separate multiview cache owns its own grace storage. Display images and scene resources are separate. History has no application byte budget. Actual GPU texture, storage-binding and per-buffer limits are checked before settings commit. The Memory tab shows the resource breakdown and device limits. Total available VRAM is not exposed by WebGPU. See [GPU memory reporting](gpu-memory.md).

`renderer.inspectSamples(x, y, layer)` returns original records, normalization-weight sum, reconstructed mean, and luminance sample variance for one history pixel. Coordinates use the renderer's bottom-left film convention; image captures have top-left row order. Readback is explicit and is not part of ordinary rendering. Capture JSON now includes a center-pixel `retainedSampleProbe` alongside settings/camera/timings.

Implementation: [`sampleHistory.ts`](../src/shaders/sampleHistory.ts) defines layout and policies, [`reprojection.ts`](../src/shaders/reprojection.ts) projects records, [`sampleResolve.ts`](../src/shaders/sampleResolve.ts) validates/gathers/traces/reconstructs, and [`render.ts`](../src/render.ts) owns resources and pass ordering. GPU tests cover layout, retention/order independence, reservoir age distribution, reconstruction, capacities, invalidation, visibility/layer reassignment, and repeated camera round trips.

## Secondary rescue planes

Enable **Render → Reprojection → Secondary rescue planes** to supplement the
ordinary primary history with XZ± and YZ± stores. This focused path currently
supports diffuse perspective rendering without GI or lens blur, with the separate
multiview cache disabled. It is opt-in for comparison with the original renderer.
The primary camera-ray peels and backward gather remain in place.

Native raster passes generate depth, geometric normal, triangle and instance IDs
for each auxiliary plane/layer. Separation uses a normal-based footprint estimate
in the perspective/log-depth coordinates, not exact triangle/cell clipping. These
passes discover geometry only; they launch no lighting paths. Static maps are
reused until the camera or geometry changes.

Before primary gather, auxiliary samples are projected by their unchanged world
positions and grouped by exact destination pixel. Their actual camera visibility
and peel are checked, independently of their auxiliary layer number. Primary
records are also classified once per point during movement, so stochastic layer
anchors cannot duplicate one reference across peels. Background references keep
their originating peel. Primary gather can recover these records. After tracing, records displaced from primary
history are retained in a suitable auxiliary cell. Capacity failures can try the
other finite auxiliary projection without displacing its accepted records.
Primary and auxiliary storage do not duplicate a surviving observation.

Presentation adds visible auxiliary observations to primary observations before
normalization. This can produce more than N observations for a display pixel;
each assigned storage cell has capacity N × grace. There is no color splatting, automatic
hole filling, or extra lighting when rendering probability is zero. All worklists
and retained payloads remain on the GPU. `renderer.inspectSecondary()` is an
explicit diagnostic readback.

A failed cell assignment no longer destroys a valid inherited observation while
the GPU population pool has vacant slots. Records that temporarily leave the
cache domain, lack a matching geometric fragment, or exceed a local cell's
capacity remain unassigned in those slots and retry assignment next frame.
Their positions and radiance stay unchanged, including background directions.
Presentation applies the same exact projection and visibility rules to them.
One bit per slot marks this temporary state; `inspectSecondary()` exposes it as
`unassigned`. For those records, reported plane/cell coordinates describe a
storage slot rather than a geometric owner. True pool exhaustion can still lose
records. `renderer.inspectSecondaryMetrics()` reports capacity, retained and
unassigned records, and capacity drops through an explicit small readback.

Auxiliary layers use the camera peel count, and cells use the configured samples
per cell and retention policy. Their horizontal resolutions match the primary
axes; **Secondary depth resolution** controls the log-depth axis. The mapping's
linear range shares `multiview.linearRange` (default 4), and grace reuses
`multiview.reprojectionCapacityScale` (default 2). Their UI controls are under
Reprojection rather than the multiview layout draft. A wide clipping range or
coarse depth resolution can still crowd cells and increase unassigned occupancy.
Memory is included in the cache category.

The regression includes the cube-in-a-corner grazing-angle cases with four/eight
layers and a full 360° orbit. The full-turn case uses N=2, grace 2, linear range 1,
depth resolution 1024, resolution scale 0.4, FAST film jitter, Keep-first, no
reconstruction, and zero rendering probability after population. It verifies that
every original observation and its radiance survive each step of the orbit.
Both 32-step (11.25° per frame) and 360-step (1° per frame) rotations pass.
The latter corresponds to a six-second orbit at 60 FPS; this compares motion
increments, not achieved rendering performance.
The 32×32 render (80×80 viewport at scale 0.4) preserves all **8,192/8,192**
original observations, with no duplicate storage and no pool drops. After the
full turn, the visible count is also **8,192**, matching the initial four layers.
Additional checks cover fresh-growth limits for all three policies, compatible
grace resizing, stationary stability, auxiliary color contributions, hidden-layer
rejection, resizing and allocation release.

Resolution scaling and tighter settings are measured by
`npm run benchmark:rescue`; see [profiling](profiling.md#secondary-rescue-resolution-and-capacity-sweep-2026-12-05).
The 32² regression is not evidence of complete high-resolution correctness:
the larger sweep found transient duplicate ownership, N=1 pixel redistribution,
and real pool exhaustion at very low depth reservations. Exact key retention,
unique storage, and final per-layer pixel coverage are separate validation gates.
