# Retained samples in depth layers

Lighting work on the diffuse pinhole cache path uses [adaptive ray scheduling](ray-scheduling.md): query or complete-sample budgets replace pixel probability there. The representation and retention rules below remain shared; descriptions of per-pixel tracing refer to the compatibility renderer.

Each pixel in each depth layer retains individual path samples instead of carrying an accumulated color estimate into the next frame. **N** limits fresh population growth; rescue cells retain up to **N + N_neighbors + N_grace** across their three groups. Configure N, depth layers, retention, grace and the shared linear depth range under **Render → Reprojection → Viewport observations and sample retention**. Startup preferences are defined in `src/store.ts`.

**Secondary views** is a separate toggle under **Render → Reprojection**. It extends the GPU rescue cache to the enabled Back, Right, Left, Up and Down directions. **Secondary rescue planes** independently adds XZ±/YZ± planes to each enabled direction; with that toggle off, the additional directions use XY only. Secondary directions preserve viewport and bounce observations; empty geometry-map cells launch no independent lighting paths. With GI enabled, populated retained nodes also receive the shared GI updates.

For this GPU path, **Render → Reprojection → Secondary view layout** configures enabled directions, base axis resolutions and a single layer count per additional view. Forward keeps the viewport resolution, camera peels and secondary depth resolution. All directions share the own/neighbor/grace quotas. The former CPU multiview backend, per-plane customization, deep scaling and selection modes have been removed. The GPU view extension currently requires diffuse, perspective, pinhole rendering with sample transport disabled. GI accumulation is supported.

The baseline descriptions below use GI accumulation and sample movement disabled. Optional [GI accumulation](gi-accumulation.md) adds state and separates primary observations from secondary GI nodes; sparse-cache storage is described in [GI across secondary planes and views](#gi-across-secondary-planes-and-views). The separate [sample transport experiment](sample-transport.md) uses 320-byte records and integration measures. Insertion policy and refinement are separate in both modes.

## Records and reconstruction

The original single-view history uses separate arrays, totaling **36 bytes per sample** without GI, an open lens, or reservoir priorities. The rescue-plane cache uses the sparse 36/40-byte records described below. The 48-byte `HistorySample` struct is a convenient logical value in shader-local code and diagnostic readback, not the stored format. Its fields are:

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

The legacy single-view buffers allocate capacity for all pixel/layer lists. With GI, lens, and reservoir disabled, each ownership buffer uses `36*C` bytes per pixel/layer, plus column alignment, where `C=N*grace`. For grace 1, two layers and N=4 use 506.25 MiB of history at 1280×720, or about 1.98 GiB at 2560×1440. The rescue path instead uses the sparse 36/40-byte records and three quotas described below. GI without secondary structures and sample transport retain their existing viewport workset layouts. Display images and scene resources are separate. History has no application byte budget. Actual GPU texture, storage-binding and per-buffer limits are checked before settings commit. The Memory tab shows the resource breakdown and device limits. Total available VRAM is not exposed by WebGPU. See [GPU memory reporting](gpu-memory.md).

`renderer.inspectSamples(x, y, layer)` returns original records, normalization-weight sum, reconstructed mean, and luminance sample variance for one history pixel. Coordinates use the renderer's bottom-left film convention; image captures have top-left row order. Readback is explicit and is not part of ordinary rendering. Capture JSON now includes a center-pixel `retainedSampleProbe` alongside settings/camera/timings.

Implementation: [`sampleHistory.ts`](../src/shaders/sampleHistory.ts) defines layout and policies, [`reprojection.ts`](../src/shaders/reprojection.ts) projects records, [`sampleResolve.ts`](../src/shaders/sampleResolve.ts) validates/gathers/traces/reconstructs, and [`render.ts`](../src/render.ts) owns resources and pass ordering. GPU tests cover layout, retention/order independence, reservoir age distribution, reconstruction, capacities, invalidation, visibility/layer reassignment, and repeated camera round trips.

## Secondary rescue planes

### Sparse retained payloads

With rescue planes enabled, XY and all auxiliary planes keep dense layer-zero lookup and sparse deeper-cell directories with 8×8 occupancy masks. A cell contains ordered own, neighbor and inherited-grace handles. Only occupied slots allocate geometry/radiance payload, including on layer zero. Empty quota slots reserve no payload. Tile masks and cell indices are separate from the point arena.

GI-off records use 36 bytes, or 40 with Reservoir priorities. GI records use 52 or 56 bytes and include residual error. Ownership and the update hash are transient; persistent neighbor hashes are removed. Positions and radiance remain f32. The shader-local value and diagnostic readback can be larger than the stored record.

Cell-index and sample-payload reservations grow independently. Overflow retries the same frame and sampling clock before either bank commits. Compatible capacity changes copy surviving records on the GPU. The previous bank stays immutable during each attempt. Predicting occupied deep cells may reserve cell indices in workgroup batches, but does not reserve their empty sample payloads.

Each arena copies a small allocation-status block at frame end. Maintenance does not download positions, colors, geometry maps or per-cell counts. These readbacks still accompany the current completion wait; asynchronous scheduling and further scratch compaction remain outstanding. Inspection follows point handles rather than assuming adjacent logical slots have adjacent payloads.

Raster geometry attachments and frame scratch counters/worklists remain dense.
Sparse allocation therefore does not imply that total memory or frame work
scales only with finite surface occupancy.

This path retains finite surface observations only. Primary-ray misses never
enter a layer bucket or the unassigned fallback pool. A fresh layer-zero miss
can participate in the current frame's silhouette antialiasing through transient
observation staging; misses on empty deeper peels create no observations.
Otherwise presentation queries the selected background directly for a native raster
miss, sharing one lookup across that pixel's empty peels. Its output alpha is
zero: direct background color is not a retained sample or a convergence count.
Reconstruction does not replace confirmed empty sky with neighboring surfaces.
An unsampled opaque surface still blocks the sky and remains empty at rendering
probability zero. Plain sky is the same constant gray radiance used by surface
paths (`0.2 × environmentIntensity`); disabled sky is black. Camera misses use
the background lookup in adaptive, legacy and transport rendering. Resumed
specular chains use the secondary-ray environment lookup even when the miss is
the first segment of that job, preserving the result across job boundaries.
No separate directional-history buffer is allocated.

Presentation records occupied-layer bits for every grid coordinate, reusing
finished offer counters during its existing classification pass. All five
planes skip empty layers and stop once no deeper occupied bit remains. The mask
contains only finite retained surface samples. An empty retained bucket alone cannot
terminate a search: eviction, capacity, or admission can leave a gap before a
populated deeper bucket. Previous-frame searches still traverse all configured
layers, without an arbitrary depth cutoff.

Enable **Render → Reprojection → Secondary rescue planes** to supplement the
ordinary primary history with XZ± and YZ± stores. This focused path currently
supports diffuse perspective rendering with or without GI, without lens blur. It can be toggled for comparison with the original renderer.
The primary camera-ray peels remain in place. A shared backward gather handles
the primary and all four auxiliary planes, across every cache layer.

Native raster passes generate depth, geometric normal, triangle and instance IDs
for each auxiliary plane/layer. Separation uses a normal-based footprint estimate
in the perspective/log-depth coordinates, not exact triangle/cell clipping. These
passes discover geometry only; they launch no lighting paths. Static maps are
reused until the camera or geometry changes.

Each finite cell has a cached depth interval derived from its raster fragment's
geometric triangle plane over the expanded cell footprint. XY uses perspective
depth; auxiliary planes include the logarithmic depth mapping and unequal axis
resolutions. Admission checks this interval on all five planes, without requiring
the same triangle identity. Singular projections defer to another cell/plane.
Ranges are not clipped at layer-center midpoints: that would exclude valid parts
of sloped surfaces at silhouettes. Separate cell ranges can overlap; colors are
never merged to widen a range. Current camera visibility remains a reuse rule.

Backward gathering projects the destination cell's footprint and depth interval
into the previous grids, including clipping against the previous near plane.
The resulting search bounds include source cells' overlap, replacing the fixed
neighbor radius for finite migration. Previous retained fragments supply
additional search hints; admission still needs a compatible current depth range.
A raster coverage gap can therefore leave no assigned cell, counted separately
from capacity. Searches remain bounded by the
configured grids and layer count, without walking indefinitely through surfaces.
At a cell footprint of 1.5 pixels, half-open owner regions overlap by .25
pixel on each side. Mixed surfaces may share a cell; triangle/normal identity is
not a storage rejection rule. Distance to the anchor and normal agreement rank
eligible owners, with a fixed cell-index tie break. Capacity is frozen within
each retry round. A source has only one canonical owner; no racing atomic claim
arbitrates ownership. Retries can use remaining capacity on other layers/planes.
The previous sample bank remains immutable throughout gathering.

Each cell has three separate contiguous groups within one compact bucket:

| Group         | Capacity setting                        | Admission                                                                               |
| ------------- | --------------------------------------- | --------------------------------------------------------------------------------------- |
| Own footprint | `gBuffer.samples` (N)                   | Fresh or inherited points inside the ordinary footprint                                 |
| Neighbors     | `gBuffer.neighborSamples` (N_neighbors) | Fresh or inherited points inside the expanded footprint, outside the ordinary footprint |
| Grace         | `gBuffer.graceSamples` (N_grace)        | Inherited points whose matching regular group is full                                   |

All admissions must fit the destination depth interval. Default capacities are
1/1/1; each auxiliary and primary cell can hold their sum. Neighbor and grace
capacities can be zero. One count word stores three eight-bit counts; payload
ranges are own, then neighbors, then grace, with no per-record category tag or
separate full-grid payload arrays. Reprojection reclassifies observations in the
new cell, filling its regular group before grace. Fresh observations never use
grace. Primary replacement policies operate within the own group without
replacing neighbor or grace records. Pending fresh transfers fill regular-group
vacancies; they cannot expand into grace or bypass a rejected primary proposal.
Presentation skips own observations in neighboring current XY cells and neighbor
observations in the target XY cell; grace and auxiliary planes retain exact
projection and visibility checks.

`multiview.reprojectionCapacityScale` controls only ordinary single-view history without rescue cells; it does not size rescue buckets. The three rescue quota
controls are under **Render → Reprojection → Viewport observations and sample
retention**. Quota edits recreate resources and reset history.

Development captures can compare per-round precomputed winners with independent
evaluation of the same rule in each gather (`rescueOwners=independent`). Winners
are never reused across moving frames. `rescueOwners=backward` compares the
backward-query backend; every ordinary retention policy uses bounded per-cell offers.

Primary camera tracing stages each fresh observation before retention. At an AA
edge, a jittered ray's geometric peel can differ from the center-ray raster peel.
An observation outside its originating cell's depth interval tries compatible
neighbors, deeper configured layers and auxiliary planes. Fresh transfers use
only the own/neighbor groups; grace is reserved for inherited observations. A valid
fresh observation rejected by retention can contribute to the current image
without becoming temporal history. Policy-rejected proposals are display-only,
so redistribution cannot bypass Replace oldest or Reservoir decisions.

Scratch storage adds eight bytes per geometric cell for cached intervals and
40 bytes per possible fresh observation for staging. Interval maps rebuild with
camera, geometry or layout changes. Only staging birth words need clearing each
frame. Count and ownership columns are reused for presentation, as described below.

Presentation gathers current neighboring cells on every plane and layer before
normalization. Auxiliary queries bound the projected pixel's depth span using
the geometric anchor's tangent plane, with neighboring geometric hints for
under-covered pixels. Every retrieved observation must still project into the
exact display pixel and pass camera visibility/peel checks, independently of its
storage layer. No color is copied from a neighboring pixel. This can produce
more than N observations for a display pixel;
each assigned storage cell has capacity N + N_neighbors + N_grace. There is no color splatting, automatic
hole filling, or extra lighting when rendering probability is zero. All worklists
and retained payloads remain on the GPU. `renderer.inspectSecondary()` is an
explicit diagnostic readback.

Unassigned fallback has been removed. An inherited observation that cannot fit
any compatible cell is discarded; no overflow archive, fallback bitset, free-slot
compaction queue, or fallback pixel index is allocated. There is no fallback
toggle. Placement diagnostics still attribute lost observations to range,
capacity, discovery, or competition. The existing source-status columns are
reused for presentation; generic bucket worklists are no longer part of this
path. Background misses remain transient or are queried directly.

Presentation now projects/classifies every retained current record once, after
fresh tracing and retention finish. One `u32` display-cell ID identifies its
exact pixel and visible camera peel, or invalid. The dead owner-key scratch
column is reused for these IDs; no persistent per-sample allocation is added.
Pixel/layer gathers reject unrelated IDs before loading RGB or reprojecting.
Visibility uses the existing cutout/triangle/orientation logic and is evaluated
at most once per record per frame, rather than once per output peel. Results
are not reused across moving frames. Development captures can compare the old
inline checks with `rescuePresentation=inline`; normal builds use classification.

The same pass counts classified observations per output pixel/peel. It reuses
the primary-to-old-source mapping column, whose lifetime ends after tracing;
only integer counts are atomic, never colors. Outputs with no eligible samples
write zero and skip neighborhood searches. Gathering stops once all observations
known to belong to that output have been found. The existing bounded neighbor
recovery remains for nonempty outputs whose samples have not yet been found.
This neither adds observations nor relaxes exact pixel/visibility ownership.

On backward-query backends, ownership also checks discoverability: a destination must
actually be able to visit the source through its geometric anchor or retained-
fragment hint. Ranking an unreachable cell used to strand observations despite
available, reachable alternatives. The same deterministic rule is used by
precomputed and independent ownership evaluation. Keep-first's bounded offers
deliver the selected source directly to the cell; they do not need this previous-
grid discovery check. Both backends use the same presentation eligibility rules.

After presentation consumes the count column, it stores a source-record index
there for the displayed pixel/peel. Reconstruction reads that record from primary
or auxiliary storage, instead of treating a mixed-surface storage cell as camera
geometry. Real display holes receive geometry anchors even if the corresponding
primary storage cell is occupied. Neighbor consensus, temporal geometry and
confidence use the displayed population; they do not infer independent evidence
from unrelated primary buckets. No representative position/normal array is added.

The regressions include grazing-angle cases and full cube/room orbits. With the
unassigned archive removed, the room orbit checks that retained records are a
unique subset of the initial finite population, preserve radiance, and account
for every loss through placement metrics. The 32-step room fixture uses own/
neighbor/grace quotas 2/2/2, linear range 1, depth resolution 1024, Keep-first,
FAST film jitter and zero rendering probability after population. Its 32×32
render starts with 3,252 finite records and ends with 1,514; points leaving the
forward cache or failing placement are no longer archived. A separate isolated
cube at footprint 2 retains all 126/126 finite records through its full orbit.
The 360-step room fixture remains available; it was not rerun for this revision.
Earlier 8,192-record results included background directions and unassigned
fallback and do not describe the present cache. Additional checks cover group
quotas, all three primary retention policies, zero-sized neighbor/grace groups,
stationary stability, auxiliary contributions, hidden-layer rejection, resizing,
and allocation release.

Resolution scaling and tighter settings are measured by
`npm run benchmark:rescue`; see [profiling](profiling.md#secondary-rescue-resolution-and-capacity-sweep-2026-12-05).
The historical forward-assignment sweep found transient duplicate ownership,
N=1 pixel redistribution, and real pool exhaustion at very low depth reservations.
Exact key retention, unique storage, and final per-layer pixel coverage remain
separate validation gates for the shared backward implementation.

For assignment diagnosis, the development URL flag `rescueDiagnostics` enables
`renderer.inspectSecondaryFailures()`. Capture occurs before overflow retention,
and explicit inspection reports finite in-domain records, primary occupancy and
failure counters. Ordinary frames have no probe allocation or dispatch. The
`RESCUE_DIAGNOSTICS=1` benchmark replays mixed-surface storage and 1.5×/2× eligible
owner footprints without using unassigned slots. It also probes neighboring-cell
discovery independently of storage. These strict-surface counterfactuals describe
the earlier admission rule, not current mixed-surface owner eligibility. See the assignment-cause
section of [profiling](profiling.md).

### Stable point-pool growth and memory pressure

The stable point pool includes records, reference marks, free handles and frame
metadata in one logical address space. Small pools use one storage binding.
When that reaches the smaller of `maxBufferSize` and
`maxStorageBufferBindingSize`, a second page can be allocated on demand. On the
2 GiB-per-binding device this raises the device ceiling to approximately 4 GiB.
`reprojection.pointPoolMiB` separately limits the complete logical pool, including
allocator and frame metadata. Its default is 3072 MiB; changing it rebuilds the
cache. Exhaustion uses the existing retention/replacement rules rather than
requesting another page beyond this limit. Scene textures, geometry and other
renderer buffers are additional allocations.
The control lives under Memory → Memory limits.

Migration's unreferenced records are reclaimed before lighting jobs, so newly
revealed cells can use their slots in the same frame. At the physical pool limit,
directional PBR replacement policies also recycle records from other cells when
the camera-deficit pyramid reports missing visible coverage. Per-cell replacement
alone cannot admit into an empty cell when all physical slots live elsewhere.
Eviction prefers the policy's least-preferred query in each eligible cell, protects
current-view pending paths, and atomically preserves at least N visible records
per pixel. Complete position/incoming-ray groups are retired together rather
than selectively deleting reflection/refraction branches. Keep-first does not
perform this global replacement.

Recycling is GPU-only and bounded by the current batch capacity. The deficit
pyramid excludes the separate uniform camera-refresh proposal, so a fully covered
image does not continuously evict records. A previously unused priority-control
word and the existing migration/indirect scratch hold the release budget; no new
point pool, worklist or readback is introduced. Cell owners return retired handles
directly to the existing free stack before the tracing pass.

Point handles and record layout do not change. Shader word access routes to the
appropriate page, including records or metadata spanning the boundary. Paging
needs one additional storage binding; the prepared pipelines' binding budget is
checked before promotion. Allocation failure retains the existing cache. WebGPU
does not expose free VRAM, so the logical ceiling is not a residency guarantee.

Large allocations grow by 25%. Once paged, growth retains the first page, copies
only a replaced second page, and relocates marks/free handles through a small
temporary buffer. Frame destinations/owners are rebuilt. It does not duplicate
the entire multi-page pool. The Memory tab counts each physical page and reports
its current layout; explicit readback and sparse inspection address both pages.

Pool-capacity growth reuses shared cell admission/presentation scratch and both
count banks. Point metadata lives in the pool, so only its runtime header and
buffer bindings change; capacity alone does not reset cache assignments or
recreate the unchanged scratch allocation. Replacements of at least 64 MiB drain
prior GPU readers before allocation, complete the copy, and destroy the old pool
before publishing the new bindings. A single-page replacement still needs both buffers, but
dependent allocations no longer overlap an unfinished copy and previous frames.
The 2560×1440 reference-default stress check passed 240 stationary frames through
growth to the device's original 2 GiB pool binding limit without validation errors or device
loss. This addresses allocation churn; the reported driver hang was not reproduced.
Paging is tested with a forced small limit: promotion, second-page growth,
cross-page records/inspection, reference/provenance marks, free-stack reclamation,
and a failed replacement preserving old data. Whole-renderer tests exercise paged
frame metadata with GI enabled and with directional PBR.

Stable-cache dispatches no longer reserve the worst-case number of path
vertices before tracing. Cold frames reserve one primary point per scheduled
job, capped by the device limit. Fresh admission uses bounded workgroup reservations
and requests growth asynchronously when accepted points need it. A replacement
reuses its exclusively owned victim handle after tracing. GI clears the victim's
pending corrections and does not reuse points born in the current frame before
their seed commits. If reservations run out, later admission rounds can replace
existing points even in a partially populated group. Keep first retains its old
points instead. A failed growth request therefore does not stop the ray budget
or write past the pool; the cache remains bounded by its actual capacity.

### Count-based migration for every retention policy

Every ordinary retention policy uses indexed per-cell offers for migration.
Keep first reserves observations that still fit their previous cells before
placing movers. Each source selects a free overlapping primary or auxiliary cell
using the existing geometric ranking. Available primary cells take precedence so
ordinary movers do not consume rescue capacity needed by compressed surfaces.
It offers its source index into that cell's
bounded candidate slots during owner selection. Atomic insertion orders candidate
indices deterministically; the cell then publishes the selected point references
(or copies immutable payloads on the nonshared path).
Unaccepted sources retry the remaining vacancies in subsequent rounds (two rounds
per configured layer, bounded to 4–16 when the camera/maps change). Stationary
shared-cache frames reuse their assignments. This is forward assignment followed by a cell gather, not
the earlier geometry-anchor backward discovery for Keep first. It needs no
active-cell list, prefix scan, linked list, or fallback payload to assign records.
Candidate indices are frame-local addresses, not persistent sample identities.
Replace oldest and Uniform reservoir sort contested offers using their own age
or stable random priority rules, then apply the existing own/neighbor/grace
admission rules. They no longer rediscover selected sources through backward
geometry queries. The development backward-only and independent-owner comparisons
retain their backward query paths. Stationary shared-cache frames skip migration
rounds entirely when the geometry and layout are unchanged.

Both frame banks keep a count per cell. Assigned records occupy a packed prefix;
queries read only that prefix, and capacity checks use its three group counts.
Quota edits reset history. Candidate indices/counts are scratch, initialized at the
start of a placement stage and consumed/cleared by each cell's gather. Auxiliary
references use ordinary reads/writes because each cell has one writer; shared
candidate IDs, flags and counters use atomics. Migration reuses the existing
offer scratch and point records without adding payload buffers.
The count-bank selector is uniform data, so swapping frame banks reuses compiled
pipelines; the warmed-frame regression checks that no compute pipeline is rebuilt.

`inspectSecondaryMetrics().unmatched` separates in-domain failures, exits from
the forward angular/depth domain, and deliberate retirement by the selected
policy. Finite and background in-domain failures are counted separately.
Replaced observations are retired rather than re-admitted elsewhere. Counters are
reduced per workgroup; inspection is explicitly requested, with no normal-frame
CPU readback. The development flag `rescueRetentionDiagnostics` additionally
classifies in-domain failures as no free candidate, backward discovery failure,
or remaining competition after the placement round limit. The no-free-candidate
counter is a local occupancy result, not a proof that global rearrangement could
not fit more observations.

### Primary raster geometry and disocclusion

The pinhole perspective renderer collects fragments for all depth layers in one
raster pass per atlas. The primary view uses reversed Z. The four auxiliary
planes and additional views occupy independent viewport regions. On devices
with small buffer limits the renderer uses scissored strips with the same
viewport transform. Camera, geometry or configuration changes trigger a
rebuild. Stationary frames reuse the maps.

Hardware selects the front surface after clipping and alpha testing. Both
triangle orientations participate. For multilayer maps each fragment also
reserves a unique slot for its linear depth and triangle-instance token. A
compute pass sorts distinct depths, applies the surface separation threshold,
and reconstructs normals and identities. Optional visibility diagnostics carry
the fragment's quad model through the same selection. Deeper layers are
approximate in dense geometry. See [fragment stack limits and measurements](adaptive-depth-binning.md).

The primary maps directly provide ownership, gather and reconstruction anchors.
The former BVH anchor pass and its persistent 32-byte-per-primary-cell table are
removed. Lighting still traces the actual jittered camera ray and its continuation;
primary geometric intersection queries include backfaces and use the same
view-depth clipping range as rasterization. Opaque geometry blocks shadow rays
from either side; cutouts still apply. Single-sided backs encountered by secondary
paths absorb the path. Presentation still classifies each retained
observation against the current ray's ordered intersections. For a closed cube,
layer 0 is the entry and layer 1 normally its exit; layers are intersection order,
not a global front/back partition. Lens/custom projection, legacy GI without secondary structures, and sample
transport retain their existing geometry-query paths.

Keep first previously treated storage occupancy as visible coverage. After an
occlusion change, hidden or neighboring observations could fill a primary bucket
and permanently stop fresh camera observations, leaving a noise-density silhouette
of the old view even with reconstruction and motion blur off. The current rule
checks the cell's depth interval and distinguishes own-footprint observations
from neighbor and grace observations. Fresh camera work is capped by the own group N,
not total bucket occupancy. The earlier transient fresh-space reservations are
removed. Fresh edge observations that belong to another geometric peel are
staged and routed to compatible cells after tracing, as described above.

Zero rendering probability stages no fresh observations and launches no new lighting
paths. At low probabilities, newly exposed surfaces still refill gradually. The
regression moves behind a foreground wall and back out: the old implementation
left 100 of 1,024 displayed pixels permanently empty despite p=1. The corrected
path fills every pixel with foreground radiance, with fallback/reconstruction off,
at grace 1 and 2. Other tests check entry/exit IDs and normals for single-sided
meshes, thin parallel surfaces, textured cutouts, and static-map reuse.

### Outward radiance and sideways coverage

Geometric peeling does not reverse a single-sided material's shading hemisphere.
Its cached diffuse radiance belongs to the outward normal, even when an exit peel
observes it from inside the object. Only explicitly double-sided materials flip
their shading and offset normals toward the incoming ray. Previously both normals
were flipped unconditionally, and shadow queries ignored opaque backs. This made
an unlit rear face as bright as the front. A closed-cube regression checks lights
on either side, an opaque back-facing blocker, and the same blocker with a cutout.
Diffuse BRDF/PDF evaluation also avoids view-dependent half-vector calculations.

The displayed Image view culls single-sided backs using the current primary raster
normal and material sidedness, including when reconstruction or hole filling is
enabled. It walks forward from the selected geometric peel to the first front-
facing or explicitly double-sided surface (or background). A backface is skipped,
not replaced with opaque black. Selection uses geometry rather than sample count:
an unsampled front-facing surface still blocks deeper colors. Enough configured
peels are required to represent the surface behind the culled backs.
Raw linear captures and geometry diagnostics retain the two-sided peels;
display culling does not delete their cached samples or reverse their lighting.

This is separate from Keep-first fresh admission and from coverage after movement.
The sideways cube/wall regression uses three peels, no new observations, no
fallback, and no reconstruction. It checks retained identities, unchanged radiance,
and presentation of every visibility-classified observation. The disoccluded wall
interior remains covered. A one-pixel silhouette strip can still be empty: a wall
point can remain occluded while the old foreground point moves into a neighboring
pixel. Neither point is lost. Exact point projection deliberately does not fill
that gap with a neighboring color or force new lighting work.

With `?rescueDiagnostics`, counter 16 counts presentation visibility queries,
17 accepted observations, 18 gathered observations, and 19 accepted observations
missed by presentation lookup, summed across display peels. These counters compile
out of ordinary frames. Coverage holes and rejected/evicted samples must be
measured separately; finding all accepted observations does not guarantee that
each display pixel contains a retained point.

## GI across secondary planes and views

The GPU rescue cache supports diffuse GI with all three retention policies. The
viewport observation pass still uses the existing ray generator and path tracer.
Its secondary hits and GI-update hits enter a bounded candidate pool, are initialized
with the same finite-depth integrator, and compete for ordinary own/neighbor
quotas. Only reprojected records may grow into grace. Overflowed candidates are
reported as dropped hits; there is no unassigned overflow archive.

Sparse GI records store updates, last update, lighting/orientation flags and residual error alongside the ordinary point data. They use 52 bytes, or 56 with Reservoir retention; GI-off records use 36 or 40 bytes. Record width is stored in the sparse header and shared by allocation, copying, inspection and both primary/auxiliary codecs. Ownership and neighbor hashes are not stored in the point record.

After migration and primary tracing, fresh hits are admitted before GI indexing.
An exact position/instance/triangle/oriented-side hash selects one shared node,
preferring evolved state over new seeds. The temporary hash, work references and
atomic correction buffers are sized from the allocated sparse arenas rather than
all theoretical view/layer cells. A small immutable grid-descriptor table lets
GI address primary and auxiliary sparse payloads through the same accessors,
including progressive endpoint reuse. GI reads the frozen radiance field, publishes
signed corrections atomically, commits once per shared node and copies its value
and counters to matching references. Geometric keys are never rewritten during
indexing/lighting updates.

GI lookup projects endpoints into all enabled planes and searches neighboring
cells through every configured layer. Progressive BRDF gathering uses the existing surface reconstruction and path integrator. Newly discovered secondary hits are seeded and admitted for subsequent updates. Independent-reference pair preconditioning and selection walks have been removed.
Only populated retained nodes receive GI updates. Pausing GI or setting rendering
probability to zero preserves migration but suppresses new lighting work.

All active cache layout controls live under **Render → Reprojection**. The
**Secondary view layout** disclosure stages axis/layer edits until Apply; the
old separate Multiview cache settings section is removed. Saved settings retain
their existing multiview keys for compatibility. Lens, custom projection and
PBR restrictions remain, and experimental sample transport keeps its own path.

Keep first preserves existing point records in a stationary cache; GI continues
updating their radiance and counters. Retained GI records are presented once.
Presentation uses retained radiance wherever a visible retained sample exists.
Fresh finite-depth observations contribute only to otherwise uncovered
pixels/peels, so they cannot dilute an evolved field. Current background
observations remain eligible for silhouette coverage. A
stochastic radiance estimate can increase or decrease as it refines, especially
while update counts are small; Keep first does not freeze lighting values.

GI arena capacities and workset offsets are runtime descriptor values. Growing
a sparse payload updates its bindings and GI workset without changing shader
source or recompiling pipelines. Pixel rendering probability remains a frame
uniform, including transitions to and from zero.

NEE suppresses secondary emitter hits only in the camera-path estimator. When
publishing a bounce observation into the GI field, restore that point's own
emission. Keep the recursion suffix unchanged so preceding vertices do not count
the same emitter again alongside NEE. Stored field radiance and the
emission-subtracted indirect continuation must use this same convention.

Reconstructing a GI point from an exit peel follows the same sidedness rule as
ordinary path tracing: a single-sided material keeps its outward shading and
ray-offset normals. Only double-sided materials orient both normals to the stored
side. Flipping only the offset normal launches visibility rays inside the surface
and can keep otherwise lit retained points self-shadowed after reprojection.

A full storage bucket is not evidence of visible coverage. Camera sampling checks
the exact visibility and camera peel of its stored points before skipping work.
A center-anchor tangent-plane match is insufficient at silhouettes: a matching
point can still be occluded at its own subpixel position. Exact visibility is
cached in unused GI flag bits, refreshed during camera movement, and reused by
presentation while the camera is stationary. Reprojected own-group records from
a hidden sheet move to spare grace slots before new visible observations enter
the nominal own group; their positions, radiance and GI counters are preserved.
When hard quotas prevent admission, an already traced visible observation can
still supply the current uncovered pixel. A small GPU pass uses retained-coverage
flags in the existing count scratch buffer; no new resident cache is allocated.

Camera film jitter stays a few `f32` ULPs inside its sampling footprint. A unit
draw below one can otherwise round onto the next integer pixel when added to a
large screen coordinate; the later world/view round trip then assigns the point
to a neighbor. Fresh primary GI observations carry their generating ray's known
camera peel instead of repeating a numerically different visibility ray.

Presentation counts describe eligible records, not successful neighborhood
discovery. The retired offer scratch column therefore stores one classified
retained source per output pixel/peel. If geometric gathering finds no finite
support, presentation reads that exact source without another visibility test.
Fresh observations remain addressable until gathering finishes and supply only
otherwise-uncovered pixels; they do not dilute an available retained GI estimate.
This introduces no persistent sample archive or new resident buffer.

A finite camera observation rejected by retention still uses the progressive GI
continuation against the frozen retained field. It must not repeatedly display
its direct-only seed in shadow simply because its subpixel surface did not fit
a cache bucket. This frame-only lighting evaluation does not publish GI updates
or admit an unassigned record to persistent history.

**Render → GI accumulation → Warm start new GI points** is enabled by default
for progressive GI with secondary cache structures. It seeds a new diffuse point
from a nearby established record on the same instance, triangle and oriented
side. The search is bounded by a world-space radius corresponding to about two
primary pixels, and requires at least four GI updates on the source. It never
copies a neighbor's identity, position, age or update count. Without compatible
support, ordinary traced initialization remains available.

Initialization is an approximate starting estimate for the iterative GI field,
not another independent Monte Carlo observation. The new point starts with one
initialization step, then uses the unchanged diminishing-step update schedule.
Its own emission is preserved. Frame-only observations rejected by retention
can use the same starting estimate. Shadows or material detail can therefore
briefly inherit spatial initialization error before refinement corrects them.

After migration and ownership resolution, one GPU pass reads the frozen surviving
previous estimates and stages priors in the existing GI correction scratch. A
second pass commits them and clears that scratch before lighting updates begin.
New points cannot initialize one another. No additional sample payload or resident
GPU buffer is allocated. The toggle is a uniform update: it affects subsequent
initialization without clearing history or recompiling pipelines. It is inactive
outside the progressive secondary-cache GI path.

### Directional reflections and refractions

Render → Sampling → Directional samples now enables the adaptive reprojection
cache for metallic/roughness shading as well as diffuse shading. The reference
scene enables this path with Replace oldest and GI propagation disabled.
Reflection and refraction events at primary and subsequent hits publish their
position, incoming direction and completed incident-light estimate through the
existing cache admission passes. No persistent path queue or new GPU buffer is
introduced. The ordinary per-cell quotas, depth intervals and finite cache
volume still determine whether each observation can be retained.

PBR directional records additionally hold the generating outgoing direction and
sampled RGB transport factor (24 bytes). A negative PDF tags a discrete or direct-only event. For sampled reflection
and transmission, its magnitude retains the proposal probability. Zero-weight
continuations terminate immediately; their direct-only records carry no
incident-light update and never supply derivative fits or reconstruction donors. Mirror and glass packets have
zero display weight for a different outgoing direction and do not count toward
current visible coverage. Glass keeps Fresnel reflection, total internal
reflection, the radiance eta-squared factor, and correct origin offsets at both
interfaces. Emitter and environment hits after a discrete event keep their full
contribution. Glossy continuous observations instead use the current BRDF and
the original proposal PDF. Lambertian direct lighting is view independent and reuses all compatible
observations. Other current-view direct-light estimates are averaged
separately from reused incoming lighting so unrelated old direct observations
cannot dilute them. While a pixel mixes current and old view-specific direct
observations, stochastic presentation conservatively collects its full list;
otherwise an early stop could skip every current direct estimate. This flag
reuses the existing count/offset metadata.

Replace oldest continues camera sampling after coverage reaches the nominal
sample target, at a lower priority than empty pixels and missing view-specific
lighting. New observations can therefore refresh full cells for the new
view. Primary own slots prefer currently usable observations over invisible
secondary packets, including when both were born in the same frame. Other
planes and overflow groups continue retaining alternate directions. A zero ray budget still launches no lighting work; a moved mirror or glass
surface can remain empty until a compatible observation is rendered. Camera
movement preserves the sampling clock. The compatibility PBR path remains
available with Directional samples disabled.

Jacobian and Hessian options retain four input coordinates. Reflection and
transmission use separate hemisphere charts, avoiding the stereographic pole at
normal-incidence transmission and preventing cross-hemisphere derivative fits.
Optional cache fill chooses a current-view event before reconstructing its
incident lighting; generated points retain update count zero until traced.

Directional Hessians store the ten unique RGB coefficients of their symmetric
4×4 tensor, rather than sixteen triples. Decoding exposes the full tensor;
encoding averages transposed coefficients, preserving the Taylor quadratic even
for nonsymmetric inputs. Including the specular connection below, the PBR record
with RGB Jacobian and Hessian is 82 words (328 bytes), with no half-float
quantization of those RGB coefficients. Optional optical coefficients described
below extend this record separately.
Fitting is dispatched and its kernel prepared only while GI propagation, cache
fill or presentation Taylor fill consumes derivatives. The storage toggles keep
their layout independently, so enabling a consumer preserves retained points;
the existing staggered fit refreshes their coefficients.

Point-allocation pressure is read once per fresh source search/admission
iteration, not repeatedly inside each candidate test. On device loss the canvas
device is no longer considered current and the renderer stops submitting frames;
failed outstanding mappings cannot turn into new allocation work.

Owner selection uses a free exact-footprint primary slot before searching rescue
planes for every retention policy. The remaining search ranks vacant groups
ahead of replacement candidates, then applies the geometric score. Replace
oldest therefore cannot continually overwrite a coarse auxiliary cell while
leaving representable primary pixels empty. This prevents logarithmic-depth
bands on grazing surfaces without changing the ray budget, footprints or quotas.

Directional PBR observations also retain one 16-word (64-byte) specular
connection: the last metallic/transmissive surface's world-space origin,
outgoing direction, face/object identity, RGB transport multiplier and local
lighting sum, plus packed depth/status and the last-work frame. Intermediate
vertices are folded into this prefix while the job's temporary path is still
available. One further word counts independent BSDF proposals separately from tail refinements, bringing the added payload to 68 bytes per PBR record. There is no persistent path list or additional continuation queue.

The ordinary point-importance tree considers pending connections every frame.
A selected job resumes at that outgoing ray, advances at most one new
metallic/transmissive hit, and stages its update for the existing cell admission
writer. Multiple jobs cannot race in-place writes or advance a point several
steps within one frame. Once the ray reaches a diffuse/other surface, later jobs
evaluate its tail with the normal tracing depth and fold the result through the
saved prefix. Misses and absorbing events close the connection; roulette after
eight interfaces bounds cycles. These are jobs in the common ray allowance;
zero allowance freezes the connection. Importance normalization uses allocated
points, rather than unused pool capacity, through an existing control word.

PBR query groups use exact position, object/triangle/side and the arriving ray
(the stored direction toward the previous vertex). The selected next direction
is path state, not the query key. Completed paths merge when their endpoint ray,
endpoint identity, depth/status, prefix multiplier/local sum and root transport/
direct term agree. Continuous proposals additionally retain their direction/PDF
identity for presentation's BRDF reweighting. Pending realizations remain separate.

Render → Reprojection → Path reprojection controls both storage and use of an
optical model. It adds 87 words (348 bytes) per PBR point; turning it off removes
those words and uses exact-query specular reuse. The model is independent of the
RGB Jacobian/Hessian switches under Sampling. With both RGB derivatives and path
reprojection enabled, a non-reservoir PBR record is 169 words (676 bytes).

The optical input is root mesh UV (barycentric coordinates for collapsed UVs)
plus a fixed two-coordinate stereographic chart around the original arriving
direction. Outputs are the last specular interface's world-space outgoing ray
origin/direction and the prefix RGB multiplier W and local sum A. First and
symmetric second derivatives are computed by forward automatic differentiation
through triangle intersections, interpolated-normal normalization, reflection,
Snell refraction and transport, and composed when a retained chain extends.

Flat delta chains instead retain up to eighteen interface identities, event
choices and original sampling probabilities in the same optical payload. Their
terminal anchor is a finite hit or an environment direction. Camera translation
unfolds mirror paths exactly; finite refractive paths solve Snell's law with
analytic ray differentials and a bounded Newton solve. Retained points move to
the new root position before cache assignment, including when the ray budget is
zero. Root and prefix transport are reevaluated, preserving observation mass and
the cached terminal lighting estimate. Crossed triangle seams use short normal
probes within the same object and material; paths leaving the actual pane,
changing surface side or crossing a critical refraction boundary are rejected.
Changed segments are checked against scene geometry, including the segment to
the finite terminal hit or the environment. Both endpoints use ray offsets, so
nearby blockers cannot hide inside a distance-proportional exclusion margin.
Failed validation disables the sample's optical model as well as rejecting its
move; the local presentation fallback cannot revive the rejected path. The
camera segment remains covered by normal presentation visibility tests. Trace
lookups may still use approximate cached baselines with independent residual
correction; borrowing a suffix does not certify its geometry for later transport.

Fresh scratch event tags distinguish actual environment escapes from roulette
termination. A killed path has no final scene segment to validate; its zero
observation and mass remain valid. Absorption/backface termination without an
endpoint and stochastic cache shortcuts cannot advertise a complete analytic
path. Scratch-only flags are stripped on stable record decode. No new buffer is
needed. Terminal lighting is still a cached zeroth-order estimate. Curved/glossy events,
emissive intermediate interfaces and longer chains retain the local Taylor
model. No extra point or path buffer is reserved. Pure camera rotation needs no
point transport; translation skips unreferenced pool slots before decoding.

An optical-construction pass reads the already published fresh suffix records
before admission. Tracing does not carry the derivative calculation alongside
BVH and lighting state; no additional path buffer is allocated. The optical
kernel evaluates ten scalar directional jets: four axes give
gradients and diagonal Hessians, and six paired axes recover mixed derivatives
by polarization. It avoids keeping twelve full derivative matrices live per
tracing invocation. Cached stochastic shortcuts reject analytic construction
before doing this work. Optical dispatches are capped at 65,536 jobs, consuming
the same frame allowance through successive indirect batches and reducing the
fresh suffix reservation. There is no derivative fit or additional work queue.
Continuation tracing carries only its existing source handle and transport
payload. The optical pass reads the old model directly from the stable pool,
copies it for tail-only refinement, or extends it for another specular interface.
Optical frames submit migration, tracing and admission in separate command
buffers. Single-buffer frames keep asynchronous GPU ordering. Once the pool
spans buffers, queue completion boundaries between stages avoid the reproduced
D3D12 device hang; this synchronization is restricted to the large paged path.
For the ordinary cache path on devices with at least sixteen storage bindings,
the second pool binding is present from startup as a sixteen-byte placeholder.
Its split point comes from the first buffer's runtime array length. Growing or
activating the second physical page therefore only rebinds resources, without
changing shader source or recompiling the tracing/cache kernels. Legacy GI and
lower binding limits retain deferred paging/binding-limit checks.
The frame's job allowance is unchanged. Fourteen coefficients per
scalar output are paired into f16 storage; all arithmetic uses f32. Nonfinite or
unrepresentable coefficients disable reprojection for that realization.

`node scripts/verify-optical-cache.mjs` explicitly exercises 100 stationary
2560×1440 reference frames, including growth into the second pool buffer. This
allocates several GiB; `--smoke` checks only the runner at a small resolution.
The report is saved to `.cache/optical-cache-check.json`.
`--move` runs 160 frames, moves the camera after frame 80, then holds it still
after frame 112. It also records the camera-deficit pyramid's root to distinguish
continued coverage recovery from a full-pool admission stall. This is explicit
test readback; ordinary rendering does not read the deficit back to the CPU.

Mirror, dielectric reflection/transmission and untextured GGX/cosine proposals
are supported. Glossy paths hold the sampled local half-vector/direction fixed.
Dielectric paths hold the selected branch and its original proposal probability
fixed; changed Fresnel factors enter W. Textured materials currently use the
ordinary path rather than estimating texture derivatives. Triangle margins,
grazing incidence, chart seams and critical refraction angles limit a conservative
local input radius. Topology/event signatures and stored geometric/throughput
coefficients must match when completed paths merge; noisy lighting derivatives
are not merge identifiers. Merging intersects valid radii, averages the local
lighting derivative payload by represented mass, and preserves that mass.

Presentation evaluates eligible retained paths at the new viewing direction;
intermediate trace lookup also accepts nearby root points within the model's
radius. It adjusts the endpoint ray, W and A without mutating the original
expansion point or accumulating Taylor drift. Endpoint lighting and sampled local
lighting are held constant while their transport changes. This is a local
second-order approximation: unrelated occluders and new lighting discontinuities
are not certified by the derivatives. Intermediate trace reuse keeps the existing
independent fresh residual correction. A path obtained through that stochastic
shortcut does not advertise an analytically differentiated optical model.

Presentation weights packets by their represented observation mass. Equivalent
paths add that mass and combine compatible tail observations; refinement does not
add new mass. If a group is full, count-weighted reservoir selection combines its
existing representatives and the new observation into one representative with
their total mass. Thus Keep first cannot repeatedly count an existing branch
while rejecting every new branch. Selection ignores RGB, branch type and completion
status. Other query groups follow the configured retention policy without a
completed-path preference. Replacement retires the victim query's other members
in that cell rather than selectively removing one represented branch. Full
Keep-first buckets still process merge/resampling offers. Directional PBR refreshes
presentation indexing after admission because merging can remove references;
the additive-only Keep-first shortcut remains enabled for other shading paths.
With stochastic stopping enabled, merged packets still
collect their full list; uniform packet stopping would distort unequal masses.

Unfinished prefixes have accumulation count zero and cannot dilute a completed
lighting estimate. Their mass is retained, and current-view pending own points
count toward scheduling coverage so they can finish. Pending extension jobs claim
an existing admission-counter hash slot during tracing, avoiding outcome-dependent
tie-breaking between competing extensions. Claims use existing scratch, cleared
before admission. Staged continuation updates identify the original handle and
birth; resampling retains a winning old handle so discarded-path updates cannot
overwrite another realization. No payload buffers or persistent path queues are
added.

The intermediate-ray lookup chooses a complete representative by observation
mass, before choosing a new BSDF event. Without a usable optical model, position
and arriving direction must match exactly; it searches perspective grids of
enabled views. It does not match the next direction. To correct finite-cache
admission/completion/eviction effects,
the estimator returns baseline B with probability 1/2, or traces a fresh independent
BSDF proposal and returns 2\*F-B with probability 1/2. Its conditional mean is F
for arbitrary B. Signed corrections are retained in linear radiance and folded
into the path's local sum and transport. Reuse and roulette use distinct random
dimensions. Missing groups trace normally. Points stored in auxiliary planes
still receive continuation jobs. Presentation reads all planes' resulting cached
radiance; it performs no extra path traversal. GI propagation remains disabled
for directional samples.

These guarantees concern completed observations at a fixed radiance query.
Budgeted unfinished chains cause transient missing coverage, and optional Taylor
reconstruction or cross-view BRDF reweighting remain approximations; this change
does not establish unbiasedness for the entire interactive image pipeline.
