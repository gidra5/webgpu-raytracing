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
multiview cache disabled. It can be toggled for comparison with the original renderer.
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

Own-footprint observations and neighbor-owned observations share a compact prefix.
Its count word packs the total and own-footprint counts into two 16-bit fields.
Neighbor observations may consume at most `C-N` slots, where `C=N*grace`; the
nominal N slots remain available to own-footprint observations. Own observations
inherited through reprojection can use all C slots. This protects coverage but
can reject a neighbor even when a nominal slot is empty. Such losses are reported
as capacity limits, separately from missing depth intervals and discovery failures.

Development captures can compare per-round precomputed winners with independent
evaluation of the same rule in each gather (`rescueOwners=independent`). Winners
are never reused across moving frames. `rescueOwners=backward` compares the
backward-query backend; Keep first normally uses bounded per-cell offers.
`rescueNeighbors=shared` is a diagnostic comparison that allows neighbors to use
nominal capacity too, without changing the allocated memory.

Primary camera tracing stages each fresh observation before retention. At an AA
edge, a jittered ray's geometric peel can differ from the center-ray raster peel.
An observation outside its originating cell's depth interval tries compatible
neighbors, deeper configured layers and auxiliary planes. Transfers can use
grace; fresh growth in the originating camera cell remains capped at N. A valid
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
Only this unassigned population has a compact forward pixel index. Assigned
auxiliary records use spatial backward lookup, not a global forward list.
Count/scan/scatter uses GPU-produced counts and indirect dispatch. One bit per
slot marks this temporary state; `inspectSecondary()` exposes it as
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

**Preserve unassigned samples (fallback)**, under the rescue-plane controls in
Reprojection, defaults to enabled. After ordinary cell assignment, unmatched
inherited records are paired with vacant auxiliary slots and marked unassigned.
Their compact pixel index supports discovery/presentation without claiming that
they occupy a geometric cell. This includes points temporarily outside the
forward domain, crowded cells and points missed by the bounded backward search.
There is no additional lighting work and no separate unbounded archive.

Turning fallback off skips its pending/free-slot compaction, preservation,
projection and index construction/query passes. Unmatched observations are
discarded instead. Toggling does not clear assigned history or reset the sampling
clock; turning it back on cannot recover already discarded records. Reserved
pool/worklist capacity stays allocated so the toggle does not recreate history.
On-demand metrics report zero unassigned records and the per-frame discarded
count when fallback is disabled. A faster full orbit with fallback off also has
a shrinking sample population; compare retained counts alongside frame time.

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

### Count-based Keep-first migration

Keep first now reserves observations that still fit their previous cells before
placing movers. Each source selects a free overlapping primary or auxiliary cell
using the existing geometric ranking. Available primary cells take precedence so
ordinary movers do not consume rescue capacity needed by compressed surfaces.
It offers its source index into that cell's
bounded candidate slots during owner selection. Atomic insertion orders candidate
indices deterministically; the cell then copies the selected immutable payloads.
Unaccepted sources retry the remaining vacancies in subsequent rounds (two rounds
per configured layer, bounded to 4–16 when the camera/maps change). Stationary
frames use one round. This is forward assignment followed by a cell gather, not
the earlier geometry-anchor backward discovery for Keep first. It needs no
active-cell list, prefix scan, linked list, or fallback payload to assign records.
Candidate indices are frame-local addresses, not persistent sample identities.
Other retention policies and the development independent-owner comparison retain
their backward query path.

Both frame banks keep a count per cell. Assigned records occupy a packed prefix;
queries read only that prefix, and capacity checks are constant-time. Compatible
grace increases rebuild counts once from the GPU-copied payloads. Counts exclude
unassigned records. Candidate indices/counts are scratch, initialized at the
start of a placement stage and consumed/cleared by each cell's gather. Auxiliary
payloads use ordinary reads/writes because each cell has one
writer; only shared candidate IDs, flags and counters use atomics. The 40-byte
auxiliary record format is unchanged.
The count-bank selector is uniform data, so swapping frame banks reuses compiled
pipelines; the warmed-frame regression checks that no compute pipeline is rebuilt.

`inspectSecondaryMetrics().unmatched` separates in-domain failures, exits from
the forward angular/depth domain, and deliberate retirement by the selected
policy. Finite and background in-domain failures are counted separately.
Replacing an observation no longer resurrects it through fallback. Counters are
reduced per workgroup; inspection is explicitly requested, with no normal-frame
CPU readback. The development flag `rescueRetentionDiagnostics` additionally
classifies in-domain failures as no free candidate, backward discovery failure,
or remaining competition after the placement round limit. The no-free-candidate
counter is a local occupancy result, not a proof that global rearrangement could
not fit more observations.

### Primary raster geometry and disocclusion

The ordinary pinhole perspective renderer now rasterizes primary depth peels,
independently of the rescue-plane toggle. The same module owns the primary and
four auxiliary maps, records their draw lists in render bundles, and reuses the
maps while camera/geometry/configuration stay unchanged. Primary passes use
reversed-Z depth testing and store linear view depth, geometric normals, triangle
IDs and instance IDs. Primary/auxiliary textures keep their own dimensions to
avoid padding every slice to the largest grid. Alpha cutouts are applied before
depth is committed; both triangle orientations participate in geometric peeling.
An empty preceding layer stops subsequent peels.

The primary maps directly provide ownership, gather and reconstruction anchors.
The former BVH anchor pass and its persistent 32-byte-per-primary-cell table are
removed. Lighting still traces the actual jittered camera ray and its continuation;
primary geometric intersection queries include backfaces and use the same
view-depth clipping range as rasterization. Opaque geometry blocks shadow rays
from either side; cutouts still apply. Single-sided backs encountered by secondary
paths absorb the path. Presentation still classifies each retained
observation against the current ray's ordered intersections. For a closed cube,
layer 0 is the entry and layer 1 normally its exit; layers are intersection order,
not a global front/back partition. Lens/custom projection, GI and the separate
six-view/transport backends retain their existing fallback.

Keep first previously treated storage occupancy as visible coverage. After an
occlusion change, hidden or neighboring observations could fill a primary bucket
and permanently stop fresh camera observations, leaving a noise-density silhouette
of the old view even with reconstruction and motion blur off. The current rule
checks the cell's depth interval and distinguishes own-footprint observations
from neighbors occupying grace. Fresh camera work is capped by own-footprint N,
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
