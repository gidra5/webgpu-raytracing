# Adaptive ray scheduling

Render → Performance budget controls lighting work independently of cache layout and geometry-map resolution. Adaptive scheduling supports diffuse and directional PBR rendering with a pinhole perspective camera and secondary planes or views enabled. All adaptive samples are directional. Shared GI can refine diffuse lighting in either shading model. Lens blur, non-perspective projection, motion blur and primary-only caching use ordinary path tracing.

The budget sizes sampling/GI dispatches, in jobs per internal render pixel or a fixed number of jobs per frame. The default is one job per pixel. An invocation chooses a camera observation, cached-point refinement or fragment discovery target from cache priorities and finishes its lighting estimate. One job can issue zero, one or several ray queries. Invalid targets may produce no sample.

One job per pixel covers the initial front image through stratified traversal without replacement. Zero pauses lighting work. Geometry maps, migration and presentation still run. The old serialized unit field is accepted for compatibility; both old unit values now size job dispatches. There is no unit selector or hard query budget.

## Display and stored layers

The adaptive cache keeps the geometry and retained points for all peels. Presentation produces one radiance image and one representative sample per display pixel. The first raster surface facing the camera or accepting both sides selects the peel. A miss can still have subpixel observations. A hole on a front surface never reveals a hidden layer. All cache planes can contribute to this image, with exact visibility checks stopping at the selected peel. Filtering, bloom and linear image capture use this one image.

In Debug, **CacheLayer** shows the mean stored RGB in a primary cell, including neighbor and grace slots. **Image** and **PrevImage** also inspect raw cells when a deeper layer is selected. This view uses the selected grid's resolution and bypasses display visibility, directional weighting and filtering. Use `inspectSamples(x, y, layer)` to read the individual records. Adaptive `captureLinear()` exposes only layer zero.

After admission, `rescueProjectCandidates` projects retained positions into per-pixel lists across views, planes and layers. The list head occupies the display index. Each link reuses a point's admission metadata. When shared GI needs triangle signatures for its next round of lookups, projection updates them in the same pass.

`rescueGatherPixel` owns one list. It selects the display peel, checks each candidate at its own subpixel position and accumulates its directional contribution. A recent visibility result can be reused when the camera and scene permit it. An observation skipped during movement needs a fresh check. With stochastic stopping, the pixel draws candidates without replacement until enough eligible observations contribute. Merged optical packets and mixed view-dependent direct lighting can require the complete list. Reconstruction reads the representative point left in the display index.

The final job batch checks fresh observations only for pixels still uncovered. Earlier batches preserve fresh fallback contributions before the next batch overwrites their scratch slots. A zero-job frame skips fresh accumulation. Development builds support `?rescuePresentation=classified` to compare against the previous classifier, prefix scans and scatter. Classification diagnostics use that path too.

 GI priority depends on free capacity for new points and on layer, secondary distance, update count, residual error and age for refinements. If the point pool needs space, a raster estimate uses projection, triangle and instance identity, direction and optical state. It prioritizes stale groups before surplus matches. Concurrent releases reserve surplus atomically and keep current matching unfinished paths. Near silhouettes the center triangle can disagree with a valid subpixel sample, so this estimate can change retention. It never authorizes a display contribution.

On Windows, optical path reprojection waits for GPU completion between rendering stages. The Reference scene reproduced a D3D12 device hang with asynchronous submissions even when the point pool fit in one buffer. This workaround costs CPU/GPU overlap. Other single-buffer modes retain their asynchronous submission path.

There is a separate risk during pool growth. Copying a live split pool requires both generations of the point and optical buffers at once. At 1440p with eight layers, this coincided with a jump in Chrome's shared GPU memory and multi-second tracing dispatches. Stage fences cannot shorten an individual dispatch.

For Windows optical rendering with a split pool, the renderer checks whether the front grid's own, neighbor and grace quotas alone could fill the smaller of the configured pool and the default 2,328 MiB budget. If so, it requests that capacity at startup, including metadata for the largest supported optical batch. Device limits still apply. This increases initial memory use while avoiding replacement copies during warm-up. A larger user limit still allows subsequent growth. A rejected startup allocation can fall back to ordinary demand-based growth. The ray allowance, bounce limit and retention policy are unchanged.

To repeat the camera-motion stress test with the Reference scene at 2560×1440, run these commands in PowerShell.

```powershell
$env:OPTICAL_LAYERS = '8'
node scripts/verify-optical-cache.mjs --move
```

## Complete cache-point updates

Camera priority is the number of free own slots in the primary front cell. A cell with two free slots gets twice the weight of a cell with one. Full cells and raster misses have zero weight in this distribution. Neighbor and grace records occupy separate quotas. The discovery hierarchy also uses free own slots across the other grids and can request a first real observation for a synthesized point. A separate hierarchy schedules refinement of stored points. Existing-point jobs start from stored surfaces. Fragment jobs sample their projected triangle footprint and validate triangle, cutout and storage interval. Camera exploration retains a five-percent floor after initial coverage.

Every job finishes in **one compute invocation**. With the default GI setting it evaluates X, traces a BRDF connection to Y and reads retained radiance at Y when available. Missing endpoints receive local lighting estimates and can be admitted alongside the root. Longer configured continuations and GI-off tracing retain their equations. NEE, MIS, visibility roulette, sidedness, local suffix estimates, canonical point keys and damping are unchanged.

In diffuse mode, materials, sampler, shadow-query and vertex data are shader-private temporaries. Directional PBR can persist unfinished optical chains in the sample records. The persistent ray queue is removed. Completed root/secondary observations use existing fresh-result admission scratch; simultaneous estimates at one point pool before one GI commit. Reading a cached endpoint does not create a new observation of that endpoint. Fresh visible results may contribute when retention rejects them.

## Budgeting and dispatch

Each dispatch launches one invocation per scheduled job, with a bounds check for its final partial workgroup. The GPU prepares the indirect dispatch and advances the sampling serial once per batch. There are no query-credit reservations, refunds, atomic credit claims or persistent workgroup claim loops. The job kernel has no diagnostic counters, reductions or workgroup barriers. Completed-job, lighting-query and cache-visibility telemetry is removed from the UI and GPU. GI/transport counter writes and the retention-statistics pass are removed too. Legacy statistics inspection methods return null. Tests audit their own output fixtures instead of adding instrumentation to the application. The integrator retains an execution-step guard to detect bugs instead of publishing unfinished estimates.

Frame work is split into device/storage-sized batches, with a final partial batch when necessary. Actual ray-query counts do not change the number of scheduled invocations. Cache occupancy and convergence choose how that work is distributed among sampling and GI targets.

The retained ceiling is **1,048,576 observations**, bounded initially by the job allowance (64-slot storage minimum) and device dispatch limits and completed-result storage size. This ceiling was selected on the preceding executor; its historical tuning below does not establish the fastest ceiling for complete jobs. Development ?ray-batch=4096, 16384, 65536, 262144, 524288, 1048576 or 2097152 changes it. Lower allowances limit active work immediately. Result scratch reuses its high-water mark during interactive edits to avoid reallocating/recompiling every edit; increasing it prepares affected layout variants while preserving radiance history and sampling serials.

Ordinary frames use a three-slot asynchronous allocation-feedback ring with at most two frames in flight, no inter-batch query readback, and no mandatory per-frame completion wait. Camera motion preserves cache data and the sampling clock. Geometry/lighting retain their existing invalidation rules.

## Allocation

Executor storage is **128 bytes of dispatch/allocation state, 12 bytes of indirect arguments and 32 bytes of uniforms**, independent of batch size or bounce count. The default 560-byte integrator payload is shader-local. Driver register/scratch allocation is outside application memory accounting.

The ray path stores unique points in **one stable pool**, shared by primary and auxiliary cells in every view. Previous/current sparse cell tables contain u32 handles only. Reprojection carries those handles; it does not allocate or copy radiance records. Own/neighbor/grace quotas and sparse deep-cell addressing are unchanged. The pixel-based comparison path retains its previous embedded arenas.

Diffuse sample identity includes position, triangle, instance, oriented side and sampled direction. Optical packets also retain the generating ray. Fresh observations use the existing cache indices to find matching points. Equal fresh keys select the same destination independently of reservoir priority and merge at that cell's single writer before another record is allocated. Existing-point refinement jobs carry their known handle in shader-local state. GI reads and writes the pool directly: there is no separate point hash, logical-owner table, alias-resolution pass or copy-back pass on the ray path.

The shared GI workset uses **eight words per reserved point** (32 bytes) for two RGB correction sums, a count and an overflow flag. Reclamation uses two u32 per reserved point for a reference mark and free-stack entry (8 bytes). Marks are rebuilt while assigning current cell references. Reclamation runs after migration's previous-history readers and before lighting jobs, making discarded slots available in the same frame. Later ordinary admission retirements are reclaimed next frame; victims reused by their cell writer need no new handle. Growth preserves handles and radiance/update counters. Shrinking/compacting the point pool would require remapping handles and is not performed.

Counts, sum trees, claims, fresh-image accumulation, completed-result staging and geometry maps remain allocated. Point payloads have one reservation, rather than separate primary/auxiliary reservations in both banks.

The pool guard uses allocated points minus free slots plus the current batch's maximum new observations. An undersized pool stops jobs before lighting starts and requests growth through existing asynchronous feedback; no completed observation is discarded because a reservation estimate was too small. Growth is applied at a frame boundary. The first frame reserves its complete-sample allowance so initial front coverage does not wait for feedback. Pages grow geometrically from 4,096 records. Cell-index reservations can shrink after sustained excess once feedback and both banks permit it. Recoverable pool allocation failure leaves the previous pool usable and presentation continues, while the guard prevents unsafe new lighting work. There is no transaction-copy journal.

## Reproducing checks

- npm run verify:rays checks scene startup, motion, dispatch sizes, zero pending paths, allocation/resize and warmed profiles.
- npm run benchmark:rays compares batch sizes, aggregate complete-job GPU time, requested job budgets and memory. Shading and traversal share a pass, so separate component GPU durations are no longer reported.

Overrides include RAY_SCENES, RAY_WIDTH, RAY_HEIGHT, RAY_FRAMES, RAY_DEPTH, RAY_GI, RAY_BATCH, RAY_RESIZE, RAY_PROFILES, RAY_OUTPUT, RAY_PROFILE_BUDGETS and RAY_PROFILE_FRAMES. Profiles use explicitly requested pass timestamps; ordinary rendering does not collect ray/sample telemetry. Diagnostic sweeps can freeze admission. Normal frame feedback reads only 40 bytes of allocation requests, occupancy and failure flags; it does not publish statistics. Explicit capture/inspection waits are outside normal scheduling.

## Historical stable-point pool measurement

These measurements predate dispatch-sized budgets and used the earlier strict query limiter.

The same 512×512 Reference protocol measured the new storage path on this RTX 3070:

| Storage                                 | Stationary GPU ms | Moving GPU ms | Tracked MiB |
| --------------------------------------- | ----------------: | ------------: | ----------: |
| Per-bank point arenas and GI aliases    |             116.4 |         194.8 |       696.4 |
| Stable point pool and direct GI updates |              74.7 |         132.4 |       387.1 |

Tracked allocation dropped **44.4%**. GPU pass times dropped 35.8% stationary and 32.0% moving. Completed-frame medians were 78.9/122.3 ms. The three stationary profiles issued 262,139–262,140 of 262,144 queries; moving profiles issued 262,139–262,141. Every started job completed, with zero bound failures, validation errors or device loss. These sequential runs have different evolving point populations and background GPU activity; they are not equal-state or equal-quality measurements.

The old banks reserved 312 MiB of point payloads plus 144 MiB of GI hash/ownership/accumulator storage. The new run reserved a 120 MiB point pool (104 MiB records plus 16 MiB allocator metadata) and 40 MiB of correction accumulators. Primary/auxiliary previous/current index tables together still used 50.2 MiB. Admission/presentation scratch used 93 MiB and priority/coverage storage 29.7 MiB. Pool capacity was 2,097,152 slots, with 874,156 initialized slots and 16,211 free slots at the final checkpoint. Conservative batch headroom and geometric growth still reserve more slots than are live; this change does not eliminate all allocation slack.

Functional scene checks also passed Reference, Bistro Exterior and Emerald Day at 320×180, depth resolution 64, four stationary and four moving frames per scene, half-resolution/down-and-back resizing and scene replacement. They reported no pending jobs, execution-bound failures, GPU validation errors or device loss. These are smoke checks rather than steady-state quality/performance measurements; reports and captures are under .cache/stable-point-pool-scenes.

Raw report: .cache/renderer-comparison-stable-points/results.json. Diagnostic: .cache/compare-renderers-stable-points.mjs. The old complete-job measurements below precede this storage change.

## Historical complete-job validation and measurement

These checks and timings predate the removal of runtime telemetry.

The targeted suite passed 47 checks: atomic job credits and constant-sized storage, integrator equivalence, sampling priorities, all three offscreen GI retention policies, primary/secondary admission, paused migration, sparse growth, NEE/MIS/visibility-RR components, budget/UI behavior and settings. Type checking, formatting and the production build passed.

At 512×512 in the Reference room, with GI enabled, two primary peels, all views/planes, depth resolution 64, Keep-first, N=1, one neighbor and two grace slots, and one lighting query/pixel:

| Executor                                | Stationary GPU ms | Moving GPU ms | Tracked MiB |
| --------------------------------------- | ----------------: | ------------: | ----------: |
| Resumable, after allocation corrections |             136.3 |         220.2 |       844.4 |
| Complete shader-local jobs              |             116.4 |         194.8 |       696.4 |

Removing the queue accounts for the 148 MiB allocation difference. Its replacement is the 128-byte counter block plus 12-byte dispatch arguments and 32-byte uniforms. The three current stationary profiles issued 262,139–262,140 queries out of 262,144; moving profiles issued 262,140–262,141. Every started observation completed, with zero pending paths, execution-bound failures, validation errors or device loss. Stationary completed-frame median was 120.4 ms and moving median 191.7 ms. As before, the harness warms 16 frames, measures eight frames per phase plus three GPU profiles, and waits for completion only in diagnostics.

Background GPU activity was present, and population/update order differs between sequential runs. These timings are practical observations, not isolated equal-state or equal-quality results. They remain slower than the historical pixel-based baseline. Raw data: .cache/renderer-comparison-complete-jobs/results.json; diagnostic: .cache/compare-renderers-complete-jobs.mjs.

Full-detail Bistro Exterior and Emerald Day each passed eight stationary and eight moving frames at 320×180 with depth resolution 64. Both reported zero pending observations, execution-bound failures, validation errors and device loss; motion preserved GI history. Final tracked allocations were 1,722 MiB and 2,097 MiB. Reports/captures: .cache/complete-jobs-city-check. These are functional smoke checks, not steady-state city benchmarks.

The normal worker-backed desktop route passed cold startup and 0.5→1 resizing at 1920×1080, reaching ten full-resolution frames with no errors. The UI heartbeat's longest gap was 71 ms; the initial tab click took 40 ms, a tab click during resize 286 ms and resize screenshot/paint check 434 ms. Tracked allocation at the full-resolution checkpoint was 4.01 GiB. Report/captures: .cache/worker-complete-jobs. These are functional/responsiveness checks, not steady-state throughput measurements.

## Historical resumable-executor measurements

The following sections retain preceding implementation results for comparison. They describe the removed resumable executor and do not establish current storage sizes or batch tuning.

## Scene acceptance

Full-detail assets, GI enabled, 320×180, depth resolution 64: each scene passed 64 stationary and 64 moving frames, warmed budget sweeps and resizing to half resolution and back. There were no GPU validation/device-loss errors, camera motion preserved GI history, and pending observations stayed below the 57,600-slot queue capacity. Allocation figures below are the final application-tracked allocation after eight frames at the restored resolution, rather than steady-state or driver-memory peaks.

| Scene           | Stationary / moving frames | Maximum pending observations | Final tracked MiB |
| --------------- | -------------------------: | ---------------------------: | ----------------: |
| Reference       |                    64 / 64 |                       19,634 |               189 |
| Bistro Exterior |                    64 / 64 |                       42,992 |             1,755 |
| Emerald Day     |                    64 / 64 |                       42,166 |             2,130 |

Per-scene reports are consolidated in `.cache/ray-acceptance-complete/results.json`, with their source report paths preserved. A separate Bistro→Emerald switch passed eight stationary and eight moving frames per scene in `.cache/ray-scene-switch-cleared`. The harness clears its local asset reference after upload; retaining an old multi-gigabyte CPU scene in an async loop while parsing the next one can exhaust the renderer process even after GPU resources are released.

The targeted suite passed 78 tests across scheduling/integrator equivalence, allocation, retention quotas and orbit provenance, offscreen GI, visibility/backfaces, lighting, pipeline reuse, worker operation, settings and desktop/narrow UI controls, including the larger batch's hardware bounds. Renderer/queue tests were rerun after extending batching.

The normal worker-backed page passed cold desktop startup and changing resolution scale from 0.5 to 1 at 1920×1080 with the final **1M ceiling**. Across the run, the UI heartbeat's maximum gap was 75.5 ms; the tab change after resize took 31 ms and a screenshot during resize took 442 ms. The full-resolution check reached ten completed frames with no application/GPU errors and approximately 5.23 GiB tracked allocation. These are responsiveness and functional checks, not a full-resolution throughput measurement. The report and captures are in `.cache/worker-startup-1m`. The earlier 64K check used about 2.54 GiB; the faster default has a substantial allocation cost.

## Measured dispatch tradeoffs

RTX 3070 (8 GiB), Chrome 158, Reference room at 512×512, GI enabled, secondary depth resolution 64, one lighting query per pixel. Each run uses 16 stationary and 16 moving frames; ordinary wall medians exclude the first two frames of each phase. GPU pass times average three timestamped frames after freezing admission at the warmed population. The populations and update order can differ between batch sizes, so this is a practical scheduling comparison rather than identical-lighting-state replay.

| Batch | GPU passes, ms | Stationary wall, ms | Moving wall, ms | Tracked allocation, MiB |
| ----: | -------------: | ------------------: | --------------: | ----------------------: |
|    4K |          2,477 |               1,483 |           2,653 |                     538 |
|   16K |            705 |                 477 |             773 |                     545 |
|   64K |            268 |                 225 |             312 |                     578 |
|  256K |            145 |                 118 |             207 |                   1,042 |

This was the initial small-resolution sweep. With the final 1M ceiling, a 512×512 image resolves to a 256K batch. These figures include explicit application allocations, not driver/browser overhead or total device memory consumption. Raw reports are under `.cache/ray-batches`, including separate closest-hit and shadow stages.

At 64K, the one-query profile spends about 122 ms in GI indexing, resolving, updates, commits and seed processing; 32 ms classifying coverage; 22 ms building priorities; 42 ms shading; and 29 ms publishing completed observations. Closest-hit and shadow traversal together take about 4.4 ms in this small scene. City traversal costs differ. A zero-query frame still costs about 28 ms of GPU passes here.

The remaining performance limit is repeated population/grid processing around each bounded publication batch. Smaller batches repeat that work more often. Large budgets and high resolutions can therefore scale worse than ray count alone; reducing the allowance does not remove geometry, migration, indexing and presentation costs. Cold native shader preparation also remains expensive. This implementation establishes bounded, resumable GPU lighting work and compact storage; it does not establish real-time full-desktop performance.

## Larger batches and final default

The extended sweep uses **2048×1024** so none of the tested ceilings is silently capped by pixel count. It runs eight stationary and eight moving frames, followed by three timestamped frames per budget against the warmed frozen population. GI is enabled and depth resolution is 64. All successful timings issued the complete configured allowance; the 1-query row means exactly 2,097,152 lighting queries per frame. Population/update-order differences between cases remain a limitation of this practical comparison.

| Batch | 0.25 queries/pixel GPU ms | 1 query/pixel GPU ms | 4 queries/pixel GPU ms | Stationary wall ms | Moving wall ms | Tracked MiB |
| ----: | ------------------------: | -------------------: | ---------------------: | -----------------: | -------------: | ----------: |
|  256K |                       628 |                1,690 |                  5,772 |                809 |          2,050 |       4,039 |
|  512K |                       556 |                1,287 |                  4,146 |                900 |          1,466 |       4,217 |
|    1M |                       559 |              **930** |              **2,734** |            **470** |          1,129 |       4,573 |
|    2M |                     2,179 |                5,455 |                 23,182 |                690 |      **1,023** |       6,897 |

**1M is the final default**, selected for its fastest warmed throughput at the default one-query allowance and at the higher allowance. The two lower-budget 512K/1M timings are effectively tied. 2M has a slightly faster initial moving median, but degrades sharply in the warmed sweep as allocation rises to 6.74 GiB; shading alone takes about 4.06 seconds in its one-query profile. It is not the fastest stable choice on this RTX 3070. The consolidated report is `.cache/ray-batches-large/complete-summary.json`; the corrected 2M run is in `.cache/ray-batches-large-2m`.

The 2M check also exercised a real dispatch boundary: its secondary suffix pool contains 4,194,304 entries, requiring 65,536 workgroups at 64 lanes. Fresh-observation accumulation and composition now use the shared 2D invocation mapping instead of exceeding the device's 65,535-group X limit. The corrected run passed without validation or device-loss errors.

## Comparison before budget/allocation corrections

A direct check before correcting budget-sized batches and per-arena allocation guards showed a performance regression against the retained pixel-based compatibility path. Both paths use the current shared cache/storage implementation; this is not a checkout-to-checkout comparison. The Reference room uses 512×512, GI enabled with one bounce, two primary peels, all secondary views/planes, depth resolution 64, Keep-first, N=1, neighbor quota 1 and grace quota 2. Reconstruction, bloom and motion blur are disabled. Each configuration warms for 16 frames, then measures eight frames and three timestamped frames per stationary/moving phase, with four settling frames before each phase. Shader preparation is excluded. Frame completion is explicitly awaited in this diagnostic.

| Configuration                               | Stationary GPU ms | Moving GPU ms | Stationary completed-frame median ms | Moving completed-frame median ms | Final tracked MiB |
| ------------------------------------------- | ----------------: | ------------: | -----------------------------------: | -------------------------------: | ----------------: |
| Pixel-based, rendering probability 1        |              55.4 |         186.1 |                                 62.6 |                            190.1 |             375.6 |
| Adaptive, allowance 1 lighting query/pixel  |             152.7 |         229.9 |                                143.0 |                            246.3 |           1,009.7 |
| Adaptive, allowance 1 complete sample/pixel |             172.7 |         316.2 |                                192.7 |                            333.0 |           1,009.7 |

GPU columns average pass timestamps from separate frames; completed-frame medians measure submission through queue completion. They need not agree because the cache and pending work continue evolving. The adaptive default is about 2.8× slower stationary and 1.2× slower moving by GPU pass time in this test, with 2.7× tracked allocation. These are practical configuration comparisons, not equal-work or equal-quality comparisons: pixel probability does not bound GI traversal count, while adaptive query allowance does. The query mode completed about 154K observations stationary and 146K moving per frame; the complete-sample mode completed about 202K and 257K. Completed observations can include cached-point refinement and discovery, so these counts are not unique output-pixel coverage.

The adaptive stationary profile spends approximately 38 ms shading, 22 ms publishing, 13 ms classifying coverage and 7 ms reducing priorities, in addition to repeated GI/cache processing. Its closest-hit and shadow query passes together cost about 7 ms. Larger batches improved the adaptive implementation, but did not establish a speedup over the pixel-based renderer. Equal-wall-time image-quality comparisons remain outstanding. Raw data and the diagnostic harness are in `.cache/renderer-comparison-current/results.json` and `.cache/compare-renderers.mjs`.

## Budget and allocation follow-up

The original 512×512 query-mode allocation increase was not just priority mipmaps. Relative to the pixel-based run it included a 148 MiB persistent observation queue, 139 MiB more GI workset storage, 315 MiB more primary/auxiliary arena reservations, and 40 MiB for priorities/claims/fresh display accumulation, offset by an 8 MiB scratch saving. The latter 40 MiB contained approximately 29 MiB of sum trees, 1 MiB of coverage claims and 10 MiB of fresh display accumulation. These are reserved resource sizes, not measured live populations.

The persistent queue stores 592 bytes per possible observation at the default GI bounce setting: 560 bytes of saved integrator payload, 16 bytes of job metadata and 16 bytes of stage-list entries. At 262,144 slots that is 148 MiB plus its header. It exists to resume partial material/lighting calculations between exact traversal-budget boundaries. It is a design choice of this resumable integrator, not a requirement of a radiance cache or of an atomic cache-point bounce update. The queue has not been removed.

Initial batch reservation now follows the configured allowance as well as pixel count and device limits. Increasing it copies pending payloads and serial/random state into the larger queue; lowering the budget retains the allocation high-water mark and restricts selected/started jobs and indirect spawning/classification extents. Group reservations avoid a contended per-job token CAS. A GPU fixture verifies a one-query cold queue reserves only 64 slots, grows to 256 without changing its unfinished payload, and completes the original observation after reducing the budget again, with no history reset.

Allocation guards now use each arena's own population plus its worst-case new suffix bound. Previously the combined primary-plus-auxiliary population was incorrectly reserved in each arena. The same 512×512 protocol after these corrections measured **844.4 MiB**, down from **1,009.7 MiB** (16.4%). Stationary/moving GPU pass times were **136.3/220.2 ms**, versus **152.7/229.9 ms** before the corrections. Both moving profiles issued the full 262,144-query allowance; the corrected stationary profile also issued it in all three measured frames. This remains slower and heavier than the pixel-based configuration, and the evolving populations prevent an equal-state or equal-quality claim. The final report is `.cache/renderer-comparison-budgeted-final/results.json`; the diagnostic is `.cache/compare-renderers-budgeted-final.mjs`. Nine focused batch/queue/renderer regressions passed after the group-reservation change, with integrator/target checks also passing during this follow-up, plus type checking and the production build.

Cold-start camera pixels use a six-round Feistel permutation with cycle walking
for rectangular viewports. Every pixel is still visited exactly once before
importance-driven refinement. Unlike the old one-dimensional bit reversal, a
small prefix spreads over both image axes instead of forming rows or columns
at power-of-two widths. This order is independent of the selected lighting
sampler; it does not change the FAST/STBN atlases or their PDFs.
