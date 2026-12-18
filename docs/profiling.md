# Renderer profiling

> See the [current renderer architecture](architecture.md) for active settings and frame order. The [interactive profile](transport-optimization.md#interactive-frame-profile) measures the current startup settings and separates pool growth stalls from GPU pass time. This page includes earlier experiments and configuration names.

The application now defaults to a background render worker. Existing capture/profile runners deliberately retain the direct backend through their `?capture` URLs so their CPU samples and GPU hooks remain comparable. They do not measure worker messaging overhead or UI responsiveness. Use `?capture&worker&manual=1` for manual worker captures; GPU objects stay private to the worker. The worker regression checks (`npx vitest --run tests/rendererWorker.spec.ts`) exercise UI responsiveness during worker work, continued rendering during a UI stall, frame/input coalescing, resizing, settings synchronization and rejected settings, and failed scene-load recovery.

`npm run verify:worker-app` checks the normal route at 1920×1080 in a visible Chrome window, without unsafe-WebGPU flags, capture parameters, or diagnostic submission fences. It uses a separate server with hot reload disabled, checks tab interaction during loading, and records worker status, UI timer gaps, allocation bytes and a screenshot under `.cache/worker-startup`. Set `WORKER_HEADLESS=1` for headless comparison; the visible run also exercises the compositor. Cold compilation is included in this startup check and excluded from ordinary warmed frame benchmarks.

On December 6, the visible default-route check reproduced `A valid external Instance reference no longer exists` after roughly 60 seconds in the first frame. Geometry/path work completed; cache presentation preparation was the long stage. Preparing selected cache kernels with native asynchronous pipeline creation before submission avoided that device loss. Cold compilation remains expensive and is shown separately in the header. Presentation specializes its display mode so retention-only branches can be removed during compilation. Worker disposal ignores late telemetry, waits for orderly GPU cleanup before a hot-reload replacement, and retains a bounded termination timeout for a stuck worker.

The final normal-route check reached 13 frames without errors at 102.8 seconds after navigation, with 1,804,960,212 tracked allocation bytes. Tab interaction during loading took 64 ms; the largest main-thread timer gap was 70 ms. These include cold preparation and are startup diagnostics, not warmed frame timings. Results are in `.cache/worker-startup/results.json`; the short worker/GPU regressions passed 16 tests and the unit/UI suite passed 33.

The subsequent resolution/movement report exposed two additional paths. The main tracing kernel still compiled synchronously when a reactive resolution change rebuilt its definition. Its definition is now reactive without initiating native compilation; frame-boundary preparation awaits the native asynchronous API before encoding. The desktop check now changes scale from 0.5 to 1 through the UI and checks both tab interaction and screenshot painting while preparation is active.

An independent presentation issue caused persistently slow stationary frames at grazing surfaces. When a corner ray was parallel to the tangent plane, the forward-view auxiliary lookup returned the entire plane as its search rectangle. The replacement intersects the pixel's tangent-plane patch with the finite near/far range, using four corner candidates and eight edge/depth intersections. It projects these candidates into cache coordinates; exact sample pixel ownership and visibility checks remain in place. The common non-grazing path retains its four-corner calculation.

Git history traces the whole-plane rectangle to `d462454` (December 6, 15:20, “multiview, again”), which also enabled secondary views by default. The preceding forward-only implementation used a narrow column in this case. This was introduced by the six-view extension rather than inherited from the original single-view renderer.

At 512² with six views, Keep first, capacity/neighbor/grace quotas of 1, three peels and depth resolution 512, the near-floor fixture averaged 251.0 ms stationary, 256.6 ms moving and 242.3 ms after stopping with the old rectangle fallback. The bounded search measured 18.9 / 28.6 / 16.5 ms respectively. Overview and near-box stationary/stopped views remained about 16–19 ms. Both runs populated for 16 frames at probability 1 and then disabled fresh observations; motion updated the pose without resetting history. These are short, separately seeded runs, rather than an image-error or equal-observation comparison. The worker/GPU math tests independently check conservative bounds against dense ray/plane probes. Local evidence is `.cache/footprint-old.json` and `.cache/footprint-new.json`.

The 1920×1080 resolution reproduction allocated 1,804,960,212 bytes at half scale and 4,820,039,844 at full scale, returning to the initial allocation after reducing scale. At full scale, admission/presentation scratch alone used 1,302 MiB; sample payload arenas and geometry maps accounted for most of the remainder. This cache representation still has substantial memory overhead. These fixes do not impose new budgets, reduce sample quotas, or automatically lower resolution.

After asynchronous tracing preparation was added, the visible normal-route UI check completed the 0.5 → 1 edit without device loss. During preparation the tab click took 218 ms and a screenshot painted in 412 ms; the largest UI timer gap across startup and resize was 54 ms. Full-resolution rendering resumed and advanced past ten frames. These interaction/painting measurements do not imply that native shader compilation itself has become fast.

The focused validation passed 28 tests across GPU bindings, finite footprint bounds, worker execution, secondary-view retention, and primary raster visibility/cutouts. The deferred tracing test verifies that changing a reactive shader definition and preparing it uses no synchronous native compute-pipeline creation. Type checking, production build, and formatting checks also passed.

The subsequent 30 ms → 500 ms scaling report is not explained by the nominal work increase. The earlier lightly populated 1920×1080 sweep measured 23–25 ms at half scale and 52–57 ms at full scale. The physical display is 2560×1440. A CPU-only evaluation of the current allocation formulas for a representative 2560×1340 viewport gives 31.49 million potential source slots and 2.04 GiB of initial sample-cache/scratch allocation at half scale, versus 87.47 million slots and 5.65 GiB at full scale. Images, geometry, pipeline/driver storage and compositor allocations are additional. These are layout estimates, not measured residency or timings; `.cache/resolution-layout.json` contains the intermediate scales and assumptions.

During the slow full-resolution report, Windows counters showed Chrome's GPU process at 5,608 MiB dedicated plus 1,074 MiB shared/system memory. A later lower-memory snapshot showed 3,134 MiB dedicated with no shared usage above the 256 MiB reporting threshold. This supports a residency-pressure hypothesis for the nonlinear slowdown, but does not establish how much of the 500 ms is GPU execution versus paging. A comparable populated-cache sweep with per-pass timings and residency measurements is needed to attribute the cliff. Windows' per-process video-memory budget can be below physical VRAM; exceeding it can cause stuttering and paging ([DXGI documentation](https://learn.microsoft.com/en-us/windows/desktop/api/dxgi1_4/nf-dxgiadapter3-queryvideomemoryinfo)).

The CPU-managed multiview backend and its experimental GPU builders were removed. Dated measurements below remain historical evidence. The current runner profiles GPU rescue planes/secondary views; the old CPU grace-replay command has been retired.

Run `npm run profile:renderer` with other GPU workloads paused. The runner starts
its own development server and headless Chrome, uses the reference scene, and
writes results under `.cache/renderer-profile`.

The default workload renders at 160×90, with a fixed seed, FAST sampling, 25%
pixel rendering probability, two camera-ray peels, and one sample per cache cell.
Non-GI cases use two path bounces; progressive-GI cases use one path bounce and
one GI walk step. Multiview cases enable all views/planes with the configured
default resolutions and layer counts. The forward-only variant disables the
other five views. Cases explicitly enable or disable multiview without changing
the application's defaults.

Measurements exclude startup and shader-compilation warmup. With PROFILE_STATISTICS=1, explicit cache inspection runs after each timed frame; normal frames do not read back sample payloads. Each case runs three
separate measurements for stationary and moving cameras:

- **Ordinary frame times:** eight frames with opt-in wall-time scopes, upload and
  allocation counters. Nested scopes report both inclusive time and self time;
  do not add inclusive parent and child times.
- **GPU pass times:** three additional frames with timestamp pairs on every
  compute/render pass, including cache geometry preparation and pixel assembly.
  Their times exclude CPU work, readbacks, copies, and buffer clears outside
  passes. They are not simultaneous with the ordinary frame measurements.
- **Browser CPU samples:** six additional frames recorded with Chrome's CPU
  profiler at a requested 1 ms sampling interval. Import the `.cpuprofile` files
  into DevTools' JavaScript profiler. These show actual sampled execution,
  including garbage collection; async wall-time scopes also include waits.

`results.json` contains raw frame measurements, exact settings, GPU identity,
initial memory accounting, retained counts and rejection counters. `summary.json`
contains per-case averages and medians. CPU hotspot line numbers in these files
refer to Vite's generated JavaScript, not original TypeScript lines. Raw CPU
profiles retain their normal source-map association when loaded with the app.
Some pipelines created before the diagnostic hooks are grouped as
`cached-pipeline`; named cache/GI passes remain individually visible.

GPU timing replaces the ordinary aggregate timer in diagnostic frames. Do not
use `runtime.timings.render.gpu` from those frames. Missing timestamp-query
support, query overflow, non-monotonic timestamps, renderer errors and uncaptured
GPU validation errors fail the run explicitly. The extra query resolve/readback
is outside the recorded renderer frame time.

## Options

Use environment variables to adjust the workload:

| Variable                          | Default                   | Meaning                                        |
| --------------------------------- | ------------------------- | ---------------------------------------------- |
| `PROFILE_WIDTH`, `PROFILE_HEIGHT` | 160, 90                   | Actual viewport and render dimensions          |
| `PROFILE_WARMUP`                  | 12                        | Frames before measurement                      |
| `PROFILE_FRAMES`                  | 8                         | Ordinary timing frames per phase               |
| `PROFILE_GPU_FRAMES`              | 3                         | GPU timing frames per phase                    |
| `PROFILE_CPU_FRAMES`              | 6                         | CPU sampling frames per phase                  |
| `PROFILE_PROBABILITY`             | 0.25                      | Probability of new pixel work                  |
| `PROFILE_SAMPLES`                 | 1                         | Base sample capacity per cell                  |
| `PROFILE_GRACE`                   | 2                         | Reprojection-only grace samples per cell, 0–64 |
| `PROFILE_SAMPLER`                 | 0                         | Sampler enum; 0 is FAST                        |
| `PROFILE_SCOPES`                  | 1                         | Set 0 to check wall-scope overhead             |
| `PROFILE_STATISTICS`              | 0                         | Set 1 to collect detailed layer statistics     |
| `PROFILE_OUTPUT`                  | `.cache/renderer-profile` | Output directory                               |
| `PROFILE_CASES`                   | all                       | Comma-separated case names                     |
| `CHROME_CHANNEL`                  | `chrome`                  | Playwright browser channel                     |

Cases are single, forward-five, six-cell, six-keep, six-frozen and single-gi. Replace oldest is used except for
`six-keep`. `six-frozen` populates the cache, sets rendering probability to zero,
and flushes dirty uploads before measuring. It isolates reuse/migration without
new lighting observations; it is not a lighting-convergence comparison.

Example in PowerShell:

```powershell
$env:PROFILE_CASES = 'single,six-cell,six-frozen'
$env:PROFILE_WIDTH = '320'
$env:PROFILE_HEIGHT = '180'
$env:PROFILE_OUTPUT = '.cache/renderer-profile-320'
npm run profile:renderer
```

Append `&profile` to the development capture URL to collect wall-time scopes
manually. The latest completed frame is available through
`rendererTest.renderer.debugGPU.profiling.lastFrame`. Scopes own no GPU resources
and do not read the clock or collect records when disabled. GPU hooks and CPU
sampling are confined to the runner's temporary browser session.

## Interpreting the baseline

This workload diagnoses the reference-room cache. It does not measure city
scenes, long GI walks, PBR, animation, full-resolution interactive rendering or
image error against a converged radiance reference. Different modes retain
different point populations; use timings to identify costs, not to claim equal
image quality or GI convergence. Changing resolution also changes sparse
occupancy, geometry-map work, and retained counts, so scaling need not be linear.

The CPU cache controller constructs snapshots, packs GPU columns and merges
exported records. The initial baseline rebuilt moving-frame snapshots three
times. The follow-up separates geometry descriptors from sample data, removing
the pre-geometry rebuild and upload. A moving frame now rebuilds once for
migration, with a second rebuild only when new records require admission.
Stationary frames with new references still rebuild globally. The scopes
aggregate all calls rather than exposing only the last rebuild.

Cache counter and payload readbacks are separate submissions. Their async scope
times include scheduling, queue completion and mapping, not just data transfer.
Likewise `cache.upload` measures the host's upload calls, not completion of the
GPU transfer. Compare it with `cache.samplePacking` before blaming bandwidth.

Use the full profiles to prioritize redundant snapshot rebuilds, host-side sample
packing/merging, synchronous round trips, temporary allocations, and statistics
publication. Then inspect repeated BVH work in geometry discovery, primary
gather/visibility and final composition. Count/scan/scatter costs should be
checked independently rather than assumed to dominate.

## Findings from 2026-12-04

Hardware: Ryzen 7 3800XT, RTX 3070 with 8 GiB, Windows, Chrome 158.0.8127.107.
These baseline recordings predate the optional statistics toggle and collected
layer statistics on every frame. Detailed statistics now default off under
**Debug → Diagnostic views → Detailed cache statistics**. Basic cache status and
allocation totals remain available without scanning every fragment. Changing
this toggle does not rebuild the cache or reset sampling. Enabled collection
also reads fixed settings once outside the fragment loop. Use
`PROFILE_STATISTICS=1` to include detailed collection in future profiles; its
cost should be measured again after that loop change.
The measured default sampler was FAST. The 160×90 run used 12 warmup frames,
eight ordinary frames, three GPU timing frames and six CPU sampling frames per
phase. The 320×180 check used 10/6/2/4 respectively. These are short diagnostic
runs, not stable performance guarantees. CPU/JIT state, GPU clocks and point
populations vary across runs; compare the large costs rather than small
differences between the two normal metrics.

A separate control with wall-time scopes disabled still measured 604/934 ms for
stationary/moving six-view frames at 160×90. This confirms that the slowdown
persists without scope recording. Its independently warmed browser and shorter
run do not provide a controlled estimate of instrumentation overhead.

Mean end-to-end renderer time, excluding diagnostic GPU-query collection:

| Configuration                        | 160×90 stationary | 160×90 moving | 320×180 stationary | 320×180 moving |
| ------------------------------------ | ----------------: | ------------: | -----------------: | -------------: |
| Original single view                 |              9 ms |         11 ms |               7 ms |           7 ms |
| Forward view, five planes            |            365 ms |        570 ms |                  — |              — |
| Six views, transformed-cell          |            371 ms |        638 ms |           1,344 ms |       2,304 ms |
| Six views, world-ray                 |            362 ms |        571 ms |                  — |              — |
| Six views, Keep first                |            302 ms |        561 ms |                  — |              — |
| Six views, no new observations       |             50 ms |        383 ms |             112 ms |       1,240 ms |
| Original single view, progressive GI |             13 ms |         11 ms |                  — |              — |
| Six views, progressive GI            |            512 ms |        751 ms |                  — |              — |

The no-new-observations row uses a populated cache with rendering probability
zero; other rows use 0.25. GI uses one-bounce progressive updates; other rows use
two-bounce path estimates. These rows isolate mechanisms, not equivalent image
quality. The original single-view timings should not be interpreted as inverse
resolution scaling; the small workload and driver/JIT variance matter.

### CPU and synchronization

Six-view transformed-cell scopes at 160×90 identified these costs per frame:

| Work                                      |       Stationary |              Moving | Evidence and implication                                                          |
| ----------------------------------------- | ---------------: | ------------------: | --------------------------------------------------------------------------------- |
| Snapshot construction/retention           | 161 ms, one call | 376 ms, three calls | Full-cache processing is repeated; movement adds pre/post-geometry reconstruction |
| Sample-column packing and hashes          |            68 ms |               88 ms | Recreates arrays and identity/hash tables rather than applying small updates      |
| Observation merge, excluding child scopes |            45 ms |               36 ms | Decodes, matches and updates host records                                         |
| Publishing diagnostics                    |            19 ms |               17 ms | Scans fragments and updates reactive state twice per frame                        |
| Cache readback scopes                     |            25 ms |               45 ms | Two sequential reads stationary; four during movement                             |
| Host upload calls                         |           1.2 ms |              2.5 ms | Much smaller than preparing the data; this is not GPU transfer-completion time    |

The scoped synchronous work is supported by actual CPU samples: `buildSnapshot`,
`fragmentInterval`, `planeOrder`, sample packing, record matching, Solid store
getters and garbage collection appear prominently. GC accounted for roughly
21 ms/frame stationary and 35 ms/frame moving in the separate CPU recording;
that time overlaps the scoped work and must not be added again.

At 320×180, snapshot construction rose to 705/1,507 ms and sample packing to
251/335 ms. This explains the resolution sensitivity more directly than the GPU
path cost. The stationary measured frames also created ten GPU buffers each:
two readback buffers plus an eight-buffer replacement cache allocation. Sparse
index growth can replace all pools even when sample payload capacity is still
sufficient. No compute/render pipeline creations occurred in the measured
frames; repeated shader compilation is not the warmed-frame culprit here.

The no-new-observations case eliminates stationary rebuilds and packing, yet
still spends about 16 ms publishing metrics and 11 ms reading a four-byte export
counter at 160×90. The latter is a synchronization/scheduling cost, not four-byte
bandwidth. Movement still runs two snapshot rebuilds and two full uploads.

### GPU work

The 160×90 six-view transformed-cell GPU recording measured approximately
23 ms of pass execution stationary and 45 ms moving. The main gather/visibility
and tracing pass group took 13/16 ms; final composition took about 6 ms. Movement
added about 18 ms of geometry discovery across 63 compute passes. The five pixel
count/scan/scatter passes together took about 0.3 ms stationary and 0.9 ms moving.

The 320×180 counterpart measured about 55/86 ms of pass execution, with geometry
discovery around 26 ms and composition around 14 ms. Repeated visibility/BVH
checks in primary gathering, composition and reconstruction anchors remain
secondary optimization candidates after CPU cache management. Auxiliary views
run geometry probes, not separate lighting passes.

GPU timestamps come from different frames than the wall-time scopes; they cannot
be subtracted to derive CPU time. They exclude copies/clears and queue gaps.
Partial NVIDIA telemetry during the 320×180 run showed low P8 clocks and low
utilization while the host worked; these timings are not peak-clock shader
throughput measurements.

### Quality and retention evidence

In the 160×90 no-new-observations test, eight camera steps totaling 0.08 radians
(4.6°) reduced retained records from 25,908 to 13,510. Summing rejection counters
across **both** rebuilds per frame accounts for all 12,398 losses: 11,884 capacity
rejections and 514 separation rejections, with zero outside-volume or invalid
rejections. This shows substantial capacity churn at N=1 under rebinning. It
does not establish that every rejected point is unrepresentable in an ideal
final layout; intermediate destructive rebuilds also need scrutiny.

The existing UI rejection counters describe the last snapshot, so they can hide
losses in earlier rebuilds of the same frame. Opt-in profiling additionally
records per-frame totals under `cache.rebuild*Drops`. Input/retained work counters
sum processing across rebuilds and are not unique point counts.

This run did not measure image error or prove GI convergence. Lower throughput
also means fewer observations in a fixed wall-time budget. Quality comparisons
therefore need both equal-observation and equal-time captures, separately from
these timing profiles.

### Next optimization order

1. Avoid repeated full snapshots; retain immutable source records until final
   destinations are decided, and update affected buckets incrementally.
2. Reuse packed arrays/hash tables and GPU pools, snapshot settings outside hot
   loops, and stop rebuilding all columns for small radiance changes.
3. Reduce counter/payload round trips and pool staging buffers; consider GPU
   retention/migration where it removes host synchronization.
4. Publish diagnostics less often and remove temporary object/string churn.
5. Reuse valid geometry/visibility results and reduce repeated peel traversals.
6. Evaluate capacity churn and image error after these changes, preserving strict
   rendering probability and exact pixel ownership.

Raw local artifacts: `.cache/renderer-profile/results.json`,
`.cache/renderer-profile-frozen/results.json`, and
`.cache/renderer-profile-320/results.json`, plus their `.cpuprofile` recordings.

## Follow-up: reuse, visibility and reprojection grace

Resolved view/plane/layer descriptors remain fixed until configuration or
projection dimensions change. Geometry-only discovery uploads descriptors and
scratch offsets without regrouping or repacking retained observations. Previous
records survive intact until the complete geometry maps arrive. Sparse indices
reserve headroom for actual growth; reapplying layout settings does not multiply
an existing allocation's capacity.

Viewport worklists clip points before reading radiance/GI state and classify
each finite point's exact visibility once per frame. Gather and composition use
that mask rather than repeat the BVH walk. Orthographic background directions
keep their per-origin checks. The original single-view gather rejects wrong
destination pixels before triangle normal/tangent-plane work. Surface matching,
cutouts, depth layers and half-open pixel ownership remain enforced.

Inherited observations may occupy up to the configured multiple of nominal N.
Fresh observations grow a cell only below N; retention policies can replace a
worse record above N without increasing the count. Default grace is 2N; the UI
allows multipliers 1–64 through Apply. Nominal N remains at most 64, and viewport
worksets remain at nominal N. Extra archived payloads allocate only for retained
records; actual device limits still apply. Grace does not relax separation.

Short 160×90 profiles in `.cache/cache-grace-1` and `.cache/cache-grace-2` measured
no-new-observations moving frames at roughly 233/266 ms for grace 1/2. Keeping
more records increases processing cost. Frozen moving frames now have one
rebuild and one sample upload instead of two of each. Frames with new
observations have two rebuilds instead of three. CPU management and synchronous
readbacks remain major costs; this is not a completed GPU cache migration.

### Retention capacity sweep

Run `retired benchmark:cache-grace CPU replay` to replay capacities against identical initial
records and raw geometry maps. The existing CPU bucket/retention implementation
replays each multiplier without new lighting; the strict-cap replay must match
the live renderer at every step. These runs measure retention, not GPU timings
or memory at large multipliers. Results are in
`.cache/cache-grace-sweep/results.json`.

With 24,332 initial records, N=1, and eight camera steps totaling 4.58°:

| Grace                 | Retained | Capacity losses | Separation losses |
| --------------------- | -------: | --------------: | ----------------: |
| 1N                    |   55.10% |          10,414 |               511 |
| 2N                    |   87.29% |           2,532 |               560 |
| 4N                    |   92.71% |           1,201 |               572 |
| 8N                    |   94.18% |             842 |               575 |
| 16N                   |   95.82% |             442 |               575 |
| 30N                   |   97.63% |               1 |               575 |
| 31N                   |   97.64% |               0 |               575 |
| 32N / 64N / unbounded |   97.64% |               0 |               575 |

Every integer multiplier from 1 through 32 was tested. 31N was the minimum
eliminating capacity losses for this trajectory; no capacity preserved all
records. Unbounded capacity still lost 575 records to separation, with zero
outside-volume or invalid rejections. This is a scene/trajectory-specific result,
not a guarantee for other grids or motions. A per-cell maximum of 31N does not
reserve 31 times the total payload memory; only occupied records allocate space.

### Turn angle versus update count

Set `GRACE_MODE=angles` when running `retired benchmark:cache-grace CPU replay` to write an
angle sweep to `.cache/cache-angle-sweep/results.json`. `GRACE_OUTPUT` overrides
either mode's output directory. The default `capacity` mode preserves the
original eight-step trajectory, including its small correlated translation.
The angle mode instead uses **pure yaw**, without translation. It starts every
replay from the same 24,332 retained records and acquires the geometry maps at
each required pose. No new lighting observations or GI updates are generated.
All loss counters were checked against the change in retained count.

For a single turn with 2N grace:

| Total angle                 | Retained | Capacity rejections | Separation rejections |
| --------------------------- | -------: | ------------------: | --------------------: |
| 0° (forced rebuild control) |   99.92% |                   1 |                    18 |
| 0.01°                       |   99.80% |                   3 |                    46 |
| 0.1°                        |   99.35% |                  42 |                   115 |
| 0.5°                        |   98.37% |                 204 |                   193 |
| 1°                          |   96.77% |                 523 |                   263 |
| 2°                          |   95.89% |                 794 |                   207 |
| 4.58°                       |   92.01% |               1,663 |                   281 |

The same final 4.58° orientation, reached through different update counts:

| Updates | Degrees/update | Retained at 2N | Retained with unbounded capacity |
| ------- | -------------: | -------------: | -------------------------------: |
| 1       |          4.58° |         92.01% |                           98.85% |
| 2       |          2.29° |         90.57% |                           98.43% |
| 8       |         0.573° |         87.32% |                           97.63% |
| 32      |         0.143° |         83.88% |                           97.16% |

Smaller **total** turns generally reduce crowding. Dividing the same total motion
into smaller steps does not remove final-pose crowding, and repeated rebinning
compounds irreversible losses. Peak demand is discontinuous: cells or projection
planes can change owner, and coarse grids can concentrate records from many
fine cells. The uncapped preferred-bucket peak was 16N at 0.1° and 13N at 1°;
this is not the minimum required grace, because a bounded run can defer samples
to other planes with spare space.

The zero-angle control is also significant: forcing a rebuild at the same pose
still lost 19 records (18 to separation). These figures therefore include
bookkeeping/representation churn, not only changes in camera orientation. The
ordinary stationary renderer skips migration, so this is not a claim of 19
losses on every stationary frame. Stable bucket assignments and separation
handling need attention independently of the grace multiplier.

### Renderer acceptance workload

Run `npm run benchmark:renderer` for the fixed forward-five-plane acceptance
workload. It uses 160×90, FAST/seed 20250802, N=1, grace=2, two camera peels,
two path bounces, GI off, rendering probability 0.25, EMA/hole filling enabled,
and bloom/motion blur disabled. Each of three fresh-browser repetitions has
30 warmup and 128 timed completed frames for each phase. Movement follows a
repeating pure-yaw 0–0.08-radian loop. Initial work and separate pass/CPU profiles
are retained alongside the ordinary timings.

`BENCHMARK_OUTPUT` selects the artifact directory (default
`.cache/renderer-acceptance`). `acceptance.json` reports median/p95, cache
maintenance excluding readback waits, routine payload bytes, per-pass times and
the last cache counters. Failure of the 55 ms frame, 2 ms maintenance or zero
routine-payload-readback gates gives a nonzero exit status. Logical geometry
traversal budgets are not claimed to be actual BVH-ray counts. Source changes
during a run reject the comparison; do not edit renderer/scripts while measuring
or run another GPU test at the same time.

For the forced zero-motion control, set `GRACE_DIAGNOSTICS=1` and run
`retired benchmark:cache-grace CPU replay`. It writes per-rejected-record alternatives,
including destination cell and fragment bounds. Triangle-aware replay obtains
canonical geometry from the renderer's diagnostic snapshot. The latest fix
preserved all 24,281 initial records; the historical angle/capacity tables above
refer to the earlier implementation and remain provenance, not current results.

The complete three-run acceptance artifact at
`.cache/renderer-issues/acceptance/acceptance.json` fingerprints the version
before the mixed-grid and duplicate-export follow-ups. Stationary medians were
476.7 / 485.5 / 466.5 ms; moving medians were 791.1 / 771.2 / 791.7 ms. Median
cache maintenance excluding readback waits was 439–458 / 730–754 ms. Ordinary
payload readbacks averaged 1.21 / 1.77 MB per frame. All performance/readback
gates failed. The stationary/moving raw captures had 1 / 1,142 empty pixels out
of 14,400, with no nonfinite values. PNG and linear `.rgba32f` files are saved
separately; display filters must not be mistaken for raw retained coverage.

Run `npm run verify:city-scenes` for isolated preview-then-source city checks.
Each case uses a fresh browser and a bounded timeout; page or device loss stops
remaining cases. A failed preview prevents its source run. `CITY_OUTPUT` and
`CITY_TIMEOUT_MS` select the report directory and per-case timeout. Scene IDs
may be passed after `--`. This is loading/correctness triage at 160×90 and four
frames, not a city throughput benchmark or a memory-residency guarantee.

### Secondary-rescue resolution and capacity sweep (2026-12-05)

This measures the focused GPU secondary-rescue path, with the CPU six-view
cache disabled. `npm run benchmark:rescue` repeats the cube-in-a-corner fixture
from `tests/support/secondaryScene.ts`. The machine used an RTX 3070 (8 GiB),
Chrome headless, high-performance adapter selection and highest exposed limits.
Another GPU workload was paused before the accepted measurements; the initial
contended run is preserved separately and excluded from these tables.

Each resolution creates a fresh browser context and device. Four peels,
Keep-first, FAST/seed 42, perspective 60°, near/far .01/1000, no GI,
reconstruction, filling, bloom or motion blur. One p=1 frame populates N
observations per pixel/layer, then p=0 remains strict. After 12 warmups, measure
64 stationary frames and a full 360-step orbit at 1°/frame. This corresponds to
a six-second orbit at 60 FPS, not achieved rendering performance. The scene
uses constant emission to isolate cache geometry, ownership and data movement;
these are not city or path-tracing throughput measurements.

Timings surround `renderFrame` and include GPU completion. Explicit inspection
and validation happen outside those intervals. These are single sweeps, not
three-run performance acceptance results. GPU validation compares exact frozen
position/triangle/oriented-instance/birth keys, counts occurrences and checks
radiance bits at 30° checkpoints and the final pose. It detects losses,
duplicates, unknown records and changed radiance without reading sample
payloads to JavaScript. The diagnostic is separately tested with deliberately
lost, cloned, moved and modified records.

Allocation is tracked logical renderer memory before validator allocation,
not physical residency. Validation scratch stays resident during measurement:
0.75/3/12/48/192 MiB for the five N=2 resolutions below. It is separate from the
reported renderer memory and released afterward.

Base settings: N=2, grace=2, D=1024, linear range b=1. Memory is MiB; time is ms.

| Render size | Initial records | Stationary median | Moving median / p95 | Allocated MiB | Original keys lost | Peak extra references |
| ----------- | --------------: | ----------------: | ------------------: | ------------: | -----------------: | --------------------: |
| 32×32       |           8,192 |              13.4 |         13.9 / 15.3 |         228.6 |                  0 |                     0 |
| 64×64       |          32,768 |              24.9 |         24.2 / 26.3 |         452.1 |                  0 |                     0 |
| 128×128     |         131,072 |              43.5 |         43.5 / 45.1 |         907.8 |                  0 |                     0 |
| 256×256     |         524,288 |              82.0 |         80.6 / 84.6 |       1,853.9 |                  0 |                     5 |
| 512×512     |       2,097,152 |             161.4 |       167.9 / 176.6 |       3,885.3 |                  0 |                    36 |

All base cases recover the initial total visible contribution and have zero
empty pixel/layer locations at the final pose. **256 and 512 fail unique
ownership during the orbit** despite losing no originals. Do not describe
these as fully passing reprojection tests. No changed radiance, unknown keys,
GPU validation error or device loss was observed in accepted runs.

Tighter settings, same motion/population protocol. Retention includes surface
and background observations; surface retention is also reported for loss cases.

| Size |   N |    D |   b | Grace | Moving median |     MiB | Original keys retained after orbit |
| ---- | --: | ---: | --: | ----: | ------------: | ------: | ---------------------------------: |
| 128² |   1 | 1024 |   1 |     2 |          27.9 |   496.3 |                               100% |
| 512² |   1 | 1024 |   1 |     2 |         101.2 | 2,113.3 |                               100% |
| 128² |   1 |  128 |   1 |     2 |           8.5 |    80.2 |                               100% |
| 512² |   1 |  128 |   1 |     2 |          23.9 |   448.8 |                               100% |
| 128² |   1 |  128 |  .1 |     2 |           8.4 |    80.2 |                               100% |
| 512² |   1 |  128 |  .1 |     2 |          23.5 |   448.8 |                               100% |
| 128² |   1 |  128 |  .1 |     1 |           8.2 |    49.9 |                               100% |
| 512² |   1 |  128 |  .1 |     1 |          19.4 |   264.6 |                               100% |
| 128² |   1 |   32 |  .1 |     1 |           5.9 |    24.1 |                               100% |
| 512² |   1 |   32 |  .1 |     1 |          11.4 |   161.5 |        27.96% (56.12% of surfaces) |
| 128² |   1 |   16 | .01 |     1 |           5.7 |    19.8 |        53.15% (69.05% of surfaces) |
| 512² |   1 |   16 | .01 |     1 |          10.2 |   144.3 |        14.97% (35.81% of surfaces) |

N=1 also exposes a presentation coverage problem independently of loss: the
loss-free 128² runs finish with one empty pixel/layer location, and the loss-free
512² runs with 41, despite unchanged total visible sample count. Samples have
been redistributed to other pixel locations. Full per-layer counts are recorded
by the v2 benchmark; equal sums alone are no longer a passing coverage criterion.
This needs exact pixel-assignment diagnosis separately from pool exhaustion.
The D128/b.1 repeat with grace 2 measured 23.2 ms at 512² (versus 23.5 ms in the
first sweep) and reproduced the same 41 holes. The split across layers 0–3 is
8/17/7/9 empty locations, with matching numbers of overfilled pixels. Grace 1
reproduces that same split; it changes memory and timing, not this coverage
failure. The single hole at 128² is in layer 2; its primary image remains full.

The scaling mechanisms are visible in the layout and dispatches:

- Primary history grows as W×H×L×N×G. Auxiliary storage reserves
  2(W+H)×D×L×N×G slots, in **two dense 40-byte banks**, plus bitsets,
  geometry textures and dense worklist scratch. The GPU kernels repeatedly scan
  and clear this reservation, even when most slots are empty and p=0.
- At 512²/D1024/N2/G2, the multiview category alone is 3,557 MiB; viewport
  history is 288 MiB. Similar stationary/moving times show that avoiding CPU
  readbacks did not eliminate the dense per-frame work.
- For a square target R, auxiliary capacity / initial population = 4DG/R.
  Thus D=32/G1 can hold one complete initial population at 128², but only a
  quarter at 512². During an orbit, most old samples can need rescue at once;
  the finite pool really exhausts. These losses include finite surfaces, not
  only background. A zero last-frame drop counter does not undo earlier loss.
- Lowering b from 1 to .1 at fixed D128 changed neither retention nor the
  measured memory meaningfully. The D16/b.01 failures change two parameters;
  they do not establish b alone as a cause.

Follow-up: fix unique ownership and same-pose pixel redistribution; then
separate payload reservation from geometric grid dimensions and make worklists
operate on occupied observations/cells. Preserve explicit capacity failures and
strict p=0. No production renderer optimizations were made for this sweep.

Reproduce with `npm run benchmark:rescue`. Override `RESCUE_SIZES` (comma-separated
actual square render sizes), `RESCUE_SAMPLES`, `RESCUE_DEPTH`, `RESCUE_LINEAR`,
`RESCUE_GRACE`, `RESCUE_STEPS`, `RESCUE_STATIONARY`, and `RESCUE_OUTPUT`.
Default output is `.cache/rescue-resolution/results.json`; tighter results are
in `.cache/rescue-n1`, `rescue-d128`, `rescue-b01`, `rescue-tight`, and
`rescue-extreme`; the grace-one control and per-layer repeat are in
`rescue-g1` and `rescue-coverage`. v2 additionally reports per-layer coverage and separate
retention/ownership/coverage gates. A failed quality gate exits nonzero, even
when the performance samples completed successfully.

### Assignment causes, mixed surfaces and overlapping cells (2026-12-05)

Run the rescue benchmark with `RESCUE_DIAGNOSTICS=1` to enable explicit GPU
capture before unassigned preservation. Ordinary frames allocate no probe
storage and execute no probe kernels. `inspectSecondaryFailures()` returns null
unless the development URL includes `rescueDiagnostics`. Capture overflow is
reported and rejects the experiment instead of silently truncating its cohort.

These are **placement experiments, not a shipped change to runtime admission**.
Geometry maps, the current gather, current per-cell capacities and existing
primary assignments are captured on the GPU. The CPU replay keeps current
primary history pinned, including background occupying primary slots. It then
jointly places the remaining in-domain finite points into genuine primary and
auxiliary cells using maximum-cardinality matching. No overflow slots are
eligible. One record has one owner. Matching is checked against exhaustive small
assignments, so the reported remaining count is a capacity bound for this graph,
not merely the result of a greedy placement order. It is still conditional on
the pinned primary population and current uniform layer resolutions.

Other views, background directions and finite points outside the forward domain
are counted separately and excluded from the placement cohort. Hidden points
inside the forward domain remain part of storage demand; currently visible and
hidden residuals are reported separately. Explicit GPU readbacks, replay CPU
work and probe GPU work make these runs unsuitable for frame-time comparisons.
Visible/hidden labels use the current BVH/side/peel classifier, not an independent
ground-truth visibility oracle. The matching bound is conditional on that
classifier as well as the pinned primary population.

Three full 360-step / 1° cube-in-corner orbits were measured: 128² and 512² with
N=1, grace=1, D=128, b=.1; and 128² with N=1, grace=2, D=32, b=.1. Four peels,
Keep-first, FAST seed 42, p=0 after population, no reconstruction or filling.
Across these runs all initial original records survived; this does not classify
unassigned overflow retention as successful cell assignment.

At the checked **30° pose at 512²**, all 377,537 in-domain finite points were
currently visible within the configured peels:

| Current GPU outcome                                    | Unique points |
| ------------------------------------------------------ | ------------: |
| Stored in primary cells                                |       254,563 |
| Primary destination full                               |       122,678 |
| Missing from primary despite free destination capacity |           296 |
| Stored in auxiliary cells                              |        18,487 |
| Unassigned, needing overflow preservation              |       104,487 |

The last two rows partition the 122,974 points outside primary storage. All
104,487 unassigned points had at least one **individually legal free auxiliary
candidate** after current admission. That does not mean their alternatives have
enough joint capacity. The replay below accounts for competition between them.
All 296 free-primary misses had their old primary cell outside the bounded
anchor-based gather window; none was an in-window omission or a miss from the
secondary forward-projection worklist in this capture.

The dominant avoidable limitation is confirmed in `rescueAssignment`: it returns
the first matching layer, and retries a different plane after failure. It does
not retry later matching layers on the same plane. Thus even existing strict
admission rules can leave usable cells idle. Across the twelve checked poses at
512², 2,120,155 of 2,132,711 unassigned sample–pose observations had a legal free
candidate; 12,556 found all their strict candidates full. These are repeated
sample–pose observations, not distinct samples lost over the orbit.

Raster identity matching was not the dominant exclusive blocker in this fixture:
no in-domain pending point lacked all matching raster layers. At 128²/N1/G2/D32,
only five sample–pose observations had free candidates blocked solely by the
stored-surface rule; 78,603 had a legal free candidate that was not reached and
155 had all strict candidates full. This does not establish material/geometry
generality; thin surfaces, cutouts and larger scenes need separate fixtures.

The mixed replay permits different surfaces in a cell and searches all enabled
cache layers. Therefore its improvement combines relaxed surface admission with
complete layer/capacity placement; it must not be attributed solely to dropping
triangle checks. It retains the auxiliary normal eligibility rule. A separate
position-only variant measures removal of that rule.

At 30°, remaining points with **no assigned cell**, excluding overflow storage:

| Placement replay                                         | 128² / N1 G1 D128 | 512² / N1 G1 D128 | 128² / N1 G2 D32 |
| -------------------------------------------------------- | ----------------: | ----------------: | ---------------: |
| Current GPU                                              |             4,208 |           104,487 |              551 |
| Mixed admission, complete placement, original footprints |               394 |            71,469 |                3 |
| Primary footprint 1.5×, auxiliary 1×                     |               212 |            45,693 |                0 |
| Primary 1×, auxiliary footprint 1.5×                     |                45 |            66,046 |                0 |
| Both footprints 1.5×                                     |                22 |            40,961 |                0 |
| Both footprints 2×                                       |                 0 |            31,075 |                0 |

A 1.5× footprint has half-width .75 cells, extending .25 cell beyond each side
of the original cell. A 2× footprint extends .5 cell beyond each side. Cells are
additional eligible owners; observations are neither duplicated nor splatted.
These promising first-turn results do not mean every pose fits. At the checked
210° pose at 512², both-1.5× still left 220,863 points without an owner: 13,952
currently visible and 206,911 hidden within the forward domain.

**Neighborhood discovery is measured separately.** Primary queries search the
neighboring owner cells around the destination pixel; all new primary owners
were within that query. Auxiliary queries use the actual GPU-traced jittered
camera anchor for the target pixel/peel, search the relevant cell neighborhood
in both signed half-planes and every cache layer, then require sample position
and visibility validation. This is not an oracle query using the retained
sample's exact world position.

At 512²/30°, the mixed-center assignment had 1,382 auxiliary anchor discovery
misses among its assigned visible points. Both-1.5× reduced this to 100, and
both-2× to 81, but did not eliminate it. At 128²/30° the corresponding values
were 636 / 51 / 44. Placement success therefore remains insufficient evidence
for successful end-to-end reuse. The current runtime still forward-projects its
auxiliary records; these counts evaluate a proposed spatial neighborhood query,
not a claim that the existing forward-projection pass missed those records.

Results: `.cache/rescue-failure-causes/results.json` and
`.cache/rescue-failure-surfaces/results.json`. Reproduce with `RESCUE_SIZES=128,512`,
`RESCUE_SAMPLES=1`, `RESCUE_GRACE=1`, `RESCUE_DEPTH=128`, `RESCUE_LINEAR=.1`,
`RESCUE_DIAGNOSTICS=1`, then `npm run benchmark:rescue`. The second configuration
uses size 128, grace 2 and depth 32. JSON exposes the actual counts, excluded
domains, layer-search failures, replay residuals and neighborhood discovery
misses. No new view pipeline, layer scaling or runtime overlap policy was added.

## Shared backward gather (2026-12-05)

The focused primary-plus-four-rescue-plane path now uses a common backward
spatial query over every previous plane/layer. Storage admits mixed surfaces and
overlapping half-open owner footprints; display reuse independently requires
exact pixel ownership and current visibility. A fixed distance/normal score and
cell-index tie break select one owner per source from frozen round capacities.
This section supersedes the earlier forward-assignment runtime description;
the strict-surface captures above remain historical counterfactuals.

Ownership strategies are compared with `RESCUE_OWNERS=precomputed` and
`RESCUE_OWNERS=independent`. The former stores winners only for the current retry
round, never across moving frames. The latter evaluates the same rule inside
each gather after a capacity snapshot. Both avoid atomic winner arbitration.
The measured default is precomputed; the independent mode remains available
only as a development comparison.

`RESCUE_PROFILE_FRAMES=8` adds separate stationary/moving GPU timestamp captures
after the measured orbit. These explicit diagnostic frames add timestamp
queries and readbacks; ordinary timing frames and renderer use neither.
Per-pass data separates gathering, presentation, owner selection and fallback
maintenance. The fallback's population is indexed compactly; assigned samples
do not enter its forward pixel index. Its remaining unmatched/free-slot index
has only two buckets, not one bucket for every auxiliary cell.

The benchmark pins `RESCUE_FOOTPRINT` (default 1.5) alongside resolution, N, grace,
depth resolution, linear range, seed and orbit step count. Interactive defaults
can therefore change without changing the fixture. `coveragePass` still means
exactly N observations at every pixel/layer. `roundTripPass` separately requires
the exact initial per-pixel count distribution, original keys/radiance, unique
ownership and zero pool drops. Equal totals alone do not pass that check.

Exploratory 64-step full orbits through 512² retained every original record,
with no duplicate references or changed radiance. At 512² this is 1,048,576
observations. Initial/final distributions were identical, including 41 already
empty layer/pixel locations (8 in the visible layer). Their strict coverage gate
therefore remains failed despite successful round-trip recovery. These initial
projection holes are a separate issue from samples being lost during movement.
Artifacts: `.cache/backward-large/results.json`. These exploratory runs inherited
the interactive owner footprint; use the explicitly pinned comparison for
ownership performance conclusions.

### Idle-GPU ownership comparison

RTX 3070, 64², four peels, N=1, grace=1, D=128, b=.1, footprint=1.5,
Keep-first, FAST seed 42. Populate once, then p=0 with no reconstruction, filling
or new lighting. Each mode uses a fresh browser context, 12 warm-up frames,
32 stationary frames and a 64-step full orbit (5.625° per move). The other
renderer was paused. Earlier runs interrupted by external GPU activity are
excluded from this comparison.

| Mode                              | Stationary median | Moving median | Moving owner selection + gather GPU | Allocated |
| --------------------------------- | ----------------: | ------------: | ----------------------------------: | --------: |
| Winners precomputed per round     |          14.45 ms |      13.65 ms |                             1.08 ms | 26.26 MiB |
| Same rule independently evaluated |          13.85 ms |      24.60 ms |                             7.89 ms | 26.82 MiB |

Both modes preserve all 16,384 original records, their radiance and exact final
per-pixel counts, with no duplicate ownership or pool drops. They finish with
the same 1,688 auxiliary records, of which 675 are unassigned fallback records.
Precomputation is therefore retained for reuse within a round, not as a cache
across camera changes. There is no atomic min/claim owner arbitration in either
mode. Independent evaluation needs frozen capacity snapshots to preserve the
same deterministic rule while neighboring cells commit their choices.

Separate GPU captures average eight poses following the full orbit, covering
the first 45° again; these are not whole-orbit GPU means. Precomputed selection
costs .34 ms and gathering .75 ms, versus .07 ms snapshots and 7.82 ms gathering
for independent evaluation. Presentation costs 2.49 / 2.39 ms respectively.
Ordinary wall-time medians above exclude the explicit profiler readbacks.
Summed pass times do not include buffer copies, clears or inter-pass barriers.

Artifacts: `.cache/backward-idle-precomputed/results.json` and
`.cache/backward-idle-independent/results.json`. Reproduce with `RESCUE_SIZES=64`,
`RESCUE_SAMPLES=1`, `RESCUE_GRACE=1`, `RESCUE_DEPTH=128`, `RESCUE_LINEAR=.1`,
`RESCUE_FOOTPRINT=1.5`, `RESCUE_STEPS=64`, `RESCUE_STATIONARY=32`,
`RESCUE_PROFILE_FRAMES=8`, changing only `RESCUE_OWNERS` between runs.

### Pinned 512² follow-up and remaining bottlenecks

The same explicitly pinned N1/G1/D128/b.1/footprint1.5 fixture at 512² retains
all 1,048,576 originals with no duplicates, changed radiance or capacity drops.
All initial per-pixel counts are recovered exactly. Its strict coverage gate
still fails: 41 initial holes (8 on layer zero) persist, with matching overfilled
locations; no additional holes are introduced by the orbit. The benchmark exits
unsuccessfully for that strict gate while reporting `roundTripPass: true`.

Stationary/moving medians are 23.10 / 91.70 ms, with 288.66 MiB allocated. Eight
separate moving GPU captures average 47.52 ms presentation, 12.45 ms gather and
6.48 ms owner selection. Fallback-related passes total 10.62 ms (6.26 ms for the
stationary captures), excluding copies/clears/barriers. Conservative retention
is therefore measurable overhead, not free. At the returned pose, 81,109 records
occupy auxiliary storage; 70,527 of them are unassigned. Keeping them alive is
not evidence that every sample found an assigned cell.

This implementation is slower than the earlier forward-indexed D128 fixture;
it must not be reported as a renderer speedup. Presentation's expanded spatial
search and repeated exact visibility work are now the largest optimization
target. The pass timings do not separate those two costs internally. Additional
targets are dense empty-cell traversal and fallback maintenance. R08/R12 remain
open. Artifact: `.cache/backward-idle-large/results.json`.

Validation: 44 focused checks cover existing sample-history rendering, rescue
orbits (including 360 one-degree steps), grace growth, GPU worklists with direct
and indirect dispatch, diagnostics/validation fault injection, placement,
settings, UI, reprojection and preflight. One grace-copy shader identifier was
rejected by WGSL; after correction its targeted rerun passes. Type checking,
production build and repository formatting pass. This is not a full-suite run.

## Presentation classification and optional fallback (2026-12-05)

The earlier 92 ms moving result included a presentation implementation that
repeatedly projected candidates and evaluated the same sample's visibility for
different output peels. Neighboring pixels rejected it by exact projected pixel
before tracing visibility, but still paid candidate loads/projection costs.
Auxiliary queries can cover long log-depth spans, and underfilled pixels also
tried neighboring geometric hints even when no further samples existed.

The new pass classifies each current retained observation once into an exact
display pixel/visible peel, using the unchanged visibility/cutout rules. It
reuses the dead owner-key scratch column. Output occupancy/counts reuse the dead
primary-to-old-source mapping column. Integer counts are atomic; colors are not.
Gathers reject unrelated IDs before fetching RGB or projecting, skip known-empty
outputs, and stop once all observations for that output have been found. No
persistent per-sample storage or CPU readback is added.

Fallback is controlled by **Render → Reprojection → Preserve unassigned samples
(fallback)** (`reprojection.preserveUnassigned`, default true). Enabled: pair
unmatched inherited sources with vacant auxiliary slots, flag them unassigned,
and maintain their compact pixel index for subsequent gather/presentation.
Disabled: skip those maintenance/query passes and discard unmatched sources.
The toggle preserves assigned history and the sampling clock. Pool/worklist
reservations stay allocated to permit switching without recreating history.
Enabling it again cannot recover discarded records.

### Matched 512² comparison

Same RTX 3070 fixture as above: four peels, N1/G1/D128/b.1, footprint1.5,
Keep-first, FAST seed42, no reconstruction/filling, populate once and then p=0.
Each variant uses a fresh context, 12 warm-up frames, 32 stationary frames and
64 full-orbit moves of 5.625°. No other GPU workload ran during measurement.

| Variant                                            | Stationary median | Moving median | Final original records |
| -------------------------------------------------- | ----------------: | ------------: | ---------------------: |
| Inline visibility, fallback on                     |          22.95 ms |      85.75 ms |              1,048,576 |
| Classification + count-based stopping, fallback on |          14.40 ms |      42.25 ms |              1,048,576 |
| Classification + stopping, fallback off            |           8.40 ms |      14.45 ms |                  **0** |

Both fallback-on variants recover identical initial per-pixel counts, with no
duplicate references, changed radiance or missing originals. The 41 initial
projection holes remain, so the strict coverage gate/benchmark exit status still
fails while `roundTripPass` succeeds. The small GPU comparison fixture additionally
checks exact linear pixel/color equality between inline and classified modes.

The fallback-off full orbit is **not an equal-quality speedup**: all observations,
including finite surface records, eventually disappear. Its static measurement
before movement still contains the full initial population, making 14.40 versus
8.40 ms the cleaner stationary maintenance comparison. Its later GPU captures
have an empty sample population. Forward-domain exits and assignment/discovery
failures both discard records without fallback; this run alone does not separate
their contributions. Standalone assigned-cell retention remains an open issue.

Separate GPU timestamp captures average eight poses following each orbit:

| GPU stage               | Inline + fallback | Classified + fallback |
| ----------------------- | ----------------: | --------------------: |
| Classification          |                 — |                .90 ms |
| Presentation gather     |          40.14 ms |                .98 ms |
| Cache gather            |          11.65 ms |              11.58 ms |
| Owner selection         |           5.73 ms |               5.70 ms |
| Fallback-related passes |          10.96 ms |              10.90 ms |

Classification plus presentation drops from 40.14 to 1.88 ms in these sampled
poses. Cache gathering/ownership and fallback maintenance now dominate. Summed
pass times exclude copies, clears and barriers and sample only the first 45°
following the completed orbit; they are not whole-orbit GPU averages. With
fallback off, the profiler records zero fallback passes; its .07 ms presentation
and .31 ms classification reflect an empty cache and must be labeled accordingly.
Allocated capacity remains about 288.66 MiB in every variant.

Artifacts: `.cache/presentation-final-512-{inline,cached,off}/results.json`.
Reproduce with the preceding pinned benchmark settings, plus
`RESCUE_PRESENTATION=inline|cached` and `RESCUE_FALLBACK=1|0`.
`rescuePresentation=inline` is development-only; production uses classification.
`tests/presentation.spec.ts` verifies visibility-call bounds, matching linear
images while moving, and fallback off/on behavior without history reset or
resurrection. Settings/UI tests cover validation and the new toggle.

Validation after count-based skipping: the presentation regression passes with
exact inline/classified image equality, bounded visibility calls, and fallback
off/on checks. The 360-step, one-degree cube orbit also passes, preserving all
8,192 originals/radiance and recovering all initial visible observations.
The 21 focused presentation/settings/UI checks, type checking, production build
and repository formatting pass. An interrupted browser connection was rerun;
the completed orbit took longer under another GPU workload. Performance numbers
above come from the earlier isolated runs, not that loaded validation rerun.

## Translation loss and hole-filling bands (2026-12-05)

Two defects were isolated rather than hiding the symptoms through fallback or
more hole filling:

- Owner ranking could pick a cell whose backward queries never visit the old
  source. Such a source was rejected by every other gather because its canonical
  owner was elsewhere. Owner selection now tests the same old-plane neighborhood
  bounds, retained-fragment hint and optional fallback lookup as destination
  gathering before accepting the preferred cell.
- Reconstruction still treated primary storage buckets as display pixels and
  visibility layers. With overlap/mixed-surface storage, a pixel displaying the
  green cube could receive geometry belonging to the red wall. Hole filling then
  rejected valid neighbors along storage/triangle boundaries. Presentation now
  exports its actual representative source ID through the already allocated
  scratch column, and reconstruction loads that primary/auxiliary observation.
  Missing displayed observations get anchors regardless of primary-cell occupancy.
  Confidence uses the raw displayed population and conservatively treats temporal
  cache observations as overlapping, rather than reading unrelated storage lists.

`tests/rescueTranslation.spec.ts` covers a flat wall and a layered, offset cube,
with no fallback, no new lighting after population, and 64 forward/backward moves
between camera z=5 and z=5.2. All original 1,024 / 4,096 observations survive with
unchanged radiance and unique ownership. Disabling only the reachability predicate
reproduces loss on the cube at the second move, z=5.0292893: 4,095/4,096 remain.
Restoring the fix retains all 4,096 through four complete cycles. Keeping the
old reconstruction lookup while retaining the other fixes reproduces a cube
pixel tagged as wall geometry; the corrected presented-surface regression passes.

Paired 384×288 reference-room captures use identical settings, stored samples,
camera trajectory and raw coverage. At the away pose both have 110,824 visible
observations and 25,470 empty primary display pixels. Only the reconstruction
lookup differs; the corrected capture removes the dark wall/box bands without
adding observations. Compare `.cache/line-artifacts-before/away.png` and
`.cache/line-artifacts-fixed/away.png`. JSON in those directories records settings
and counts; return-pose captures are included too. These are visual checks,
not isolated performance measurements.

Ten focused GPU checks covering translation, presented geometry, presentation,
spatial/temporal reconstruction, EMA and anchor consensus pass. The existing
32-step full orbit also retains/re-presents all 8,192 records. Type checking,
production build and formatting are checked separately. Reconstruction metadata
now supports explicit diagnostic copies; the generic readback API rejects buffers
without COPY_SRC instead of returning misleading zeros after a validation error.

This fixes unreachable-owner selection, not global matching under unlimited
motion: finite capacity, range/domain exits and bounded discovery still apply.
The earlier fallback-off full-orbit figures remain historical measurements.

### Count-based retention without fallback (2026-12-05)

Keep first now reserves fitting prior occupants and uses bounded per-cell offers
for moving records. Primary vacancies are tried before auxiliary rescue cells.
Owner selection inserts source indices into deterministic
atomic candidate slots; cell gathering copies their payloads once. This removes
geometry-anchor discovery from Keep-first assignment. Per-cell counts replace
capacity scans and bound retained-payload queries. There is no active-cell list
or new payload archive. Other policies retain backward gathering. Auxiliary
payload loads/stores no longer use atomics; shared flags/IDs/counts still do.

A count-based backward-only trial at 128², N1/G2/D128/b.1 lost
16,364 in-domain observations during the 64-step corner orbit: 14,591 could not
be discovered by their candidate cells, 1,728 still competed for free cells
after three rounds, and 45 had no free candidate. Increasing only the backward
footprint coverage reduced the losses slightly while increasing cost, so that
experiment was not retained. Direct cell offers remove discovery losses; more
placement rounds resolve most remaining contention.

`RESCUE_RETENTION_DIAGNOSTICS=1` enables aggregate placement diagnosis and an
explicit small metrics readback after each measured frame. These readbacks are
outside the frame timer but perturb scheduling; use a separate run without this
flag for performance. All cases below use 64 moves of 5.625°, four peels, N1,
grace 2, D128, b=.1, a 1.5-cell footprint, strict p=0 after initial population,
no GI/reconstruction, and **fallback off**. Initial sample positions/radiance are
validated independently on the GPU. No unknown, duplicated or changed-radiance
records were found at the checkpoints.

| Render size | Initial records | Outside-domain losses | In-domain: no free candidate | In-domain: round limit | Discovery losses | Final records |
| ----------- | --------------: | --------------------: | ---------------------------: | ---------------------: | ---------------: | ------------: |
| 128²        |          65,536 |                48,403 |                          657 |                    465 |                0 |        16,011 |
| 512²        |       1,048,576 |               753,607 |                       51,291 |                 62,131 |                0 |       181,547 |

Domain exits account for 97.7% / 86.9% of losses respectively. They include
background directions and finite points leaving the forward angular/depth range;
only the forward cache volume is enabled in this path. A locally full candidate
set does not prove that a global rearrangement could not retain more samples.
The round limit is bounded work, not a maximum matching algorithm. At 512²,
101,979 in-domain finite records and 11,443 background records still fail
assignment over the orbit. These are remaining defects/representation pressure,
not reclassified as offscreen losses.

A separate 512² run with the same settings and no retention-diagnostic reads
matches the 181,547 final records and measures **8.70 ms stationary / 14.95 ms
moving** (moving p95 18.3 ms). It allocates 516.91 MiB excluding validation
resources. Eight post-orbit moving GPU profiles average 3.24 ms in owner selection,
.79 ms in gathering, .84 ms in classification, .27 ms in presentation and .61 ms
in geometry maps/anchors. These profiles use the depleted population after the
orbit; they are not an equal-population speedup comparison. The warmed-frame GPU
regression checks that bank swaps do not recreate compute pipelines: the bank
selector is uniform data, not a changing shader source constant.

For a population-controlled historical comparison, fallback is enabled only for
this separate run: 512²/N1/G1/D128/b.1 with all 1,048,576 original records retained
at every checkpoint. Moving median changes from 39.60 to **28.95 ms** (27% lower),
while stationary changes from 13.45 to **15.60 ms** (slower). New per-cell count
banks and bounded candidate scratch add 32 MiB: 288.66 → 320.66 MiB. Final visible
counts match the baseline, including its 41 pre-existing empty layer pixels;
there are no new missing/duplicate records or radiance changes. Stationary fallback
maintenance and owner selection remain work to optimize. This is a same-protocol,
same-GPU comparison to the historical run, not a concurrent A/B measurement.

Artifacts: `.cache/retention-complete-off/results.json` (aggregate causes at both
sizes), `.cache/retention-perf-off/results.json` (normal fallback-off performance),
and `.cache/retention-complete-on/results.json` (equal original population with
fallback). The previous comparison is `.cache/bottlenecks-current-512/results.json`.

The earlier no-fallback cube-only test kept all 126 finite observations through a
64-step full orbit; its remaining losses are background directions, including
172 in-domain capacity/contention losses. It also checks packed payload/count
agreement. Stationary replacement tests ensure that Replace-oldest/Reservoir
retirement does not create unassigned history. Existing exact-pixel coverage
and all-original retention benchmark gates remain unchanged: the corner runs
above intentionally fail those stricter gates because domain exits are allowed
and lost observations are not silently refilled.

## Depth-bounded cells and useful layer reach (2026-12-06)

The focused primary/rescue path now admits finite observations only inside a
normal-derived cell depth interval, and limits neighboring observations to grace
slots. Migration projects the cell's bounded volume into previous grids rather
than choosing a fixed search radius. Fresh AA observations are staged so that a
ray-peel/center-raster mismatch can move to another compatible cell or layer.
This changes the representation relative to the unrestricted historical figures
above; a full local bucket or absent geometric range can legitimately reject a
record with fallback disabled. All-original benchmark gates remain strict.

`RESCUE_LAYER_COVERAGE=1` adds an opt-in survey to `benchmark:rescue`.
It requires `RESCUE_FALLBACK=0` and cached visibility classification.
`RESCUE_LAYERS=1..16` sets the configured layer count. At checkpoints the survey
reads the same frozen retained population and the existing visibility result,
then counts observations and unique displayed pixels reachable through prefixes
of one, two, four and all configured **storage** layers. This is hypothetical
lookup truncation, not a rerun with less storage. It therefore isolates lookup
coverage but does not measure a shorter lookup's GPU time or retention effects.
Primary storage peels include backfaces; two storage layers do not mean two
front-facing surfaces.

The edge mask marks a pixel if its 3×3 raster neighborhood has a depth jump over
`max(.1 world units, .1*depth)` or normal dot product below .8. It includes
silhouettes and creases and is diagnostic only. Visibility is still checked at
each observation's actual position. Survey readbacks run outside measured frames.

Protocol: emissive cube in a corner, 60° FOV, near .01/far 1000, FAST seed 42,
eight layers, N1/grace2/D128/b1, 1.5× footprints, no GI or reconstruction.
Populate once at p=1, then use strict p=0 for 64 full-orbit steps of 5.625°.
Checkpoints are 0, 30, 60 and 64. Sources preserve exact positions/radiance; no
unknown, duplicated or changed-radiance records occur at these checkpoints.

| Resolution / checkpoint | Edge pixels available with all layers | Missing with first layer | Missing with first two | Missing with first four | Missing with all eight |
| ----------------------- | ------------------------------------: | -----------------------: | ---------------------: | ----------------------: | ---------------------: |
| 64², initial            |                                   460 |                       11 |                      7 |                       0 |                      0 |
| 256², initial           |                                 1,972 |                       56 |                     48 |                       0 |                      0 |
| 64², orbit return       |                                   258 |                       10 |                      6 |                       0 |                      0 |
| 256², orbit return      |                                   879 |                       29 |                     17 |                       0 |                      0 |

The deepest currently visible observation is in storage layer **2** (zero based)
at every sampled checkpoint in both runs. Finite hidden observations are stored
as deep as layer 4 initially. Four-layer lookup recovers every visible retained
observation in this fixture; eight adds none. This supports bounded lookup for
the common case, without establishing a universal depth bound for other scenes.
Most importantly, these percentages are relative to **surviving visible records**,
not full image coverage. The returning image covers only 1,342/4,096 and
13,143/65,536 pixels respectively after capacity/domain losses. Even the initial
256² image has five exact-point holes; these are not implicitly reconstructed.

Neighbor admission was also replayed with `RESCUE_NEIGHBORS=shared`, allowing
neighbors to consume nominal slots in the same allocation:

| Resolution | Final finite, grace-only neighbors | Final finite, shared slots | Final covered pixels, grace-only | Final covered pixels, shared |
| ---------- | ---------------------------------: | -------------------------: | -------------------------------: | ---------------------------: |
| 64²        |                              2,489 |                      2,512 |                            1,342 |                        1,353 |
| 256²       |                             25,562 |                     25,745 |                           13,143 |                       13,229 |

The modest gain does not currently justify a third neighbor pool or sacrificing
nominal slots. Grace-only admission remains the default. In that run, in-domain
losses are 2,103 capacity / 23 missing-range at 64² and 51,847 capacity / 59
missing-range at 256², with zero discovery or retry-limit losses. Outside-domain
losses are 28,153 / 446,819. Capacity means the bounded local candidate set is
full or its neighbor quota is exhausted; this is not proof of a global optimum.

The separate 32² cube-only regression now explicitly compares footprint widths:
1.5× retains 119/126 finite observations (six capacity failures, one missing
range); **2× retains all 126/126**, with the same four layers, N1/grace2/D128/b1.
Both runs have zero discovery/retry failures, duplicates or changed radiance.
Thus expanding the overlapping neighborhood resolves this case without deeper
search or unassigned storage. Tests freeze the narrower footprint's loss bound
and preserve the all-finite gate for 2×; they no longer call out-of-band storage
successful reprojection. Flat-wall translation stays lossless; the layered,
jittered translation fixture permits only explicitly attributed capacity losses.

Timings are **GPU-contended**, as requested by the user; another renderer stayed
running. Both variants include retention-counter readbacks and checkpoint surveys
that perturb scheduling. Do not infer a speedup from their large timing difference:

| Resolution | Grace-only stationary / moving median | Shared stationary / moving median | Renderer allocation, either variant |
| ---------- | ------------------------------------: | --------------------------------: | ----------------------------------: |
| 64²        |                      13.45 / 27.30 ms |                   6.90 / 16.70 ms |                           81.03 MiB |
| 256²       |                      18.50 / 42.95 ms |                   9.20 / 23.15 ms |                          417.69 MiB |

Memory is captured before validator/survey allocations and includes the renderer's
geometry/history/staging resources. Allocation is the same in both variants.
Artifacts: `.cache/cache-layer-reach/results.json` and
`.cache/cache-layer-shared/results.json`. Set `RESCUE_CONTENDED=1` to record that
timing context explicitly. Sample-based reconstruction remains a separate next
step; this work does not fill exact-point holes or average across depth jumps.

## Isolated depth-scaling profile (2026-12-06)

Run `npm run benchmark:cache-depth` to separate presentation lookup depth from
configured camera/cache depth. Controls are `DEPTH_SIZES` (256,512), `DEPTH_LAYERS`
(1,2,4,8,16), `DEPTH_LOOKUP_LAYERS` (8), `DEPTH_FRAMES` (24), `DEPTH_MODE`
(`lookup`, `configured`, `both`), `DEPTH_WARM_MS` and `DEPTH_OUTPUT`.

The RTX 3070 was available without the other renderer running. The fixture is
the same emissive cube/corner with FAST seed 42, 60° FOV, near .01/far 1000,
N1/grace2, secondary depth resolution D128, b1 and 1.5× footprints. GI, bloom,
motion blur, reconstruction and unassigned fallback are disabled. After one
p=1 population frame, p stays zero: this measures cache maintenance, visibility
and presentation, rather than new lighting paths.

GPU columns below are **sums of timestamped compute/render pass durations**.
They exclude buffer clears/copies, CPU encoding, scheduling and waits. Wall time
is measured separately through frame completion; timestamp readback follows it.
These are instrumented frames, not uninstrumented application FPS estimates.

### Fixed population: presentation lookup

One eight-layer renderer retains the same population while specialized compose
pipelines vary only lookup depth, output peel count and optional support/neighbor
recovery. The specialization constants exist only in development shaders and are
absent from production builds; application defaults remain unchanged. All variants
share resources and explicit pipeline layouts. Compilation and four settling
frames are excluded. Three rounds alternate case order, collecting 24 frames per
variant. Exact GPU validation confirms the frozen 512² population remains
**2,097,137 records**, with zero missing/unknown/duplicated/changed-radiance records.

| Lookup layers | Compose, all 8 output peels | Compose, main output only | Main output, recovery disabled | Main covered pixels, recovery enabled |
| ------------- | --------------------------: | ------------------------: | -----------------------------: | ------------------------------------: |
| 1             |                    6.815 ms |                   .907 ms |                        .284 ms |                               262,021 |
| 2             |                    4.190 ms |                   .912 ms |                        .317 ms |                               262,031 |
| 4             |                    2.238 ms |                   .466 ms |                        .390 ms |                               262,135 |
| 8             |                    2.562 ms |                   .603 ms |                        .483 ms |                               262,135 |

Only the compose kernel changes. Global classification still processes every
record and costs approximately **2.94 ms** in each variant. At lookup depth four,
classification plus composition costs about 5.17 ms for all eight outputs or
3.40 ms for the main output. The latter is an experimental viewport-only assembly,
not a production optimization; other renderer passes still process their usual
layers, and debug/deep output correctness would need to be handled before shipping.

The uncapped four/eight-layer cases recover the same visible coverage in this
fixture. With support/neighbor recovery disabled, four layers cover 262,123
pixels: twelve fewer. Lower caps make the existing retry logic more expensive,
because classification still counts records in layers the compose variant cannot
visit. This is why a one-layer cap can be slower than an eight-layer cap. It is
not an inherent inverse relationship between lookup depth and cost. A production
bounded-search policy must define its completion/counting and retry rules together.

Recovery means querying auxiliary projections using the current surface, an
already found sample, and up to eight neighboring geometry anchors when initial
searches underfill a pixel. These are existing-record lookups, separate from
unassigned fallback and new lighting. The disabled variant removes support and
neighbor-hint retries while keeping the initial camera-anchor auxiliary lookup.

The classification prepass is separate from storage admission: it projects current
records, determines visibility/camera peel, atomically counts each output pixel's
eligible observations, and stores one destination ID per record in scratch space.
Gathering checks that ID before fetching radiance; it does not project or trace
visibility again in the cached path. Without counts a complete gather must exhaust
its candidate neighborhoods. For all-peel presentation their union covers much
of the cache, so the benefit is sharing projection across overlapping searches,
sharing visibility across output peels, and count-based early completion. The
prepass does not eliminate that work; assess **classification plus gathering**.
Its current implementation still repeats visibility with an unchanged camera/scene.

### Configured layer count: full renderer

This sweep recreates the renderer at each layer count. It intentionally includes
the extra allocation, observations, native geometry maps and cache passes.
Stationary frames follow 32 settling frames. Moving frames use a reversible
±.003-radian orbit perturbation: maximum step about **.045° per frame**, following
twelve settling moves. All cases use 24 measured stationary and moving frames.
Sample loss over these small moves stays below 1.5%; counts are recorded, rather
than comparing a mostly depleted full-orbit cache with a populated stationary one.

The first unconditioned one-layer stationary window ran at a lower GPU power
state and was an outlier. The configured sweep was repeated with
`DEPTH_WARM_MS=250`: synthetic GPU work completes before each measured phase to
condition clocks. It never overlaps timed rendering and is excluded from the
timings. Clocks are not locked. This separates idle power-state effects from the
depth trend; CPU/driver timing variation remains visible in wall times.

| Configured layers | 256² stationary GPU | 256² moving GPU | 512² stationary GPU | 512² moving GPU | 512² moving wall median | 512² allocation |
| ----------------- | ------------------: | --------------: | ------------------: | --------------: | ----------------------: | --------------: |
| 1                 |             .772 ms |         .971 ms |            1.754 ms |        2.244 ms |                 9.60 ms |      153.53 MiB |
| 2                 |            1.320 ms |        1.801 ms |            3.079 ms |        4.290 ms |                11.40 ms |      294.66 MiB |
| 4                 |            1.840 ms |        4.012 ms |            5.309 ms |       10.915 ms |                19.80 ms |      576.91 MiB |
| 8                 |            3.331 ms |       11.568 ms |           10.860 ms |       35.559 ms |                50.20 ms |    1,141.42 MiB |
| 16                |            8.551 ms |       25.743 ms |           28.463 ms |       85.682 ms |                99.55 ms |    2,270.43 MiB |

Allocation is captured before validator and warmup buffers; it includes a constant
96 KiB of profiler resources. The raw initial/unconditioned profile captured
memory after allocating its validator, so its memory figures additionally include
`48*population + 64` bytes. Use the repeated sweep for allocation comparisons.

Moving owner/gather rounds are **4, 4, 8, 16, 16** respectively. Repeatedly scanning
larger slot/cell tables explains much of the superlinear moving growth.
At 512² the moving pass breakdown is:

| Stage, mean GPU duration summed over its passes | 4 layers | 8 layers | 16 layers |
| ----------------------------------------------- | -------: | -------: | --------: |
| Owner selection                                 |  4.36 ms | 16.86 ms |  38.33 ms |
| Retention gather                                |  1.76 ms |  7.58 ms |  13.94 ms |
| Visibility classification                       |  1.48 ms |  3.11 ms |   6.20 ms |
| Compose all output peels                        |  1.05 ms |  3.19 ms |  15.78 ms |
| Native geometry raster passes                   |   .18 ms |   .34 ms |    .65 ms |

Means in this breakdown need not sum to the median total above. At eight layers,
owner selection plus retention consumes about **69%** of mean GPU pass time.
Native raster geometry is a small part of this fixture's GPU cost.

Population also grows unnecessarily for the visible task: at eight layers the
initial 512² cache contains 419,765 finite observations and 1,677,372 background
direction records; sixteen layers retains the same finite count but **3,774,524**
background records. Empty camera peels still generate/store directions tied to
their originating peel. They are not all identical samples, but adding these
records does not add finite-surface coverage here, and classification/assembly
continues processing them.

Priorities supported by these measurements:

1. Bound and skip unnecessary owner/retention work using existing cell counts or
   occupancy, instead of sweeping all physical slots through every retry round.
2. Assemble only required output peels, with explicit debug/deep-output handling.
3. Avoid redundant per-empty-peel background storage/work.
4. Reuse unchanged visibility/assembly when camera, scene and records permit.
5. Tune lookup depth with its counting/recovery policy. Four layers suffice for
   this fixture's visible retained observations; this is not a universal bound.

Artifacts: `.cache/cache-depth-profile/results.json` (fixed-population variants
and initial power-state-dependent sweep), `.cache/cache-depth-steady/results.json`
(repeated conditioned sweep). All cases report zero WebGPU validation errors;
configured small-motion cases preserve radiance and have no duplicate/unknown
records. These results do not establish performance for dense city geometry or GI.

## Sparse deep-layer payloads (2026-12-06)

The XY/rescue path now uses dense layer zero plus sparse deep buckets on all
five planes. Allocation metadata is atomic; payloads and read-index lookups are
plain loads/stores. Previous occupied cells receive workgroup-batched
reservations, with lazy allocation for other destinations. Presentation reuses
finished offer counters as occupied-layer masks, skipping gaps and terminating
only when no deeper occupied bit remains. No presentation prepass is added.

Reproduce the final probe with `benchmark:cache-depth`, `DEPTH_SIZES=512`,
`DEPTH_LAYERS=8`, `DEPTH_FRAMES=8`, `DEPTH_WARM_MS=2000`,
`DEPTH_MODE=configured`. Results and allocation breakdowns are in
`.cache/cache-depth-sparse-final/results.json`.

| Measure                                        |      Result |
| ---------------------------------------------- | ----------: |
| Total renderer allocations                     |  990.84 MiB |
| Previous dense allocation for the same fixture | 1141.42 MiB |
| Allocation reduction                           |       13.2% |
| Stationary GPU passes, median                  |    12.25 ms |
| Moving GPU passes, median                      |    33.95 ms |
| Stationary frame wall time, median             |    21.45 ms |
| Moving frame wall time, median                 |    51.00 ms |

This is a short RTX 3070 diagnostic run on Chrome 158.0.8127.108, rather than a
formal performance acceptance run. The older dense timing capture used more
frames and Chrome 158.0.8127.107. Earlier captures in
`.cache/cache-depth-sparse/` and `.cache/cache-depth-sparse-split/` were contended
by a regular desktop Chrome GPU process and preceded the final bank-reservation
and allocator batching fixes; do not use them as current performance results.

The final probe retained exact radiance and provenance: zero duplicate, unknown,
or changed-radiance records. Its initial population was 2,097,137 observations,
including 419,765 finite points and 1,677,372 background directions. The small
camera-motion sequence with fallback disabled ended at 2,081,120 observations;
sparse storage does not eliminate the existing bounded-retention losses.

At this measurement stage, geometry attachments, frame scratch, and worklists
remained dense. Background directions still had a per-peel representation and
largely populated deep XY buckets. The 40-byte sparse record also includes a
priority word in every policy. These costs limited the total memory reduction
despite sparse auxiliary payloads. Memory inspection separates allocation
metadata, read indices, dense slots, and reserved deep slots.

### Direct background presentation

The XY/rescue path now retains only finite surfaces. Empty primary peels no
longer create persistent background records or unassigned fallback entries.
Presentation queries the environment directly behind native raster misses;
current-frame primary misses may still participate in silhouette antialiasing.
No directional-history buffer is allocated. Sky lookup does not launch surface
lighting at rendering probability zero. Legacy single-view, GI, transport, and
six-view backends retain their existing background behavior.

The repeated 512×512/eight-layer probe is in
`.cache/cache-depth-direct-background/results.json`, using the same command and
Chrome version as the preceding sparse probe. Its initial population contains
the same 419,765 finite observations, with zero background directions instead
of 1,677,372. Total allocations fall from 990.84 to **750.67 MiB** (24.2%).
The primary history pair falls from 349.29 to 109.13 MiB; the auxiliary pair
remains at 109.13 MiB. Dense scratch, geometry attachments, worklists, and initial
sparse reservations remain allocated.

The small-motion sequence ends with 417,219 finite records, versus 417,216 in
the preceding probe. It reports zero duplicate, unknown, changed-radiance, or
WebGPU validation errors. Removing background history does not eliminate the
remaining bounded-capacity/depth retention losses.

This run was **contended**: another desktop GPU workload was active before
launch (20% utilization, 6,159 MiB occupied). Current median GPU pass sums are
5.24 ms stationary and 19.35 ms moving; median frame wall times are 12.70 and
36.10 ms. These are diagnostic timings, not a controlled speedup comparison
against the preceding uncontended run.

## Separate cell groups and removal of unassigned fallback (2026-12-06)

The rescue path now stores separate contiguous own, neighbor and grace groups,
with independent counts packed into one word per cell. Capacities are absolute
`gBuffer.samples`, `gBuffer.neighborSamples` and `gBuffer.graceSamples`; defaults
are 1/1/1. Fresh observations can fill the two regular groups. Only inherited
observations can use grace when their matching regular group is full. Points
without an admissible cell are discarded. The fallback toggle, preservation/
projection passes, two generic worklists, command buffer and unassigned bitsets
are removed. Source/cell scratch required by admission and presentation remains.

The 512×512/eight-layer allocation probes use `benchmark:cache-depth`,
`DEPTH_FRAMES=4`, `DEPTH_WARM_MS=1000`, `DEPTH_MODE=configured`:

| Quotas own/neighbor/grace                    | Total slots/cell | Renderer allocations |
| -------------------------------------------- | ---------------: | -------------------: |
| Previous shared two-slot layout              |                2 |           750.67 MiB |
| 1/0/1 (`DEPTH_NEIGHBORS=0`, `DEPTH_GRACE=1`) |                2 |           673.66 MiB |
| New default 1/1/1                            |                3 |           809.35 MiB |

At equal total capacity, removing the worklists and bitsets saves **77.01 MiB**.
The new default reserves an additional slot per cell and consequently allocates
more than the old two-slot default. The complete source/cell scratch and initial
sparse reservations still scale with configured capacity, not just live records.

Artifacts: `.cache/cache-depth-separate-matched/results.json` and
`.cache/cache-depth-separate-default/results.json`. They start with 419,561 and
419,760 finite records and finish the small-motion sequence at 417,433 and
418,737 respectively. Both report zero background records, duplicate/unknown
records, radiance changes or GPU validation errors. The populations differ, so
these are allocation comparisons, not equal-population quality/speed comparisons.
Median GPU pass sums are 6.06/18.63 ms stationary/moving at two slots and
6.44/22.32 ms at three. The machine had another GPU workload active before the
probe (25% utilization, 1,560 MiB occupied); timings are contended diagnostics.

Targeted regressions check the three group limits and packed ranges, prohibit
fresh observations in grace, exercise zero neighbor/grace capacity, compare
cached/inline presentation, and cover movement, backface visibility and sparse
growth. The independent-owner comparison now freezes all three group counts and
restores the destination after nested owner selection; its depth-range and quota
checks pass. At footprint 2, the isolated-cube orbit preserves all 126 records.
The room orbit attributes losses instead of relying on the removed archive;
older full-population fallback retention claims no longer apply.

## Visibility roulette experiment — December 6, 2026

`npm run benchmark:visibility` runs an isolated browser/GPU workbench using the
real scene uploader, software BVH, materials and mesh-light samplers. It does not
enable roulette in the application. `VISIBILITY_CASES`, `VISIBILITY_SAMPLES`,
`VISIBILITY_REPETITIONS`, `VISIBILITY_ROUNDS` and `VISIBILITY_OUTPUT` select the
workload and output directory. Defaults are all six cases, 262,144 observations,
15 timestamped dispatches and three counterbalanced rounds. Each variant sustains
GPU work for at least 120 ms before measurement to reduce idle-clock effects.

For an unoccluded lighting estimate F and binary visibility V, the experiment uses

    estimate = F * (1 + R * (V - 1) / p),  R ~ Bernoulli(p),  0 < p <= 1.

Unchecked connections contribute F. Checked visible connections also contribute
F; checked blocked connections contribute F(1 - 1/p). At p=0.25 that correction
is -3F. Preserve its sign through accumulation. Per-observation clamping changes
the target: in the fully blocked fixture, clamping the signed mixture observations
at p=0.25 gives mean luminance about 1.13 instead of zero. Ordinary cache payloads
already use signed f32 values; enabling this would still need validation through
GI, reconstruction and presentation, especially with small frozen populations.

The added conditional variance is

    (1-p)/p * E[F² * (1-V)²].

Thus the estimator saves work, rather than reducing variance. Fully visible
connections have exactly zero correction. Shadowed connections pay the noise
penalty. This is the nonzero termination-estimate case of
[Russian roulette](https://www.pbr-book.org/4ed/Monte_Carlo_Integration/Improving_Efficiency#RussianRoulette).
The related [Billen et al. 2014 experiment](https://graphics.cs.kuleuven.be/publications/BLD14PVUERT/BLD14PVUERT_abstract.pdf)
uses a different, zero-valued termination estimate inside BVH traversal; its
reported equal-quality result is not evidence for the always-visible predictor.

Only the area branch of the area/BRDF mixture applies roulette. The BRDF branch
still needs closest-hit traversal to discover its endpoint. There is one mesh
lighting estimate per workbench observation and no punctual/environment terms,
secondary bounces, cache migration, reconstruction or presentation. The room case
includes primary intersections from the reference overview camera; the controlled
fixtures start from known receiver points. The synthetic foliage fixture uses
1,024 small opaque leaf instances, not a downloaded city asset.

Available GPU: RTX 3070, 8 GiB. The renderer was paused for the warmed rerun.
Values below use the median of three round medians. Some individual dispatches
still show scheduling outliers; raw per-round timings and ranges are retained.
Times are per 262,144 observations, not complete frames. The equal-time column is
the asymptotic independent-sample MSE proxy `variance * GPU time`, normalized to
the same sampler with all checks; it is not a measured full-frame image MSE.

| Workload / mesh sampler       | Check p | Full checks (ms) | Roulette (ms) | Variance ratio | Equal-time MSE proxy |
| ----------------------------- | ------: | ---------------: | ------------: | -------------: | -------------------: |
| Reference room / mixture      |    0.25 |            0.927 |         0.926 |          1.224 |                1.223 |
| Reference room / area         |    0.25 |            0.710 |         0.460 |          1.784 |                1.156 |
| Reference room / area         |   0.125 |            0.710 |         0.406 |          2.780 |                1.588 |
| Foliage / area                |    0.50 |            0.418 |         0.328 |          1.153 |                0.905 |
| Foliage / mixture             |    0.25 |            0.727 |         0.628 |          1.168 |                1.009 |
| Half-shadow fixture / mixture |    0.25 |            0.096 |         0.092 |          1.904 |                1.823 |
| Clear fixture / mixture       |    0.25 |            0.054 |         0.054 |          1.000 |                1.000 |

Raw artifacts: `.cache/visibility-warmed/results.json` and
`.cache/visibility-warmed.log`. Earlier exploratory/contended runs are in
`.cache/visibility`, `.cache/visibility-complex`, `.cache/visibility-repeat` and
`.cache/visibility-isolated`; use the warmed run for the table above.

The simple always-visible predictor is not a useful default for the current
mixture/room. The best synthetic-foliage result suggests only a marginal potential
win, with a smaller gain expected in a complete frame. Reducing ray count does
not remove the remaining BRDF endpoint queries, primary work, shading or stores;
independent roulette also leaves divergent BVH work within GPU subgroups. A future
experiment should predict both blocked and visible connections, use confidence
to choose p, and retain a nonzero correction probability. That is a visibility
prediction/cache experiment, not evidence that lowering p alone is beneficial.

A separate sampler finding: in the room overview, area/BRDF mixture variance is
about 5.25 times area-only variance and costs roughly 1.31 times as much GPU time.
The earlier nearby-light fixture's 92% variance reduction is specific to a large
nearby emitter. Area-only remains the better choice for this overview; the
application settings/defaults are unchanged by this visibility experiment.

## Analytic diffuse and ratio lighting — December 7, 2026

The runtime now exposes the earlier assume-visible RR experiment and two analytic
ratio variants under **Render → Sampling**. The original learned predictor,
which multiplied a noisy light sample by its visibility ratio, did not implement
the analytic factor in [Heitz, Hill and McGuire (2018)](https://casual-effects.com/research/Heitz2018Shadow/index.html).
The updated implementation evaluates U, the unoccluded diffuse illumination,
using the closed-form cosine integral over each uniform-emission triangle. The
triangle is clipped against the receiver hemisphere before integrating its
spherical edges. Transforms, unequal scale and emitter sidedness are included.
Textured/cutout emitters stay in a separate, fully traced stochastic term. PBR
and experimental transport retain their existing traced evaluation.

**Analytic diffuse + ratio shadows** is selectable independently of RR. With the
visibility toggles off it uses all shadow checks and the paired RGB ratio
`U * sum(F*V) / sum(F)`. The learned sums are checked observations weighted by
`1/p`, and use identical samples/PDFs in both terms. The implementation stores
blocked energy and total energy and obtains visible energy by subtraction; this
keeps fully visible ratios exactly one despite floating-point addition order.
The previous-frame world-cell snapshot supplies warm ratios. Cold cells use a
current one-observation ratio until sufficient past observations exist. This is
a finite-sample approximation, with additional approximation from spatial reuse
and one-frame latency. Only shadow modulation is stochastic; U is evaluated at
the current shading point. No LTC fit for general BRDFs is claimed.

**Ratio visibility RR** instead uses the analytic control variate
`U*r + R/p * F*(V-r)`. Its ratio r is frozen independently of the current draw.
For the supported diffuse integral, the residual correction preserves the physical
expectation even if the spatial ratio prediction is imperfect. Signed observations
must remain signed. **Visibility RR** with analytic mesh lighting uses the same
formula with r=1 and needs no learning table. **Direct visibility ratio** omits
that correction and uses the ratio approximation above. Ratio modes override the
mesh sampler with paired area-light samples so the learned numerator and
denominator represent the same complete eligible-light integral.

Ratio RR now uses ordinary shadow-tested `F*V` while its predictor is cold or
when the check probability is 1. Previously a cold ratio of 1 produced `U-F`
even for a fully blocked connection. Although this cancels in expectation,
Keep first could freeze positive and negative startup residuals indefinitely;
clamping the final displayed color left apparent light in dark regions. Small
world cells made this more persistent by limiting opportunities to warm the
predictor. A renderer regression reproduces the nonzero blocked result before
the fix and verifies exact zero afterward with Keep first at both p=1 and cold
p=0.25. The full-check branch still trains ratio statistics but skips the
all-emitter analytic integral. Analytic lighting with direct ratio scaling
retains its separate approximation; warm corrected RR at p<1 keeps signed
residuals.

The optional learning table has 32,768 tagged surface cells at 64 bytes each
(2 MiB), with RGB energy sums and an immutable frame snapshot. Hash collisions
remain cold rather than merging unrelated cells. It is owned by the scene/frame
pipeline, reset on history invalidation, and released when no learning mode is
active. The initial toggle failure was a missing `COPY_DST` flag on the buffer
cleared at frame boundaries; the usage is corrected and GPU errors now preserve
the original validation diagnosis instead of a cascading invalid-command echo.

GPU regressions compare analytic triangle integrals against independent area
quadrature for horizon crossing, winding, degeneracy and distance. Renderer tests
check constant clear-region radiance across random observations, transformed
emitters, learned colored shadows, signed corrections, optional resource release,
and primary/rescue shader bindings. The earlier roulette timing tables measure
the stochastic unoccluded estimator, not this newly analytic baseline; they do
not establish the performance of the analytic variants. Evaluating every eligible
emitting triangle per shading point is an explicit current cost.

## Settings and pipeline compilation

`tests/pipelineInvalidation.spec.ts` counts native pipeline-creation calls in a
real 8×8 renderer fixture with primary and secondary-plane cache passes. Editing
sun intensity, visibility probability, ratio cell size/warmup, environment
intensity, normals mode, ordinary bounce count and exposure creates zero compute
or render pipelines. Doubling sun intensity also doubles captured linear radiance.
Changing Ratio RR to Assume-visible RR creates only the main lighting kernel;
returning to Ratio RR creates none. These are dependency/reuse checks, not timing
measurements or a guarantee that every structural setting affects only one pass.

Each compute entry point links only its transitive WGSL declarations and used
bindings. Dynamic buffer layout entries remain even when unused, because pass
dispatchers still provide their offsets. Regression coverage reproduces that
contract, concurrent compile deduplication, fresh resource bindings and bounded
variant retention. Browser/driver caching already made some revisits quick;
the application now explicitly retains compiled pipeline objects as well.

## Bistro traversal and search optimization — December 8, 2026

The current target remains 30 FPS at the default Bistro exterior settings and
half resolution. It has **not** been reached. A fresh desktop Chrome run on the
RTX 3070 used a 1920×1080 CSS viewport, a 960×540 render target, source geometry,
the scene's one camera peel, all enabled cache views/planes, GI, and the default
one-job-per-pixel dispatch budget. Only the random seed was fixed for repetition.
After 32 startup frames, the complete renderer measured:

| Work                    | Stationary wall time | Moving wall time |
| ----------------------- | -------------------: | ---------------: |
| Default 1 job/pixel     |            122.60 ms |        200.20 ms |
| Diagnostic 0 jobs/pixel |              7.89 ms |         46.94 ms |

The default lighting kernel accounts for about 104.74 ms stationary and
130.26 ms moving. Moving retained-sample visibility classification accounts for
24.45 ms. Memory tracked by the application was 2,451,087,880 bytes, including a
4,194,304-point reservation. Captures contained no non-finite values, allocation
overflow, device loss or uncaptured GPU errors. The zero-job measurements isolate
cache/presentation costs; they do not represent the requested rendering budget.

Accepted changes preserve the lighting estimator and sampling budget:

- Traversal stacks store node indices and retain near-first child order. One
  shader-private stack per hierarchy is reused across serial queries; scene and
  mesh stacks remain separate because scene traversal calls mesh traversal.
- The instance hierarchy uses a 16-bin surface-area split and one instance per
  ordinary leaf. Mesh construction settings remain unchanged. Frozen ray replay
  found no hit/miss or distance failures. Equal-distance overlaps can select a
  different triangle; the Bistro audit found small normal-map/LOD differences
  on those coincident surfaces, rather than strict shaded-bit equivalence.
- Area-light sampling computes its unoccluded RGB weight before visibility,
  reducing the material state that must survive shadow traversal. A fixed-input
  root/endpoint comparison was bit-for-bit equal.
- Box tests encode parallel outside slabs as empty intervals without a divergent
  per-node return. Parallel-boundary, clipping and captured-ray checks pass.
- Finite sample visibility uses the known point distance as a conservative
  traversal limit. Final identity, sidedness and position acceptance are
  unchanged. Missing or ambiguous bounded queries recover the original camera
  range. GPU regressions cover cutouts, edges, transforms and multiple peels;
  2,337,914 allocated Bistro points produced the same classification results.

[Demofox's fixed-step search](https://blog.demofox.org/2017/06/20/simd-gpu-friendly-branchless-binary-search/)
was tested on emitter CDFs, environment row/column CDFs, cache-plane lookup and
the two sparse metadata directories. The metadata-only variant reduced the
frozen complete-lighting kernel median from 130.53 to 127.71 ms over alternating
runs. Adding the other conversions did not improve that result; environment
search alone was slower. Only the two metadata predecessors were changed.
The shared generator handles arbitrary lengths, empty ranges and eager `select`
evaluation without out-of-range loads. GPU tests and 30,594 real-table probes
preserved selections, environment UV/PDFs and cache addresses. Fixed lighting
inputs also produced identical root/endpoint RGB values.

Do not add gains from separate frozen experiments or compare their absolute
times to complete frames: population, target mix and cache maturity differ.
One controlled complete-frame comparison replacing only the job kernel reduced
stationary time from about 198 to 145–149 ms and moving time from 304–328 to
235–242 ms. The fresh measurements above additionally include the other accepted
changes and a different cache history.

Rejected diagnostics remain outside the renderer: coarse geometry-anchor shadow
probes, left-first stackless traversal, per-job-type dispatch splitting and
workgroup-resident traversal stacks did not establish a useful complete-workload
gain. A stochastic direct/indirect split nearly halved refinement time, but its
equal-time per-point variance was about 2.2 times higher, so it was not adopted.
The BVH4 experiment is parked; no wide hierarchy is used by production
rendering. Further work is judged by image error and convergence at equal wall
time, including camera movement. Dispatch budgets, cache assignment and useful
sample fields may change when that comparison supports them. A faster frame
alone does not establish an improvement if it leaves a noisier or less complete
image after the same elapsed time.

### Cache lookup filtering and equal-time quality

A conservative eight-bit triangle/object signature now occupies the spare upper
byte of each existing cell-count word. Coverage classification builds it while
already visiting that cell's references. Reference writes invalidate it; zero
means unknown and cannot reject a candidate. GI matching and nearest-point
queries use it before reading unrelated payloads. This adds no buffer or pass.
GPU tests cover mixed/immature records, sparse directories, hash collisions,
same-count replacement and incremental admission. Frozen Bistro query/RGB
results matched, with lookup time 8.66 to 4.55 ms and the complete frozen job
kernel 130.22 to 115.52 ms. These are frozen-kernel measurements, not total
frame savings.

Complete rendering was also compared with all affected pipelines switched
together. Restarting cache, sampling clock and dispatch serial for each paired
seed produced valid captures without allocation overflow or GPU errors. Across
three alternating seed rounds, stationary wall-time medians were 140.50 versus
116.69 ms, and moving medians 193.73 versus 184.70 ms. Individual runs varied
substantially, so these medians are evidence of a useful filter, not a guaranteed
percentage speedup.

A separate equal-time experiment used two independent trial seeds, 15 seconds
stationary followed by 15 seconds of a smooth closed camera trajectory. Each
budget followed the same continuous trajectory in wall time. Two independent
60-second 1-job/pixel runs formed the common noisy reference. Endpoint alignment
used no lighting jobs. Capture, compression and setup were excluded from the
rendering budget; final GPU drains were included. The Bistro scene preset uses
Area-only mesh lighting and coherent GI sampling.

| Jobs/pixel | Stationary FPS | Moving FPS | Stationary RGB RMSE | RMSE change stationary / moving |
| ---------: | -------------: | ---------: | ------------------: | ------------------------------: |
|          1 |           9.03 |       5.05 |             0.19898 |                         0% / 0% |
|        0.5 |          15.79 |       7.12 |             0.20128 |                   +1.2% / +3.6% |
|       0.25 |          25.40 |      10.06 |             0.20661 |                   +3.8% / +9.1% |
|      0.125 |          37.72 |      12.23 |             0.21138 |                  +6.2% / +11.1% |

These are means over the two seeds. Lower budgets alone did not establish equal
quality and were not adopted as defaults. Moving quality is measured after the
closed trajectory, not throughout it. The reference is the renderer's own
longer-running cache result, not independent path-traced ground truth; its two
foreground captures disagreed by 0.20277 RGB RMSE. The foreground mask excludes
finite raster pixels uncovered in either reference, including intentional
single-sided backfaces and potentially unresolved reference holes. Logical
allocation remained 2,451,087,880 bytes across trials because reservations were
shared and did not shrink between budgets.

Actual fixed-root jobs separately measured 26.72 ms for direct lighting and
71.24 ms for continuation, versus 97.43 ms together at 518,400 jobs. Continuation
includes BSDF environment misses under the current MIS partition. Replaying
32 independent observations at 65,536 immutable roots gave only about 10–12%
held-out MSE improvement from separate direct/continuation means, before extra
record and commit costs. That pilot does not justify a persistent component
layout change yet. Category-grouped ray replay is a throughput diagnostic;
its timings must not be summed as a full-frame profile.

Layer-zero visibility can also reuse the previous frame's proven point segment
during a pure camera rotation. The host requires the same f32 camera origin,
history revision and clipping settings, with adjacent submitted frames. The
shader requires a previous visible layer-zero result, a nondecreasing effective
near bound, and the complete point/tolerance band inside current clipping.
Translation, hidden/deeper results, stale proofs and incompatible projections
fall back to ordinary visibility. No new buffer or pass is used. Real-BVH GPU
fixtures cover cutouts, clipping exposure, transformed geometry, sides and
frame-stamp wrap. In two Bistro zero-lighting-budget panning comparisons, total
wall time changed from 37.91/38.40 to 32.09/31.76 ms. The translating control
retained its roughly 24 ms visibility-classification cost. These isolate cache
work and do not establish 30 FPS with lighting enabled.

Two additional continuation/direct-light proposals were not adopted:

- A flat owner-view XY SSRT walk accepted only 15–18% of bounce rays within
  64/128 cells; most exhausted the walk budget and used BVH fallback. About a
  quarter of accepted endpoints missed nearer geometry. The 64-cell hybrid
  continuation cost 65.62 ms versus 55.53 ms exact at 518,400 jobs, before
  stochastic error correction. Hierarchical skipping is needed before another
  practical SSRT comparison; exactness cannot be inferred from a valid triangle
  intersection in these incomplete geometry maps.
- Fresh mesh-light RIS with two/four unoccluded area proposals changed total
  root-direct variance by only −0.14%/−0.18%. Whole-job variance × time was
  1.064/1.283 relative to Area-only. K=1 reproduced the Area estimator, and
  continuation/emission/identity checks passed. The explicit Area+BRDF mixture
  also lost at equal cost in this Bistro experiment. This does not prove which
  lighting component dominates the remaining variance.

Stronger averaging with a lower budget is promising but remains diagnostic.
Two additional 15-second seeds at 0.125 jobs/pixel and exponent 1 reached
35–36 FPS stationary, with about 12.5% lower endpoint RGB RMSE than 1 job/pixel
and exponent 0.51. However, one-second error was worse, brightness recovered
more slowly, and moving RGB RMSE was about 2.8% higher despite slightly lower
log-RGB error. Moving speed was still about 12 FPS. No default was changed from
this tradeoff. Diagnostic PNG export now explicitly flips bottom-up history
rows into top-down display rows; stored linear data and error comparisons are
unchanged.

### Raster visibility confidence pilot

A frozen comparison forced fresh visibility queries for the same 2,034,208
allocated Bistro points. Of these, 1,179,552 were visible under the BVH reference.
Accepting a sample when its projected pixel's raster triangle/instance matched
reduced warm standalone time from roughly 31 to 22 ms, but falsely accepted
5,505 hidden points. Requiring matching identities at four surrounding raster
centers reduced false accepts to 592; a full 3×3 neighborhood reduced them to 188. Both neighborhood variants cost roughly 27–30 ms, limiting the saving.
These use no new buffers and do not write GI visibility flags. Cold compilation
spikes are excluded from those approximate timings. No raster approximation was
adopted: even unanimous center samples can miss thin subpixel occluders, and
identical-point color/coverage error still needs measurement.

The subsequent identical-point classifier/presenter replay included the actual
coverage pass and original scan/scatter/compose passes, with GI flag writes
disabled. Warm combined GPU medians were 20.86 ms exact, 17.77 ms center,
24.25 ms four-center, and 26.18 ms 3×3. Relative to exact presentation, center
changed 3,645 pixels (linear RGB RMSE 0.02053, maximum channel error 6.31);
four-center changed 332 pixels (RMSE 0.00838); 3×3 changed 117 pixels (RMSE
0.00519, maximum error 1.93). Repeating exact classification changed no pixels
above 1e-5. All false accepts in this capture belonged to double-sided target
surfaces. These observations do not establish safety elsewhere; none of these
raster variants was adopted. This integrated result supersedes the larger
standalone timing saving when estimating practical frame benefit.

A separate known-triangle query confirmed the sample intersection directly,
then used any-hit traversal excluding that exact triangle/instance. Invalid
triangle matches and endpoint-band ambiguity fell back to the original query;
earlier blockers only rejected immediately in the one-peel configuration.
On the same 2,034,208-point snapshot it matched every original visibility result,
but cost about 33.8 ms against 27–31 ms for warmed original queries. No production
change was made: direct confirmation plus blocker traversal did not save work.

An exact-sample raster visibility prototype now compiles against the existing
scene buffers. It projects retained points into the existing count/scan/scatter
worklist, scatters physical point indices, and tests triangles against those
points rather than raster-center substitutes. Cutouts and endpoint ambiguity
are reserved for BVH fallback. The first unrestricted geometry run exceeded
the driver execution limit and lost the isolated profiling device; it is not
production code. After recovery, preflight validated 1,693,761 projected
references, at most 23 per pixel, zero invalid point indices, and 1,916,502
potentially visible triangles. Near-plane bounds were tightened and subsequent
draw testing is gated behind bounded batches. No timing or visibility parity
claim is established for this prototype yet.

The bounded draw follow-up isolated a severe dynamic-loop cost in the diagnostic
fragment shader. Repeating the same 16-triangle draw still took 116–121 ms;
removing its sample loop reduced it to approximately 0.016 ms. Bounding that
loop to 32 entries reduced the same draw to 0.013–0.015 ms while producing the
same 21 ambiguous flags. This snapshot's validated maximum was 23 entries per
pixel, so the bound did not truncate its work. The underlying compiler/helper
invocation behavior has not been established; this is not evidence that an
arbitrary fixed cap is safe for production populations.

With the bounded loop, all 1,916,502 triangles completed in 31.01 ms, submitted
in groups of 32 instance draws. The 2,223,945 allocated-point snapshot yielded
269,165 blocked-only, 47,892 ambiguous-only and 29,423 combined flags; unprojected
points are included among clear flags. No visibility parity claim follows from
these flags. Projection/scan/scatter and final known-triangle confirmation plus
ambiguity fallback are additional costs. Since raster work alone exceeds the
existing roughly 20–25 ms integrated visibility path, this implementation is
rejected as a performance replacement; it remains diagnostic only. No renderer
settings, budget or lighting estimator were changed by this experiment.

### Re-evaluating saved bounce connections

A diagnostic replay selected the same immutable receivers and BRDF directions,
then replaced closest-hit traversal with the saved original intersection. It
still re-evaluated current cached radiance at the endpoint, and retained fresh
local lighting. All 518,400 root outputs matched the traced version exactly on
the frozen field. Median job time decreased from 93.82 to 62.95 ms. Of the jobs,
369,477 (71.3%) found cached endpoint lighting, 67,191 hit uncached surfaces, and
81,732 missed geometry. These are diagnostic GI-only receivers, not a normal
frame's mixture of camera, discovery and refinement jobs.

A subsequent live prototype stored one last bounce connection per physical
point. One invocation could use/update each point's connection per frame;
others used ordinary fresh rays. It refreshed the connection with probability
0.25 and otherwise reused its direction/intersection while looking up the
current radiance field. Point generation and shading-normal changes invalidated
reuse. The deliberately simple diagnostic used 64 bytes per reserved physical
point (256 MiB at the current pool reservation); it was never integrated into
production or counted in the renderer's tracked-memory UI.

An eight-second-per-phase, single-seed paired pilot at 1 job/pixel produced:

| Variant                      | Stationary FPS | Moving FPS | Stationary RGB RMSE | Moving RGB RMSE |
| ---------------------------- | -------------: | ---------: | ------------------: | --------------: |
| Fresh bounce rays            |           7.48 |       4.23 |             0.21929 |         0.29923 |
| Last connection, 25% refresh |           9.03 |       4.35 |             0.29509 |         0.30306 |

Both cases used the same two previously captured noisy cache references, cold
starts, and closed wall-time motion. Stationary one-second RMSE also worsened,
from 0.33697 to 0.38540. The reuse variant dispatched its replacement kernel
111 times, so this was not an inactive-hook comparison. It caused no new GPU
validation errors. The stationary endpoint's relative luminance bias increased
from approximately +0.12% to +4.21%. A single pilot is insufficient to establish
bias generally, but the large error increase already rejects this naive reuse
rule against the equal-time quality requirement. Repeated directions introduce
temporal correlation and interact with the changing cached field; frozen replay
parity does not establish live estimator quality. The hook and 256 MiB temporary
buffer were disposed after the comparison. No production defaults changed.

### Layer-column connections for GI propagation

A geometry audit tested neighboring peels and opposing auxiliary half-planes.
At 480×270 with four Forward peels, 583 Forward XY anchor pairs passed the
facing and triangle-containment checks. Snapping reconstructed endpoints to
their triangle planes reduced endpoint self-hits from 242 to two; there were
no remaining interior blockers. This supports the consecutive-center-ray
construction, not arbitrary points sharing a storage pixel.

With the default 960×540, one-peel setup, opposing auxiliary layer-zero anchors
provided 1,914 eligible pairs across the six views. Of these, 1,794 were clear,
117 had interior blockers and three had endpoint blockers. First retained
records from those columns were visible in 2,377 of 2,892 facing pairs. These
are uniform cell pilots, not importance-weighted lighting statistics. Requiring
3×3 identical triangle IDs retained only 18 eligible pairs; allowing coplanar
triangles retained 73 and still had one blocked pair. Raster adjacency alone
therefore cannot certify the exact retained endpoints currently stored here.

The experimental **GI accumulation → Layer-pair propagation** option selects
facing same-column neighboring peels or opposing auxiliary layer-zero cells.
It uses the existing finite-fragment diffuse connection factor, shared with
`transportGI`, to transfer a root's already computed signed GI correction to a
neighbor. It does not add another radiance observation or substitute axis rays
for the BRDF integral. A zero residual emits no transfer, preserving the same
lighting fixed point. Each source can emit at most one transfer per job batch,
with each channel bounded to half its correction.

Selected exact point pairs receive one cutout-aware BVH visibility check at
base texture level. Validated connections and their bounded factors survive
camera movement while the exact source/target point generations survive.
Rejected searches back off eight frames; ordinary BRDF refinement continues.
Geometry/material/lighting history resets clear connections, and recycled point
IDs fail their birth-stamp checks. Factors are an approximate preconditioner;
they are not added as stationary light transport estimates.

The optional link table uses six u32 words per reserved physical point: target
handle, target birth, source birth and three factor channels. At 4,194,304 pool
slots this is 96 MiB, allocated only while enabled. There is no path queue or
new per-frame maintenance pass. The existing GI workset uses two spare count
bits for source ownership and pending transfers. Transfers do not increase the
independent observation count or its GI step clock; receiver-only transfers
still commit without inventing observations.

GPU tests cover primary/auxiliary-only and six-view renderer paths, verified
link persistence through camera motion, reset invalidation, transfer-only and
combined correction commits, overflow handling, and settings/history behavior.
Type checking and production build pass. The option remains off by default;
complete Bistro timing and equal-time convergence are separate acceptance
checks, not implied by the functional tests.

Bistro's cached connections also passed a full endpoint audit: 52,929 live
connections were clear in the stationary snapshot. After a 0.05-unit translation
and three frames, all 56,425 live generation-matching connections were still
clear. The latter snapshot contained 219 stale-source and 648 recycled-target
rows; the generation guards rejected those rows rather than trusting their old
proofs. Both audits used the production BVH and base-level cutout masks.

A two-seed, alternating-order confirmation at 960×540 used ten seconds per
stationary/moving phase, 1 job/pixel and the same two noisy cache references:

| Variant                | Mean stationary FPS | Mean moving FPS | Stationary RGB RMSE | Moving RGB RMSE |
| ---------------------- | ------------------: | --------------: | ------------------: | --------------: |
| Ordinary GI            |                9.54 |            5.17 |             0.20668 |         0.28942 |
| Layer-pair propagation |                8.66 |            4.67 |             0.21027 |         0.29222 |

The earlier single-seed pilot had appeared faster, but did not reproduce under
alternating order. No performance or convergence improvement is established;
the feature remains explicitly experimental and off. A separate warmed-table
sample found 51,755 connections with median maximum-channel transfer factor
9.89e-6, p90 2.39e-4 and p99 0.00953. Only 34 reached the 0.5 bound. Most
finite-cell connections subtend tiny solid angles, explaining why merely
building correct links need not produce a useful convergence improvement.
These measurements motivate improving selection/conditioning before spending
more dispatch budget on this path.

The shared-factor regression check uncovered a pre-existing compatibility test
failure: `transportRenderer`'s explicit matrix-entry case differs by 0.7395765.
Re-running it with the original inline transfer-factor expression produced the
identical failure. The shared helper was restored after that controlled test;
this legacy failure is not claimed fixed. The new layer-connection, coupled
commit and settings tests passed (28 checks across three files), as did type
checking and the production build.
