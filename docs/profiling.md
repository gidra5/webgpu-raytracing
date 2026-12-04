# Renderer profiling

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

Measurements exclude startup and shader-compilation warmup. Each case runs three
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

| Variable                          | Default                   | Meaning                                    |
| --------------------------------- | ------------------------- | ------------------------------------------ |
| `PROFILE_WIDTH`, `PROFILE_HEIGHT` | 160, 90                   | Actual viewport and render dimensions      |
| `PROFILE_WARMUP`                  | 12                        | Frames before measurement                  |
| `PROFILE_FRAMES`                  | 8                         | Ordinary timing frames per phase           |
| `PROFILE_GPU_FRAMES`              | 3                         | GPU timing frames per phase                |
| `PROFILE_CPU_FRAMES`              | 6                         | CPU sampling frames per phase              |
| `PROFILE_PROBABILITY`             | 0.25                      | Probability of new pixel work              |
| `PROFILE_SAMPLES`                 | 1                         | Base sample capacity per cell              |
| `PROFILE_GRACE`                   | 2                         | Reprojection capacity multiplier, 1–64     |
| `PROFILE_SAMPLER`                 | 0                         | Sampler enum; 0 is FAST                    |
| `PROFILE_SCOPES`                  | 1                         | Set 0 to check wall-scope overhead         |
| `PROFILE_STATISTICS`              | 0                         | Set 1 to collect detailed layer statistics |
| `PROFILE_OUTPUT`                  | `.cache/renderer-profile` | Output directory                           |
| `PROFILE_CASES`                   | all                       | Comma-separated case names                 |
| `CHROME_CHANNEL`                  | `chrome`                  | Playwright browser channel                 |

Cases are `single`, `forward-five`, `six-cell`, `six-ray`, `six-keep`,
`six-frozen`, `single-gi` and `six-gi`. Replace oldest is used except for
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

Run `npm run benchmark:cache-grace` to replay capacities against identical initial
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

Set `GRACE_MODE=angles` when running `npm run benchmark:cache-grace` to write an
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
`npm run benchmark:cache-grace`. It writes per-rejected-record alternatives,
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
