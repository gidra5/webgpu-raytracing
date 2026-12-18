# Full-material transport measurements

See the [architecture](architecture.md) for the interactive defaults. The full-resolution Bistro run uses automatic budgeting. The smaller reflective-room run holds the job count fixed. Their bottlenecks differ.

## Bistro exterior at full resolution

Chrome on an RTX 3070, full source scene, 2560 × 1440 at scale 1, one layer, seed 42, automatic budgeting at 30 FPS and 6,144 MiB. After 40 warm-up frames the harness measures 12 stationary frames and 12 translations of 0.025 world units each. The camera starts at the authored pose. Loading, compilation, profiler readback and checkpoint writes are excluded. Each frame waits for GPU completion. Wall times measure latency in the harness.

The old **Retention and presentation** row covered projection, gathering, fresh observations and estimating uncovered pixels. Cache admission was charged to ray jobs. The panel now separates **Projection and visible samples** from **Fresh samples and hole filling**. Both intervals still count toward the controller's maintenance cost. The profiling harness preserves the renderer's timestamp queries and checks that the feedback belongs to the measured frame.

The costly pass was `rayComposeFresh`. For each uncovered surface pixel it can search eight neighbours at each of six distances from 1 to 32 pixels. Previously it decoded a full record for each candidate before checking whether it belonged to the right surface. The new shader reads object and side together, then checks update count and angular support. A patch with one observation only needs its anchor, spatial moments, evidence and lighting. A mature patch still receives the full conditional evaluation. A [GPU test](../tests/patchHoleEstimate.spec.ts) checks a mixture with both kinds of patches, rejected candidates and a brighter outer ring.

### Integrated results

Mean milliseconds over the measured frames. The presentation total combines the two new panel rows. Whole-frame GPU times use the panel's start and end timestamps, so they also include gaps between submissions.

| Measurement | Stationary before | Stationary after | Moving before | Moving after |
|---|---:|---:|---:|---:|
| Project candidates | 0.26 | 0.35 | 0.25 | 0.29 |
| Visibility and gather | 7.80 | 10.06 | 9.81 | 13.13 |
| Accumulate fresh | 0.29 | 0.25 | 0.20 | 0.08 |
| Compose fresh and fill holes | 116.65 | 6.18 | 113.95 | 5.97 |
| Optical reconnection | Included above | 6.07 | Included above | 6.06 |
| **Presentation total** | **125.13** | **22.99** | **124.29** | **25.60** |
| Migration | 2.16 | 2.71 | 21.37 | 27.52 |
| Whole frame GPU | 146.72 | 45.82 | 170.36 | 74.95 |
| Whole frame wall | 151.75 | 51.33 | 176.79 | 81.52 |

The final shader uses selective reads and the occupancy mask described below. A separate pass evaluates optical reconnection. It can overwrite a neighbour estimate only when the connection succeeds. The old combined kernel also gave reconnection priority.

All 64 frames completed with finite final HDR output in both runs. Automatic budgeting changed the workload. At the end of the stationary phase the original run held 65,536 points and the optimized run held 128,000. The larger cache coincided with higher gathering and migration times. These timings do not establish image equivalence. Both runs still missed the 33.3 ms target and scheduled regular jobs on only three of twelve frames in each measured phase. Image probes remained active.

### Isolating shader costs

A separate diagnostic replay ran multiple composition kernels on the same projected samples within each frame. These are median GPU milliseconds over five frames in each phase after six warm-up frames. Later kernels skip pixels already filled with fresh observations. Estimates never change which neighbours are available. The fixed replay order, warm caches and extra dispatches make this a comparison of shader costs only.

| Composition kernel | Stationary | Translating |
|---|---:|---:|
| Original full decode | 120.46 | 120.11 |
| Check neighbour occupancy first | 63.15 | 63.88 |
| Selective record reads alone | 30.48 | 30.46 |
| Occupancy and selective reads | 21.76 | 21.72 |
| Both, omitting optical reconnection for diagnosis | 4.64 | 4.65 |
| Fresh samples alone, all hole filling disabled for diagnosis | 0.65 | 0.65 |

The occupancy mask records the available neighbours in each ring. Reading the lowest set bit first preserves the accumulation order. Removing reconnection also changes shader compilation and resource use, so the difference cannot be attributed entirely to mirror rays.

An independent Nsight Systems 2024.6.2 DX12 capture of ten Bistro frames recorded 2,373 API events including 207 queue submissions. The tool reported discarding 207 GPU events during timestamp conversion. Pass durations here come from WebGPU timestamps. The browser reported the NVIDIA Ampere adapter in both runs.

```powershell
$env:PROFILE_OPTICAL_SCENE='bistro-exterior'
$env:PROFILE_OPTICAL_AUTO_BUDGET='1'
$env:PROFILE_OPTICAL_WIDTH='2560'
$env:PROFILE_OPTICAL_HEIGHT='1440'
$env:PROFILE_OPTICAL_WARMUP='40'
$env:PROFILE_OPTICAL_WARMUP_TIMESTAMPS='1'
$env:PROFILE_OPTICAL_FRAMES='12'
$env:PROFILE_OPTICAL_OUTPUT='.cache/transport/bistro-profile'
node scripts/profile-optical-cache.mjs
node scripts/report-transport-profile.mjs .cache/transport/bistro-profile
```

### Migration of retained patches

In the run above, the first three translations took 79.38, 83.60 and 82.35 ms in migration. The offer gather alone consumed 74–78 ms. Once the controller began moving a fraction of the cache each frame, migration settled at 8.51–10.74 ms. The mean obscured the cost of starting to move.

The [migration shader](../src/shaders/secondaryCache.ts) now handles retained Gaussian points separately from fresh observations. A retained point needs an available own, neighbour or grace slot. Its previous projection supplies a stable handle. Only the anchor and object identity are needed to classify that handle. The fresh pass still supports patch fitting, merging and replacement. Both passes use the same ordered handle insertion.

In a repeat of the protocol above, the first three translations cost 6.37, 5.64 and 5.67 ms in migration. The controller kept the migration period at one for all twelve translations. Mean GPU times in milliseconds follow.

| Moving stage | Before | After |
|---|---:|---:|
| Migration including gather | 27.52 | 6.07 |
| Whole frame | 74.95 | 54.48 |
| Whole frame wall | 81.52 | 61.22 |

Stationary GPU time was 44.39 ms. Both runs entered movement with 128,000 points and scheduled 768 regular jobs across the twelve moving frames. They finished with 127,779 and 127,527 points respectively. Different migration periods can change which points survive. These population totals cannot establish identical retention.

### Sustained performance goal

Target 30 FPS at 2560 × 1440, scale 1, full assets and automatic budgeting across the available catalog. Track stationary and moving performance separately. Maintain useful sampling and compare quality at equal elapsed time. Once the frame rate holds, use the headroom for lower reference error, fewer outliers, better motion stability and faster recovery.

Set `$env:PROFILE_OPTICAL_THROUGHPUT_FRAMES='64'` before running the profile above to add two bursts after the latency measurements. The first holds the last camera pose. The second translates in reverse by 0.025 units per frame. Allow up to two submitted frames in flight, omit per-pass profiling and checkpoint writes within each burst, and include the final GPU drain. The report includes completed frames per second and completion interval percentiles. This measures renderer throughput without UI or display refresh pacing.

The first 64-frame Bistro exterior bursts with handle transfer used a 30 FPS budget and a 6,144 MiB memory target on the RTX 3070. The target remains open.

| Camera | Completed FPS | Median interval | P95 interval | Longest interval |
|---|---:|---:|---:|---:|
| Stationary | 21.83 | 38.0 ms | 80.7 ms | 85.7 ms |
| Reverse translation | 18.49 | 46.4 ms | 84.5 ms | 98.0 ms |

The remaining Bistro costs include gathering visible patches (10.0 ms stationary, 13.6 ms moving), hole filling and optical reconnection (about 12 ms together) and image correction (7.6–7.9 ms). Regular jobs were skipped on nine out of twelve measured frames per phase. Investigate sparse gather, compacting image probes while preserving skipped-trial statistics, and fixed scheduling costs of small job batches. Compare these changes against scene references and check point survival through motion.

### Separating target selection from path tracing

The [migration regression](../tests/migrationPeriod.spec.ts) hit a D3D12 device hang on the second frame of a 16 × 16 emissive wall. Diagnostic waits isolated the failing batch after the priority reductions and pressure passes. A guard on missing or invalid tree heights alone did not help. Moving importance sampling and camera claims into a [separate dispatch](ray-scheduling.md#budgeting-and-dispatch) passed the 12-frame turn, return and drain both with stage waits and in two normal runs. The precise driver failure is unknown. Selection took about 0.01 ms on frames with 256 jobs in the Bistro test. Splitting the passes changes claim lifetimes.

Repeating the 64-frame Bistro bursts after that change gave the following results. Jobs count scheduled allowances including any connection share. A scheduled job can fail to produce an observation.

| Camera | FPS | Median | P95 | Worst | Frames with jobs | Jobs |
|---|---:|---:|---:|---:|---:|---:|
| Stationary | 22.51 | 37.0 ms | 78.0 ms | 81.6 ms | 17/64 | 4,352 |
| Reverse translation | 19.09 | 45.1 ms | 87.2 ms | 96.7 ms | 16/64 | 4,096 |

Reported peak renderer allocation was 3,277 MiB against 3,290 MiB previously. Both final HDR captures were finite. The stationary population was 102,400 points against 128,000 in the previous run. The automatic controller varied its early work, so the FPS difference cannot be assigned to selection alone. Moving P95 increased by 2.7 ms. These are single runs without an equal-time accuracy comparison.

On the three active frames of each 12-frame profile, the jobs stage averaged 36.11 ms stationary and 20.61 ms moving. Tracing accounted for 16.08 and 13.69 ms. Check the stationary cost outside tracing, separate dispatch latency from traversal work with fixed populations and compare larger, less frequent batches at equal wall time. Include completed observations, coverage and residual error. The 30 FPS goal requires useful progress on lighting.

### Full pool and sampling progress

When growth pauses and the pool is full, the [release shaders](../src/rays/pressure.ts) count coverage, release weak groups and then try surplus groups. Each invocation used to read the same remaining-release counter before inspecting its cell. The census already has a zero-sized indirect dispatch when nothing needs releasing. It can skip that read entirely. Both release passes now reject empty cells before checking the counter. The atomic slot claim and last-coverage protections remain in place.

On the full 1440p Bistro exterior profile the three passes averaged 4.56 + 4.40 + 4.19 ms on active stationary frames before this change and 0.25 + 0.28 + 0.13 ms afterward. The runs had 102,400 and 128,000 points respectively. Stationary throughput rose from 22.51 to 23.64 FPS, moving throughput changed from 19.09 to 18.24 FPS. The pressure passes did no work on the measured moving frames of either profile.

For the following measurements add both `$env:PROFILE_OPTICAL_USAGE='1'` and `$env:PROFILE_OPTICAL_THROUGHPUT_FRAMES='64'` to the profile command. The profiler reads the live marks and Gaussian statistics after each phase outside timing. The sum of patch evidence counts fractional observation assignments. Its change includes lost work when patches leave the cache. A single path may observe several surfaces. This is a measure of retained work, not a count of independent rays or a measure of image accuracy.

### Sparse presentation

The full-screen gather pays for a visibility shader even when most pixels have no observations. At a point capacity of at most one quarter of the viewport pixel count, [pixel gather](../src/shaders/pixelGather.ts) now handles empty pixels with a light pass. Each nonempty pixel publishes its index at the head point of its projected list. A point projects to just one pixel, so the heads are unique. This reuses the idle offer counts, with no new buffer or global append. The visibility pass runs over the point capacity and consumes those indices. Larger pools still use the direct gather. Both paths use the same per-pixel evaluation and output conventions.

| Bistro 1440p, automatic budget | Direct gather | Index and sparse gather |
|---|---:|---:|
| Point capacity | 102,400 | 160,000 |
| Stationary gather, mean GPU ms | 9.04 | 0.47 + 2.02 |
| Moving gather, mean GPU ms | 10.79 | 0.44 + 5.20 |
| Stationary throughput, FPS | 25.20 | 26.72 |
| Moving throughput, FPS | 19.31 | 20.70 |
| Stationary frame median / P95, ms | 35.60 / 63.50 | 30.90 / 64.10 |
| Moving frame median / P95, ms | 42.50 / 80.50 | 40.00 / 76.60 |

Runs `bistro-refine` and `bistro-sparse` used identical limits and redirected failed releases to refinement. The controller grew different populations, so these are integrated results. The [gather fixture](../tests/pixelGather.spec.ts) exercises both routes. The sparse run still spent 6.05 ms stationary and 6.09 ms moving in mirror composition alone. Bursts of tracing remain visible at P95.

### Sampling under pressure

The initial camera sweep can outlast the available storage by millions of jobs. Redirecting jobs only after failed releases still allows the renderer to evict accumulated patches first. The [scheduler](ray-scheduling.md) now reserves work before releasing slots when eligible patches exist. The fraction applies only to jobs that exceed available storage. It leaves camera trials for holes and new surfaces. The [pressure](../tests/rayPressure.spec.ts) and [selection](../tests/rayTargets.spec.ts) tests exercise a full store, missing refinement mass, unfulfilled releases, and resumption of the initial sweep.

Adding `$env:PROFILE_OPTICAL_POOL_MIB='64'` to the full-resolution profile limits the point allocation. In this comparison both runs reached exactly 126,786 slots by warm-up. Both used sparse presentation and automatic budgeting. The application tracked a peak allocation of 3,289 MiB in each run. This excludes driver allocations. The controller is free to change job counts.

| 64-frame burst | After failed release only | Reserve before release |
|---|---:|---:|
| Stationary FPS | 27.33 | 26.46 |
| Stationary median / P95 / worst, ms | 30.9 / 57.5 / 64.4 | 32.5 / 57.0 / 100.6 |
| Stationary jobs | 6,144 | 5,376 |
| Net stationary evidence | +576 | +5,437 |
| Net stationary evidence per second | +246 | +2,248 |
| Refined points at end of stationary burst | 5,073 | 13,669 |
| Moving FPS | 22.20 | 20.99 |
| Moving median / P95 / worst, ms | 37.0 / 69.9 / 71.0 | 41.9 / 73.1 / 84.3 |
| Moving jobs | 4,352 | 4,352 |
| Net moving evidence | −672 | −227 |

Runs `bistro-sparse-64` and `bistro-reserve-64` show the sampling tradeoff. Keep the reservation for its much higher stationary progress. A single pair of bursts does not establish the size of the performance cost. The net change can still be negative during motion as points leave the cache. Check equal-time image error and disocclusion recovery before tuning the split further.

### Textured reflectors and small batches

The [mirror pass](../src/rays/cache.ts) used to evaluate the entire material whenever a metallic texture could contain a mirror. It now reads the metallic and roughness factors first using the same intersection, texture transform and mip level. At the root, a textured opaque surface that fails the perfect mirror test needs no normal, base or emission textures. Otherwise the full evaluation reuses that same texel. Glass and secondary hits still receive full shading. Mean mirror time in the 12-frame phases fell from 5.93 to 3.85 ms stationary and 5.85 to 3.65 ms moving.

Across four early runs, 256-job frames typically spent 22 ms on jobs, compared with 24 ms for 1,024. The repeated scheduling and tracing cost made further shrinking expensive per observation. The [controller](../src/rays/budget.ts) still spaces batches out during overload. Below or at 1,024 jobs, it now halves the batch only if the jobs stage alone exceeds its frame target with headroom. Larger batches retain the 80% threshold. The minimum remains 256 or the configured ceiling if smaller.

The combined run `bistro-mr-64` had the same 64 MiB ceiling but settled at 102,400 slots, with a peak tracked allocation of 3,277 MiB. The table includes the effects of this lower population. Stage timings are more useful than attributing the entire change in FPS to either optimization.

| 64-frame burst | Stationary | Reverse translation |
|---|---:|---:|
| FPS | 28.45 | 23.70 |
| Median / P95 / worst, ms | 29.1 / 62.8 / 66.2 | 36.5 / 72.8 / 76.5 |
| Scheduled jobs / active frames | 17,408 / 17 | 8,192 / 8 |
| Net evidence | +16,020 | +830 |
| Net evidence per second | +7,122 | +307 |

The stationary P95 worsened from 57.0 to 62.8 ms. The extra observations increased the cost of evaluating mature patches. The neighbouring-patch pass averaged 9.22 ms stationary and 7.49 ms moving. The next comparison should include a longer warm-up and actual reference error.

### Rejected image probe queue

In `bistro-queued-64`, an 8×8 selection pass updated skipped trials in place. Selected pixels appended their index and exact probability to a strip-local queue. An indirect pass of 64-thread groups reinitialized the pixel RNG and traced only selected entries. Selection cost 1.45 ms per frame in both phases. The trace pass alone averaged 27.85 ms stationary and 28.89 ms moving. The original combined pass averaged 8.10 and 7.35 ms. Throughput fell to 18.01 and 15.44 FPS. The pool reached 126,786 points and tracked memory peaked at 3,297 MiB. The extra cost was concentrated in the trace pass. Timing alone cannot separate the effects of ray coherence, divergence, and indirect dispatch over many small strips. Removed the queue.

The experiment passed a matched-seed GPU comparison of the residual records and HDR values on a synthetic 33 × 13 image with full, empty and partially populated strips. Both existing residual integration tests also passed. The performance regression ruled out this layout even though the small fixture matched.

### Fixed-index outgoing Gaussian evaluation

The [outgoing point query](../src/shaders/gaussianPatch.ts) now generates scalar steps for the regularized 5×5 LDLᵀ solve in face coordinates, outgoing direction and time. It keeps all cross terms and the five-standard-deviation guard. Incoming directions, footprint convolution and strict cache lookups still use the general solve. The [GPU comparison](../tests/patchHoleEstimate.spec.ts) checks 512 cases against that solve, including rank-deficient covariances, nonzero RGB correlations, unsupported queries and singletons. Maximum absolute RGB disagreement was below 0.00001.

At 1440p in `bistro-fit-64`, neighbouring-patch evaluation fell to 5.33 ms stationary and 4.95 ms translating, from 9.22 and 7.49 ms in `bistro-mr-64`. The pool reached 126,786 points. The stationary burst ended with 17,864 refined points compared with 31,935 previously. These populations differ enough that the stage difference alone cannot establish the isolated shader speedup.

Stationary throughput was 28.00 FPS (28.2 / 54.7 / 58.9 ms median, P95 and worst), and moving throughput was 22.25 FPS (38.9 / 68.5 / 116.6 ms). Net evidence was +7,162 and −426. Frame 40 spent 77.3 ms in priority reduction and 16.4 ms tracing. After that outlier the controller dropped to 256 jobs per batch despite subsequent jobs stages taking 21–25 ms. A single slow frame could reduce the batch indefinitely.

### Reference checks in the full-resolution profiler

Set `PROFILE_OPTICAL_QUALITY=1` and `PROFILE_OPTICAL_POSE=overview` for the room or Emerald dusk. The room also supports [the two mirror cameras](convergence/README.md#mirror-cameras), `reflective` and `mirror-room`, and [three stress tests](convergence/README.md#optical-stress-tests), `caustics-glass`, `caustics-mirror` and `kaleidoscope`. Each view requires both linear RIS checkpoints under `.cache/convergence` with seeds 42 and 31337. Use 8,192 samples per pixel per seed for `caustics-mirror` and 1,024 for the other views. The [profile](../scripts/profile-optical-cache.mjs) validates the scene, lighting, lens and depth. Quality runs use the offline depth of eight for GI and image residuals and disable motion blur by default. Ordinary profiles use the interactive settings. The older room checkpoint assumes the original overview at (0, 0, 3).

The [error calculation](../scripts/support/profile-quality.ts) averages each 8×8 footprint at 1440p in linear light before comparing against the 320×180 reference. Relative linear RMSE divides by reference RMS. Display RMSE uses the reference exposure and the same tone curve as the convergence report. The raw and corrected measurements precede display postprocessing. Both use raw alpha for coverage because the correction pass writes unit alpha. Background lookup can have zero alpha and valid RGB. The empty fraction therefore requires both zero weight and zero RGB. The raster census checks the first-layer object ID separately and marks four-neighbour instance boundaries. A raster hit alone can include a one-sided back face. The smaller reference cannot resolve high-frequency aliasing or individual fireflies. A resolution-dependent mip level can also change texture appearance.

Set `PROFILE_OPTICAL_MOVE_FRAMES` equal to `PROFILE_OPTICAL_THROUGHPUT_FRAMES` to remeasure the original camera after the return and again after a stationary recovery burst. Captures occur between bursts outside timing.

### Warm image dispatch and sampling recovery

The [controller](../src/rays/budget.ts) now waits for two consecutive over-budget job stages before halving a batch of 1,024 or fewer jobs. Smaller batches can recover after four inexpensive observations. The [residual pass](../src/rays/residuals.ts) budgets warm strips from the probability actually passed to the shader. At or below 0.25% it may dispatch four times as many pixels together, subject to the same expected segment limit. The 1440p viewport then fits one dispatch. Startup and page-fenced work still use the original strips.

| Bistro 1440p, 64 MiB ceiling | Fixed-index solve | With both scheduling changes |
|---|---:|---:|
| Point capacity | 126,786 | 126,786 |
| Tracked peak MiB | 3,289 | 3,289 |
| Stationary image correction, mean ms | 8.06 | 4.74 |
| Moving image correction, mean ms | 8.70 | 4.65 |
| Stationary FPS | 28.00 | 31.57 |
| Stationary median / P95 / worst, ms | 28.2 / 54.7 / 58.9 | 24.8 / 57.0 / 59.4 |
| Moving FPS | 22.25 | 27.20 |
| Moving median / P95 / worst, ms | 38.9 / 68.5 / 116.6 | 31.4 / 64.1 / 77.2 |
| Stationary jobs / net evidence | 7,424 / +7,162 | 23,552 / +22,257 |
| Moving jobs / net evidence | 4,352 / −426 | 8,192 / −612 |

Runs `bistro-fit-64` and `bistro-fit-batches-64` both used 40 warm-up frames, 12 frames per latency phase and 64 frames per throughput burst. The second run reached 35,381 refined points at the stationary checkpoint and averaged 4.95 ms for neighbouring patches. It improved mean throughput and stationary sampling, but stationary P95 increased and net evidence loss during motion grew. Motion reduced the live population by 1,291 patches in that burst. The controller can add new work while migration removes older observations.

### Emerald Square dusk, eight-vertex reference comparison

Both runs used full assets, the ordinary pool limit, the automatic 30 FPS budget, a 40-frame warm-up, 12 stationary frames, 64 translations and three 64-frame throughput bursts. Recovery holds the original camera after the return. Timings use one run per configuration. The controller populated 250,368 slots before the scheduling changes and 200,192 afterward, so this is a comparison of interactive behaviour. The bursts use equal frame counts and different wall times.

| Metric | `dusk-fit-quality` | `dusk-batches-quality` |
|---|---:|---:|
| Stationary FPS | 28.36 | 31.02 |
| Stationary median / P95 / worst, ms | 30.0 / 54.7 / 135.6 | 25.6 / 54.4 / 110.7 |
| Moving FPS | 20.06 | 22.13 |
| Moving median / P95 / worst, ms | 44.0 / 82.0 / 95.9 | 39.8 / 75.1 / 85.8 |
| Recovery FPS | 27.88 | 30.40 |
| Recovery median / P95 / worst, ms | 28.8 / 62.9 / 114.9 | 27.2 / 54.7 / 111.1 |
| Tracked peak MiB | 3,764 | 3,739 |
| Image correction stationary / moving, ms | 7.8 / 7.6 | 4.5 / 4.4 |

On the second run, mean moving GPU time was 44.04 ms. Geometry used 11.0 ms, migration 6.6 ms, visible sample gathering and projection 6.8 ms, composition 7.5 ms, image correction 4.4 ms, quality probes 2.6 ms, jobs 3.6 ms and other work about 1.5 ms. Even without jobs this exceeds 33.3 ms.

| Second run, original pose | Raw relative RMSE | Corrected relative RMSE | Raw / corrected display RMSE | Zero RGB and weight | Corrected squared error in worst 0.1% |
|---|---:|---:|---:|---:|---:|
| Frame 52 | 57.8% | 68.9% | 36.3% / 35.8% | 58.9% | 70.7% |
| Immediately after return | 53.9% | 332.2% | 36.2% / 36.2% | 57.6% | 98.8% |
| After 64 recovery frames | 53.8% | 57.3% | 36.2% / 35.8% | 57.4% | 68.6% |

After recovery, corrected mean RGB reached 98.6% of the reference while raw mean RGB was 48.1%. The mean conceals large spatial errors. The first run still had 305.7% corrected relative RMSE after recovery. These sparse estimates are unstable and cannot establish a quality gain. Regions with a majority of empty pixels accounted for 80.1% of the corrected squared error on the second recovery capture.

### Ordinary pool limit and longer bursts

These runs used full assets, 2560×1440, scale 1, one geometry layer and automatic budgeting at 30 FPS. After 72 warm-up frames, the harness measured 12 stationary frames and a translation of 0.025 units per frame. It then allowed two frames in flight for each 128-frame burst. The stationary burst holds the *translated* pose. Bistro translated for 12 frames before the bursts, so its reverse motion crossed the starting pose and continued past it. Dusk translated for 128 frames, returned to the original camera and held it for another 128 frames. Dusk used eight residual vertices to match the reference, Bistro used six. Times below are GPU completion intervals including CPU submission and the final wait. They exclude the UI and snapshot readbacks.

| Scene and burst | FPS | Median / P95 / worst ms | Jobs / active frames | End live / refined | Net evidence |
|---|---:|---:|---:|---:|---:|
| Bistro stationary | 29.37 | 26.3 / 64.5 / 83.4 | 35,840 / 38 | 200,192 / 33,898 | +39,889 |
| Bistro reverse | 25.49 | 33.2 / 70.6 / 110.6 | 11,264 / 17 | 197,497 / 30,041 | −7,506 |
| Dusk stationary | 30.49 | 26.9 / 55.9 / 109.0 | 45,056 / 44 | 299,220 / 3,796 | +97,439 |
| Dusk reverse | 20.39 | 44.0 / 78.9 / 136.2 | 16,384 / 16 | 277,686 / 4,076 | −21,312 |
| Dusk recovery | 29.87 | 27.4 / 57.1 / 115.0 | 38,912 / 38 | 313,088 / 24,797 | +56,796 |

Net evidence is the change in summed statistical weight of live patches, including admissions, updates and losses. A job can contribute to multiple patches. Peak renderer allocations were 3,326 MiB in Bistro (200,192 slots) and 3,807 MiB at dusk (313,088 slots). Both captures were finite. During both reverse translations, accumulated work decreased despite ongoing sampling.

Mean times from the separate, individually synchronized latency phases follow. The controller can assign different amounts of work to the bursts above.

| Scene | GPU / wall ms | Geometry | Migration | Jobs | Project and gather | Compose | Image | Quality |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Bistro stationary | 29.24 / 35.53 | 0 | 2.3 | 6.8 | 3.2 | 9.3 | 4.7 | 2.5 |
| Bistro moving | 37.06 / 44.58 | 4.3 | 6.6 | 2.8 | 6.6 | 8.3 | 4.6 | 2.3 |
| Dusk stationary | 33.55 / 40.29 | 0 | 2.5 | 9.4 | 4.9 | 9.3 | 4.6 | 2.4 |
| Dusk moving | 47.04 / 53.66 | 10.5 | 8.0 | 3.4 | 8.9 | 7.6 | 4.4 | 2.6 |

At dusk 3,499,906 pixels had a front-layer object. All 186,494 sky pixels had nonzero RGB. Missing estimates concentrate near instance boundaries, but also affect large parts of the interior. The edge column measures empty pixels among the 1,171,986 hit pixels with a different neighbouring object ID, including the sky sentinel.

| Dusk, original pose | Empty hits | Empty edges | Empty interiors | Raw / corrected relative RMSE | Corrected display RMSE |
|---|---:|---:|---:|---:|---:|
| Frame 84 | 50.1% | 73.8% | 38.2% | 44.6% / 48.8% | 35.4% |
| Return, frame 468 | 59.2% | 80.7% | 48.4% | 51.7% / 534.0% | 36.5% |
| Recovery, frame 596 | 55.4% | 78.1% | 44.0% | 48.6% / 39.5% | 35.7% |

The worst 0.1% of reference footprints accounted for 99.7% of corrected squared error at return. Holding still reduced the outliers substantially. Matching mean brightness alone would hide the holes and temporal instability.

Run each profile in isolation with the local reference inputs described above.

```powershell
$env:PROFILE_OPTICAL_WIDTH='2560'
$env:PROFILE_OPTICAL_HEIGHT='1440'
$env:PROFILE_OPTICAL_AUTO_BUDGET='1'
$env:PROFILE_OPTICAL_EPHEMERAL='0'
$env:PROFILE_OPTICAL_WARMUP='72'
$env:PROFILE_OPTICAL_WARMUP_TIMESTAMPS='1'
$env:PROFILE_OPTICAL_FRAMES='12'
$env:PROFILE_OPTICAL_THROUGHPUT_FRAMES='128'
$env:PROFILE_OPTICAL_USAGE='1'
$env:PROFILE_OPTICAL_POOL_MIB=$null
$env:PROFILE_OPTICAL_PATCH_TILES='0'
$env:PROFILE_OPTICAL_POSE='overview'
$env:PROFILE_OPTICAL_MOVE_FRAMES='12'
$env:PROFILE_OPTICAL_QUALITY='0'
$env:PROFILE_OPTICAL_SCENE='bistro-exterior'
$env:PROFILE_OPTICAL_OUTPUT='.cache/transport/bistro-batches-128'
node scripts/profile-optical-cache.mjs
$env:PROFILE_OPTICAL_MOVE_FRAMES='128'
$env:PROFILE_OPTICAL_QUALITY='1'
$env:PROFILE_OPTICAL_SCENE='emerald-dusk'
$env:PROFILE_OPTICAL_OUTPUT='.cache/transport/dusk-batches-128'
node scripts/profile-optical-cache.mjs
node scripts/report-transport-profile.mjs $env:PROFILE_OPTICAL_OUTPUT
```

### Indexed patch neighbourhood experiment

[The tile search](../src/rays/cache.ts) uses scratch space in the leaves of the primary importance tree after the last tracing batch. Scheduling regenerates these leaves before the next query. One 16-bit mask per 4×4 tile identifies projected point IDs. No new persistent buffer is required. A hole searches four nearby tiles, up to 64 locations, using the immediate 3×3 neighbours first. The original search tests up to 48 locations along axes and diagonals out to 32 pixels. Both reject incompatible identities, sides, materials, planes and outgoing directions before fitting a patch. The [GPU fixture](../tests/patchHoleEstimate.spec.ts) checks the inner-ring weighting and a location two pixels across and one down, in a partial tile, that the axial and diagonal search misses.

Run the following after the preceding dusk commands. This is a development profiler option. The normal renderer keeps the original search.

```powershell
$env:PROFILE_OPTICAL_PATCH_TILES='1'
$env:PROFILE_OPTICAL_OUTPUT='.cache/transport/dusk-tiles-128'
node scripts/profile-optical-cache.mjs
node scripts/report-transport-profile.mjs $env:PROFILE_OPTICAL_OUTPUT
```

| Emerald dusk | Original | Tile index |
|---|---:|---:|
| Tracked peak MiB / point capacity | 3,807 / 313,088 | 3,764 / 250,368 |
| Stationary index + neighbour query, mean ms | 6.03 | 0.13 + 3.52 |
| Moving index + neighbour query, mean ms | 4.41 | 0.11 + 2.96 |
| Stationary FPS | 30.49 | 31.32 |
| Stationary median / P95 / worst ms | 26.9 / 55.9 / 109.0 | 25.2 / 51.9 / 143.9 |
| Moving FPS | 20.39 | 22.16 |
| Moving median / P95 / worst ms | 44.0 / 78.9 / 136.2 | 38.8 / 70.3 / 128.4 |
| Recovery FPS | 29.87 | 30.71 |
| Recovery median / P95 / worst ms | 27.4 / 57.1 / 115.0 | 26.1 / 53.6 / 143.7 |
| Stationary / moving / recovery jobs | 45,056 / 16,384 / 38,912 | 54,272 / 17,408 / 49,152 |
| Stationary / moving / recovery net evidence | +97,439 / −21,312 / +56,796 | +87,602 / −5,683 / +45,665 |

| Dusk, tiled search | Empty hits | Empty edges | Empty interiors | Raw / corrected relative RMSE | Corrected display RMSE |
|---|---:|---:|---:|---:|---:|
| Frame 84 | 40.9% | 65.6% | 28.5% | 33.4% / 37.6% | 36.0% |
| Return, frame 468 | 52.5% | 74.9% | 41.3% | 48.2% / 446.6% | 36.9% |
| Recovery, frame 596 | 51.9% | 74.9% | 40.3% | 44.8% / 103.5% | 36.0% |

Keep the tiled search experimental. It found more compatible samples at every checkpoint, and the raw linear error fell. Corrected display error increased at every checkpoint. The worst 0.1% of footprints still accounted for 97.4% of corrected squared error after recovery. Automatic budgeting reached different populations in these two runs, so the timing and quality differences include sampling changes. A paired replay at the same population should also check whether the smaller spatial reach hurts very sparse regions.

### Reuse on quiet frames

The [renderer](../src/render.ts) keeps gathering on the first unchanged frame without jobs. The preceding frame may still have shown fresh samples without a retained representative. On the next eligible frame the static cell copy preserves signatures, owners and pixel representatives. One [compute pass](../src/shaders/pixelGather.ts) advances recent GI visibility timestamps and a texture copy publishes the raw image in the other history bank. Image correction, quality probes, reconstruction, bloom and display still use the current frame. The [eligibility rules](ray-scheduling.md#display-and-stored-layers) exclude stochastic sampling and pending changes.

The [16 × 16 GPU test](../tests/quietPresentation.spec.ts) checks bit-for-bit linear image reuse before and after an emission edit. It also checks that only recent visibility timestamps advance and that fresh jobs, camera movement and lighting changes invalidate reuse.

The 72-frame warm-up Bistro run with the ordinary pool limit, `bistro-reuse-128`, copied 11 warm-up frames, three of twelve stationary latency frames and no moving frames. Presentation plus composition averaged 0.32 ms on the three copies and 13.34 ms on the other nine frames. The full frames include active work and can have different occupancy. These intervals include the texture copy in the panel timestamps. The compute pass timestamps alone exclude it.

| Bistro, ordinary pool limit | Original | Quiet reuse |
|---|---:|---:|
| Stationary FPS | 29.37 | 30.77 |
| Stationary median / P95 / worst ms | 26.3 / 64.5 / 83.4 | 23.6 / 62.0 / 129.3 |
| Moving FPS | 25.49 | 22.49 |
| Moving median / P95 / worst ms | 33.2 / 70.6 / 110.6 | 39.0 / 81.3 / 100.9 |
| Stationary jobs / net evidence | 35,840 / +39,889 | 42,496 / +109,663 |
| Moving jobs / net evidence | 11,264 / −7,506 | 16,384 / −13,543 |
| Final capacity / peak tracked MiB | 200,192 / 3,326 | 313,088 / 3,395 |

The controller grew the pool during the stationary burst. The larger pool coincided with worse movement timings and more lost evidence. The run did not isolate growth as the cause. Subsequent runs exclude copied frames from the growth decision while still charging their actual time to the sampling budget. Set `PROFILE_OPTICAL_REUSE_PRESENTATION=0` to disable the shortcut in the profiler.

### Moving the old cell's retained handles

The [old-cell pass](../src/shaders/secondaryCache.ts) previously sent a moving retained point through general admission. Pinhole Gaussian points now use the same handle insertion as the retained offer gather. The old-cell check reads position, instance, birth and RGB for the original validity checks. It still evaluates cell containment, core membership and own, neighbour and grace quotas. It skips covariance decoding and logic specific to fresh updates. Aperture sampling still uses the original pass.

At a fixed 64 MiB ceiling, both runs reached 126,786 slots, 3,289 MiB peak tracked allocation, 23,552 stationary jobs and 8,192 moving jobs over 64 frames per burst. `bistro-handles-64` included quiet reuse. The two passes below were measured in the separate 12-frame latency phases.

| Bistro 1440p | `bistro-fit-batches-64` | `bistro-handles-64` |
|---|---:|---:|
| Stationary old-cell check ms | 1.52 | 0.54 |
| Moving old-cell check ms | 2.11 | 0.60 |
| Moving total migration ms | 6.01 | 6.21 |
| Moving gather ms | 4.35 | 7.02 |
| Moving image residuals ms | 4.65 | 7.01 |
| Stationary FPS | 31.57 | 30.66 |
| Stationary median / P95 / worst ms | 24.8 / 57.0 / 59.4 | 29.2 / 59.0 / 62.1 |
| Moving FPS | 27.20 | 21.35 |
| Moving median / P95 / worst ms | 31.4 / 64.1 / 77.2 | 41.5 / 70.7 / 102.1 |
| Stationary / moving net evidence | +22,257 / −612 | +21,937 / −428 |

The old-cell kernel became cheaper in both phases. Simultaneous regressions in gather, image tracing and other migration passes outweigh that local change. The two captures alone do not establish a frame-time win.

### Pixel footprint fit and controller feedback

The [pixel footprint query](../src/shaders/patchFootprint.ts) now uses the scalar five-axis LDLᵀ generator with both film differentials added to the covariance. It computes the density determinant and support weight needed to mix several patches. The [512-case GPU comparison](../tests/patchHoleEstimate.spec.ts) checks RGB and weight against the general convolution, with absolute differences below 0.00001. Strict transport queries still use the general solver.

In `bistro-pixel-fit-64`, growth feedback excluded copied images. Capacity and memory matched the 64 MiB runs above. Five of twelve stationary frames reused presentation, averaging 0.35 ms including the copy. The remaining seven frames spent a mean 0.84 ms in the gather kernel, compared with 1.09 ms over eight full gathers in `bistro-handles-64`. On movement the gather fell from 7.02 to 6.58 ms. These are observations on different live populations. One stationary projection took 67.53 ms against a median of 0.40 ms for that kernel. Keep the outlier in all totals.

| Burst | FPS | Median / P95 / worst ms | Jobs | Net evidence |
|---|---:|---:|---:|---:|
| Stationary | 30.40 | 24.7 / 58.3 / 62.5 | 24,576 | +23,671 |
| Reverse translation | 21.32 | 42.0 / 71.1 / 105.7 | 8,192 | −292 |

Moving old-cell classification averaged 0.57 ms, total migration 5.80 ms, composition 10.97 ms and image residuals 6.88 ms. GPU-wide one-second samples in `.cache/bistro-pixel-fit-64-smi.csv` showed graphics clocks of 1,935–1,950 MHz and memory at 7,001 MHz during rendering. Observed usage reached about 5,994 MiB across all applications while the renderer tracked 3,289 MiB. This coarse sampling cannot explain a single pass spike or establish clock rates for previous runs.

Reproduce using the ordinary Bistro settings above with the following overrides.

```powershell
$env:PROFILE_OPTICAL_SCENE='bistro-exterior'
$env:PROFILE_OPTICAL_QUALITY='0'
$env:PROFILE_OPTICAL_WARMUP='40'
$env:PROFILE_OPTICAL_MOVE_FRAMES='12'
$env:PROFILE_OPTICAL_THROUGHPUT_FRAMES='64'
$env:PROFILE_OPTICAL_POOL_MIB='64'
$env:PROFILE_OPTICAL_REUSE_PRESENTATION='1'
$env:PROFILE_OPTICAL_OUTPUT='.cache/transport/bistro-pixel-fit-64'
node scripts/profile-optical-cache.mjs
node scripts/report-transport-profile.mjs $env:PROFILE_OPTICAL_OUTPUT
```

### Ordinary pool recheck after the presentation changes

`bistro-final-128` repeats `bistro-batches-128` with the ordinary pool limit, 72 warm-up frames, 12 latency frames in each phase and two 128-frame bursts. Both runs used 200,192 slots and peaked at 3,326 MiB tracked allocation. The final capture was finite. The runs were taken at different times and the adaptive populations diverged. The changes have **no demonstrated end-to-end win**.

| Bistro at native 1440p | Earlier control | Recheck |
|---|---:|---:|
| Stationary FPS | 29.37 | 28.71 |
| Moving FPS | 25.49 | 18.95 |
| Stationary median / P95 / worst ms | 26.3 / 64.5 / 83.4 | 27.4 / 62.4 / 77.1 |
| Moving median / P95 / worst ms | 33.2 / 70.6 / 110.6 | 48.2 / 79.7 / 128.8 |
| Stationary jobs / net evidence | 35,840 / +39,889 | 26,624 / +32,429 |
| Moving jobs / net evidence | 11,264 / −7,506 | 8,704 / −13,734 |
| Moving old-cell classification ms | 2.41 | 0.70 |
| Moving migration total ms | 6.60 | 6.93 |
| Moving pixel gather ms | 5.80 | 10.80 |
| Moving neighbour estimates ms | 4.42 | 8.35 |
| Moving mirror reconnection ms | 3.82 | 4.15 |
| Moving image residuals ms | 4.58 | 8.13 |

Stage means use the latency phases. Three stationary copies averaged 0.46 ms for presentation plus composition. None occurred during motion. Both runs used one image residual dispatch per moving latency frame at probability 1/1,800. Check shared GPU conditions and repeat interleaved controls before attributing the slowdown to a particular change. Error against a linear reference was not measured in this run.

The [report](../scripts/report-transport-profile.mjs) now includes `activeStageMs` alongside the amortized means. It groups by label within each frame, excludes frames without that label and records the median, nearest-rank P95 and maximum with frame, dispatch count, jobs and pool growth context. In the recheck, two moving frames ran 1,024 jobs each. The tracing kernel averaged 18.15 ms on those frames and 3.02 ms across all twelve. The moving burst separately scheduled jobs on 17 of 128 frames. Lowering average trace time by skipping updates can lose accumulated evidence.

### Interleaved image residual trials

The [probe shader](../src/rays/residuals.ts) can run selection and correction separately. A dense pass computes the original probability and draw for each pixel. Skipped trials update moments with zero signed correction and publish the corrected control. Selected trials save the probability in the existing record and append one pixel index to the worklist. The second pass restores the same RNG state from the pixel index and frame seed, traces one path and updates that record once. The list has space for every pixel, adding 14.06 MiB at 2560 × 1440. The selector publishes indirect arguments without a CPU readback. Proposal reservoir reuse keeps the original path.

The baseline and worklist alternate within one run. The comparison uses the panel interval including clearing and copying dispatch arguments. Frames share an evolving cache and see different random draws and poses. The [paired GPU test](../tests/imageProbes.spec.ts) separately compares the same inputs with a synthetic path function. It checks every word of the statistics and corrected texture for empty, full and adaptive trials on a 33 × 13 image split into two strips.

In `bistro-image-alt`, the first version put 128 tracing lanes in a workgroup. Of the 32 latency frames per phase, 16 used each path at the same maximum rate of 1/1,800. Stationary median cost increased from 6.15 to 10.27 ms and moving from 6.89 to 10.09 ms. Selection took 1.50 ms and tracing took 8.50 ms at their respective moving medians. The expected number of selected pixels is at most about 2,048 here, enough for only about 16 full groups. The mixed run peaked at 3,365 MiB and produced finite HDR. Its 28.76 stationary and 18.25 moving FPS combine both versions.

`bistro-image-sweep` instead dispatches 32-thread groups, assigning 32, 8, 2 or 1 different paths per group. Each group returns unused lanes immediately. The dispatch still addresses blocks of 128 indices, with extra groups in Y and Z. This is a tradeoff between active lanes and the number of groups available for scheduling independent paths. The experiment does not directly measure hardware occupancy.

Each row below contains 12 frames per phase, interleaved over 60 stationary and 60 moving latency frames. All used the same budget rate of 1/1,800. Median and P95 include the entire image interval in milliseconds. With 12 observations P95 equals the maximum.

| Path | Stationary median / P95 | Moving median / P95 |
|---|---:|---:|
| Original dense dispatch | 6.43 / 7.41 | 6.81 / 7.84 |
| 32 rays per group | 10.26 / 10.96 | 10.72 / 11.60 |
| 8 rays per group | 11.11 / 13.33 | 10.38 / 11.71 |
| 2 rays per group | 5.70 / 6.62 | 5.79 / 7.25 |
| 1 ray per group | 4.99 / 6.56 | 5.32 / 6.12 |

The last layout saved about 22% during motion. Selection took 1.42 ms and the sparse trace took 3.89 ms at their moving medians. The mixed throughput bursts reached 29.27 and 19.79 FPS respectively, with +42,643 and +1,793 net evidence, 3,340 MiB peak tracked memory and finite HDR. These bursts include all five layouts. They cannot establish the sustained speed of any individual layout.

Run these overrides on the ordinary 2560 × 1440 Bistro profile with 72 warm-up frames, timestamps enabled and 128-frame throughput bursts. The original 128-thread experiment above predates the change to 32-thread groups.

```powershell
$env:PROFILE_OPTICAL_COMPACT_PROBES='sweep'
$env:PROFILE_OPTICAL_FRAMES='60'
$env:PROFILE_OPTICAL_MOVE_FRAMES='60'
$env:PROFILE_OPTICAL_OUTPUT='.cache/transport/bistro-image-sweep'
node scripts/profile-optical-cache.mjs
node scripts/report-transport-profile.mjs $env:PROFILE_OPTICAL_OUTPUT
```

### Small GI batches

The [ray job dispatch](../src/rays/jobs.ts) uses the same 64 serials per X block for every layout. Only Y group zero selects targets. Each Y group then traces a distinct contiguous subset of the block using the original slot and sampling serial. The [queue test](../tests/rayQueue.spec.ts) checks selection and commit for each serial, including partial groups and multiple batches.

`bistro-jobs-sweep` rotated through four configurations on successive active frames with up to 2,048 jobs. The worklist used one image ray per group at the sparse floor. Each latency phase contained 96 frames. The following medians include only 1,024-job frames. The jobs interval includes setup, tracing and admission.

| Jobs per group | Stationary frames | Stationary trace / jobs ms | Moving frames | Moving trace / jobs ms |
|---|---:|---:|---:|---:|
| 64 | 9 | 18.86 / 30.10 | 3 | 19.27 / 29.45 |
| 16 | 10 | 13.91 / 25.34 | 3 | 12.86 / 23.43 |
| 4 | 9 | 8.94 / 20.79 | 3 | 7.69 / 17.90 |
| 1 | 9 | 8.79 / 19.77 | 3 | 9.10 / 17.97 |

Four jobs per group also took 7.70 ms for the median 1,024-job trace during warm-up, compared with 12.85 ms for one per group. Use four on scenes over 500,000 instanced triangles when the allowance is 1–2,048. Larger allowances keep 64. The low number of active moving frames limits precision. The mixed bursts were 30.05 stationary and 18.01 moving FPS with 48,128 and 16,384 jobs, +47,160 and +8,213 net evidence. Peak tracked allocation was 3,340 MiB.

Use these overrides for the job experiment. For the ordinary production layout set `PROFILE_OPTICAL_COMPACT_PROBES=auto`, `PROFILE_OPTICAL_JOB_SWEEP=0` and `PROFILE_OPTICAL_JOB_SPREAD=1`. Setting both compact probes and job spread to `0` disables both changes. The profiler's `jobComparison` groups by allowance, phase and layout.

```powershell
$env:PROFILE_OPTICAL_COMPACT_PROBES='1'
$env:PROFILE_OPTICAL_JOB_SWEEP='1'
$env:PROFILE_OPTICAL_FRAMES='96'
$env:PROFILE_OPTICAL_MOVE_FRAMES='96'
$env:PROFILE_OPTICAL_OUTPUT='.cache/transport/bistro-jobs-sweep'
node scripts/profile-optical-cache.mjs
node scripts/report-transport-profile.mjs $env:PROFILE_OPTICAL_OUTPUT
```

### Combined defaults on Bistro exterior

`bistro-spread-128` used both selected layouts, full source materials, native 2560 × 1440, automatic budgeting, ordinary memory limits, 72 warm-up frames and two 12-frame latency phases before the two 128-frame bursts. The run completed with finite HDR. Compared with `bistro-final-128`, the governor grew to 250,368 slots instead of 200,192. Peak tracked allocation rose from 3,326 to 3,365 MiB, including both growth and the index list. GPU-wide readings during the bursts were around 6,100 MiB and 1,935 MHz.

| Burst | FPS before → after | New median / P95 / max ms | Jobs before → after | Net evidence before → after |
|---|---:|---:|---:|---:|
| Stationary | 28.71 → 30.76 | 29.9 / 58.1 / 79.1 | 26,624 → 48,128 | +32,429 → +78,536 |
| Reverse translation | 18.95 → 18.02 | 52.4 / 74.5 / 104.9 | 8,704 → 17,408 | −13,734 → −5,101 |

Stationary throughput exceeded 30 FPS on average with substantial frame-time variation. The moving run scheduled jobs on 17 of 128 frames in both versions. The new batches did twice as much sampling in total and reduced net loss, but moving throughput regressed. This comparison includes different populations and sampling trajectories. Evidence measures stored work, and no reference error was measured for Bistro.

Moving latency means in ms were 1.45 updates, 4.52 geometry, 6.91 migration, 4.16 jobs, 0.05 patch and graph work, 12.35 presentation, 11.96 composition, 6.15 image correction, 2.37 independent quality probes and 0.18 effects. Presentation plus composition consumed 24.31 of 50.11 GPU ms. The leading kernels were pixel gathering at 11.19, neighbour estimates at 8.16 and mirror reconnection at 3.71. The two frames with jobs averaged 19.59 ms on that stage. The previous two averaged 26.78 ms.

### Separating visibility from footprint evaluation

The `bistro-gather-sweep` profile interleaved five pixel gather implementations during a single native 2560 × 1440 Bistro exterior run. Set `PROFILE_OPTICAL_GATHER_TRIAL=sweep`, `PROFILE_OPTICAL_FRAMES=80` and `PROFILE_OPTICAL_WARMUP_TIMESTAMPS=1` with the 72-frame warm-up and 128-frame bursts above. The [profile report](../scripts/report-transport-profile.mjs) groups the actual GPU passes and excludes copied presentations. Moving frames had 16 measurements per variant and median populations between 267,619 and 267,950 points. The values below are milliseconds. The gather column includes both passes for split variants and excludes the common 0.51–0.52 ms pixel index. The presentation column includes the entire category. Medians are computed independently.

| Moving variant | Visibility | Accumulation | Gather median / P95 | Presentation median |
|---|---:|---:|---:|---:|
| Original | combined | combined | 13.79 / 18.53 | 14.91 |
| Check 15 fields before loading the whole patch | combined | combined | 15.38 / 18.25 | 17.03 |
| Split, 64 active lanes per group | 12.94 | 0.30 | 13.23 / 20.79 | 14.35 |
| Split, 16 active lanes | 30.17 | 0.31 | 30.48 / 35.38 | 31.77 |
| Split, 4 active lanes | 46.12 | 0.31 | 46.43 / 51.77 | 47.54 |

The split prepass checks eligibility, traces visibility where needed, stamps the proof and removes rejected points from the temporary pixel list. One invocation owns each list. The second pass accumulates the remaining observations in their original order. The split saves little on median moving frames and regresses at P95. Reducing active lanes, which helped the small ray job batches, hurt this larger dispatch. Keep the narrow variants experimental.

Twenty stationary frames reused presentation. The other variants saw different mixes of fresh work and cached visibility proofs, with 11–14 timings per variant. The mixed 128-frame bursts reached 30.43 FPS stationary and 14.41 FPS moving with 49,152 and 16,384 scheduled jobs, respectively. Net retained evidence changed by +81,355 and −1,701. Peak allocation was 3,409 MiB. These rates include the intentionally slow variants.

The [fixed-list GPU tests](../tests/pixelGather.spec.ts) compare packed color, weights, representatives and per-point visibility stamps against the original shader. They use controlled hit decisions and a synthetic footprint to isolate ordering and record decoding. Real scene timing runs advance the camera and lighting state between trials.

### Spatial grouping of camera rays

`bistro-gather-spatial` used the same 80-frame interleaved protocol with `PROFILE_OPTICAL_GATHER_TRIAL=spatial`. A 16 × 16 workgroup gathers the nonempty pixel indices within its tile and reserves one contiguous range in the existing admission counters. A single spare word serves as the cursor. Each nonempty pixel owns at least one unique point, so the number of indices cannot exceed the point capacity. The index stays in place through visibility filtering. The gather consumes it. Neither the links within a pixel nor the subpixel rays are reordered by tiling.

Each moving variant saw 20 frames with median populations between 127,317 and 127,857 points. The total here **includes indexing**. Numbers in ms are medians except the indicated P95.

| Variant | Index | Moving index + gather / P95 | Moving presentation | Stationary index + gather / P95 |
|---|---:|---:|---:|---:|
| Original | 0.51 | 6.26 / 8.92 | 6.77 | 1.31 / 1.91 |
| Split | 0.51 | 5.82 / 7.57 | 6.36 | 0.87 / 1.13 |
| Tiled | 0.44 | 4.29 / 6.16 | 4.81 | 1.18 / 1.45 |
| Tiled and split | 0.44 | 3.81 / 4.06 | 4.33 | 0.77 / 1.06 |

Tiled and split reduced moving presentation by 36% in this run. Stationary timings exclude eight copied frames. The mixed bursts reached 31.09 FPS stationary and 23.67 FPS moving, scheduling 60,416 and 17,408 jobs. Net evidence grew by 53,712 and 7,067. Peak allocation was 3,304 MiB. The previous sweep reached roughly twice this population, so compare variants within each sweep.

The automatic choice uses tiled and split on scenes over 500,000 triangles with shared GI, Gaussian records, deterministic pinhole gathering and a point capacity at most one quarter of the pixel count. The other cases keep the original path. Use `PROFILE_OPTICAL_GATHER_TRIAL=original` for the control.

### Automatic gather under ordinary budget growth

`bistro-gather-auto-128` repeats the `bistro-spread-128` profile with the new automatic gather. Both reached 250,368 slots and 3,365 MiB tracked allocation at 2560 × 1440. The new run produced finite HDR. All frame intervals in this table are milliseconds.

| Bistro | FPS before → after | New median / P95 / worst | Jobs before → after | Net evidence before → after |
|---|---:|---:|---:|---:|
| Stationary | 30.76 → 30.98 | 30.0 / 52.0 / 98.8 | 48,128 → 55,296 | +78,536 → +74,427 |
| Reverse translation | 18.02 → 22.32 | 42.0 / 60.0 / 102.0 | 17,408 → 16,384 | −5,101 → −11,812 |

The moving latency phase averaged 44.93 GPU ms, down from 50.11. Updates took 1.53 ms, geometry 4.49, migration 6.74, jobs 4.72, patch and graph work 0.05, presentation 6.90, composition 12.02, image correction 5.90, independent quality trials 2.39 and effects 0.20. The visibility prepass took 5.65 ms. Neighbour search and mirror reconnection were 8.15 and 3.76 ms.

The moving burst started with 45,409 refined patches and finished with 39,796. The earlier run went from 33,842 to 30,260. More refined points remained in the new run, but it also lost more accumulated work. Only 16 of the 128 moving frames scheduled new tracing. The two runs share a seed and trajectory, with different admission and refinement decisions under the feedback controller.

### Dusk return with automatic gather

`dusk-gather-spatial-128` repeats the 128-step dusk trajectory and quality checkpoints from the ordinary pool comparison. It reached 250,368 slots and 3,778 MiB with finite HDR. The outbound latency frames averaged 10.22 ms of geometry, 7.23 of migration, 5.79 of presentation, 10.42 of composition and 7.81 of image correction plus quality probes.

| Dusk burst | FPS | Median / P95 / worst ms | Jobs / active frames | Net evidence |
|---|---:|---:|---:|---:|
| Stationary at translated pose | 30.33 | 32.0 / 53.9 / 118.3 | 57,344 / 59 | +92,340 |
| Reverse translation | 8.97 | 104.5 / 153.0 / 195.1 | 10,240 / 17 | −2,905 |
| Recovery at original pose | 30.99 | 29.1 / 49.2 / 117.0 | 54,784 / 56 | +49,228 |

The moving regression persisted through the whole burst. Each consecutive 16-frame group averaged 103–122 ms. The earlier `dusk-batches-128` averaged 48–53 ms across the same groups. That earlier run had different settings for several scheduling and presentation optimizations. This observation alone cannot identify the culprit. The profiler now records the controller's asynchronous timestamp feedback during throughput measurements. Each report includes the sample count and any missing frames, as callback delivery can lag the queue drain.

| Dusk checkpoint | Empty hits | Empty edges | Empty interiors | Raw / corrected relative linear RMSE | Corrected display RMSE |
|---|---:|---:|---:|---:|---:|
| Frame 84 | 54.3% | 77.1% | 42.9% | 50.2% / 52.9% | 35.4% |
| Return, frame 468 | 62.0% | 82.6% | 51.6% | 57.9% / 611.8% | 36.5% |
| Recovery, frame 596 | 61.6% | 82.8% | 50.9% | 57.7% / 107.0% | 35.6% |

Over recovery the number of refined points increased from 24,320 to 62,858 while the fraction of uncovered hits improved by only 0.4 percentage points. At return the worst 0.1% of footprints accounted for 99.69% of corrected squared error. Their share was still 94.82% after recovery. These runs leave two distinct quality problems, poor spatial coverage and occasional extreme residuals.

### Fresh samples and Gaussian composition at native 1440p

The first contributor to a pixel now owns its transient geometry. All readers run in later passes and check the count first. Splitting counts, RGB sums and geometry removes the separate ownership word, saving 14.06 MiB. A frame with tracing clears 56.25 MiB instead of 140.63 MiB. Idle frames clear only the 14.06 MiB of counts.

The composition sweep rotates three kernels on consecutive frames. The original reads the full patch, the deferred variant postpones that read and the narrow variant fetches only the outgoing fit's joint UV, direction and time moments and RGB cross terms. The estimator is unchanged. The following entries give median / P95 GPU milliseconds for full evaluations, excluding copied presentations.

| Scene and phase | Original | Deferred | Narrow |
|---|---:|---:|---:|
| Bistro exterior stationary, 18–20 frames each | 7.53 / 8.32 | 8.03 / 8.63 | 6.53 / 7.22 |
| Bistro exterior moving, 20 each | 7.35 / 8.33 | 8.47 / 8.94 | 6.69 / 7.26 |
| Emerald dusk moving, 42–43 each | 6.24 / 7.19 | 6.72 / 7.73 | 5.47 / 6.42 |

Large scenes now use the narrow read. Set `PROFILE_OPTICAL_COMPOSE_SWEEP=1` to repeat the comparison or `PROFILE_OPTICAL_COMPOSE_CONTROL=1` for the original alone. The GPU regression test exercises all three with a nonzero RGB slope and overlapping fresh writes across batches.

The mixed runs used automatic budgeting, 72 warm-up frames and 128-frame throughput windows. Bistro used 60 stationary and 60 moving measurement frames before the windows. Dusk used 12 and 128 with quality and usage enabled.

| Local run | Peak MiB | Stationary FPS | Reverse FPS | Reverse median / P95 ms | Reverse jobs / net evidence |
|---|---:|---:|---:|---:|---:|
| `bistro-fresh-sweep-128` | 3,326 | 31.61 | 24.10 | 37.8 / 58.1 | 17,408 / +1,637 |
| `dusk-fresh-sweep-128` | 3,807 | 13.12 | 20.99 | 43.4 / 63.5 | 16,384 / −24,168 |

The 8.97 FPS dusk slowdown did not reproduce. This run showed three separate stationary stalls of 1.89–2.32 seconds during pool growth, with corresponding GPU budgets of 33–229 ms. The median stationary interval was 32.1 ms. Recovery reached 32.01 FPS. Empty surface hits fell from 62.6% on return to 56.1% after recovery. Corrected display RMSE remained 35.5%, with relative linear RMSE still 101.46%. There is no evidence of convergence at that point.

### Link work during pool growth

The linked shader source cache now keeps 160 entries. The native compute pipeline cache still holds 96. Profiling also replays source keys through a 96-entry cache without linking twice. Set `PROFILE_OPTICAL_LINK_CACHE_CONTROL=1` to use 96 for both.

In `dusk-link-160-128` the second and third growth frames each made 104 source requests. The shadow cache missed 98 on each. The larger cache missed zero on both. Ray preparation took 19.4 and 22.3 ms and the following bank rebinds took 21.5 and 20.3 ms. The first growth still spent 1,011 ms in ray preparation with only 0.4 ms in source linking. Separate first-use pipeline creation from binding cost in the next profile.

Do not use the throughput windows in this run for a speed comparison. A second Chrome GPU process was active, with high utilization even after the benchmark closed. Windows GPU engine counters sampled during reverse translation showed significant contention. Check per-process activity before comparing the dusk regressions.

With the other renderer paused, `dusk-link-160-isolated` reached 23.01 FPS stationary, 8.05 FPS in reverse translation and 24.75 FPS during recovery. The moving latency sweep averaged 45.64 ms in mirror reconnection, 42.20 ms in pixel visibility and 12.31 ms tracing image probes. The two most expensive passes both traverse the scene. The benchmark reached only 65,536 slots and 82.95% of surface hits were empty after recovery.

Windows counters sampled every three seconds showed at most 0.10% 3D activity for the other Chrome GPU process. It still held about 3.4 GiB of dedicated memory. The benchmark process used about 2.25 GiB dedicated and 1.91 GiB shared while moving. These process totals include browser allocations. They cannot establish which resources were resident or whether paging caused the slowdown. Repeat with the second allocation released to isolate memory pressure.

### Native D3D12 inspection

Use [the native launcher](../scripts/capture-d3d12.mjs) from the project root. It starts a separate headless Chrome profile with the GPU in the browser process. The profiling harness labels compute pipelines explicitly because the compiled entry points have generic Dawn names. See [Dawn's debugging guide](https://chromium.googlesource.com/experimental/external/gob/dawn/dawn/%2B/e853b021e448ab681eb25455b6a67514a8c7a15d/docs/dawn/debugging.md).

```powershell
$env:RENDERDOCCMD = 'E:\Program Files\RenderDoc\renderdoccmd.exe'
node scripts/capture-d3d12.mjs renderdoc
# Select a file from the capture folder printed by the launcher.
$env:RDC_FILE = (Resolve-Path .cache\capture-EXAMPLE\renderer_capture.rdc).Path
& 'E:\Program Files\RenderDoc\qrenderdoc.exe' --python scripts/report-d3d12.py
$env:NGFX = 'E:\Program Files\NVIDIA Corporation\Nsight Graphics 2026.4.1\host\windows-desktop-nomad-x64\ngfx.exe'
node scripts/capture-d3d12.mjs nsight
```

The RenderDoc launcher limits recording to one cold and one moving frame because Dawn can write a capture on every frame. The first present may only establish a boundary. The default probe uses the Reference room at 2560×1440 with automatic budgeting and a 96 MiB point pool limit. Override the scene and pool with `PROFILE_OPTICAL_SCENE` and `PROFILE_OPTICAL_POOL_MIB`. Allow extra disk and GPU memory for full assets. The local folder includes a browser profile and should stay private.

RenderDoc 1.47 exposed D3D12 dispatches, pipeline labels, resources, GPU duration and compute invocation counts. [The replay script](../scripts/report-d3d12.py) writes a sibling `.rdc.json` with per-event details and totals by pipeline. The moving Reference room frame contained 148 compute dispatches across 33 labels, with both counters available for every dispatch.

| Selected pipeline | Dispatches | Threads launched | One replay, ms |
|---|---:|---:|---:|
| rayComposeMirror | 1 | 3,686,400 | 91.68 |
| jobRun | 2 | 22,976 | 31.73 |
| rescueGatherFreshOffers | 4 | 30,605,312 | 12.72 |
| rayComposeFresh | 1 | 3,686,400 | 6.52 |
| rescueSelectFresh | 4 | 589,824 | 4.40 |
| rayBuildPriority | 70 | 31,926,912 | 2.93 |
| rescueAllocateOffers | 8 | 61,210,624 | 1.68 |

Event 2657 launched one thread per pixel, but only eligible uncovered mirror and glass pixels enter traversal. The recorded WebGPU time for this kernel was 85.02 ms. Separate replays measured 91.68 and 158.43 ms. Use replay to investigate dispatch sizes and bindings. Capture, cold compilation and competing GPU workloads change timings substantially. Measure interactive performance with the ordinary profiler.

Nsight Graphics 2026.4.1 GPU Trace connected to the D3D12 device but reported unavailable performance counters. No hardware stall, occupancy or bandwidth attribution is available from this run. See [NVIDIA's counter access guidance](https://developer.nvidia.com/nvidia-development-tools-solutions-err-nvgpuctrperm-nsight-graphics).

### Next measurements

Prioritize moving presentation. Check spatial grouping of camera visibility rays and include the cost of building the index. Repeat the combined defaults at dusk with the paired image reference before drawing quality conclusions.

1. Compare compacting eligible mirror pixels against full-screen traversal and measure sparse admission worklists against the dense gather. Include list construction and preserve per-cell offer order.
2. Profile actual reference error and newly uncovered pixels after return motion. Measure the effect of the new reserve fraction at equal elapsed time as well as equal capacity. Separate the cost of the independent error probes from the image correction itself.
3. Investigate burst latency and slow-moving coverage. Timing spikes on unrelated passes warrant separating scheduling stalls from actual GPU shader cost.
4. Extend the long runs to the remaining scenes and include turns, disocclusions and steady motion. The full-catalog 30 FPS goal remains open.
5. Compare growth after motion across longer holds. The [report](../scripts/report-transport-profile.mjs) separates copied and full presentation intervals. Check whether the controller can reserve movement headroom without reducing the population available for stationary refinement.

## Interactive frame profile

[The profile harness](../scripts/profile-optical-cache.mjs) loads the reflective room camera with the actual interactive settings, 640 × 360, seed 42, 65,536 jobs, 5% connection share, eight lighting bounces and one geometry layer. Each fresh browser process runs 24 warm-up frames, 12 stationary frames and 12 translations of 0.025 scene units. The harness runs the renderer directly in Chrome and waits for GPU completion per frame. It excludes worker messaging and UI overhead. It measures latency with GPU pass timestamps, excluding the timestamp readback. The difference between wall time and summed passes includes driver waits, copies, CPU work and unmeasured GPU operations.

```powershell
$env:PROFILE_OPTICAL_SCENE='reference'
$env:PROFILE_OPTICAL_AUTO_BUDGET='0'
$env:PROFILE_OPTICAL_WIDTH='640'
$env:PROFILE_OPTICAL_HEIGHT='360'
$env:PROFILE_OPTICAL_WARMUP='24'
$env:PROFILE_OPTICAL_EPHEMERAL='1'
$env:PROFILE_OPTICAL_FRAMES='12'
$env:PROFILE_OPTICAL_OUTPUT='.cache/transport/interactive'
node scripts/profile-optical-cache.mjs
node scripts/report-transport-profile.mjs .cache/transport/interactive
```

The [report](../scripts/report-transport-profile.mjs) separates the frame where stable pool allocation increases and the following frame from all other frames. Rebinding both history banks can span two frames. Shader preprocessing on the CPU and native pipeline compilation are separate operations. A new buffer needs a new binding even when the compiled pipeline is reusable.

### Avoiding stalls during point pool growth

[The GPU context](../src/gpu.ts) used to keep 64 linked WGSL modules for 96 compute pipelines. The profile recorded 82 compute pipeline preparations. Rebinding a long sequence of shaders in the same order could evict entries before their next use. The linker cache now follows the compute pipeline capacity. For the control, set the linked module capacity alone to 64 and save to a separate output directory. Both runs used the same graph submission schedule.

| Phase | Linked modules | Median wall ms | Mean wall ms | Worst wall ms | Mean GPU pass sum ms | Median gap near growth ms | Median gap otherwise ms |
|---|---:|---:|---:|---:|---:|---:|---:|
| Stationary | 64 | 331.7 | 465.4 | 1,164.2 | 328.0 | 758.5 | 13.4 |
| Stationary | 96 | 385.8 | 393.3 | 520.4 | 372.6 | 45.6 | 14.5 |
| Moving | 64 | 459.0 | 699.2 | 1,266.1 | 447.4 | 729.4 | 14.3 |
| Moving | 96 | 453.4 | 479.5 | 673.0 | 452.8 | 53.4 | 13.9 |

**Keep the larger linker cache for growth stalls.** Both runs grew on the same frames, once during the stationary window and twice during movement. Each growth and its next frame are included in the growth column. Peak tracked GPU allocations were 602.5 MiB in both runs. Up to 32 additional linked sources and symbol sets can occupy CPU memory. Their heap cost was not measured. Cold preparation remains expensive. The larger cache does not remove native compilation.

One run per setting cannot establish a steady-state throughput gain. The stationary median increased by 54 ms, and GPU execution varied across frames. Both final captures were finite with mean RGB channels within 0.0005 of each other. The image hashes differed despite matched seeds. This workload includes parallel admission and cannot establish pixel equality or ground-truth accuracy.

### Remaining GPU costs

Mean timestamped milliseconds with 96 entries, grouped by pass name. Graph work sums the path, chain and cluster kernels. The gap between pass sums and wall time includes the synchronization cost of propagation.

| Pass | Stationary | Moving |
|---|---:|---:|
| Lighting jobs | 271.74 | 267.31 |
| Fresh sample admission | 69.95 | 92.64 |
| Migration offer gathering | 0 | 41.50 |
| Fresh sample selection | 14.87 | 16.11 |
| Pixel gather | 3.93 | 6.44 |
| Graph work | 4.37 | 4.63 |
| Image residuals | 1.26 | 1.43 |

Lighting jobs and fresh admission account for about 92% of the stationary GPU pass sum and 79% during motion. Split the job measurement into traversal, cache lookup and the reverse walk before changing the integrator. For admission, measure how many cells receive fresh offers per batch before considering a compact worklist. Compare against the same eight-bounce control with the same 62,260 regular jobs.

## Keeping graph submissions bounded

The two [shared GI](gi-accumulation.md) regressions reproduced D3D12 device loss in Chrome on an RTX 3070 even on an 8 × 8 viewport. One trace completed the first 17 frames and failed around a lighting edit. That update solves the frozen graph, applies the local lighting change, then solves again. A first-frame wait cannot protect later edits. Device removal is asynchronous, so the failing wait does not identify the offending shader.

[Graph encoding](../src/rays/pathCache.ts) now cuts command buffers between input, refresh, proposal and admission, receiver and cluster construction, cluster solution, chain construction, downward propagation and delivery. Commands share one upload of the dynamic uniform rows before submission. A lighting edit gets its own boundary. [The frame encoder](../src/render.ts) keeps the preceding sampling work separate and drains the queue after each group during reset, motion replay and lighting edits. Ordinary shared-GI solves drain after at most three groups. The app starts at a 5% connection share. Setting this share to zero removes graph waits.

A freshly cleared graph has no paths to refresh. Every proposal reads the previous graph before admission. Each admission round can increase the maximum tree height by one, even if the number of represented surfaces doubles. The first solve therefore issues two level dispatches instead of 24. Replays cannot increase the bound. Migrated or externally populated graphs start with the full bound of eight.

### Submission cost

The [graph fixture](../tests/pathCache.spec.ts) uses four aligned patches and 17 connection slots with synthetic visibility. Each trial starts from an empty graph. The all-level control clears the graph separately to exercise the same conservative bound used for imported records. Five warm-up repetitions precede 30 measured repetitions per mode, with rotating order. Wall time includes encoding, submission and completion. The small fixture emphasizes driver overhead.

| Command buffers and waits | Levels | Median ms | P95 ms |
|---|---|---:|---:|
| One command buffer, one wait | All | 6.10 | 8.10 |
| Separate buffers submitted together, one wait | First solve | 5.00 | 7.00 |
| Wait after each phase | All | 28.00 | 32.00 |
| Wait after each phase | First solve | 23.95 | 26.70 |
| Wait after input and at most three phases at a time | All | 14.90 | 17.00 |

Grouping saved 13.1 ms at the median versus waiting after each phase with all levels active. Skipping unreachable levels and their empty refresh boundary saved 4.05 ms on the fully isolated first solve. The one-wait controls ran only in the synthetic fixture. The previous unbounded renderer failed on real shared-GI work.

Both [connection replay](../tests/pathRenderer.spec.ts) and [sparse residual correction](../tests/residuals.spec.ts) passed in isolated Chrome processes with full phase isolation and again with the final grouped schedule. These use 8 × 8 images, 512 jobs, two bounces and 251 connection slots. The first case checks camera footprint accumulation, reversible lighting edits, motion and changes in obstruction. The second uses resampled emitters and 25% image correction. Passing the reproductions does not establish a driver-level fix for every workload.

## Direct light sampling

The [offline comparison](../scripts/benchmark-area-control.mjs) runs 320 × 180, eight lighting vertices, scrambled Sobol sampling, full geometry and seeds 137 and 719. Each trial has 64 camera samples per pixel. The independent [reference](convergence/README.md) averages two 1,024-sample linear runs with seeds 42 and 31337. Exposure is 1 for the room and 256 for dusk.

- **Area** selects a triangle by its emitter probability and samples a point uniformly.
- **Analytic control** adds a signed, zero-mean correction for that triangle. The control uses the [horizon-clipped cosine integral](../src/shaders/analyticDiffuse.ts) minus the sampled unoccluded cosine contribution, divided by the triangle selection probability. A coefficient fixed before sampling the point scales both terms. The normal lighting estimator still evaluates visibility, the authored texture, reflection and transmission. Cutouts skip the correction.
- **Resampled** selects one shadow ray from 16 first-hit or eight later mesh-light proposals and balances them against the BSDF continuation. This comparison includes both changes.

The first control only supported uniform emission. All 20 emissive materials in the prepared dusk scene use textures. Both dusk trials were byte-identical to Area. The revised control samples the texture at the triangle centroid to keep its coefficient independent of the sampled point. This approximates only the control term.

The two reference seeds differ by 4.73% relative linear RGB RMSE and 1.27% display RMSE in the room, and 0.69% and 8.75% at dusk. Bright light sources dominate linear normalization at dusk. The reference itself still has visible noise.

### Results at 64 samples per pixel

Values are arithmetic means over the two trial seeds. Display errors use the 0–1 range after exposure, ACES and sRGB conversion. HDR outliers exceed four times the reference luminance and one additional exposed linear unit. Display excess counts pixels more than 0.25 brighter in tone-mapped luminance. Both counts are one-sided. Wall time is the elapsed difference between samples 8 and 64 divided by 56, including readbacks and checkpoints. The timing spread between seeds makes small differences inconclusive.

| Scene | Method | Linear RMSE | Display RMSE | HDR outliers | Display excess | Wall ms/sample |
|---|---|---:|---:|---:|---:|---:|
| Room | Area | 11.96% | 2.85% | 35 | 17.5 | 38.59 |
| Room | Analytic control | 11.95% | 2.83% | 34.5 | 17.5 | 37.80 |
| Room | Resampled | 11.19% | 2.69% | 25.5 | 10.5 | 40.75 |
| Dusk | Area | 3.76% | 32.19% | 882.5 | 2,050 | 82.88 |
| Dusk | Analytic control | 6.47% | 31.25% | 930.5 | 2,356 | 74.23 |
| Dusk | Resampled | 3.11% | 21.72% | 159.5 | 2,424 | 85.34 |

At dusk the single worst pixel explained 42.6% and 29.9% of the analytic control's squared linear error, against 15.5% and 10.8% for Area. The centroid can be a poor predictor when emission varies sharply or an occluder blocks the connection. A large signed correction remains possible even when the original shadow ray would return zero. The results do not identify the cause of each individual outlier.

**Keep the correction experimental.** Resampling gave the lowest average RMSE in both scenes and reduced extreme HDR outliers at dusk by 82%. It also increased the number of moderate positive display errors at dusk. Keep resampling for the reference images. Interactive rendering still defaults to Area. Shared GI, motion, residual sampling and frame budgets change the interactive tradeoff and require their own measurements.

## Reproduce

Use Chrome with hardware WebGPU and the prepared full scenes. Run one GPU workload at a time. Generate the [local reference inputs](convergence/README.md#reproduction) first. The commands write HDR data to `.cache/convergence` and numeric reports to `.cache/transport/{reference,emerald-dusk}-area/metrics.json`. Set `REPORT_ONLY=1` to reuse existing captures. The benchmark does not publish additional images.

```powershell
node scripts/benchmark-area-control.mjs reference
node scripts/benchmark-area-control.mjs emerald-dusk
node node_modules/vitest/vitest.mjs --run tests/pathRenderer.spec.ts -t "shared GI true"
node node_modules/vitest/vitest.mjs --run tests/residuals.spec.ts -t "sparse true"
$env:VITE_GRAPH_BENCH='1'
node node_modules/vitest/vitest.mjs --run tests/pathCache.spec.ts --reporter=verbose
$env:VITE_GRAPH_BENCH=$null
```

The [integrated benchmark](transport-roadmap.md#measurement-protocol) now selects the calibrated dusk inputs and enables shared GI before scene loading. Its historical results use older settings. The controlled tests above do not update those integrated timings.
