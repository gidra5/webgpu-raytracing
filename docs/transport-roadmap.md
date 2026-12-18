# Transport implementation and validation

The [latest profile and light sampling comparison](transport-optimization.md) use the current full-material renderer. The [model notes](gaussian-patches.md) describe the estimator, storage layout and settings. The [offline reference suite](convergence/README.md) includes independent seeds, convergence curves and images. This pass keeps explicit links, including internal cluster edges. Partial visibility changes and FGD-AR are outside this pass.

## Implementation ledger

The checks below refer to implementation and exercised behavior. They do not certify convergence, unbiased graph estimates, or sustained 30 FPS. The measurements below show where those distinctions matter.

### Maintenance and quality measurement

- [x] Amortize migration. `MigrationPeriod` rotates over stable point IDs. Pending records stay alive and addressable until revisited. Stopping or changing periods drains outstanding work. The manual range is 1–16 frames. Automatic budgeting can increase the period to four on sustained expensive movement. The recovery test freezes admission, so new points cannot mask losses. See [migration tests](../tests/migrationPeriod.spec.ts).
- [x] Amortize grouping. Retain every explicit seam and test changed endpoints and availability on the GPU. Skip grouping dispatches on unchanged topology, repair dirty roots when at most 1/16 of slots change, and reconsider all groups every eighth active update or after large changes. Even reused groups need their current lighting solve. [GPU path fixtures](../tests/pathCache.spec.ts) exercise composition, connectivity changes and refresh.
- [x] Measure interactive error. For each of 256 stratified pixels, compare linear RGB Y with two independent finite-depth paths A and B using `dot(Y-A,Y-B)/3`. Their independent noise cancels in expectation. The result can be negative and the panel shows its sampling uncertainty. These holdouts contribute no training samples. They measure the current view before shutter integration and display effects. At high cost, paired measurement frames run less frequently. See [estimator](../src/rays/onlineError.ts) and [budget integration test](../tests/budgetRenderer.spec.ts).
- [x] Allocate work using timestamp feedback, intermittently randomized reductions in each budget, separate motion and rest histories, estimated point lifetime and spatially varying verification rates. The controller waits for statistically distinguishable returns before adapting task weights. Smaller batches and intermittent updates bound average work. The controller can suppress point growth. Image resolution and cache layer settings remain user choices. See [allocation tests](../tests/budget.spec.ts) and [regional verification](../tests/visibilityRR.spec.ts).
- [x] Preserve graph work under memory pressure. Grow by copying paths. Shrink by prioritizing height then log throughput and remapping child references. Tier changes rebuild clusters and reset affected residual history. Shrinking the underlying point pool can still restart the cache. The controller cannot reclaim fixed scene allocations. See [resize test](../tests/pathResize.spec.ts).

### Transport and derivatives

- [x] Condition RGB mixture components on spatial and angular pixel footprints. Adapt occupied slots with compatible observations and pair coalescence. At discontinuities the fit can fall back to the actual visible anchor. A broad Gaussian does not guarantee a visible anchor. See [footprint mapping](../src/shaders/patchFootprint.ts), [moment tests](../tests/gaussianPatch.spec.ts) and [accumulation test](../tests/patchAccumulation.spec.ts).
- [x] Condition on position and time before joining angular distributions. Retain angular coupling, propagate local affine RGB variation and carry conditional angular/RGB cross moments and RGB covariance through the observation. This bounded representation omits higher-order gain correlations. See [angular composition](../src/rays/pathGaussian.ts) and [seam fit](../src/rays/pathProjection.ts).
- [x] Distinguish reflection and transmission mass and response. Project a required specular direction onto a compatible smooth donor triangle, validate displacement and visibility and refresh it on motion. Iterate the local half-vector constraint against the original prior. Reject invalid branches including total internal reflection. This is a local repair within a chart. A failed fit needs a new proposal. See [constraints](../src/rays/materialConstraint.ts) and [directional tests](../tests/directionalSamples.spec.ts).
- [x] Differentiate chain and cluster responses, including feedback and the changing RGB estimate at a displaced join. Use finite differences for motion of the local fit. Reset the operator across discontinuities and use observed rates when the predicted response is unreliable. See [rate tests](../tests/transportRates.spec.ts).
- [x] Preserve per-member exits, include directional response on smooth metal links and solve reciprocal subgraphs with missing edges. Optional adaptive groups require at least half of cross pairs to be reciprocal and support up to eight underlying members in the sparse solve. The ordinary hierarchy still counts direct children. Ill-conditioned responses revert to explicit propagation. See [cluster solver](../src/rays/pathClusters.ts).

### Native sampling and residuals

- [x] Sample independent shutter times for camera, moving vertices, instances and lights. Four piecewise intervals approximate nonlinear animation. Swept bounds include simultaneous vertex and instance movement. If the snapshot exceeds the binding limit the renderer falls back to four sampled poses. See [deformation test](../tests/motionTracing.spec.ts) and [shutter interpolation](../src/shaders/shutterScene.ts).
- [x] Correct shrinking patch kernels, exact anchors, path endpoints, solved groups and linear images with fresh reference observations. Only exact anchor draws calibrate parents and their inclusion probability includes the anchor choice. A secondary hit can use a signed continuation correction. The reference depth remains finite. See [residual math](../tests/residualMath.spec.ts) and [renderer tests](../tests/residuals.spec.ts).
- [x] Sample conditional anisotropic directions and both ends of graph seams with evaluated proposal densities. Validate and resample prior guides from the reprojected pixel and four neighbors. Only a matching live anchor can provide a previous signed correction. Freeze that prediction before the fresh inverse-probability trial. See [density test](../tests/guiding.spec.ts) and [recycling test](../tests/residualReuse.spec.ts).
- [x] Compare static and returning views, sparse sampling, glossy and glass transport, pressure and high-resolution motion. Lighting and connectivity edits are covered by controlled GPU fixtures. The timed comparisons use camera motion in static scenes. They do not measure reference error for a continuously deforming scene.

## Measurement protocol

Run from the repository root with dependencies installed and Chrome WebGPU available. First generate the two offline RIS seeds per scene using the [reference commands](convergence/README.md#reproduction). Start in a fresh shell to avoid inheriting settings overrides.

```powershell
node scripts/benchmark-transport.mjs room
node scripts/benchmark-transport.mjs dusk
node scripts/benchmark-transport.mjs large
```

Current runs use shared GI and the authored material model. The [dusk preset](convergence/dusk-lighting/README.md) uses sky intensity 1 and exposure 256. The room and dusk each use two 1,024-sample reference inputs. Results go to `.cache/transport/<workload>` by default. Set `OUT` to redirect one report. The older measurements below used different settings.

The first two runs use their respective presets at 320 × 180, seed 42, eight lighting vertices, resampled mesh lights and Sobol film samples. The frame allowance is at most 16,384 jobs. The performance target is 30 FPS and 7,680 MiB of tracked allocations. The graph gets up to 10% of the jobs, 4,096 connection slots, material-balanced retention and adaptive clusters. The ceilings are 1% graph probes and 25% image probes with reuse and 25% guiding. The control switches off path proposals and graph probes. It retains Gaussian patches, independent image correction and the frame controller. Both resampled PBR configurations can spend a lighting vertex retaining a second interface after a delta root. This compares the two complete configurations.

The movement pass translates the camera by up to 0.35 scene units in both directions over the middle half of the run. It returns to the original pose for the last quarter. Only identical camera poses enter comparisons with the offline image. The 2560 × 1440 stress pass runs for 96 frames with ceilings of 65,536 jobs, 1% image probes and 5,200 MiB. That run uses online measurements.

The harness synchronizes feedback for each frame. GPU timestamps include queue gaps within a frame. They exclude initial shader preparation and benchmark readbacks. The first three frames are omitted from timing aggregates. Motion phase boundaries exclude transition frames. Offline comparisons use the nearest captured checkpoint at the requested cumulative GPU time. Inspect the actual times, especially when a stall separates checkpoints. Per-frame CSV files retain spikes. Each configuration uses a single run. Small differences are inconclusive.

Linear error is the RGB error norm divided by the reference norm. Display error is absolute RMSE after the display transform. Both appear as percentages. An image with correction writes a unit weight even where the original cache missed. Its weight cannot measure coverage. Online MSE is in squared linear units. The phase spread reported as probe SE combines per-frame sampling errors assuming independence and omits run-to-run variation.

## Historical results on the RTX 3070

The dusk runs in these tables used the former diffuse override, sky intensity 1,000 and exposure 8. These measurements predate the current shared-GI benchmark.

**Keep the graph and reuse controls configurable.** Neither scene demonstrated a clear equal-time quality advantage from enabling the graph. With few fresh samples, inverse-probability correction can increase variance enough to dominate the result.

### Stationary images at comparable GPU time

| Scene | Configuration | Frame | GPU ms after warm-up | Relative linear RMSE | Display RMSE |
|---|---|---:|---:|---:|---:|
| Reference room | Graph | 128 | 3,562 | 74.37% | 5.79% |
| Reference room | Control | 124 | 3,542 | 24.48% | 4.88% |
| Emerald Square dusk | Graph | 104 | 5,246 | 44.20% | 10.64% |
| Emerald Square dusk | Control | 128 | 5,230 | 42.85% | 9.66% |

The independent room references disagree by 4.73% relative linear RMSE at 1,024 samples per seed. Dusk references disagree by 0.35% at 2,048 samples per seed. Each target averages its two offline runs.

In the room, **one pixel accounts for 88.02% of total squared RGB error** at graph frame 128. At pixel coordinates (181, 155) measured from the top left, corrected red went from 1.91 at frame 12 to 2,127.30 at frame 16, then 1,064.48 at 32, 533.30 at 64 and 267.47 at 128. The raw control at that pixel stayed between 1.39 and 1.79 at those checkpoints. The large residual persists in the running mean. The captures do not isolate which sampled light path caused it. Each metrics file now records the worst pixel, its error fraction and both RGB values. No outliers were removed.

The [room connection trace](convergence/room-transport/connection-counts.json) shows 4,096 live records at stationary frame 128, including 3,378 compositions. The longest stored chain had 79 nodes. There were 23 seams with at least one delta endpoint, 17 with reflection and eight with transmission, with two in both categories. The return run ended with 1,134 live records, 637 compositions and 137 delta seams. Chain length counts stored nodes, not independently traced physical bounces. A live graph alone does not establish estimator quality.

### Correction and recovery at frame 128

| Scene and trajectory | Raw relative linear RMSE | Corrected relative linear RMSE | Raw display RMSE | Corrected display RMSE | Raw zero weights |
|---|---:|---:|---:|---:|---:|
| Room static | 43.82% | 74.37% | 7.19% | 5.79% | 0 |
| Room after return | 133.05% | 86.44% | 11.07% | 10.83% | 0 |
| Dusk static | 56.63% | 40.84% | 13.72% | 10.01% | 6,261 |
| Dusk after return | 66.44% | 97.12% | 13.82% | 15.09% | 13,715 |

The return test allows only the last quarter for recovery. Correcting the dusk image after motion increased visible bright differences from 984 to 2,073. The correction targets the finite-depth tracer in expectation. A short run can have much larger error than the original image.

### Frame costs

| Scene and phase | Median ms | Mean ms | P95 ms | Max ms | Mean quality measurement ms | Peak tracked MiB |
|---|---:|---:|---:|---:|---:|---:|
| Room graph static | 27.28 | 28.50 | 60.16 | 108.48 | 1.69 | 192 |
| Room control static | 24.11 | 29.25 | 55.12 | 61.69 | 1.49 | 177 |
| Room graph moving | 25.70 | 31.06 | 54.86 | 157.96 | 1.68 | 232 |
| Dusk graph static | 32.46 | 53.53 | 82.15 | 941.06 | 4.13 | 7,138 |
| Dusk control static | 31.09 | 41.84 | 50.01 | 1,017.63 | 3.18 | 7,123 |
| Dusk graph moving | 31.67 | 39.70 | 58.62 | 259.84 | 2.77 | 7,138 |
| Room 1440p early | 26.91 | 59.47 | 258.46 | 347.57 | 1.85 | 1,818 |
| Room 1440p moving | 34.56 | 48.50 | 116.98 | 228.55 | 1.54 | 1,818 |
| Room 1440p recovery | 24.97 | 34.22 | 55.58 | 61.36 | 1.41 | 1,818 |

The 1440p run completed 96 frames without device loss or a cache reset. Moving median stage costs were 15.26 ms presentation, 9.15 ms migration, 3.69 ms image correction, 1.62 ms scene updates, 1.50 ms holdouts, 0.93 ms geometry, 0.71 ms jobs, 0.36 ms patch probes, 0.18 ms effects and 0.02 ms propagation. Independently computed medians need not sum to the frame median. The migration period reached four. Of 46 moving frames, 28 exceeded 33.33 ms. The controller averaged just 164 jobs per moving frame including two proposals. A low propagation median reflects skipped updates. The test shows no sustained 30 FPS guarantee.

At 1440p, average moving holdout MSE was 2.99 before correction and 1,724 after correction with a probe SE of 1,144. At the nominal sampling floor of 2,048 / 3,686,400, a single new draw scales the difference by 1,800 even before spatial modulation. A camera move restarts the corrected mean. This combination is especially prone to bright transients. The 256-pixel estimate can miss a rare excursion entirely. Use the offline comparison for tail errors. The 1440p result argues against enabling sparse correction by default for interactive movement.

### Stability and reproduction notes

The initial no-graph PBR control hit DXGI_ERROR_DEVICE_HUNG during the first tracing batch after switching from the graph configuration. Independent restarts failed by frame two at both 16,384 and 4,096 jobs per submission. Reducing the batch size did not solve it and was reverted. The no-graph camera shader had folded a second delta interface while the material-balanced variant retained it. After aligning the resampled camera integrators the isolated control completed 128 frames at the original batch limit. The comparison script runs the control in its own browser. The driver-level cause remains unconfirmed. Other configurations can still hang.

Earlier [memory pressure](convergence/pressure/timings.json) and [allocation experiments](convergence/transport/timings.json) predate the current probability floor and measurement cadence. In the pressure run, a 5,500 MiB target could not accommodate the scene alone. The point pool reached its minimum of 4,096 and reset once. The newer experiments above reported zero point resets. The earlier runs are retained separately for inspection.

| Workload | Per-frame log | Stage summaries | Image statistics | Matched checkpoints |
|---|---|---|---|---|
| Room | [CSV](convergence/room-transport/frames.csv) | [JSON](convergence/room-transport/timings.json) | [Metrics](convergence/room-transport/metrics.json) | [Times](convergence/room-transport/matches.jsonl) |
| Dusk | [CSV](convergence/dusk-transport/frames.csv) | [JSON](convergence/dusk-transport/timings.json) | [Metrics](convergence/dusk-transport/metrics.json) | [Times](convergence/dusk-transport/matches.jsonl) |
| Room 1440p | [CSV](convergence/large-transport/frames.csv) | [JSON](convergence/large-transport/timings.json) | Online probes only | — |

### Checks

The production build and type check passed. The final focused run passed 140 tests in 17 files. Additional renderer-level tests for migration, accumulation, budget feedback, both shading models and residuals ran separately during development. A full repository suite was not run.

```powershell
npm run typecheck
npm run build
node node_modules/vitest/vitest.mjs --run --no-file-parallelism tests/guiding.spec.ts tests/gaussianPatch.spec.ts tests/pathCache.spec.ts tests/budget.spec.ts tests/residualMath.spec.ts tests/residualReuse.spec.ts tests/transportRates.spec.ts tests/onlineError.spec.ts tests/pathResize.spec.ts tests/motionTracing.spec.ts tests/motionControlVariate.spec.ts tests/pointPool.spec.ts tests/directionalSamples.spec.ts tests/lightingEdit.spec.ts tests/settings.spec.ts tests/directionalPBR.spec.ts tests/rayBatch.spec.ts
node node_modules/vitest/vitest.mjs --run --no-file-parallelism tests/migrationPeriod.spec.ts tests/patchAccumulation.spec.ts tests/residuals.spec.ts tests/budgetRenderer.spec.ts tests/pathRenderer.spec.ts
```

## Full material rendering checks

The renderer now uses authored materials for all jobs. Older diffuse-mode selections are ignored. Legacy analytic light sampling selects area sampling and ratio shadows revert to fully traced visibility. The UI, settings, material, one-bounce GI, integrator and Gaussian patch checks passed. The experimental lighting and reconstruction shader tests also passed.

Before the [graph submission changes](transport-optimization.md), two renderer tests encountered D3D12 device loss (`DXGI_ERROR_DEVICE_HUNG`) during the transition. [Path connections](../tests/pathRenderer.spec.ts) failed with shared GI enabled even in isolation. [Sparse residual correction](../tests/residuals.spec.ts) failed with shared GI and resampled emitters. Both use an 8 × 8 canvas, two lighting vertices, 512 jobs and 251 connection slots. A device loss can invalidate the next test's adapter. Run these cases in separate processes. The failing submission varied with synchronization, so the responsible kernel remains unknown.

## Follow-up experiments

The [first full-material lighting comparison](transport-optimization.md) tests an analytic diffuse control. Learned visibility ratios and separate diffuse reconstruction remain open. The old selector overrode the materials and cannot establish the benefit of isolating one component. Keep reflection and transmission unchanged. Compare the diffuse term and the recombined image against matched linear references at equal frame time, measuring bias, noise, shadow leakage and error after motion. Test each technique separately before combining them.

The experimental [triangle integral](../src/shaders/analyticDiffuse.ts), [visibility estimator](../src/visibilityCache.ts) and [reconstruction kernels](../src/shaders/reconstructionDiffuse.ts) remain available for that work. They have no active renderer controls.
