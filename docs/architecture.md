# Interactive renderer architecture

The renderer estimates light at surface points and projects those estimates into one displayed image. The depth maps index the points. A deeper layer or a side view can supply light to a reflection even when its points are invisible to the camera.

## What runs by default

Startup and explicit resets use [defaultSettings](../src/store.ts). [Scene changes](../src/scene/catalog.ts) replace lighting, exposure and camera values while preserving rendering options. The application starts paused.

| Setting | Default | Effect |
|---|---|---|
| Adaptive ray budget | 65,536 jobs per frame | Schedules camera observations, surface discovery and refinement. A job may trace several rays. |
| Shared GI | On, one bounce, coherent sampling on | A job can fetch an existing estimate at its next lighting vertex. Multiple updates can carry light beyond one bounce. |
| Cache layout | Two layers, six views, auxiliary planes, 0.75 layer scale | Deeper cache grids shrink. The front remains full resolution. |
| Per-cell quotas | One own, one neighbor, one grace | Grace admits displaced observations during migration. |
| Connections | 0% of jobs, 4,096 configured slots | Zero share disables the graph and preserves shared GI. |
| Residuals | 2% image, six reference bounces, 1% graph | Independent camera paths correct the image even with connections off. |
| Automatic budget | On | Targets 30 FPS and 6,144 MiB of tracked memory. |
| Reconstruction, motion blur, bloom | Off, on, off | Motion blur uses one true shutter sample. |

The adaptive path requires a perspective camera, reprojection and the ray budget. A single view with one plane and one layer qualifies. A finite aperture and native shutter sampling also work with this cache. Other configurations trace ordinary viewport history. Both evaluate the authored material. Old diffuse-only settings are ignored.

## Frame order

[The frame encoder](../src/render.ts) owns submission order. The [budget meter](../src/rays/budgetMeter.ts) measures groups of passes. The table follows the adaptive path.

| Stage | Work and state |
|---|---|
| Updates | Apply compatible lighting changes or animated geometry updates. Recheck potentially obstructed graph edges through the [inverse BVH](../src/rays/inverseBVH.ts). Incompatible changes invalidate history. |
| Geometry | Reuse unchanged maps. On a rebuild the hardware depth test selects the front, and a bounded fragment stack supplies deeper surfaces. |
| Migration | [Sparse cells](../src/secondaryCache.ts) transfer handles into the current layout. Reclaim released points before admitting fresh observations. Migration can span several frames. |
| Jobs | [Importance](../src/rays/importance.ts) and [targets](../src/rays/targets.ts) allocate work. The [integrator](../src/rays/integrator.ts) evaluates the path and walks it backward. [Cache admission](../src/rays/cache.ts) merges observations into compatible patches. |
| Patch correction | Optional independent probes evaluate patch errors and refresh proposal guides. |
| Propagation | Optional [connection jobs](../src/rays/pathCache.ts) validate seams, retain paths, solve groups and deliver observations to patches. Shared GI lookups also run when this stage is empty. |
| Projection and visible samples | [Project and gather](../src/shaders/pixelGather.ts) tests visibility for the selected surface. Other layers stay available for transport and inspection. |
| Fresh samples and hole filling | [Composition](../src/rays/cache.ts) adds fresh observations at uncovered pixels. Where these are missing it can reconnect an optical ray or search six rings of nearby projected patches. These display estimates never enter the observation pool. |
| Reconstruction and image correction | Filter the displayed linear RGB estimate. [Residual sampling](../src/rays/residuals.ts) corrects it against independently traced paths. |
| Quality | When the controller requests a measurement, independent holdout paths estimate error for future allocations. |
| Effects and display | Evaluate enabled shutter and bloom passes, then apply exposure and tone mapping. |

## State and convergence

The stable point pool stores each [Gaussian patch](../src/gaussian.ts) once. Its physical anchor identifies a surface. Its statistics describe position in the triangle, incident and exit directions, time and incident RGB. The symmetric covariance needs 55 words. The full record takes 488 bytes, or 504 with shared GI, excluding allocator and cell tables. Cells keep refining compatible patches after filling their quotas. The viewport history policy starts at Keep first. Adaptive patch refinement uses its own compatibility rules.

[Chains](../src/rays/pathChains.ts) and [clusters](../src/rays/pathClusters.ts) have separate storage and retention. Each defaults to four immediate children per group. The graph retains its internal edges. Connection visibility and camera presentation visibility answer different questions. The diagnostic visibility mipmaps are outside the default transport path.

Increasing the frame count can reduce noise while leaving cache approximation error. For a linear control B, a fresh reference path L sampled with probability p and a selection indicator I, the basic image correction is `B + I × (L − B) / p`. At zero probability there is no correction. Small probabilities can produce large signed differences. Accuracy is relative to the chosen finite-depth integrator. See the [estimator and limitations](gaussian-patches.md#image-correction).

## Validation and older work

- [Reference images](convergence/README.md) describe the matching scene, pose, seed and light calibration. Compare linear images before display effects.
- [Current optimization results](transport-optimization.md) cover frame latency, graph submissions and light sampling. The [transport roadmap](transport-roadmap.md) records earlier experiments with different settings.
- [GI updates](gi-accumulation.md) and [scheduling](ray-scheduling.md) describe the transport jobs. [Sample history](sample-history.md) also documents earlier record layouts.
- [Geometry experiments](adaptive-depth-binning.md), [the earlier transport predictor](transport-measurements.md) and [visibility mipmaps](visibility-mips.md) are research history. Their benchmark options and timings belong to the versions that produced them.
