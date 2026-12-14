# Visibility reuse in the compacted classifier

## What the renderer runs

The compacted diffuse classifier checks a point's history during its existing projection pass. It publishes the current display destination and count for a reusable point. All other in-view points enter the original indirect BVH dispatch by handle. There is no second filter, list of indices, per-point history allocation, separate history pass or CPU synchronization. The live-reference word already allocated per point carries a valid bit, a layer including a hidden sentinel and a 24-bit frame stamp. Each write, offscreen rejection or slot allocation invalidates the previous classification. Fresh admissions get a stamp only if they were actually classified. An empty indirect dispatch remains legal.

For stationary views, successive batches in one frame and pinhole FOV changes the segment stays fixed. A changed projection still needs new pixel coordinates. A rotation leaves the eye fixed but can move the near and far clip planes along a ray. The renderer verifies the endpoint tolerance band in both ranges. For all-layer reuse, one invocation of the existing migration setup checks for an empty cube around the eye using the scene and mesh BVHs. If that proof fails, a front point can still be reused when the near clip only removes an already empty prefix. Other uncertain cases take the exact trace. Camera translation, even by one float step, always invalidates inherited visibility. Reuse remains available for subsequent batches of that same frame.

For animated glTF scenes the standard undirected diffuse path without GI propagation, derivative fitting or cache fill can offer old positions to existing discovery jobs for one frame. Light changes invalidate all RGB. Mesh movement also rebuilds geometry. The previous and current world bounds of changed instances are aggregated separately. Deforming meshes count as changed even if their bounds stay fixed. Endpoints within a changed box are discarded. If a camera segment's bounding box overlaps either changed box, the point loses its visibility proof. Unlit positions never contribute to presentation and expire at the next migration unless refreshed. This is conservative for oblique rays and dispersed movers. Unsupported combinations or missing bounds still use the scene reset. The animation checks are correctness fixtures, with no claim of a speedup for full animated frames.

## Why the remaining BVH work is expensive

These are means over five consecutive small translations on Emerald Square day at 1920×1080, eight layers, RTX 3070. The test used diffuse shading, 65,536 jobs, seed 42 and 72 warm-up frames. The classifier can issue several scene queries for a point because it peels surfaces up to the target and can retry an ambiguous endpoint. A separate instrumented traversal counted scene calls, node visits in both hierarchies and leaf triangle tests. Those counters were absent from timed kernels.

| Selection          | Points traced | Scene calls | Nodes visited | Triangle tests | Tests per point |
| ------------------ | ------------: | ----------: | ------------: | -------------: | --------------: |
| All                |       3.045 M |     4.760 M |      512.22 M |       136.89 M |            45.0 |
| Clearance fallback |       2.058 M |     3.773 M |      451.17 M |       132.38 M |            64.3 |
| Tile fallback      |       2.759 M |     4.475 M |      501.33 M |       136.00 M |            49.3 |

The clearance rule removed 987,079 points and exactly as many scene calls per frame. Those points cost only 4.6 triangle tests each on average. The remaining set retained 96.7% of all triangle tests. For the tile rule that fraction was 99.35%. Summing the maximum node count per consecutive 32 indices gives a rough measure of the long-running lanes. That sum fell by 7.2% for clearance and rose by 0.9% for tiles relative to the original order. This estimates the impact of long lanes. The benchmark did not collect hardware divergence counters.

### Matched fallback dispatches

Each cell below is the GPU time in ms for traversal alone. The original full-list oracle averaged **168.98 ms**. The columns are alternative ways to trace the same surviving set. They should never be added. Every version was checked against the oracle.

| Selection          | Repacked indices | Repacked handles | Original order with mask | Workgroup-packed handles |
| ------------------ | ---------------: | ---------------: | -----------------------: | -----------------------: |
| All                |           188.68 |           180.80 |                   191.85 |                   177.01 |
| Clearance fallback |           169.83 |           171.38 |                   184.12 |                   176.91 |
| Tile fallback      |           183.64 |           186.69 |                   173.71 |                   176.87 |

Removing one dependent read or preserving the order inside each 64-thread group did not consistently help. The experimental filters also took 9–11 ms before charging any proof construction. The exact layout ranking varies by frame, and the variants run in a fixed order within each method. The structural result is clearer than small timing differences. Neither filter removes enough expensive work to justify adding it to translation.

[Raw fallback rows](fallback.csv) include the initial frame, five translations and three combined movements. The oracle time repeats for each method on that frame.

## Production classifier paired with exact compacted traversal

Emerald Square day, RTX 3070, 1920×1080, eight layers, all 30 projections, scale 0.75, scene preset with directional diffuse samples, 65,536 jobs and seed 42. After 72 warm-up frames the benchmark compares the old compacted traversal and the new classifier on identical points within each of 32 frames. Column totals below are **classification only**, in GPU ms. The control and production paths are alternative executions. Within each path add packing and tracing once. The four HDR capture frames perform an extra production classification, so they count toward accuracy only.

| Motion                                   | Timed frames | Control pack | Control trace | Control total | Reuse pack | Reuse trace | Reuse total |
| ---------------------------------------- | -----------: | -----------: | ------------: | ------------: | ---------: | ----------: | ----------: |
| Stationary                               |            7 |         1.13 |        152.27 |        153.40 |       1.53 |       0.004 |        1.53 |
| Rotation                                 |            7 |         1.37 |        184.79 |        186.16 |       4.77 |        4.27 |        9.04 |
| FOV changes                              |            2 |         1.21 |        135.94 |        137.15 |       1.99 |        7.12 |        9.11 |
| Stationary between and after FOV changes |            5 |         1.26 |        131.79 |        133.06 |       2.06 |       0.004 |        2.06 |
| Translation and rotation                 |            7 |         1.46 |        169.80 |        171.26 |       1.78 |      167.36 |      169.14 |

The migration setup containing the shared near check averaged 0.015 ms on rotation frames, outside the table. Small differences on translation are within frame variation. These classification timings exclude camera migration, lighting, presentation, comparison and readback. They also exclude shader compilation. The first actual FOV edit still took about 56 seconds of wall time in the instrumented browser with its extra shader variants. Preserving the cache does not prevent projection shader preparation.

All 93,441,491 in-view classifications agreed, including hidden points and all eight layers. The 8 stationary frames required no fallback queries. Rotation traced 2,760 of 25,219,468. Zooming in traced zero and zooming back out traced 140,988. All 24,040,291 queries in the final translation segment used the original traversal. In four matched HDR captures, no additional holes were observed and maximum normalized RMSE was 5.83 × 10⁻⁹ or less, comparable to replaying the control. This measures a particular trajectory. The separate GPU fixtures exercise scene invalidation and relighting.

[Frame-level comparisons](integrated-reuse.csv) include raw GPU times, list sizes, disagreement counts and HDR metrics.

### Reproduction

Run the following sequentially from the repository root with local Emerald assets and hardware WebGPU timestamps available.

```powershell
node scripts/benchmark-reuse.mjs --fallback
node scripts/benchmark-coverage.mjs --reuse
node scripts/report-fallback.mjs
node_modules/.bin/vitest.cmd run tests/incrementalCacheClassification.spec.ts tests/animationInvalidation.spec.ts tests/animation.spec.ts tests/settings.spec.ts tests/visibilityReuseGPU.spec.ts tests/visibilityReuse.spec.ts tests/cacheCellSignature.spec.ts
```

The two runs write JSON into `.cache/fallback-emerald-day` and `.cache/coverage-reuse`. The reporting script emits both CSV files and rejects missing data or visibility disagreements.
