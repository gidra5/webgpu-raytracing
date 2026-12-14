# Coverage classification investigation

**The critical distinction is whether the camera eye translates.** On Emerald Square the integrated classifier almost eliminates retained-point tracing when the eye stays fixed. With translation we still trace millions of points, often traversing the scene several times for one point. Our safe translation shortcuts mostly skipped the cheap queries.

## What the work buys us

A point stored on the back view, an auxiliary plane or a deeper peel can contribute to the primary camera. **Migration** decides who owns that point under the current cache quotas. **Classification** projects the surviving point into the display and assigns its camera pixel and ordered layer, or records that it has no display assignment. A hidden result does not by itself evict the point. **Scheduling** uses counts to identify coverage deficits. **Presentation** builds lists from the classified destinations, then gathers and shades the output. The 65,536-job budget limits new sampling work. It does not cap the number of retained points examined.

The reference for a classification is the renderer's existing BVH decision at the point's subpixel ray. A surface in the same raster cell can be in front of the point, beside the ray, or behind a cutout. Knowing the target triangle can prove that the ray hits it, but other triangles can lie in front. A front-only occlusion query also cannot tell us whether a sample belongs on layer 1, 2 or 7.

## Current integrated measurements

Emerald Square day, RTX 3070, 1920 x 1080, 8 layers, 30 projections, 0.75 layer scale, scene preset, seed 42, 65,536 jobs per frame after 72 warm-up frames. All timings are mean GPU ms unless marked otherwise. The old [1440p geometry study](../README.md) measured 19.50 ms geometry and 222.02 ms coverage in a different configuration before this work. Do not use it as the 1080p control.

### Retained points on identical inputs

Each row is a choice between **control total** and **current total**. In each alternative the total is the first pass plus the trace pass. The current first pass includes projecting the point, testing reuse, publishing accepted results and packing the rest.

| Motion | Frames | Control pack | Control trace | Control total | Current first pass | Current trace | Current total |
|---|---:|---:|---:|---:|---:|---:|---:|
| Stationary | 7 | 1.13 | 152.27 | 153.40 | 1.53 | 0.004 | **1.53** |
| Rotation at a fixed eye | 7 | 1.37 | 184.79 | 186.16 | 4.77 | 4.27 | **9.04** |
| FOV changes | 2 | 1.21 | 135.94 | 137.15 | 1.99 | 7.12 | **9.11** |
| Stationary around zoom | 5 | 1.26 | 131.79 | 133.06 | 2.06 | 0.004 | **2.06** |
| Translation plus rotation | 7 | 1.46 | 169.80 | 171.26 | 1.78 | 167.36 | **169.14** |

The control already uses compacted BVH traversal. A migration setup pass containing the shared near-plane check averaged another 0.015 ms for rotation. We did not separately timestamp the arithmetic inside the first pass. The zoom test has only two timed changes. Its first projection edit took about 56 seconds of wall time preparing shaders in the instrumented browser. GPU timestamps exclude that delay.

Across 32 frames, including four additional frames used for HDR comparisons, all **93,441,491** decisions agreed with the control. The four images had no additional holes and maximum normalized RMSE of 5.83e-9. Stationary frames sent zero retained points to traversal. Rotation sent 2,760 of 25,219,468. Zoom in sent zero and zoom out sent 140,988. Translation sent all 24,040,291. The 2.12 ms translation difference is too small to call a reliable gain. [Frame data](integrated-reuse.csv) and [validation details](integrated.md).

### Complete renderer

The following **fresh runs** used the application path with no experimental comparison or replay passes inside the timed frames. Keep First and directional diffuse sampling were active. The standard cycle alternates eight stationary frames with eight moving frames twice, moving out and then back. A second run holds camera position fixed and follows the same rotations. Still and mixed motion come from the standard run, rotation from the second. Each column averages 16 frames. Different motions naturally produce different cache populations. GPU utilization varied before the runs, so small differences between runs are inconclusive.

| Per-frame GPU work | Still | Rotate only | Translate + rotate |
|---|---:|---:|---:|
| Geometry culling, compaction and ranges | 0.000 | 0.540 | 0.546 |
| Geometry collection | 0.000 | 10.625 | 10.539 |
| Geometry stack resolve | 0.000 | 2.191 | 2.236 |
| Cache initialization, cell allocation, static copy and migration setup | 3.970 | 4.996 | 5.187 |
| Migration owner selection | 0.000 | 23.937 | 29.405 |
| Offer allocation, including fresh rounds | 0.821 | 5.219 | 5.247 |
| Migration scatter, gather, count rebuild and reclaim | 0.065 | 14.601 | 15.175 |
| **Retained projection, reuse and packing** | 2.248 | 5.352 | 1.881 |
| **Retained BVH dispatch** | 0.004 | 4.761 | 204.434 |
| Priority reduction and scheduling | 1.721 | 1.810 | 1.933 |
| Sampling jobs | 21.564 | 30.693 | 29.749 |
| Fresh selection, scatter and admission | 20.408 | 16.025 | 16.675 |
| **Fresh classification** | 7.031 | 4.320 | 4.605 |
| Fresh accumulation | 1.151 | 1.814 | 1.976 |
| Presentation scans, offsets and scatter | 2.056 | 2.115 | 2.240 |
| Composition and remaining render pass | 4.708 | 4.989 | 5.013 |
| **Sum of timed passes** | 65.747 | 133.989 | 336.839 |
| Time between timed passes | 1.504 | 2.862 | 2.908 |
| **GPU frame span** | 67.251 | 136.851 | 339.748 |
| **Sustained wall ms/frame, separate loop** | 70.36 | 159.39 | 408.47 |

Retained classification alone cost **2.25 / 10.11 / 206.31 ms**. With fresh classification the totals were **9.28 / 14.43 / 210.92 ms**. Only the three bold classifier rows count toward these totals. During mixed motion, retained tracing alone accounted for 60% of the frame span. The 16 trace times ranged from 186.98 to 257.54 ms. Rotation took 3.76 to 6.25 ms of tracing, but still incurred migration and geometry construction.

The earlier 169.14 ms mixed-motion classifier above is a paired result on one translation segment after rotation and zoom. The 206.31 ms here is the absolute cost on a different out-and-back trajectory without validators. These are measurements of the same type of work under different conditions. Only compare control and reuse speedups within the paired test.

The frame span measures the first through last GPU timestamps. Wall time uses separate 16-frame loops including queue drain, equivalent to **14.2 / 6.3 / 2.45 FPS**. Both runs ended with 4,700,781,232 tracked GPU bytes and reported no errors. Offer allocation combines 16 migration and four fresh rounds on moving frames. Raw data for [standard motion](current-stages.csv) and [rotation only](current-rotation-stages.csv) separates individual pass labels.

## How the current path works

1. After migration, [rayClassify](../../../src/secondaryCache.ts) clears display counts. In [rescueCompactCoverage](../../../src/shaders/secondaryCache.ts), one invocation visits an owning cell and projects its retained records. Invalid or offscreen records lose their proofs.
2. [coverageReuse](../../../src/visibilityReuse.ts) checks an existing word per point. Two bits still belong to the allocator, one bit means valid, five encode the layer including hidden, and 24 store a frame stamp. A new occupant or changed point cannot inherit the old proof. Keeping the old layer still requires recomputing the pixel. Accepted hits write a destination and increment a count. Reused hidden points skip both.
3. For a previous-frame proof, the pinhole eye must be identical at GPU float precision, the projection and revisions compatible and the frames consecutive. Rotation can change where the near and far planes cut a ray. We check the entire endpoint tolerance band. One BVH bounds check for an empty cube around the eye can certify the changing near segment for all layers together. An inconclusive cube still allows a front hit when clipping only removes an empty prefix. Translation invalidates previous-frame proofs. Later batches in that same frame can reuse a current proof.
4. Uncertain points append a 32-bit handle to existing admission scratch. The GPU supplies the indirect dispatch size with a 12-byte copy. [rescueTraceCoverage](../../../src/shaders/secondaryCache.ts) traces only that list and saves the results. There is no CPU count readback, separate history-save dispatch or dedicated per-point allocation. An empty trace dispatch still has a small timing cost.
5. [visibleSampleLayerGeometry](../../../src/shaders/sampleResolve.ts) checks sidedness and searches closest hits up to the configured layer limit, including alpha acceptance. A known endpoint narrows the far bound. A miss or ambiguous endpoint retries with the original camera range. Each preceding surface advances the minimum by 0.00001. Triangle, instance and position must match. A single listed point can therefore require several scene calls.
6. After jobs and admission, Keep First can classify just newly added points. Replacing policies may need to rebuild counts and destinations. This is why a stationary frame can show zero **retained** traces and still spend time classifying fresh points.

This path applies to eligible shared diffuse caches. Physical optical records, legacy GI and diagnostic configurations have other paths. Animation has additional restrictions described below. The timing results do not establish performance for those paths.

## How we got here

### First isolate the cost

The initial Emerald ablation ran alternative kernels over the same inputs. Each number includes the cell walk and writes. These are separate answers to the same query, so the rows do not add up.

| Initial probe | Still | Translation plus rotation | Limitation |
|---|---:|---:|---|
| Assign every eligible point to the front | 1.52 | 1.93 | Lower-bound probe only |
| Match the front raster identity | 1.58 | 1.91 | Discard misses |
| BVH limited to one peel | 87.15 | 99.12 | Cannot assign deeper points |
| Accept center identity, run full BVH inline otherwise | 207.54 | 264.18 | False accepts, sparse tracing lanes |
| Original inline multilayer BVH | 243.32 | 287.82 | Exact control |

The difference between one and eight allowed peels made repeated closest-hit traversal a suspect early on. Subtracting these timings does not give the marginal cost of a single peel. Different kernels have different execution behavior.

The same diagnostic run separated **migration** into 16 rounds. Owner selection, offer allocation, scatter and gather cost 24.71, 8.29, 3.62 and 1.38 ms **by round** for the first four, then 6.59 ms for rounds 5-16 combined, 44.59 ms total. Within round one those four steps cost 14.25, 1.56, 3.67 and 5.23 ms respectively. Eliminating every late round would still leave most of the moving-frame cost. [Recorded probes and migration passes](initial-probes.csv).

### First exact win, compact the queries

The old invocation both walked a cache cell and traced its points. Empty cells and different point counts left the expensive part sparsely populated. The new first pass flattens eligible handles. The second pass starts one invocation per point. This experiment measures both the packing and the change in shader structure.

| Same-point comparison | Inline | Pack | Packed trace | Packed total | Reduction |
|---|---:|---:|---:|---:|---:|
| Stationary | 228.33 | 1.34 | 174.14 | 175.47 | 23.1% |
| Translation plus rotation | 290.19 | 1.59 | 192.33 | 193.92 | 33.2% |

All 107,865,571 decisions agreed. Independent renderer runs before adding temporal reuse measured frame spans of 291.63 to 241.36 ms still and 443.45 to 356.01 ms moving. See [same-point accuracy](production-rates.csv) and [whole frames](production-frames.csv). Subsequent paired tests used the packed path as the control. The savings from these separate experiments cannot be added.

### Raster shortcuts, with and without fallback

The [full sweep](README.md#main-sweep) contains every tested rule. Here are the key tradeoffs. Front FP is the percentage of BVH non-front points promoted to front. Front FN is the percentage of BVH front points missed. Correct layer recall counts exact layer matches among BVH-assigned points. The four paired image captures compare normalized linear RGB RMSE with identical samples and fresh composition. These errors measure immediate presentation, excluding the long-term effects of changing scheduling.

| Local rule, discard unresolved points | Moving ms | Front FP | Front FN | Correct layer recall | Mean HDR error |
|---|---:|---:|---:|---:|---:|
| Center triangle and instance | 2.01 | 5.18% | 20.93% | 59.47% | 19.88% |
| Also accept coplanar faces on that instance | 2.14 | 5.28% | 18.41% | 61.37% | 15.90% |
| Also accept compatible planes across instances | 2.34 | 5.28% | 18.38% | 61.39% | 15.86% |
| Also accept neighboring identity | 2.60 | 19.34% | 6.15% | 70.59% | 11.24% |
| Center and four axial neighbors agree | 1.92 | 0.061% | 58.55% | 31.18% | 41.11% |
| Triangle majority | 2.04 | 1.39% | 38.22% | 46.47% | 27.11% |
| Object majority | 2.08 | 35.91% | 13.48% | 65.08% | 13.93% |
| Triangle majority plus actual target and blocker intersections | 2.47 | 0.30% | 38.22% | 46.46% | 26.98% |
| Broad neighbors plus target and blocker intersections | 4.17 | 2.23% | 6.18% | 70.57% | 9.31% |
| First matching ID in scaled layers | 3.27 | 5.18% | 20.93% | 72.20% | 19.88% |
| Count distinct nearer hits across layers | 6.25 | 11.28% | 17.40% | 72.23% | 19.65% |
| Count across 3 x 3 neighbors on every layer | 39.32 | 2.84% | 4.97% | 91.12% | 11.38% |

A separate [edge audit](edge-matrix.csv) divided points by whether the four axial neighbors had the same front identity as the center. The simple ID rule had 6.25% FP and 35.53% FN near identity changes, versus 0.333% FP and 0.322% FN inside uniform regions. Even the uniform interiors had 17,184 false accepts across that run. Thin occluders can fall between raster centers.

The next test sent unresolved points to a **separate indirect BVH pass**. In the table, local + trace = total, within rounding. Times and trace fractions are for movement. Accuracy includes still and moving frames. [Raw timing breakdown](guards-rates.csv) and [image metrics](guards-images.csv).

| Hybrid | Local + pack | Trace | Total | Sent to BVH | Correct layer recall | Mean HDR error |
|---|---:|---:|---:|---:|---:|---:|
| Exact, send all | 1.90 | 198.34 | 200.24 | 100% | 100% | <0.001% |
| Center ID | 2.20 | 173.50 | 175.70 | 40.54% | 98.66% | 3.24% |
| Uniform cross and target test | 2.25 | 204.28 | 206.53 | 69.08% | 99.987% | 0.47% |
| Verified triangle majority | 2.65 | 198.80 | 201.45 | 54.04% | 99.92% | 1.31% |
| Verified plane majority | 4.22 | 201.64 | 205.86 | 50.67% | 99.91% | 1.41% |
| Verified center | 2.92 | 188.26 | 191.18 | 41.53% | 99.73% | 1.70% |
| Verified wide neighborhood | 5.48 | 166.97 | 172.45 | 30.77% | 99.42% | 2.75% |
| First ID across layers | 3.40 | 107.19 | 110.59 | 21.74% | 91.46% | 6.83% |
| Neighborhood depth rank | 39.64 | 47.77 | **87.41** | 6.64% | 96.31% | 3.22% |
| Same rank with plane prefilter | 44.83 | 51.59 | 96.41 | 6.64% | 96.31% | 3.22% |

Only the uniform-cross shortcut stayed below 1% HDR error in every capture. It incurred 14,036 false front accepts and was slower than exact compaction. The fastest hybrid promoted 793,187 points to front incorrectly, missed four front points and made many additional deeper-layer mistakes. Checking the plane before intersecting a candidate cost more and gave the same decisions. Confirming the target alone did very little. Testing nearby competitors helped with blockers represented in the G-buffer.

We also isolated **inline versus compacted fallback**. For the same broad verified rule, moving time fell from 255.09 to 170.03 ms. For the multilayer rank rule with plane prefilter it fell from 212.45 to 89.33 ms. Their confusion matrices were identical between dispatch styles. These figures come from the first sweep, so use that sweep's control when comparing them.

## Reusing a previous decision

The early stationary prototype averaged 13.52 ms after priming versus 231.94 ms on the same frames. The next replay asked whether the same result could be reused on a changed view. The current implementation then folded the successful checks into ordinary compaction.

### Experimental replay costs

Each row compares **trace all** against **reuse total** on the same prepacked list. Only the components to the right of trace all are added together. Setup, construction, filtering and history save were separate benchmark passes. The previous frame's clearance build is charged to the frame using it. Totals use unrounded values. [All stages and controls](emerald-day-summary.csv).

| Trial | Reused | Trace all | Setup | Tiles | Clearance | Filter | Trace remaining | Save | Reuse total |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Still | 99.1% | 162.98 | 0.013 | 0.00 | 0.00 | 7.94 | 11.75 | 5.78 | 25.48 |
| Pinhole zoom | 82.3% | 142.69 | 0.013 | 0.00 | 0.00 | 7.82 | 26.67 | 5.90 | 40.40 |
| Rotate, front only | 28.0% | 181.11 | 0.013 | 0.00 | 0.00 | 9.51 | 170.10 | 6.73 | 186.35 |
| Rotate, per-ray near test | 78.4% | 181.11 | 0.013 | 0.00 | 0.00 | 9.64 | 44.22 | 6.73 | 60.61 |
| Rotate, combined | 80.4% | 181.11 | 0.013 | 0.47 | 18.76 | 9.65 | 39.56 | 6.73 | 75.19 |
| Rotate, shared near test | 78.4% | 181.11 | 0.013 | 0.00 | 0.00 | 9.46 | 41.95 | 6.73 | 58.16 |
| Translate, repack only | 0.0% | 175.70 | 0.012 | 0.00 | 0.00 | 9.32 | 182.72 | 6.29 | 198.34 |
| Translate, clearance | 32.3% | 175.70 | 0.012 | 0.00 | 18.78 | 9.70 | 186.54 | 6.29 | 221.33 |
| Translate, tiles | 9.3% | 175.70 | 0.012 | 0.56 | 0.00 | 9.52 | 208.56 | 6.29 | 224.94 |
| Translate, both | 32.5% | 175.70 | 0.012 | 0.56 | 18.78 | 9.28 | 185.78 | 6.29 | 220.70 |
| Translate and rotate, both | 17.8% | 197.86 | 0.013 | 0.48 | 15.45 | 10.28 | 200.07 | 6.86 | 233.16 |
| Distant blocker | 74.8% | 215.06 | 0.006 | 0.00 | 0.00 | 10.15 | 84.98 | 6.84 | 101.98 |
| Moving blocker | 78.8% | 239.30 | 0.006 | 0.00 | 0.00 | 10.51 | 78.59 | 7.03 | 96.13 |
| Moving blocker plus depth test | 79.6% | 239.30 | 0.006 | 0.00 | 0.00 | 10.46 | 80.40 | 7.03 | 97.89 |
| Resizing blocker | 81.7% | 227.43 | 0.007 | 0.00 | 0.00 | 10.61 | 68.59 | 7.12 | 86.33 |
| Disappearing blocker | 76.3% | 216.54 | 0.006 | 0.00 | 0.00 | 10.56 | 69.75 | 7.18 | 87.50 |
| Appearing blocker | 64.7% | 263.61 | 0.005 | 0.00 | 0.00 | 11.12 | 151.58 | 7.10 | 169.80 |
| Light only | 99.4% | 266.13 | 0.006 | 0.00 | 0.00 | 11.10 | 13.00 | 7.36 | 31.46 |
| Near clip stress | 24.4% | 253.41 | 0.007 | 0.00 | 0.00 | 11.07 | 242.56 | 7.30 | 260.94 |
| Camera and blocker motion | 24.5% | 265.83 | 0.006 | 0.48 | 16.91 | 12.16 | 267.66 | 8.39 | 305.60 |

- **Stationary, rotation and pinhole zoom.** All-layer reuse, including hidden results, was much better than front-only reuse. The prototype checked the changing near segment per point or proved many segments empty with one shared check. The latter is in the renderer. The replay saved a separate history array before admission and required older points. Current code stamps freshly classified admissions too. Camera paths also differ. The 58.16 ms replay and 9.04 ms integrated rotation timings cannot be subtracted to isolate a single optimization.
- **Translation clearance.** Expand bounds around a previous front segment, excluding its target. If the tube is clear, a small eye displacement can keep the ray clear. The build itself involved another hierarchy walk.
- **Conservative G-buffer.** Propose the center triangle of a 4 x 4 tile, then prove a volume clear of other geometry using the scene hierarchy. Reuse requires that the sample lies in that volume, has the certified identity and passes a current-ray intersection, position, side and alpha check. This accounts for blockers missed by rasterization. A cheap tile build was possible, but too few expensive points qualified.
- **Scene motion.** In replay an analytic blocker moved, deformed, appeared or disappeared. Checking both its old and new bounds allowed safe reuse. Depth-aware bounds rescued some additional points but usually cost more overall. We also tested simultaneous eye and panel motion, lighting-only edits and clipping changes. In [Reference at 512 x 384](reference-summary.csv), even 81.4% reuse with clearance cost 2.99 ms against 0.74 ms tracing all. The separate replay infrastructure was expensive for a simple scene.

In the guarded replays, 204,937,561 reused decisions across both scenes and multiple rules agreed with the oracle. **Errors came from deliberately unsafe controls.** Blindly trusting the old answer across small translations gave 149,794 wrong results. Trusting matching face and instance gave 114,639. Invalidating only a moving panel's new bounds gave 1,531,911 errors including 1,117,880 missed front points. A blocker can uncover its old footprint.

For actual animated glTF scenes, [scene preparation](../../../src/scene/gltf.ts) and the shader now use separate previous and current world bounds of changed instances, including deforming meshes. Moved endpoints are discarded. An overlapping segment bounding box invalidates the visibility proof. Light changes invalidate RGB. Eligible undirected diffuse caches can offer unlit positions for one frame of rediscovery. Unrefreshed positions expire and cannot contribute stale lighting. Unsupported GI, derivative, fill or directional configurations retain reset behavior. Real geometry fixtures tested refits, deformations, alpha and shading changes. The panel timings are **simulation results**, with no full animated-frame timing claim.

### Why tracing fewer points did so little

A follow-up measured five small translations with diagnostics disabled for timed kernels. The separate counting run measured work for the same selections.

| Selection | Points | Scene calls | Node visits | Triangle tests | Tests per traced point |
|---|---:|---:|---:|---:|---:|
| All | 3.045 M | 4.760 M | 512.22 M | 136.89 M | 45.0 |
| After clearance | 2.058 M | 3.773 M | 451.17 M | 132.38 M | 64.3 |
| After tiles | 2.759 M | 4.475 M | 501.33 M | 136.00 M | 49.3 |

Clearance removed 32.4% of queries, 11.9% of node visits and **3.3% of triangle tests**. Each skipped point averaged just 4.6 tests. Tiles saved 0.65% of triangle tests. A proxy for long-running lanes, the sum of maximum node counts in consecutive groups of 32, fell 7.2% with clearance and rose 0.9% with tiles. This is a workload proxy. We have no direct GPU divergence counter here.

To isolate ordering and indirection we retraced each residual set four ways. The original direct full list averaged **168.98 ms**. Each cell below is an alternative traversal alone. No proof construction or filtering is included.

| Selection | Repacked indices | Repacked handles | Keep original order, mask | Pack handles per workgroup |
|---|---:|---:|---:|---:|
| All | 188.68 | 180.80 | 191.85 | 177.01 |
| Clearance residual | 169.83 | 171.38 | 184.12 | 176.91 |
| Tile residual | 183.64 | 186.69 | 173.71 | 176.87 |

The extra dependent read and global append order were plausible contributors. Removing either did not consistently fix the slowdown. The cheapest clearance residual alone was about as costly as the original list before paying for the proof. Results support targeting expensive points and repeated peels. They do not isolate the costs of alpha accesses, cache misses or individual BVH levels. [Raw fallback timings](fallback.csv).

## Earlier related work

The [historical profiling notes](../../profiling.md#raster-visibility-confidence-pilot) cover earlier paths with different scenes, layer counts and budgets. These help identify ideas already tried, but their timings must stay separate from the current Emerald measurements.

- **Known endpoint.** The finite far bound with recovery is in the classifier. A frozen Bistro check of 2,337,914 allocated points agreed with original-range classification. In the last four recorded passes the original ranged from 51.67 to 53.54 ms and the bounded version from 47.30 to 47.51 ms. The earlier, more restricted front-only rotation reuse reduced two zero-budget Bistro pan tests from 37.91 / 38.40 to 32.09 / 31.76 ms wall time.
- **Raster confidence.** On an older Bistro snapshot of 2,034,208 points the exact classifier plus presenter cost 20.86 ms. Center identity, four-center agreement and 3 x 3 agreement cost 17.77, 24.25 and 26.18 ms. They changed 3,645, 332 and 117 image pixels respectively. All observed false accepts in that capture targeted double-sided surfaces.
- **Directly intersect target, then any-hit for blockers.** Exact on that one-peel snapshot, about 33.8 ms versus 27-31 ms with the normal query. This does not answer multilayer rank.
- **Rasterize blockers against exact sample positions.** An unrestricted diagnostic draw hit the driver limit. Bounding the fragment loop to 32 on a snapshot with a verified maximum of 23 references per pixel made it finish. The draw alone took 31.01 ms across 1,916,502 triangles before building point lists, target confirmation and ambiguous fallback. Existing integrated visibility was around 20-25 ms. End-to-end parity was never established.
- **Early tapered clearance cones.** Local 4,096-point pilots tested eye perturbations in six axial directions. More permissive clipping made many points appear safe, but the edge-cone run still had 40 failed perturbed rays on 19 points, 38 involving the target face. This diagnostic used offset endpoints. Its failures cannot be counted as errors of the later guarded classification algorithm. [Pilot counts and timings](clearance-pilots.csv).
- **Viewport-only assembly.** An older [composition experiment](../../profiling.md) reduced the gather cost for fewer outputs while global classification continued processing all layers. It did not test deferring deep classification itself.

## Work still open

### Follow-ups to actual experiments

1. **Explain expensive rays by result.** We know aggregate node, triangle and scene-call counts. We have yet to time the first hit, subsequent peels, finite-bound recovery and alpha rejection separately for front, deeper and hidden points. First capture a frozen population, count each category, then time uninstrumented replays. Separate cheap and expensive rays using measured work to establish an upper bound before designing a predictor.
2. **Check which consumers actually need rank.** The [camera deficit calculation](../../../src/rays/cache.ts) reads front coverage, whereas [presentation](../../../src/shaders/cachePresentation.ts) can assemble every configured output. Other paths use destinations for decisions such as [eviction protection](../../../src/rays/pressure.ts). We only timed the one-peel lower bound and fewer composition outputs. We have not established whether delayed deeper classification can preserve the requested outputs, retention and scheduling.
3. **Validate animation end to end.** Run real animated assets with lighting, simultaneous camera translation and deformation. Count discarded endpoints, invalidated proofs, refreshed positions and stale holes. Compare with a reset and a full BVH control. The current synthetic panel, real GPU fixtures and scoped glTF integration answer different parts of this question.
4. **Test long-term feedback if revisiting shortcuts.** The image comparisons restored reference decisions before scheduling. Measure matched-seed trajectories with the alternative actually feeding the scheduler. Include zero-admission segments, canonical survival and error on return. Less than 1% immediate RMSE does not guarantee stable accumulation.
5. **Separate zoom setup from steady GPU work.** Profile the first FOV edit without the comparison variants, identify which pipeline keys changed and measure repeat edits. The observed preparation delay is outside the GPU numbers.
6. **Check generalization.** Repeat the integrated path for other cache populations, layer counts, replacement policies, 1440p, Bistro and smaller scenes. Verify the cost of guarding reuse where full traversal is already cheap. The figures here are specific to the measured preset.

### New experiments worth prioritizing

| Priority | Experiment | How to judge it |
|---|---|---|
| 1 | **One ordered multi-hit traversal** to the known endpoint. Keep the nearest eligible depths in a small local set instead of restarting the hierarchy for every peel. | Compare against repeated closest hits, including alpha, coincident triangles, the peel epsilon and overflow. Measure register pressure and fallback. Exact ties and separation may require retrying with the baseline. |
| 2 | **Compact only continuation rays** after the first traversal. Compare with bucketing by prior rank, display tile or predicted cost before tracing. | The earlier repack test preserved or changed append order without deliberate spatial or difficulty sorting. Include the cost of bucketing, extra state and all dispatches. |
| 3 | **Use the G-buffer to predict hard blockers.** Intersect a short list of likely occluders from the new pixel or the preceding ray. A verified closer hit can exclude the front. It cannot certify the exact deeper rank by itself. | For front-only demand, count early exits. For full rank, use tentative hits to guide bounded traversal with a fallback for missing or ambiguous intersections. Measure work skipped in triangle tests, not just points. |
| 4 | **Classify newly admitted points from trustworthy source data.** A primary job may already have produced the required camera hit. Preserve that fact only when pose, sampling ray, clipping, layer and stored position agree. | Isolate the 7.03 ms stationary fresh-classification pass. Do not assume secondary hits or reconstructed points have the same proof. |
| 5 | **Reduce migration and stationary bookkeeping.** Test an active-round cutoff based on whether any offers remain, dirty counts for unchanged cells, and separate changed-instance bounds for dispersed movers. | Compare point ownership, counts, image and lifetime. Empty rounds can be skipped exactly. A hard round cap can lose samples. |

The strongest next step for translation is the category replay followed by the one-traversal and continuation experiments. For rotation, migration owner selection and offer processing already cost much more than visibility. For stationary rendering, sampling jobs and fresh admission dominate. Optimizing the same stage for all three motions would miss those differences.

## Reproduction and data

Use the [classifier commands](README.md#method), [reuse replay](reuse.md#reproduction) and [integrated fallback commands](integrated.md#reproduction) separately. For the current full-frame profile use the following PowerShell commands at the repository root with the Emerald assets available. The separate output directory preserves the historical control. The second run uses a temporary benchmark-only Vite transform to remove translation from the same trajectory. The transform affects neither renderer code nor shader variants.

```powershell
$env:RASTER_WIDTHS='1920'
$env:RASTER_LOCAL='0'
$env:PEEL_LAYERS='8'
$env:RASTER_SCENE='emerald-day'
$env:STACK_REPLAY='1'
$env:STACK_TIMING='1'
$env:STACK_APPLICATION='1'
$env:STACK_WARM='72'
$env:STACK_CYCLE='1'
$env:STACK_SCALE='0.75'
$env:BIN_MODES='baseline,A1'
$env:BIN_VARIANTS='compactStack1'
$env:RASTER_PORT='3193'
$env:RASTER_OUTPUT='.cache/coverage-current'
node scripts/benchmark-raster-batches.mjs

$env:RASTER_OUTPUT='.cache/coverage-current-rotation'
@'
const fs = require('node:fs')
const source = fs.readFileSync('scripts/benchmark-raster-batches.mjs','utf8')
const plugin = `{name:'only-rotation', enforce:'pre', transform(s,id) {
  if(id.endsWith('/scripts/support/stack-frames.ts')) {
    if(!s.includes('camera.position[0] + dx')) throw Error('Missing motion')
    return s.replace('camera.position[0] + dx','camera.position[0]')
  }
}}`
fs.writeFileSync('.cache/current-rotation.mjs',source
  .replaceAll("'./support/","'../scripts/support/")
  .replace('plugins: [','plugins: ['+plugin+','))
'@ | node
node .cache/current-rotation.mjs
```

For each results.json use `results[0].frames` grouped by `moving`. Each `stages[name].gpuMs` already sums all dispatches of that name for a frame. Treat absent labels as zero. Take throughput from `results[0].throughput`. Timings are not corrected for system activity.
