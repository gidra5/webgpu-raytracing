# Adaptive depth binning experiment

> See the [current renderer architecture](architecture.md) for active settings and frame order. This page includes earlier experiments and configuration names.

For the scaled Stack layout, new measurements and retention comparisons, see [Multilayer geometry experiments](stack-lab/README.md).

The interactive renderer uses the smaller fragment stack across all enabled views and projection planes. Single-layer maps use ordinary hardware rasterization without stack storage. Sequential peeling now lives only in the benchmark tools as an independent reference in `scripts/support/sequential-reference.ts`. The benchmark server can inject it into a full frame for image comparisons.

## Single-pass fragment stacks on Emerald Square

The production stack keeps the Fine chunk filter and submits each surviving chunk once per projection. The hardware depth buffer still selects the exact first surface. Every eligible fragment reserves an independent slot containing the depth bits and a chunk-instance/triangle token. Compute sorts the nearest distinct depths, breaks equal-depth ties by the smaller token, reconstructs normals from the original geometry and applies the existing separation test. There is no history prediction, refinement draw or attribute replay. Stationary geometry still reuses its maps.

- `compactStack1` reserves K eight-byte hits per pixel and shares seven extra twelve-byte linked hits per pixel on average.
- `compactWide1` reserves 2K hits and shares five extras per pixel on average. More inline storage reduces allocator contention and linked reads.
- Both reuse scratch across projection atlases. The sort retains K + 4 depths beyond the front threshold. The dedicated Forward auxiliary atlas additionally searches the original hits when separation exhausts that prefix. The main and packed atlases can lose deeper hits beyond the prefix. Depth ties based on interpolated surface depth can also differ from hardware depth ordering.
- Storage is bounded. If a pool stripe fills, additional hits for that stripe can be lost. The CSV reports occupied pixels, pixels needing links, extra fragments requested and pixels truncated by the pool in the separate inspection sweep. A zero truncation count does not guarantee exact deeper layers. With visibility diagnostics enabled, each hit also carries a 64-byte local model. Resolve keeps it paired with the winning fragment. If a binding would exceed the device limit, the renderer processes scissored strips with the original viewport. Devices without indirect first-instance support draw the chunks directly.

### 2560×1440 results

RTX 3070, Chrome on Windows, 30 projections, eight layers, secondary depth 128, 64 triangles per chunk, visibility diagnostics off. These are GPU geometry-build timings over three eight-step sweeps (24 moving frames), excluding warm-up, cold and stationary frames. Each sweep translates by 0.2 units and yaws by 0.04 radians. P95 uses nearest rank. Memory is incremental GPU allocation above the ordinary geometry maps. Triangle slots and recall are measured at the shared final pose.

| Method | Median ms | P95 ms | Extra MiB | Submitted slots | Deeper recall |
| --- | ---: | ---: | ---: | ---: | ---: |
| Sequential | 81.40 | 87.03 | 0 | 163.57 M | reference |
| Fine, three rounds | 86.35 | 94.31 | 423.82 | 87.69 M | 99.42% |
| Stack | 28.69 | 29.19 | 548.53 | 22.59 M | 99.83% |
| Wide | 26.16 | 26.66 | 689.16 | 22.59 M | 99.83% |

Both stacks matched front depth and identity exactly at the endpoint, with zero ordering gaps. Of 14,736,753 reference deeper surfaces, 24,987 were missing and 25,831 returned surfaces had no match. Recall was 99.93% for the main atlas, 99.66% for Forward auxiliary and 99.27% for the packed secondary views. The subset requested at cache layer scale 0.75 reached 99.77%. No fallback or pool truncation was observed at the inspected poses. All three stationary frames reused geometry. These measurements do not establish image error, retention or full-frame performance.

The smaller stack saves 140.63 MiB for about 2.53 ms of extra work. In pilot runs, smaller pools of four and two extra records per pixel left 911,024 and 412,396 pixels truncated at the final pose. Without the auxiliary rescan that atlas scored 94.78%. Enabling rescans everywhere raised overall recall by only 0.001 percentage points over the selective version and cost about 9–10 ms more.

To reproduce, use the large-scene command below with `RASTER_WIDTHS=2560`, `BIN_VARIANTS=compactStack1,compactWide1,compactFine3` and `BIN_REPEAT=3`.

### Integration check

Using the same Emerald Square setup, the integrated stack took 28.66 ms median (29.19 ms P95) for moving geometry builds versus 86.88 ms (97.44 ms P95) for the sequential reference. Stack scratch and parameters added 548.44 MiB. The inspected endpoint had zero front-surface differences, zero ordering gaps and 99.83% deeper recall. No pool truncation appeared at the inspected poses. These timings cover only geometry construction.

A separate full-frame test used the Reference room at 512×384, eight layers, a fixed budget of 65,536 and seed 42. Across six poses, median normalized linear image RMSE against the first sequential run was 14.67% for the stack and 14.77% for a repeat sequential run. Variation between runs prevents establishing the 1% image-error target with this test.

## Earlier experiments at 1080p and 1440p

These runs measure GPU time to rebuild the geometry maps on an RTX 3070 in Chrome on Windows. Each row uses all 30 projections, eight layers, secondary depth resolution 128, and visibility diagnostics off. Timings are the median of two eight-step camera sweeps (16 moving frames). Each sweep starts cold and moves 0.2 units with 0.04 radians of yaw. Cold initialization, stationary reuse, shader compilation, CPU setup, and readbacks are excluded. These numbers do not represent full-frame rendering.

The last pose of the separate inspection sweep has a matching sequential reference. A match requires identical depth bits, triangle ID and object ID in the same pixel. Deeper recall allows a different layer index. The requested subset includes only occupied sequential cells addressed by a cache with layer scale 0.75, again allowing index shifts. It measures whether a surface exists in the stack. It cannot establish that the downstream cache fetches the right layer or that image error is small.

**Correction to earlier runs.** The depth-only resolve previously supplied the height of the auxiliary depth grid but left the camera axis width zero. This could make the slope-based separation threshold infinite. In one Emerald Square 1440p run the Forward auxiliary atlas lost every deeper hit. The new resolve supplies the raster width for the axis selected by each auxiliary plane. Older depth-only recall numbers below this section predate the fix. The full-payload variants compute this threshold during rasterization.

### Results

GPU build medians in ms, with full-grid deeper recall in parentheses. The table uses 64-triangle chunks except where marked. A dash means the configuration was omitted.

| Scene | Resolution | Sequential | Compact, 2 rounds | Fine, 2 rounds | Fine, 3 rounds |
|---|---|---:|---:|---:|---:|
| Reference | 1080p | 2.32 | 16.49 (>99.99%) | 8.76 (>99.99%) | — |
| Reference | 1440p | 3.42 | 27.35 (>99.99%) | 14.26 (>99.99%) | — |
| Bistro | 1080p | 26.09 | — | 27.80 (97.44%) | — |
| Bistro | 1440p | 34.91 | — | 44.07 (97.42%) | — |
| Bistro, 32 | 1080p | 24.87 | — | 27.67 (97.44%) | 32.85 (98.47%) |
| Bistro, 32 | 1440p | 35.14 | — | 44.30 (97.42%) | 52.31 (98.45%) |
| Emerald | 1080p | 66.60 | 63.56 (96.62%) | 49.23 (96.72%) | 60.62 (99.38%) |
| Emerald | 1440p | 85.98 | 93.34 (96.98%) | 70.09 (97.10%) | 86.58 (99.42%) |

All inspected front depths and IDs matched sequential peeling exactly. The Emerald 1080p additional-view atlas had one ordering flag in every configuration, including sequential. No other inspected endpoints had ordering flags. No run used device fallback. Only the endpoint was inspected for correctness at these sizes.

- **Emerald Square.** At 1440p, changing the initial and final draw filter reduced the slots per draw from 33.81 million to 22.59 million. The refinement draw barely changed, from 22.18 million to 22.09 million. Two rounds of Fine were 24.9% faster than the original compact method. A third round exceeded 99% deeper recall at both sizes, saving about 9% against sequential at 1080p and effectively tying it at 1440p. Forward auxiliary recall alone was still only 87.7% at 1440p with three rounds.
- **Bistro.** At 1440p the layer-major change reduced the median from 63.26 ms (Gather) to 46.09 ms (Planes) at identical measured recall. Cull took 45.67 ms and Fine took 44.07 ms. Tightening the predicted intervals (Focus) improved recall over Planes by only 0.072 percentage points. Halving chunk size reduced Fine’s total submitted slots from 19.16 million to 16.30 million, but the 32-triangle filter took more GPU time. Total build time stayed within 1% at both sizes. A third round improved full-grid recall but still missed 99%.
- **Scaling.** At 1440p the dense tuned variants used 423.82 MiB of incremental GPU memory, Scaled used 211.23 MiB and Guard used 284.45 MiB. On Emerald, Scaled recovered only 86.27% of the requested subset and Guard reached 93.72%. Both lose too much coverage for default use.
- **Other experiments.** The count-based estimate had negligible effect on the 1080p and 1440p Bistro pilot. In the Reference pilot, testing the bit before an atomic mark did not help. That check was removed. At high resolutions the unmarked draw avoids expensive contention when large triangles cover many pixels.

This experiment predated the single-pass stack and kept sequential peeling in the renderer. The main remaining cost on Emerald is repeated rasterization. The higher-precision retry hierarchy alone removed less than 1% of submitted retry slots at 1440p. No full-frame RMSE or temporal error was measured for these variants.

### What changed

The suffix digit selects the maximum number of rounds. Each experiment still uses current geometry to choose the front and the deeper identities.

| Name | Change relative to the indicated control |
|---|---|
| `compact2` | Original depth-only discovery with a dense forward scatter and neighbor-based prediction. The final draw writes the front attachment and resolves IDs. |
| `compactFast2` | Append already ordered first-round endpoints. Fuse classification, range reduction and indirect active-tile selection. Reuse the same tile logic as the full-payload path. |
| `compactStats2` | Starting from Fast, estimate interior population as count minus two. Split the most populated interval first, use span to break ties and apportion counts equally to children. This is a heuristic when depths coincide. |
| `compactGather2` | Starting from Fast, use the previous front as a depth guess and inverse-warp the current cell to a previous stack. Transform its depths forward in the same dispatch. Missing or unusable history falls back to cold discovery. |
| `compactPlanes2` | Starting from Gather, store each bin and depth rank contiguously across pixels so neighboring lanes can read neighboring addresses. |
| `compactCull2` | Starting from Planes, sample one finer mip when four reads still cover the projected footprint. Test the four intervals independently to avoid spanning unrelated depths. |
| `compactFine2` | Starting from Cull, also reject projected chunk boxes that cannot cover any pixel center on initial and final draws. Keep near-plane crossings and pad for projection error. |
| `compactFocus2` | Starting from Planes, use available cuts to bracket the predicted stack with a 0.5% guard in the plane’s binning coordinate. Keep the entire unknown near and far ranges eligible. |
| `compactScaled2` | Starting from Gather, pack each pixel’s bins and depths up to the deepest requested layer, rounded up to whole bins. Skip discovery where only the front is requested. A static per-pixel offset and count cost four bytes. |
| `compactGuard2` | Starting from Scaled, reserve one extra bin where possible to absorb duplicate and nearly coplanar candidates. |

Scaling reduces temporary memory only. The output textures still have full dimensions. The remaining suffix at each truncated pixel is empty. All CPU layout construction happens at setup and requires no GPU readback. The adaptive memory column includes address maps, scratch, tile work lists and the hierarchy. The 32-triangle experiment halves the size of each consecutive chunk while preserving triangle order. It tests tighter chunk bounds without spatially reordering the mesh.

### Reproduce

```powershell
$env:RASTER_SCENE = 'emerald-day'
$env:RASTER_OUTPUT = '.cache/large-emerald'
$env:RASTER_WIDTHS = '1920,2560'
$env:PEEL_LAYERS = '8'
$env:RASTER_LOCAL = '0'
$env:RASTER_CHUNK_SIZE = '64'
$env:BIN_MODES = 'baseline,A1'
$env:BIN_VARIANTS = 'compact2,compactPlanes2,compactFine2,compactFine3,compactScaled2,compactGuard2'
$env:BIN_STEPS = '8'
$env:BIN_REPEAT = '2'
$env:BIN_PASS_DETAILS = '1'
$env:BIN_METRICS = '1'
node scripts/benchmark-raster-batches.mjs
node scripts/summarize-adaptive.mjs .cache/large-emerald > .cache/large-emerald.csv
```

Use a separate output directory for each scene and chunk size. The benchmark server accepts 16, 32 or 64 triangles per chunk. The interactive renderer keeps 64.

## Filtering the final attribute draw

The three marking variants use recycled bins and two depth discovery rounds. All three keep the exact front attachment in the first hardware pass. The final draw finds the primitive ID at each selected depth and the resolve reconstructs the normal and surface threshold. Optional visibility models are disabled. These changes are confined to the benchmark encoder.

### Measurements

Median moving GPU geometry build times in ms on an RTX 3070, Chrome on Windows, 512×384, eight layers, all 30 projections. Three repeats of the 32-step sweep give 96 measurements per cell. The memory columns show incremental adaptive allocations in MiB.

| Variant | Reference | Bistro | Emerald | Reference MiB | Bistro MiB | Emerald MiB |
|---|---:|---:|---:|---:|---:|---:|
| Sequential | 3.206 | 13.026 | 36.257 | 0 | 0 | 0 |
| neighbors2 | 2.279 | 9.743 | 19.203 | 135.22 | 135.22 | 135.22 |
| compact2 | 2.403 | 10.888 | 26.757 | 22.67 | 22.67 | 22.67 |
| full2 | 2.335 | 10.946 | 27.032 | 22.67 | 22.67 | 22.67 |
| chunks2 | 2.917 | 10.512 | 20.483 | 22.67 | 22.80 | 23.14 |
| triangles2 | 2.908 | 9.485 | 19.858 | 25.22 | 37.33 | 58.90 |
| hybrid2 | 3.656 | 10.338 | 20.394 | 37.22 | 49.33 | 70.90 |

The table below averages separate pass captures at steps 4, 8, 16 and 32. Submitted slots include partial chunk padding. Discovery includes fragment marking. Refinement includes classification and the second raster round. Compaction counts only the three mask compute passes. These are partial costs and exclude initialization, chunk culling, final resolve and clears.

| Scene | Variant | Final draw slots | Discovery ms | Refinement ms | Compaction ms | Final draw ms |
|---|---|---:|---:|---:|---:|---:|
| Reference | full2 | 82,880 | 0.151 | 0.516 | 0 | 0.109 |
| Reference | chunks2 | 23,872 | 0.706 | 0.516 | 0.026 | 0.092 |
| Reference | triangles2 | 1,194 | 0.743 | 0.513 | 0.026 | 0.091 |
| Reference | hybrid2 | 1,193 | 0.237 | 1.649 | 0.026 | 0.091 |
| Bistro | full2 | 9,940,256 | 3.388 | 2.517 | 0 | 2.964 |
| Bistro | chunks2 | 1,603,376 | 4.767 | 2.900 | 0.030 | 0.743 |
| Bistro | triangles2 | 162,820 | 4.323 | 2.808 | 0.171 | 0.431 |
| Bistro | hybrid2 | 150,619 | 3.832 | 3.795 | 0.170 | 0.321 |
| Emerald | full2 | 33,895,200 | 8.776 | 6.115 | 0 | 8.275 |
| Emerald | chunks2 | 4,959,216 | 9.692 | 6.162 | 0.038 | 1.760 |
| Emerald | triangles2 | 477,172 | 9.425 | 6.051 | 0.540 | 0.728 |
| Emerald | hybrid2 | 449,982 | 9.166 | 7.314 | 0.538 | 0.640 |

All 63 marked snapshots matched the full2 control at every layer in object ID, triangle ID and depth bits. No stream overflows or device fallbacks occurred. Deeper recall against sequential was 99.95% on Reference, 96.89% on Bistro and 95.68% on Emerald. One ordering flag persisted in the sequential and neighbors2 controls on Emerald. No depth-only variant had an ordering flag. This test excludes full-frame rendering and image error.

For these workloads, use direct triangle marking for large-scene throughput or chunk marking to limit memory. The hybrid reduced submitted slots further on both large scenes, but its extra per-bin data and classification cost outweighed those savings. Skip marking on Reference. Its unfiltered final draw cost only 0.109 ms, and repeat timings varied most on that scene.

### Comparison controls

- `full2` uses the same pass order and depth selection as the marked variants. It resubmits the full frustum-culled list for the final draw. Include it first among the marking variants for direct per-layer comparisons.
- `compact2` is the earlier unfiltered control that writes the front attachment in the final draw.
- `neighbors2` is the earlier two-round path that saves full candidates and avoids a final draw. Its separation and tie handling differ from depth-only discovery.

### Marking and compaction

- `chunks2` sets one bit per chunk instance whenever a fragment establishes or ties a running depth minimum or maximum. Replay submits all 64 triangle slots for each marked chunk.
- `triangles2` applies the same rule per individual triangle instance. Both variants can mark transient extrema that lose later.
- `hybrid2` stores the first two arrivals per bin as pairs of depth and triangle reference. Classification marks only those first two that match final extrema. Later arrivals conservatively mark running extrema in the fragment shader. This adds 16 bytes per bin while avoiding a second draw for overflowing bins.

Each projection has an independent mask. Marks accumulate across rounds. Three GPU passes count set bits per block, compute offsets and indirect draw arguments, then scatter the IDs in original primitive order. The output uses a retired chunk list where large enough, otherwise a bounded shared stream. The overflow path draws all chunks for the affected projection. The benchmark counts these fallbacks separately. Timing includes mask clearing, marking, compaction and the final draw. Counters and snapshot comparisons run separately.

### Reproduction

Use the depth-only command below with the following overrides before the benchmark invocation. Repeat for each scene.

```powershell
$env:RASTER_OUTPUT = ".cache/marks-run-$env:RASTER_SCENE"
$env:BIN_VARIANTS = 'neighbors2,compact2,full2,chunks2,triangles2,hybrid2'
node scripts/benchmark-raster-batches.mjs
node scripts/summarize-adaptive.mjs .cache/marks-run-reference .cache/marks-run-bistro-exterior .cache/marks-run-emerald-day > .cache/marks-run.csv
```

## Depth-only discovery and boundary experiments

These measurements predate the integration of the fragment stack. They use the geometry harness with eight layers, all 30 projections, visibility models disabled and a 512×384 viewport.

### Results

Median GPU geometry build time in ms over three 32-step camera sweeps on a GeForce RTX 3070. Parentheses give pooled deeper-surface recall at steps 4, 8, 16 and 32, matching both primitive IDs and depth bits regardless of layer index. The final column is adaptive memory in addition to ordinary geometry storage.

| Variant | Reference | Bistro exterior | Emerald Square day | MiB |
|---|---:|---:|---:|---:|
| Sequential | 3.202 (100%) | 13.164 (100%) | 36.219 (100%) | 0 |
| neighbors2 | 2.195 (99.50%) | 9.776 (97.81%) | 19.207 (96.15%) | 135.22 |
| upper2 | 2.461 (99.50%) | 10.181 (96.62%) | 19.471 (95.14%) | 135.22 |
| compact2 | 2.363 (99.95%) | 11.381 (96.89%) | 26.885 (95.68%) | 22.67 |
| anchored2 | 2.322 (99.95%) | 11.013 (65.05%) | 27.084 (64.57%) | 22.67 |
| compactUpper2 | 2.361 (99.95%) | 11.133 (95.76%) | 26.948 (94.67%) | 22.67 |
| anchoredUpper2 | 2.355 (99.92%) | 11.026 (56.31%) | 26.937 (59.00%) | 22.67 |
| compact3 | 2.497 (99.95%) | 12.908 (97.48%) | 32.413 (98.84%) | 22.67 |

Front identity and depth agreed at all 147 checked adaptive poses. No variant triggered a device fallback. The order check flagged one Emerald auxiliary cell at step 2 for sequential, neighbors2 and upper2. Depth-only runs had zero order flags. The check counts both gaps and non-increasing depths. No final-image comparisons were run here.

Keep midpoint cuts and recycle all bins for unresolved interiors. Depth-only discovery cuts adaptive memory by 83.2%. For compact2 the final draw alone averaged 0.13 / 3.26 / 8.65 ms on Reference / Bistro / Emerald at the four inspection steps. Total submitted slots on Bistro grew from 14.86 to 25.03 million and on Emerald from 51.84 to 86.96 million. This comparison also changes when separation is evaluated and how classification is dispatched. It does not isolate the effect of removing the tile list.

### Variants

- `neighbors2` collects full candidates during two rounds. This is the reference for the adaptive variants.
- `upper2` changes only warm initialization. The split between consecutive predicted pairs moves from the midpoint to one representable depth step below the reconstructed first depth of the next pair. Spare cuts in the widest intervals also receive the one-step bias. Camera depths pass through log and exp, so the cut can differ slightly from the original prediction. Cold initialization stays unchanged.
- `compact2` discovers depths in two rounds, then runs one additional full-domain raster pass. Each round saves distinct extrema in a bounded sorted depth array and dedicates all available bins to the unresolved interiors. `compact3` adds a third discovery round.
- `anchored2` uses the same depth-only pipeline but reserves one bin for each resolved nonempty interval, even for a single hit. It revisits crowded intervals including their endpoints and distributes spare bins by the same width score. It can run out of free bins when every interval is occupied. The final round accepts the available extrema. This tests a fixed budget and does not run to convergence or regroup neighboring singletons.
- `compactUpper2` and `anchoredUpper2` apply the upper cut to each depth-only policy.

### Depth-only data flow

Each bin contains two bounds, a count and two observed extrema, all 32-bit words. An atlas pixel also needs a count, a reserved-bin count and K saved depths. For eight layers this totals `4 × 20 + 8 + 8 × 4 = 120` bytes. Reprojection temporarily uses the depth array. Final rasterization reuses the bin buffer for primitive IDs. There are no candidate chains, allocation counters or per-tile worklists in these variants. Classification uses dense dispatches, skips pixels with no active bins and builds a separate conservative tile hierarchy for chunk filtering. Both discovery draws have no color attachments or depth writes. The second draw filters the surviving chunk list by the remaining intervals.

The final raster pass restores full frustum coverage and writes the front layer through ordinary hardware depth testing. At selected depths the shader uses an atomic operation to keep the earliest chunk-instance and triangle in draw order. This gives one deterministic ID per depth. The resolve shader decodes that ID, fetches the face and instance, computes the transformed normal and applies the same surface separation function as ordinary peeling. Saving K depths before applying separation can spend slots on surfaces that the resolve later drops. The depth-only benchmark omits optional visibility quad models and the exact fallback. Its timing includes the additional draw, culling and resolve.

### Reproduction

Run once per scene with the prepared assets.

```powershell
$env:RASTER_SCENE = 'bistro-exterior' # also emerald-day and reference
$env:RASTER_OUTPUT = ".cache/depth-shapes-$env:RASTER_SCENE"
$env:RASTER_WIDTHS = '512'
$env:RASTER_LOCAL = '0'
$env:PEEL_LAYERS = '8'
$env:BIN_MODES = 'baseline,A1'
$env:BIN_METRICS = '1'
$env:BIN_PASS_DETAILS = '1'
$env:BIN_REPEAT = '3'
$env:BIN_STEPS = '32'
$env:BIN_VARIANTS = 'neighbors2,upper2,compact2,anchored2,compactUpper2,anchoredUpper2,compact3'
node scripts/benchmark-raster-batches.mjs
node scripts/summarize-adaptive.mjs .cache/depth-shapes-reference .cache/depth-shapes-bistro-exterior .cache/depth-shapes-emerald-day > .cache/depth-shapes.csv
```

## Fragment binning without endpoint replay

The revised two-round path beat sequential geometry time on all three scenes in this run. Bistro remains below 99% deeper recall even at three rounds. The new measurements cover geometry only. Full-frame image error and large-resolution performance still need a new comparison.

Moving GPU build medians in ms, with deeper recall in parentheses. The test used an RTX 3070, Chrome 158, 512×384, eight layers, all six views and auxiliary planes, and visibility diagnostics off. The 32-step sweep below was repeated three times. Recall pools steps 4, 8, 16 and 32. The old column comes from the earlier two-repeat sweep.

| Scene | Sequential | Old two rounds | Revised two rounds | Revised three rounds |
|---|---:|---:|---:|---:|
| Reference | 3.54 | 5.17 | 2.25 (99.50%) | 2.49 (99.50%) |
| Bistro exterior | 12.97 | 16.29 | 9.74 (97.81%) | 11.60 (98.45%) |
| Emerald Square day | 36.05 | 33.86 | 19.18 (96.15%) | 24.42 (99.32%) |

All 42 inspected adaptive poses, including the cold starts, matched sequential front depth and identity. No inspected bin exhausted the shared records and no configuration fell back. Incremental storage grew from 118.67 to 135.22 MiB. Reference has shown substantial timing variation across runs.

The old Bistro breakdown below counted 24.21 million submitted triangle slots against 37.62 million sequential. The two endpoint draws accounted for 9.35 million. The revised version submits 14.86 million and spends 5.94 ms in raster passes, down from 10.11 ms. Initial collection still takes 3.85 ms. The shader evaluates coverage, alpha, depth, normal and surface span, updates atomic extrema and saves potential winners. Final resolve copies the retained payloads. It cannot reconstruct a missing winner from depth alone.

In the same four-pose breakdown, reprojection and initialization took 0.80 ms, chunk selection and mip reduction 0.36 ms, classification including tile summaries 1.90 ms, and final resolve 0.34 ms. The stage samples are separate from the whole-build measurements.

To reproduce, use the motion command below with `BIN_PASS_DETAILS=1`, `BIN_STEPS=32`, `BIN_REPEAT=3` and `BIN_VARIANTS=neighbors2,neighbors3`. The following earlier measurements through the motion breakdown describe the original implementation with endpoint replay.

## Decision from the first runs

**Keep sequential peeling.** The two-round fragment implementation (A1) saved geometry work on Emerald Square at low resolution. None of the alternatives met the speed and quality goals across scenes. Complete refinement recovered all checked surfaces at a substantial cost.

Measurements used Chrome 158 on Windows with a GeForce RTX 3070 (8 GiB). The matrix covers three scenes, three resolutions, 2/4/8/16 layers, visibility diagnostics off/on and five methods. Of 360 combinations, 256 ran and 104 exceeded the 4,900 MiB estimated geometry benchmark budget. There were two extra runs for a four-row atlas. The largest measured adaptive allocation was 2,638 MiB in addition to ordinary resources.

### Geometry

Median moving GPU build times in milliseconds, eight layers, all views and planes. Percentages are deeper-surface recall for the two bounded methods. A2 and B2 use complete refinement. A dash means the adaptive case exceeded the budget.

| Scene | Raster | Visibility | Sequential | A1 | A2 | B1 | B2 |
|---|---|---|---:|---:|---:|---:|---:|
| Reference | 512×384 | off | 0.87 | 3.98 (99.32%) | 10.18 | 8.10 (99.76%) | 23.03 |
| Bistro | 512×384 | off | 12.65 | 16.01 (82.29%) | 42.91 | 31.00 (82.57%) | 96.61 |
| Emerald | 512×384 | off | 36.94 | 33.44 (80.75%) | 117.16 | 89.69 (80.93%) | 270.72 |
| Reference | 512×384 | on | 1.15 | 9.79 (99.32%) | 10.72 | 10.97 (99.76%) | 32.83 |
| Bistro | 512×384 | on | 16.27 | 21.84 (82.29%) | 53.37 | 42.74 (82.57%) | 119.80 |
| Emerald | 512×384 | on | 47.88 | 42.01 (80.75%) | 144.25 | 114.63 (80.93%) | 352.51 |
| Reference | 1920×1080 | off | 2.21 | 30.86 (99.73%) | 62.47 | 55.56 (99.93%) | 159.02 |
| Bistro | 1920×1080 | off | 100.60 | 105.99 (77.34%) | 242.47 | 128.17 (77.32%) | 653.54 |
| Emerald | 1920×1080 | off | 74.10 | 124.67 (75.58%) | 346.95 | 223.88 (75.67%) | 707.89 |
| Reference | 2560×1440 | off | 3.46 | 52.63 (99.74%) | 103.82 | 90.36 (99.94%) | 259.35 |
| Bistro | 2560×1440 | off | 151.60 | — | — | — | — |
| Emerald | 2560×1440 | off | 84.98 | — | — | — | — |

The largest gain was on Emerald at 512×384 with 16 layers and visibility enabled. A1 took 51.20 ms versus 79.30 ms sequential, with 82.44% recall. At 1440p with four layers and diagnostics off, A1 took 166.64 ms versus 77.51 ms on Bistro and 112.63 ms versus 45.64 ms on Emerald. Recall was 72.56% and 68.23% respectively. Packing four rows in B1 on the 512×384 reference case reduced eight-layer bit-exact recall to 94.95%. Keep the original raster origins for exact comparisons.

Across 576 adaptive pose comparisons, there were **zero front identity or depth mismatches**. A2 and B2 also had zero deeper identity or depth mismatches at the same layer indices. The stricter full-payload checks run on synthetic fixtures. The order check flagged a small number of Emerald samples even in sequential output. Complete refinement reproduced those flags. No encoder rebuilt stationary geometry.

Two cases illustrate the bottlenecks during small translations with eight layers and diagnostics off.

- Emerald at 512×384 submitted 130.14 million triangle slots sequentially, 87.38 million with A1 and 278.02 million with B1. Of 294,728 occupied pixels, A1 still had 99,901 unresolved after the first round and 36,395 after the second. A2 spent 36.79 ms just on masked fallback.
- Reference at 1440p reduced 660,480 slots to 190,592 with A1. Of 5,001,218 occupied pixels only 6,085 needed refinement, then 13 remained unresolved. A1 still paid 12.96 ms for prediction and initialization, 11.21 ms for culling and hierarchy work, 9.63 ms for initial raster, 12.56 ms for refinement and 3.48 ms for resolve. B1 spent 42.10 ms copying attachment winners into records. A1 added 2,223 MiB and B1 added 2,477 MiB.

If revisiting A1, first compact active tiles and avoid processing empty rounds at full resolution. For dense geometry, measure how often the two nearest useful surfaces share a bin with a distant endpoint. Recovering the far endpoint consumes a slot even when it lies well beyond the first K surfaces.

These are exploratory measurements. Moving medians pool the translation, rotation, rapid movement and disocclusion samples with 2–5 repeats per pose. Some runs showed large timing spikes under memory pressure or concurrent compilation. The original Bistro, Emerald and early Reference runs included round-counter atomics in the measured kernels. The final harness and the later Reference runs collect counters separately. Per-pose CSV rows include minima and maxima.

### Frame and cache checks

These checks cover 512×384, four layers, visibility off. The table shows median moving full-frame GPU milliseconds and, in parentheses, median linear image NRMSE across all six captures relative to the first sequential run. The second sequential run repeats the same seed and camera sequence.

| Scene | Sequential | Repeat | A1 | A2 | B1 | B2 |
|---|---:|---:|---:|---:|---:|---:|
| Reference | 10.78 | 18.55 (15.05%) | 13.36 (14.71%) | 14.76 (14.73%) | 21.54 (15.01%) | 16.48 (14.85%) |
| Bistro | 39.91 | 46.41 (114.98%) | 49.82 (114.88%) | 56.59 (114.76%) | 54.03 (113.58%) | 67.96 (115.46%) |
| Emerald | 38.74 | 44.31 (59.53%) | 40.66 (59.97%) | 47.26 (59.46%) | 47.31 (59.35%) | 49.69 (59.78%) |

**The 1% image target remains unverified.** Even the repeated baseline changes substantially. The captures are noisy, with sparse bright samples in Bistro. Visual inspection found no obvious new large silhouette breaks in the A1 stationary comparisons. These images cannot rule out subtle flicker or bias. Median normalized temporal error across the four moves was 0.349, 1.747 and 0.080 for repeated sequential versus 0.349, 1.742 and 0.079 for A1. A controlled comparison needs repeatable cache admission or averaging across many seeds.

At the last frame the repeated baseline retained 359,370 / 224,664 / 433,758 older records in Reference / Bistro / Emerald. A1 retained 358,914 / 220,973 / 438,053. Counts use record age, so they cannot establish that exactly the same points survived. The full-frame matrix at larger resolutions and other layer counts remains unmeasured.

## Neighbor prediction and sustained camera motion

The geometry times in the first table already include warm predictions. Cold A1 builds at 512×384 with eight layers and diagnostics off took 3.48 / 15.59 / 33.88 ms in Reference / Bistro / Emerald. The warm moving medians were 3.98 / 16.01 / 33.44 ms. The original recall figures pooled one cold and four warm poses. Only the stationary pose skips building the G-buffer.

In the experimental encoder, a pixel with fewer than three valid reprojected depths now checks its eight neighbors in the same projection rectangle. It borrows a single stack with at least three valid depths, favoring a similar nearest depth, more observed layers and then an axial neighbor. The source is the completed prediction grid, so the result cannot depend on the order in which pixels initialize their bins. With no donor the pixel uses the original cold boundaries. Single-bin builds skip the search. No cached fragment becomes visible through this lookup.

The motion benchmark moves the camera by 0.2 world units along X and rotates it by 0.04 radians around Y. Each sweep resets history, builds the same initial view, then divides that path into equal steps. This simulates the effect of changing the distance traveled per frame at a fixed camera speed. The step counts are independent of the actual display refresh rate. Geometry builds use all six views and their auxiliary planes, 512×384, eight layers and diagnostics off.

The timing median includes every moving step. The inspection run checks the first frame, powers of two and the endpoint. For comparable recall across step counts, sum matched and reference deeper surfaces at the same four positions along each path (⅛, ¼, ½ and the endpoint). Each new view consumes the previous approximate result for predictions. A round includes collection, selective endpoint replay for overflowing bins and classification, so two rounds can require up to four draws per projection before accounting for chunk subdivision.

### Motion results

Moving geometry time in ms and deeper recall in parentheses, with two timing runs. All methods here use fragment binning except the sequential control. The original two-round predictor uses just the pixel's own history. Reference timings fluctuated more than the larger scenes, particularly for the sequential control.

| Scene | Steps | Sequential | Own history, 2 | Neighbors, 2 | Neighbors, 3 |
|---|---:|---:|---:|---:|---:|
| Reference | 8 | 2.37 | 3.89 (99.47%) | 5.24 (99.50%) | 5.46 (99.50%) |
| Reference | 32 | 2.41 | 4.16 (99.47%) | 5.17 (99.50%) | 5.43 (99.50%) |
| Reference | 128 | 1.05 | 4.08 (99.47%) | 4.92 (99.50%) | 5.44 (99.50%) |
| Bistro | 8 | 13.02 | 16.17 (94.59%) | 16.33 (94.64%) | 20.97 (98.23%) |
| Bistro | 32 | 13.04 | 15.27 (97.74%) | 16.29 (97.81%) | 20.77 (98.45%) |
| Bistro | 128 | 13.06 | 15.52 (97.42%) | 16.48 (97.42%) | 20.56 (98.38%) |
| Emerald | 8 | 35.67 | 33.06 (94.10%) | 33.32 (94.20%) | 44.28 (99.27%) |
| Emerald | 32 | 36.80 | 32.55 (96.05%) | 33.86 (96.15%) | 44.62 (99.32%) |
| Emerald | 128 | 36.81 | 32.75 (97.05%) | 33.47 (97.06%) | 44.40 (99.44%) |

For the 128-step trajectory the two-round neighbor method converged rapidly. The table below tracks individual frames. Each frame rebuilds its own geometry and uses the previous output only to predict boundaries.

| Scene | Cold | 1 | 2 | 4 | 8 | 32 | 128 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Bistro | 70.95% | 90.56% | 96.45% | 97.40% | 97.48% | 97.27% | 97.51% |
| Emerald | 69.66% | 90.51% | 95.97% | 97.08% | 97.08% | 97.07% | 97.07% |

The largest gain from neighbor prediction at a fixed step count was about 0.11 percentage points. Most of the gains over cold starts came from each pixel's own predictions. The third round met the 99% target on Emerald at every tested speed, at a higher cost than sequential peeling. For the same final pose on Bistro, decreasing the step size from 1/32 to 1/128 actually reduced two-round recall from 97.81% to 97.51%.

One additional sweep per method with `BIN_STEPS=32`, `BIN_REPEAT=1` and `BIN_VARIANTS=local3,neighbors4,neighbors5` tested the effect of more rounds.

| Scene | Steps | Sequential | Own history, 3 | Neighbors, 4 | Neighbors, 5 |
|---|---:|---:|---:|---:|---:|
| Bistro | 32 | 13.06 | 19.48 (98.44%) | 23.34 (98.51%) | 25.75 (98.51%) |
| Emerald | 32 | 36.27 | 44.20 (99.30%) | 53.56 (99.64%) | 59.97 (99.67%) |

All 213 inspected adaptive poses across the motion runs agreed with sequential front identity and depth. These are G-buffer comparisons only. Going beyond three rounds yielded diminishing returns. On Bistro it is worth examining the points lost to capacity, separation and ambiguous endpoint ties before adding more rounds.

### Where the two-round time goes

For a detailed Bistro run set `BIN_PASS_DETAILS=1`, `BIN_STEPS=32`, `BIN_VARIANTS=neighbors2` and `BIN_REPEAT=3` in the motion example below. Inspect `passes[phase]` for GPU timestamps and `draws[phase].byPass` for indirect triangle slots in the JSON. The benchmark collects draw counts separately from timings. In the sequential path the Primary count includes the Forward auxiliary planes because they share an argument buffer.

At 512×384 and eight layers the median moving build was 13.09 ms sequential and 16.09 ms adaptive. The following pass times and counts are means at steps 4, 8, 16 and 32, so their sums differ slightly from the whole-build medians.

| GPU work | Sequential | Two rounds |
|---|---:|---:|
| Submitted triangle slots | 37.62 million | 24.21 million |
| Raster passes | 11.91 ms | 10.11 ms |
| Hierarchy and chunk selection | 1.38 ms | 1.81 ms |
| Reprojection and initialization | — | 2.03 ms |
| Bin classification and refinement | — | 1.60 ms |
| Final resolve | — | 0.40 ms |

| Adaptive draw | Million slots | GPU ms |
|---|---:|---:|
| Initial collection | 9.94 | 3.84 |
| First endpoint replay | 5.27 | 2.28 |
| Second collection | 4.92 | 2.13 |
| Second endpoint replay | 4.08 | 1.86 |

Sequential peeling progressively shrank its draws from 9.94 million slots in the first layer to 3.01 million in the eighth. The original adaptive filter started from the full list for each range test. The 8×8 summary and higher mips span all unresolved depths in their footprint. Even a small number of unresolved pixels can keep a large chunk eligible. The two endpoint replays alone took 4.14 ms.

### Running the motion comparison

Use a separate output directory for each scene. `local2` uses the original per-pixel predictions, `neighbors2` adds the fallback and `neighbors3` adds a third bounded round. The suffix is the maximum number of rounds, capped at the requested layer count. Complete modes always use their ordinary K-round policy. Motion runs omit the draw-count replay unless `BIN_PASS_DETAILS=1`. At large resolutions they inspect only the endpoint to limit host memory.

```powershell
$env:RASTER_SCENE = 'bistro-exterior'
$env:RASTER_OUTPUT = ".cache/warm-$env:RASTER_SCENE"
$env:RASTER_WIDTHS = '512'
$env:RASTER_LOCAL = '0'
$env:PEEL_LAYERS = '8'
$env:BIN_MODES = 'baseline,A1'
$env:BIN_METRICS = '1'
$env:BIN_REPEAT = '2'
$env:BIN_STEPS = '8,32,128'
$env:BIN_VARIANTS = 'local2,neighbors2,neighbors3'
node scripts/benchmark-raster-batches.mjs
node scripts/summarize-adaptive.mjs $env:RASTER_OUTPUT > .cache/motion.csv
Remove-Item Env:BIN_STEPS, Env:BIN_VARIANTS, Env:RASTER_LOCAL
```

## Reproduce the original geometry comparison

From PowerShell in the project root with the prepared scene assets available, run the following for each of `reference`, `bistro-exterior` and `emerald-day`.

```powershell
$env:RASTER_SCENE = 'reference'
$env:RASTER_OUTPUT = ".cache/bins-$env:RASTER_SCENE"
$env:BIN_MODES = 'baseline,A1,A2,B1,B2'
$env:BIN_VARIANTS = 'local2'
$env:BIN_METRICS = '1'
$env:BIN_REPEAT = '3'
$env:RASTER_WIDTHS = '512,1920,2560'
$env:PEEL_LAYERS = '2,4,8,16'
node scripts/benchmark-raster-batches.mjs
node scripts/summarize-adaptive.mjs $env:RASTER_OUTPUT > .cache/bins.csv
Remove-Item Env:BIN_VARIANTS
```

Leave `RASTER_LOCAL` unset to test both visibility settings. Use `0` or `1` for just one. The geometry runner estimates scene, atlas and working storage before attempting each case. `BIN_MAX_MIB` defaults to 4900 for this test machine. This is a benchmark safeguard, independent of device limits and the renderer's memory settings. A skipped row has no timing. Unsupported experimental configurations can fall back to the renderer stack.

For image and cache checks use a separate output directory. The second baseline measures variation when repeating the same trajectory. This run also exports two tone-mapped frames per mode for visual comparison. Numerical differences use the original linear RGB values.

```powershell
$env:BIN_FRAMES = '1'
$env:BIN_MODES = 'baseline,baseline,A1,A2,B1,B2'
$env:RASTER_OUTPUT = ".cache/frames-$env:RASTER_SCENE"
$env:RASTER_WIDTHS = '512'
$env:PEEL_LAYERS = '4'
$env:RASTER_LOCAL = '0'
node scripts/benchmark-raster-batches.mjs
node scripts/summarize-adaptive.mjs --frames $env:RASTER_OUTPUT > .cache/frames.csv
Remove-Item Env:BIN_FRAMES
```

The frame benchmark uses the diffuse renderer with GI propagation and optical samples off, 65,536 jobs, seed 42 and six warmup frames per mode. It explicitly restarts the sampler on each run. It records six frames spanning the initial pose, a small translation, a yaw, a larger movement, a disocclusion and a stationary frame. Frame timings sum GPU pass timestamps. A cache snapshot at the end records the number of stored observations and how many predate the last frame. Keep the frame comparison small enough to accommodate the ordinary renderer's cache in addition to the geometry buffers.

## Implementation

- The existing geometry shaders handle alpha, two-sided triangles, projection ownership, clipping and surface separation. All 30 projection rectangles use the ordinary group bindings and viewport layout. Single-layer configurations bypass the experiment.
- Each pixel has `ceil(K / 2)` half-open intervals. Cold boundaries are logarithmic for perspective and uniform for signed auxiliary projections. When the camera changes, previous layer anchors scatter predicted depths into the candidate scratch space. Sorting, pairing and subdividing gaps initialize the bins. A history revision invalidates predictions. An unchanged pose and revision skip the build.
- A1 and A2 write the conventional front surface in the initial draw. Each bin holds its first payload inline. Subsequent potential winners, including ties, use unique records in a shared pool. Fragments strictly inside both running extrema can skip the write after the first two tickets. After rasterization, classification reads the immutable records and selects those matching the final extrema. Ambiguous overflow endpoints are omitted in A1 and marked for exact fallback in A2. An exhausted pool triggers a retry of the whole affected interval. If still exhausted in the last round, bounded mode omits uncertified records and exact mode uses the masked fallback.
- The initial fragment draw computes cold bin indices on demand. Warm initialization shares predicted depths over an 8×8 workgroup with a one-pixel halo. Classification writes the base hierarchy and compacts unresolved tiles for indirect dispatch in the next round. Nested refinement tests filter the preceding surviving chunks in stable order. New projections, unrelated hardware bins and exact fallback require independent selection. Prediction, initial classification, mip reduction and output remain grid-wide.
- B1 and B2 use a full-domain nearest draw, then stable chunk lists for individual bins, opposite depth tests for the two endpoints, and depth-pass and depth-fail stencil increments on the nearest draw. The stencil saturates in hardware and capture clamps it to three. `BIN_ROWS` can pack multiple bins vertically for B1. The default recycles a single atlas region. B2 keeps the original pixel origins because changing the viewport offset can perturb interpolated depth.
- Each interval hierarchy stores the minimum lower bound and negated maximum upper bound for 8×8 tiles. Mips include odd edge rows and columns. The existing filter, prefix and scatter stages use projected chunk bounds to reject empty and disjoint footprints. Once resolved, a pixel contributes no intervals. Empty rounds still pay for dispatches and reductions, with zero indirect geometry instances.
- The first policy runs two classifications. The second runs up to K, then applies a masked conventional replay where exact ordering, separation or the quad model is uncertain. Hardware overflow is conservatively ambiguous because a saturated count cannot certify a unique far endpoint. The complete modes replay deeper diagnostic surfaces to reproduce previous-layer helper-lane validity. Fallback loads the resolved outputs and writes only marked pixels. No round reads population counts back to the CPU.
- The resolve writes contiguous deeper layers into the ordinary geometry, identity, packed threshold and optional visibility textures. The front attachment is left untouched. For P pixels in the largest atlas, B bins and K layers, hardware shared buffers use `P × (28B + 8 + (2B + K) × recordBytes)`. Fragment shared buffers use `P × (28B + 8 + (B + K) × recordBytes) + extra × (recordBytes + 4) + 1024`. The pool rounds `P × max(B, 6)` up to a multiple of 256 with a minimum of 1024 extra records. Each record takes 32 bytes, or 96 with four visibility vectors. Tile lists, mipmaps and dispatch data are additional. The Memory report groups incremental allocations under **Adaptive depth binning**.

## Reading the results

A geometry sample brackets the entire encode with two GPU timestamps. Separate passes collect stage timings, so their sums can differ from the bracketing time. The cold measurement rebuilds without predictions after warming the pipelines. It excludes asset loading and shader compilation. The other poses retain history. Stationary reuse checks that neither encoder submits geometry.

The CSV separates initialization and prediction, chunk selection and hierarchy construction, initial rasterization, hardware capture, refinement including subsequent rasterization, masked fallback, and final resolve. Submitted triangle slots are indirect vertex counts divided by three times instance counts. They include padding in partial 64-triangle chunks. Per-round columns use a vertical bar between rounds. The current harness collects round counters, including `spillExhaustedBinsPerRound`, and draw arguments in a separate untimed replay.

The benchmark compares both primitive IDs and depth bits. Front errors include empty-to-occupied changes. Deeper recall matches each sequential observation at most once anywhere behind the front in the same pixel. This counts every occupied deeper surface as useful. Missing and redundant counts allow index shifts. The index error count requires the original ordering. Geometry snapshots cover all five poses at 512×384 and the disocclusion pose at larger sizes.

Image NRMSE is the L2 norm of the RGB error divided by the L2 norm of the corresponding sequential image. Temporal error uses the change in the error image between consecutive poses with the same normalization. The fraction of channels with absolute error above 0.1 is also reported. Compare against the independent repeated baseline before attributing an image difference to binning.

```powershell
npx vitest run tests/adaptivePeeling.spec.ts tests/rasterBatch.spec.ts tests/rasterGeometryCulling.spec.ts tests/rasterWork.spec.ts
```
