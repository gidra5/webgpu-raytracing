# Visibility reuse under camera and scene motion

The [integrated follow-up](integrated.md) measures the production classifier and isolates the work done by fallback rays. This earlier report measures experimental replay kernels.

These are experimental GPU replays. The application still uses its existing classifiers and invalidation rules.

## Results

For Emerald Square, prioritize stationary reuse, same-eye rotation across all layers, and previous plus current invalidation bounds when only part of the scene moves. Keep ordinary compacted traversal during camera translation. In Reference the small BVH was faster than any guarded version of the replay. A renderer policy needs to account for the cost of tracing the actual scene.

Across both scenes the guarded methods reused 204,937,561 query results without a layer disagreement. This includes repeated evaluations of the same queries by different methods. Negative controls are excluded. The all-layer rotation run with the shared near check reused 211,793 hidden results on Emerald along with hits on all eight layers.

### Emerald Square day

| Motion or change | Rule | Reused | Trace all (ms) | With reuse (ms) |
| --- | --- | ---: | ---: | ---: |
| Still | Previous stamp | 99.1% | 162.98 | 25.48 |
| Pinhole zoom | Previous stamp | 82.3% | 142.69 | 40.40 |
| Rotation | Front only | 28.0% | 181.11 | 186.35 |
| Rotation | All layers, check near segment | 78.4% | 181.11 | 60.61 |
| Rotation | All layers, shared near check | 78.4% | 181.11 | 58.16 |
| Rotation | Add clearance and tiles | 80.4% | 181.11 | 75.19 |
| Small translation | Point clearance | 32.3% | 175.70 | 221.33 |
| Small translation | G-buffer tiles | 9.3% | 175.70 | 224.94 |
| Small translation | Both | 32.5% | 175.70 | 220.70 |
| Translation and rotation | Point clearance | 17.0% | 197.86 | 235.61 |
| Translation and rotation | G-buffer tiles | 9.5% | 197.86 | 215.48 |
| Translation and rotation | Both | 17.8% | 197.86 | 233.16 |
| Distant panel | Old and new bounds | 74.8% | 215.06 | 101.98 |
| Distant panel | Also check depth | 78.0% | 215.06 | 104.75 |
| Moving panel | Old and new bounds | 78.8% | 239.30 | 96.13 |
| Moving panel | Also check depth | 79.6% | 239.30 | 97.89 |
| Resizing panel | Old and new bounds | 81.7% | 227.43 | 86.33 |
| Panel disappears | Old and new bounds | 76.3% | 216.54 | 87.50 |
| Panel appears | Old and new bounds | 64.7% | 263.61 | 169.80 |
| Near clip cuts past panel | All layers | 24.4% | 253.41 | 260.94 |
| Camera and panel moving | Combined | 24.5% | 265.83 | 305.60 |

For a small translation, the tile build averaged 0.56 ms and the clearance build 18.78 ms. The tile-only fallback took 208.56 ms, and the clearance-only fallback took 186.54 ms. **Even free construction would not have won in this implementation.** The filtered list is reordered through an atomic append, involves an extra indirection and leaves more complex queries. The measurement does not isolate their respective costs. A separate pass that compacts even with no reuse took 198.34 ms versus 175.70 ms for the original list. A future integration could filter during the existing compaction pass. The few milliseconds separating the two successful rotation checks or two bounds rules warrant further timing before choosing between them.

### Reference room

| Motion | Rule | Reused | Trace all (ms) | With reuse (ms) |
| --- | --- | ---: | ---: | ---: |
| Still | Previous stamp | 98.9% | 0.60 | 0.95 |
| Rotation | All layers, shared near check | 70.7% | 0.60 | 1.55 |
| Small translation | G-buffer tiles | 68.4% | 0.74 | 2.21 |
| Small translation | Point clearance | 81.4% | 0.74 | 2.99 |
| Moving panel | Old and new bounds | 95.3% | 0.87 | 2.46 |

The simple room benefits from large planar triangles. Checking only triangle bounding boxes failed to certify the interiors of paired triangles forming a quad in the preliminary run. Adding transverse edge tests recovered many valid regions. Its compacted full traversal still costs less than the separate filter and history passes.

### Negative controls on Emerald

| Unsafe shortcut | Queries | Wrong layers | Front FP | Front FN |
| --- | ---: | ---: | ---: | ---: |
| Small translation, trust old result | 13,327,582 | 149,794 | 34,425 | 8,480 |
| Small translation, trust matching instance and face | 13,327,582 | 114,639 | 114,639 | 0 |
| Moving panel, invalidate its new bounds only | 15,265,310 | 1,531,911 | 0 | 1,117,880 |

A moving blocker can uncover points in its former footprint. Testing only its new position leaves some of those points incorrectly hidden. The previous and current rectangles can be tested separately. There is no need to invalidate the whole region between them for these instantaneous visibility queries.

## How to read the results

Each comparison uses the same compacted list of retained samples, collected before new admissions. The baseline traces every query against the scene BVH, plus an analytic moving rectangle when enabled. The experiment first checks for reuse, then traces every undecided query in a second indirect dispatch. The table includes setup, checking, fallback traversal, writing the history and any required construction. For a clearance test the previous frame pays the construction cost. The table charges it to the frame consuming the result. Both columns exclude the identical initial compaction pass. Timings are GPU timestamps, in ms per frame, excluding validation, copies and readbacks. They measure the query stage only.

The benchmark compares each resulting display layer, including hidden, with the reference. An FP means that a query was wrongly assigned to the front. An FN means that a front query was lost. Errors include both of those and any deeper or hidden disagreement. Raw frame data separates front, deeper and hidden reuse. Passing a finite test does not prove general correctness.

## Experiments

- **Stationary and zoom.** A point must have the preceding frame's stamp and predate the current admission batch. The pinhole FOV test crops and re-expands the actual projected sample domain at fixed origin. It exercises in-view changes without recompiling the renderer. Previously out-of-view points need fresh classification.
- **Rotation.** Compare the old front-only rule with all layers. For a fixed eye and target, verify the target band is inside both clipping ranges. Test the segment added or removed at the near plane against conservative BVH bounds. The near-cube variant first tests an empty region around the eye once per frame. When this covers both clip distances, it avoids the individual segment checks. The clip stress test alternates a near bound of one world unit with the normal near bound while the panel crosses the clip range.
- **Translation.** The clearance pass tests a fixed radius around the previous eye-to-point segment for front points. It expands hierarchy bounds and tests competing leaf triangle bounds and separating axes, excluding only the target triangle. This measures a separate proof traversal. It does not assume that every pruned node in ordinary nearest-hit traversal proves empty space. Camera steps are 0.002 and 0.025 world units, with radii 0.003 and 0.03 respectively. Combined motion also rotates by 0.005 radians per step.
- **G-buffer.** Use the center surface of each 4×4 tile as a proposed target. Check a volume around its camera segment against all other geometry, including potential subpixel blockers. Reuse requires the exact instance and triangle, a point inside the tested volume and a successful current-ray intersection with the required position, side and alpha. A matching ID alone serves as an unsafe control.
- **Scene changes.** The replay inserts a moving rectangle into the closest-hit routine. Its exact intersection competes with the real BVH at every peel. Try changes of position, width, height, opacity and simultaneous camera motion. Compare invalidation by previous and current projected bounds with a depth-aware version and an intentionally incomplete current-only version. Both bounds are projected into the new view. The depth check allows points in front of both regions. In the combined rule, a clean dynamic region still needs a camera-motion proof.
- **Endpoint and shading changes.** The separate [GPU test](../../../tests/visibilityReuseGPU.spec.ts) uses actual uploaded meshes, instance refits, vertex deformation, texture alpha, emission and base color edits. It tests the original and reconstructed sample positions against the real BVH. The timed lighting control simply holds coverage constant.

## Scope and limitations

Each method starts from the preceding exact classification to isolate single-step errors. Reuse is measured among current in-view queries. The analytic panel does not create cached points or affect the production sampling scheduler. The replay does not measure a full animation pipeline, indirect-light invalidation, or long-term error feedback. Costs include a general-purpose filter and explicit history pass, so they may change with specialization. The experiments use a 32-bit stamped result per handle plus benchmark-only buffers for the reference, decisions, fallback indices and tile flags.

## Reproduction

Use Chrome with GPU timestamps on an RTX 3070. Both scenes use eight layers, all 30 projections, 0.75 layer scaling, diffuse shading, seed 42 and 65,536 jobs per frame. The Reference reflective room runs at 512×384 after 10 warm-up frames. Emerald Square day runs at 1920×1080 after 72. Each run measures 45 frames, alternating method order. The first and reset frames are recorded separately.

```powershell
node scripts/benchmark-reuse.mjs --small
node scripts/benchmark-reuse.mjs
node scripts/report-reuse.mjs
node_modules/.bin/vitest.cmd run tests/visibilityReuse.spec.ts tests/visibilityReuseGPU.spec.ts
```

[Replay code](../../../scripts/support/reuse-lab.mjs) · [GPU checks](../../../scripts/support/reuse-lab.wgsl) · [Reference summary](reference-summary.csv) · [Reference frames](reference-detail.csv) · [Emerald summary](emerald-day-summary.csv) · [Emerald frames](emerald-day-detail.csv)
