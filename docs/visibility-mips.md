# Projected visibility mipmaps

See [whole-footprint visibility mipmaps](visibility-mip-footprints.md) for conservative triangle lists, patch resolution and the alignment comparison.

This experiment classifies a world-space segment from the current multilayer raster. It runs on demand, independently of the boundary overlay. Normal rendering keeps its existing visibility checks. No permanent region IDs or new fields are added to samples.

See [build optimizations, captured failures and replay instructions](visibility-mip-experiments.md) for the follow-up experiments. The measurements below describe the original layout.

See [end-to-end visibility measurements](visibility-mip-e2e.md) for the GPU fallback and equation storage comparison.

See [pair generation and visibility routing](visibility-mip-routes.md) for camera-grid proposals, front-triangle tests and short-segment clearance.

See [sampling inside concave regions](visibility-mip-regions.md) for the fixed-start and free-endpoint comparisons.

See [importance sampling from alignment maps](visibility-mip-alignment.md) for weighted pair generation, geometric seams and two-interval queries.

## Use

After a frame with the adaptive cache and secondary projections, call

```ts
const run = await renderer.queryVisibilityMips(
  [{ a: [0, 0, 1], b: [0, 0, -1] }],
  { reference: true }
);
console.log(run.results[0]);
await renderer.releaseVisibilityMips();
```

Each endpoint accepts an optional world normal (`normalA`, `normalB`). Both the field and the optional BVH reference evaluate the same offset, open segment. A decision is 1 for visible, 0 for blocked and null for uncertain. Conflicting votes are a subset of uncertain results. With `reference: true` the renderer traces every segment in a separate pass for comparison. A caller needing a complete answer should trace uncertain segments. Raster decisions themselves are approximate.

Only the first query builds the maps. A geometry rebuild, scene revision or camera change invalidates them. The next query builds the current maps again. `rebuild: true` forces construction for profiling. `prune: false` moves the depth rejection after the endpoint reads. Map allocations are tracked as diagnostics and released on request or scene disposal.

## Construction

Each projection and layer uses its actual scaled grid. The base pass converts the raster triangle plane to an affine function of two projective coordinates. For the camera grid these are x/z and y/z, with height −1/z. For side grids the coordinates are one angular coordinate and −1/z, with height given by the signed remaining angular coordinate. The existing logarithmic depth mapping selects side-grid rows. It is inverted at cell corners before computing bounds. This keeps projected segments straight in the coordinates used to compare slopes.

A base entry stores the two derivatives, constant term and existing instance identity in 16 bytes. A mip entry uses 32 bytes. It stores minimum and maximum height over the cell corners, componentwise gradient minima and maxima, and packed validity masks. Each mask contains a continuity bit, four convexity bits and four concavity bits for the two axes and two diagonals. The reduction combines 2×2 children with MIN, MAX and bitwise AND. It also retains the outward positive X and Y edge masks to test seams inside larger parents. Empty cells contribute no extrema. Holes, degenerate planes, alpha-tested geometry, instance changes and disagreement between the two predicted heights at a shared edge prevent continuity across that tile. An isolated empty projection has no vote.

## Query

1. Project both points to the owning camera view and its eligible side planes. Segments lacking a shared view or outside its depth bounds are uncertain. Each side raster covers one signed half, so both points must be inside that half.
2. For each layer, scale both projected addresses to its dimensions. The highest differing bit of the two integer addresses gives the smallest common tile. Check the segment height range against that tile before reading leaf equations.
3. On a continuous layer, opposite endpoint signs indicate a crossing. For an endpoint on the layer, use the derivative into the segment. A tangency is uncertain.
4. On the same side, positive clearance above a convex layer or negative clearance below a concave layer supports visibility. General directions use the bracketing directions in the same octant. If the sign test is inconclusive, bound signed clearance from both endpoints using the gradient extrema. A strictly positive lower envelope also rules out a crossing.
5. A plane votes visible only if every represented layer can be excluded and the segment does not run behind a full stack. A separating layer can vote blocked even if other layers are incomplete. Conflicting results remain uncertain.

Matching uses position and layer lookups only. Independently sorted layers can change correspondence near silhouettes. Sparse coverage can miss thin occluders and side projections can lose edge-on surfaces. There is no conservative rasterization or guarantee that accepted queries match original geometry.

## Reproduce

```powershell
node scripts/benchmark-visibility-mips.mjs reference bistro-exterior emerald-day
node node_modules/vitest/vitest.mjs --run tests/visibilityMips.spec.ts
```

The benchmark uses 512×384, eight layers at 0.75 scale, secondary depth 128, and 30 projections. Set `MIP_WIDTH`, `MIP_HEIGHT`, `MIP_LAYERS` or `MIP_COUNT` to override the defaults. Each group contains 16,384 segments sampled with seed 42. Local pairs come from a 33×33 front-surface neighborhood, with random fallback. Broad pairs use independently chosen front surfaces. Crossing rays span 90–110% of a front hit's camera distance. Free-space controls span 40–80%. The BVH supplies ground truth, including for the controls. These are diagnostic query distributions, not a measured distribution of ray jobs.

GPU timestamps separate extraction, mip reduction, projection queries and BVH traversal. Query times exclude upload, readback, pipeline creation and fallback tracing. Map bytes exclude temporary batch input and output. Raw timings and decision counts are written under `.cache/visibility-mips/`.

## Measurements on the RTX 3070

GPU milliseconds per batch of 65,536 segments. Each timing is the median of five warm measurements, each averaged over 16 consecutive repetitions on the GPU. Column medians are independent. Build includes extraction and all mip reductions across 30 projections, excluding existing G-buffer rasterization. The first three runs use 512×384 and 35.79 MiB per scene (1,400,405 base cells and 471,119 higher-level nodes). Reference at 2560×1440 uses 379.88 MiB (14,917,812 base cells and 4,987,266 higher-level nodes). Stationary queries reuse these maps.

| Scene              | Extract | Reduce | Total build | Early depth check | Late depth check | BVH alone |
| ------------------ | ------: | -----: | ----------: | ----------------: | ---------------: | --------: |
| Reference          |    0.16 |   0.18 |        0.34 |              0.11 |             0.12 |      0.24 |
| Bistro exterior    |    0.20 |   0.17 |        0.37 |              0.12 |             0.12 |      2.17 |
| Emerald Square day |    0.21 |   0.19 |        0.40 |              0.11 |             0.12 |      1.52 |
| Reference 1440p    |    2.10 |   1.58 |        3.68 |              0.16 |             0.17 |      0.22 |

Each row covers 16,384 segments. Decided is the share with a non-null answer. Error is the share of those decisions that disagreed with the BVH. False visible means a missed blocker. False blocked means a clear segment was rejected. Conflicts are included in unknown. Skipped counts early depth exclusions divided by visited layer tiles, including empty tiles in the denominator. It measures logical exclusions. The compiler may already defer loads in the late-check shader.

| Scene              | Segment group | Decided |  Error | False visible | False blocked | Unknown | Conflicts | Skipped |
| ------------------ | ------------- | ------: | -----: | ------------: | ------------: | ------: | --------: | ------: |
| Reference          | local         |  45.75% |  4.78% |           357 |             1 |    8889 |         2 |   9.32% |
| Reference          | broad         |   2.26% | 11.32% |            42 |             0 |   16013 |         0 |  10.00% |
| Reference          | crossing      |  41.31% |  0.00% |             0 |             0 |    9615 |      9615 |   8.72% |
| Reference          | free          |  99.98% |  0.12% |             0 |            20 |       3 |         3 |  11.78% |
| Bistro exterior    | local         |   7.15% | 16.47% |           166 |            27 |   15212 |         0 |  11.67% |
| Bistro exterior    | broad         |   0.19% | 22.58% |             6 |             1 |   16353 |         0 |   1.55% |
| Bistro exterior    | crossing      |  96.00% |  0.01% |             0 |             2 |     656 |       656 |  10.65% |
| Bistro exterior    | free          |  97.68% |  0.30% |             0 |            48 |     380 |         0 |  25.49% |
| Emerald Square day | local         |  16.24% | 20.56% |           540 |             7 |   13723 |         4 |   9.07% |
| Emerald Square day | broad         |   0.79% | 20.93% |            27 |             0 |   16255 |         0 |   3.88% |
| Emerald Square day | crossing      |  75.54% |  0.00% |             0 |             0 |    4007 |      4007 |   7.82% |
| Emerald Square day | free          |  87.26% |  0.94% |             1 |           134 |    2088 |         7 |  18.99% |
| Reference 1440p    | local         |  60.52% |  0.99% |            97 |             1 |    6468 |         1 |   8.94% |
| Reference 1440p    | broad         |   2.31% |  9.52% |            36 |             0 |   16006 |         0 |   8.62% |
| Reference 1440p    | crossing      |  33.78% |  0.00% |             0 |             0 |   10850 |     10850 |   9.39% |
| Reference 1440p    | free          |  99.99% |  0.00% |             0 |             0 |       1 |         1 |  11.91% |

## Interpretation

- Moving the depth check ahead of the two endpoint lookups preserved every decision and conflict flag across all four runs. The median query difference was at most 0.01 ms. The check still needs the shared tile, and for endpoints in the same base cell it already has to read the leaf.
- The free-space and crossing controls are much easier than arbitrary connections. Even in Reference at 1440p, the planes disagreed on 10,850 of 16,384 crossing segments. Almost all broad pairs need another test. A small segment can straddle a large tile boundary, so unrelated holes and discontinuities can invalidate the whole tile.
- For Reference, the fraction of local pairs decided rose from 45.75% to 60.52% and the conditional error fell from 4.78% to 0.99%. The 33×33 neighborhood spans a smaller angle at higher resolution and the aspect ratio changed. These are different query populations.
- Of the 547 wrong local decisions in Emerald Square, 540 missed a blocker. Tracing only unknowns would leave these errors intact. The standalone query times exclude any such fallback. Keep the current visibility path while investigating disagreement across projections and gaps in raster coverage.
