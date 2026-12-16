# Selecting a pair inside a concave region

**Choose a region first when both endpoints are free.** On Bistro and Emerald, taking the first valid pair from up to 64 draws produced 13,841 and 12,439 distinct visible connections. The interval scan produced 6,304 and 4,858. Ranking the same draws by their cosine product yielded fewer distinct connections but many more strongly facing ones. When A was fixed, random draws inside its tiles had much the same low yield as scanning with the original concavity mask.

## What changed

The [earlier experiment](visibility-mip-routes.md) picked a random starting pixel A and searched four lines for the farthest mutually facing partner B. Its concavity variant checked the mask of the smallest tile containing both pixels. It never sampled from a list of concave regions. This experiment separates the case where A is already assigned a GI update from the case where either endpoint is free.

The [new sampler](../src/visibility/mipRegions.ts) builds a GPU index over 2×2 through 32×32 tiles of the forward front grid. A bit per tile records eligibility. An inclusive count per 32 tiles allows a random rank to select a tile with a binary search. This costs about 0.29 MiB at 1440p beyond the existing maps. Construction runs once per changed map or eligibility rule. Selection only reads this index, the mip masks and the front equations. No BVH query participates in proposing a pair.

Each attempt chooses two distinct raster pixels uniformly within a uniformly chosen eligible tile. This weights each tile equally, including nested tiles. It is not uniform over area or over all possible pairs. The sampler checks the concavity bits bracketing the chosen direction, using a single bit along an axis or diagonal. It requires the cosine at both ends to exceed 0.05. The reference is an independent any-hit BVH test aimed between the normal-offset endpoints, the same convention for every method.

| Method   | How A and B are chosen                                                                                                                            |
| -------- | ------------------------------------------------------------------------------------------------------------------------------------------------- |
| interval | Fixed A. Scan four directions out to 32 pixels. Maintain the running depth limit over each intervening cell and choose the farthest acceptable B. |
| concave  | Fixed A. Original four-direction scan with the common-tile concavity requirement.                                                                 |
| fixed    | Fixed A. Up to 128 draws of a random level and another pixel in A's tile, accepting the first valid pair.                                         |
| all      | Choose any continuous tile with a concave direction, including flat ones. One draw.                                                               |
| bend     | Require at least one direction marked concave and not convex. One draw.                                                                           |
| retry    | Up to 64 independent bend draws across regions. Stop on first success.                                                                            |
| best     | Same 64 draws as retry. Keep the highest product of the two endpoint cosines.                                                                     |

The 64-draw budget allows up to 128 endpoint reads. The fixed scans inspect up to 128 neighbors plus A. Their total work differs because of early exits, directional tests, rank lookups and memory locality. The same 16,384 jobs per method use seed 42. Results count draws, so an unordered pair can occur many times.

## Measurements

Visible, distinct pair, distinct start pixel, touched pixel and strong counts all use BVH-visible results. Strong requires both cosines to be at least 0.5. Other than the explicit P90, geometry metrics are medians over visible draws. Cos product measures how directly both surfaces face the connection. Normal dot is the dot product between the two camera-facing unit normals. A value near +1 means nearly parallel normals. Distance is measured in projected pixels.

The **transfer proxy** for a white diffuse receiver is `cosA × cosB × areaB / (π × distance²)`, with world-space distance and the differential area subtended by the target pixel on its plane. This is a small-patch approximation. It can be inaccurate for adjacent or grazing footprints. It excludes incident radiance, material response beyond unit diffuse, sampling probabilities and statistical weights. It cannot establish GI convergence, image error or an unbiased lighting estimate.

| Scene     | Method   | Proposed | Visible | Blocked | Distinct pairs | Distinct A | Pixels | Strong | Select ms |
| --------- | -------- | -------: | ------: | ------: | -------------: | ---------: | -----: | -----: | --------: |
| Reference | interval |     1558 |    1558 |       0 |           1546 |       1553 |   3085 |    168 |     0.328 |
| Reference | concave  |       13 |      13 |       0 |             13 |         13 |     26 |      0 |     0.356 |
| Reference | fixed    |       11 |      11 |       0 |             11 |         11 |     22 |      0 |     0.994 |
| Reference | all      |        3 |       3 |       0 |              3 |          3 |      6 |      0 |     0.156 |
| Reference | bend     |      284 |     284 |       0 |            237 |        242 |    426 |      0 |     0.035 |
| Reference | retry    |    10993 |   10993 |       0 |           1217 |       1432 |   1599 |      0 |     2.205 |
| Reference | best     |    10993 |   10993 |       0 |           1193 |       1406 |   1564 |      0 |     2.643 |
| Bistro    | interval |     6338 |    6326 |      12 |           6304 |       6314 |  12470 |    577 |     0.306 |
| Bistro    | concave  |      411 |     410 |       1 |            409 |        409 |    816 |     33 |     0.350 |
| Bistro    | fixed    |      416 |     413 |       3 |            411 |        412 |    818 |     19 |     1.855 |
| Bistro    | all      |      126 |     124 |       2 |            124 |        124 |    248 |      5 |     0.027 |
| Bistro    | bend     |     2809 |    2782 |      27 |           2708 |       2710 |   5254 |    142 |     0.072 |
| Bistro    | retry    |    16384 |   16185 |     199 |          13841 |      13722 |  23489 |    779 |     0.848 |
| Bistro    | best     |    16384 |   16119 |     265 |           8657 |       9014 |  12850 |   6549 |     0.640 |
| Emerald   | interval |     4961 |    4871 |      90 |           4858 |       4864 |   9587 |    505 |     0.254 |
| Emerald   | concave  |      306 |     303 |       3 |            303 |        303 |    602 |     22 |     0.302 |
| Emerald   | fixed    |      327 |     322 |       5 |            321 |        322 |    638 |     16 |     0.363 |
| Emerald   | all      |      119 |     119 |       0 |            117 |        118 |    234 |      9 |     0.020 |
| Emerald   | bend     |     3395 |    3365 |      30 |           3164 |       3183 |   6001 |    172 |     0.013 |
| Emerald   | retry    |    16384 |   16233 |     151 |          12439 |      12565 |  19899 |    875 |     0.152 |
| Emerald   | best     |    16384 |   16346 |      38 |           6073 |       6947 |   9037 |   7661 |     0.432 |

| Scene     | Method   | Cos product | Normal dot | Distance px | Transfer proxy |     P90 |
| --------- | -------- | ----------: | ---------: | ----------: | -------------: | ------: |
| Reference | interval |      0.1285 |     0.0000 |        32.0 |        4.07e-5 | 2.56e-4 |
| Reference | concave  |      0.0076 |     0.9737 |         2.0 |        8.72e-4 | 3.25e-3 |
| Reference | fixed    |      0.0062 |     0.9821 |         1.0 |        1.11e-3 | 8.39e-3 |
| Reference | all      |      0.0060 |     0.9830 |         1.4 |        6.21e-4 | 6.21e-4 |
| Reference | bend     |      0.0087 |     0.9743 |         1.0 |        2.10e-3 | 6.71e-3 |
| Reference | retry    |      0.0087 |     0.9751 |         1.0 |        2.02e-3 | 5.86e-3 |
| Reference | best     |      0.0105 |     0.9692 |         1.0 |        2.42e-3 | 7.23e-3 |
| Bistro    | interval |      0.0933 |     0.0913 |        23.0 |        8.33e-5 | 2.25e-3 |
| Bistro    | concave  |      0.1021 |     0.6952 |         2.0 |        6.40e-3 | 6.86e-2 |
| Bistro    | fixed    |      0.0725 |     0.7071 |         2.0 |        5.40e-3 | 4.14e-2 |
| Bistro    | all      |      0.0703 |     0.7072 |         1.0 |        1.28e-2 | 7.92e-2 |
| Bistro    | bend     |      0.0773 |     0.7071 |         1.4 |        1.32e-2 | 8.60e-2 |
| Bistro    | retry    |      0.0756 |     0.7071 |         1.4 |        1.32e-2 | 8.53e-2 |
| Bistro    | best     |      0.3391 |     0.0000 |         1.0 |        9.74e-2 | 3.43e-1 |
| Emerald   | interval |      0.1225 |     0.0000 |        19.0 |        1.60e-4 | 6.48e-3 |
| Emerald   | concave  |      0.1162 |     0.5986 |         1.0 |        9.73e-3 | 9.51e-2 |
| Emerald   | fixed    |      0.0858 |     0.5986 |         1.4 |        8.37e-3 | 7.01e-2 |
| Emerald   | all      |      0.0900 |     0.6001 |         1.4 |        1.37e-2 | 1.24e-1 |
| Emerald   | bend     |      0.0874 |     0.5994 |         1.0 |        1.54e-2 | 9.88e-2 |
| Emerald   | retry    |      0.0894 |     0.5994 |         1.0 |        1.51e-2 | 1.04e-1 |
| Emerald   | best     |      0.3949 |    -0.0000 |         1.0 |        1.33e-1 | 3.35e-1 |

## Why the original mask accepted so few connections

The first table counts eligible tiles at each level. Flat regions can be simultaneously convex and concave. Requiring a bend filters those out without changing the underlying maps. The index GPU time includes computing eligibility words and constructing the rank prefix.

| Scene     | Filter |    2×2 |    4×4 |   8×8 | 16×16 | 32×32 | Index ms |
| --------- | ------ | -----: | -----: | ----: | ----: | ----: | -------: |
| Reference | all    | 859244 | 208339 | 50309 | 12005 |  2798 |    1.395 |
| Reference | bend   |   5857 |   1211 |   202 |    94 |    46 |    1.631 |
| Bistro    | all    | 800822 | 170599 | 33781 |  6165 |  1023 |    0.241 |
| Bistro    | bend   |  31440 |   9078 |  2414 |   592 |   109 |    1.252 |
| Emerald   | all    | 521360 | 103697 | 20107 |  3766 |   605 |    0.171 |
| Emerald   | bend   |  18370 |   3626 |   416 |    41 |     1 |    0.170 |

For each visible pair produced by the interval scan, we tested the original mask of its smallest common tile, including levels larger than 32 pixels. The first four outcomes after Visible are mutually exclusive. The last column independently counts oversized tiles. The scan and the mask selector can choose different B pixels, so the Pass count here differs from the number of successful jobs when scanning for any acceptable partner.

| Scene     | Visible | Different instances | Same instance, discontinuous tile | Direction fails | Pass | Tile wider than 32 |
| --------- | ------: | ------------------: | --------------------------------: | --------------: | ---: | -----------------: |
| Reference |    1558 |                1250 |                               307 |               1 |    0 |               1456 |
| Bistro    |    6326 |                3654 |                              2476 |             150 |   46 |               4115 |
| Emerald   |    4871 |                2076 |                              2610 |              98 |   87 |               3019 |

## Interpretation

- **Where the pairs disappeared.** In Reference, 1,250 of the interval scan's 1,558 visible pairs crossed instances. Our [continuity test](../src/visibility/mipShader.ts) fails at every instance change. Of the remaining 308, all but one failed tile continuity. Across all three scenes, the common tile was wider than 32 pixels for 8,590 of 12,755 visible interval pairs despite their short projected span. Crossing a grid split can require a much larger parent. This leaves a lot of unrelated geometry in the test.
- **Location versus direction.** Randomizing B alone did little to improve yield. Sampling both pixels from tiles with an actual bend helped dramatically. A single draw found 284, 2,782 and 3,365 visible pairs respectively. The first successful draw from 64 tries increased those to 10,993, 16,185 and 16,233. On Reference that first-success count represents only 1,217 distinct connections, with nearly parallel normals on the typical pair.
- **Geometric utility.** On Bistro and Emerald, selecting the best-facing random pair raised the median cosine product to 0.339 and 0.395. The original scan prioritized projected distance. Both the change in endpoint freedom and the new ranking objective matter. The median one-pixel span accounts for much of the rise in the transfer proxy. On Reference no region-first pair reached the strong criterion. Lighting, materials and convergence need a separate comparison.
- **Limits.** Even the best-facing selection produced 265 blocked proposals in Bistro and 38 in Emerald. A raster tile is still approximate. Selecting regions also heavily favors tiny bends. For lighting, retain wider sampling support and avoid assigning equal Monte Carlo weight to these overlapping, preferentially selected pairs. For a fixed starting sample, the next promising experiment is continuity along the actual segment, especially across instance seams, rather than requiring a continuous square tile.

## Reproducibility

The [benchmark](../scripts/support/mip-region-experiment.mjs) uses the RTX 3070, Chrome, full source scenes, eight geometry layers scaled by 0.75, secondary depth 128 and all 30 projections. Pair selection uses the front camera grid only. The [raw measurements](visibility-mip-results/regions-1440p.jsonl) contain the counts and GPU timing samples. Normal dot is the negative of the raw opposition field. Timing is the median of five measurements of 16 GPU repetitions. Selection assumes existing maps and a ready index. Map construction, CPU inspection, BVH validation and readback are excluded. Clocks varied significantly between short dispatches. The Reference repeat overlapped Emerald asset loading. Small timing differences should not be used to rank the methods.

```powershell
$env:MIP_EXPERIMENT = 'regions'
$env:MIP_WIDTH = '2560'
$env:MIP_HEIGHT = '1440'
node scripts/benchmark-visibility-mips.mjs reference bistro-exterior emerald-day
node node_modules/vitest/vitest.mjs --run tests/visibilityMips.spec.ts
```

For the diagnostic API, pass `{regions: {strict: true, tries: 64, best: true}}` to `renderer.queryVisibilityMips`. The input array sets the job count. Only the fixed variant uses the input positions. Each successful result exposes the two front-grid pixel indices. The sampler assumes a fixed diagnostic seed. This experiment changes neither the production GI distribution nor the cache admission rules.
