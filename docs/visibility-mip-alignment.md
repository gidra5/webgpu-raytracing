# Importance sampling from alignment maps

**Squared cosine produced the most strongly facing visible draws in all three scenes.** It concentrated the sampling distribution. Plain cosine kept more distinct links. Geometric seams and interval splitting increased the pool available for sampling, with errors that make the same split less attractive as a general clearance test. These are diagnostics only.

## Construction

The [alignment map](../src/visibility/mipAlignment.ts) is an optional GPU proposal distribution for **two free endpoints**. It runs on the forward camera front grid. It does not yet change production lighting, cache admission or GI. For background, see [sampling within concavities](visibility-mip-regions.md).

1. Take the first five levels of the existing visibility hierarchy, corresponding to tiles 2, 4, 8, 16 and 32 pixels wide. Each tile has up to four children. Use the lower central pixel of each child as its representative, clipping the child to the real image extent. A missing child contributes no links.
2. Each tile considers the two horizontal and two vertical connections between representatives. Each unordered pair belongs to the lowest tile containing both pixels. The endpoints are real front-surface samples at raster centers. The support is limited to these links, so the method cannot propose every possible surface pair.
3. Require geometric eligibility as described below. Let d be the unit direction from A to B. Form the two cosines `a = dot(nA, d)` and `b = dot(nB, -d)` with the same camera-facing geometric normals used in the earlier benchmark. Both must exceed 0.05.
4. Each link gets one byte. Zero means ineligible. Uniform uses one for every eligible link. Cosine uses `max(1, round(255 × a × b))`. Squared uses `max(1, round(255 × (a × b)²))`. Quantization preserves nonzero support even at grazing angles. The map packs all four bytes into a single 32-bit word.
5. For each block of 32 tiles, reduce the weights and write an inclusive prefix. The [region index](../src/visibility/mipRegions.ts) already supplies the parallel prefix and binary search. A random integer in the full weight range selects a block. Scan its local weights to select a link, then randomly reverse it with probability 1/2. The returned directed probability mass is `weight / (2 × totalWeight)`. This is discrete mass on the supported links. It is not a solid-angle density.
6. Reuse the map until geometry or a relevant option changes. Rebuild the index after switching selection methods, seam handling or weights. An empty distribution returns no pair. No BVH traversal is involved during construction or selection.

At 2560×1440 this uses 4,910,400 bytes for scores and 306,904 bytes for the shared rank index, for about 4.98 MiB in total, in addition to the existing mipmaps. Packed scores are allocated only after requesting alignment sampling. The sampler uses a 32-bit prefix and rejects layouts where even the worst-case sum could overflow.

## Surface continuity and interval splitting

- **Original** requires matching object instances, valid surface equations, height agreement at both ends of each shared edge, and a continuous common tile with the directional concavity bit.
- **Geometry** removes the instance equality requirement. It retains both edge-height comparisons, the slope tests and rejection of missing, degenerate or cutout equations. Separate objects that meet may now be continuous. This remains a sampled test.
- **Split** keeps instance equality inside each child. When the parent is discontinuous and the two endpoint children share an edge, [split the projected chord](../src/visibility/mipQuery.ts) at the exact shared boundary. Evaluate the two one-sided height limits independently at the cut. Require both intervals to have clearance on the same side, and require a valid directional mask on each non-leaf child. Endpoints on a surface use the inward slope. Two diagonally opposite children can require a third interval, so this shortcut declines them. A split that cannot prove clearance under these assumptions leaves the layer uncertain.
- **Combined** permits geometric seams inside each tile and applies the two-interval test where the parent is still discontinuous.

The alignment sampler uses the camera side of the front layer. Arbitrary visibility queries may also apply the split to deeper layers and side projections, including their nonlinear depth addressing. Another projection may still vote clear under the ordinary query policy. Occlusion requires a verified finite-triangle hit in the benchmark. A sampled clearance decision can miss geometry absent from a raster cell.

## Pair measurements

Each row uses 16,384 draws with replacement. Links counts all eligible unordered pairs. Blocked counts proposed segments rejected by an independent BVH check between normal-offset endpoints. Distinct counts unique visible unordered pairs. Strong counts visible draws with both cosines at least 0.5, including repeats. The cosine product, distance in pixels and transfer proxy are medians over visible draws. The proxy is the [same differential diffuse estimate](visibility-mip-regions.md) as before. It can be inaccurate for one-pixel separations and does not predict actual radiance or convergence.

Build is the GPU time in milliseconds for weight construction and the rank prefix on top of existing maps. Draw is the time for generating all 16,384 directed pairs using that index. Upload, readback and BVH validation are excluded. Timings varied with GPU clocks, particularly on short dispatches. Small differences between configurations should be treated cautiously.

| Scene     | Seams    | Weights | Links | Blocked | Distinct | Strong | Cos product | Pixels | Transfer proxy | Build ms | Draw ms |
| --------- | -------- | ------- | ----: | ------: | -------: | -----: | ----------: | -----: | -------------: | -------: | ------: |
| Reference | original | uniform |   502 |       0 |      502 |      0 |       0.009 |    1.0 |        2.35e-3 |    0.929 |   0.028 |
| Reference | original | cosine  |   502 |       0 |      502 |      0 |       0.016 |    1.0 |        4.60e-3 |    1.010 |   0.031 |
| Reference | split    | uniform |  3070 |       3 |     3053 |    402 |       0.055 |    1.0 |        9.29e-3 |    0.995 |   0.026 |
| Reference | split    | cosine  |  3070 |       4 |     2339 |   1793 |       0.195 |    1.0 |        5.47e-2 |    0.935 |   0.026 |
| Reference | geometry | uniform |  1026 |       0 |     1026 |     87 |       0.059 |    1.0 |        3.59e-3 |    0.642 |   0.026 |
| Reference | geometry | cosine  |  1026 |       0 |      893 |    394 |       0.199 |    1.0 |        1.70e-2 |    0.601 |   0.025 |
| Reference | combined | uniform |  3295 |       5 |     3275 |    441 |       0.061 |    1.0 |        8.16e-3 |    0.715 |   0.028 |
| Reference | combined | cosine  |  3295 |       1 |     2488 |   1771 |       0.199 |    1.0 |        4.92e-2 |    0.657 |   0.023 |
| Reference | combined | squared |  3295 |       0 |     2408 |   3422 |       0.257 |    1.0 |        7.09e-2 |    1.219 |   0.029 |
| Bistro    | original | uniform | 25316 |     199 |    11885 |   1302 |       0.088 |    1.0 |        2.00e-2 |    4.209 |   0.040 |
| Bistro    | original | cosine  | 25316 |     284 |     9697 |   4396 |       0.240 |    1.0 |        5.93e-2 |    0.372 |   0.015 |
| Bistro    | split    | uniform | 44220 |     167 |    13496 |   1424 |       0.092 |    1.0 |        2.12e-2 |    0.556 |   0.023 |
| Bistro    | split    | cosine  | 44220 |     154 |    11834 |   4578 |       0.264 |    1.0 |        6.82e-2 |    1.004 |   0.028 |
| Bistro    | geometry | uniform | 32214 |     205 |    12740 |   1585 |       0.105 |    1.0 |        2.11e-2 |    0.362 |   0.014 |
| Bistro    | geometry | cosine  | 32214 |     183 |    10799 |   4997 |       0.280 |    1.0 |        6.25e-2 |    0.603 |   0.023 |
| Bistro    | combined | uniform | 45084 |     150 |    13629 |   1404 |       0.094 |    1.0 |        2.10e-2 |    0.425 |   0.014 |
| Bistro    | combined | cosine  | 45084 |     168 |    11874 |   4712 |       0.275 |    1.0 |        6.51e-2 |    0.664 |   0.023 |
| Bistro    | combined | squared | 45084 |     161 |     9629 |   7840 |       0.411 |    1.0 |        1.09e-1 |    1.082 |   0.031 |
| Emerald   | original | uniform | 15519 |     169 |     9953 |   1143 |       0.098 |    1.0 |        1.97e-2 |    0.774 |   0.033 |
| Emerald   | original | cosine  | 15519 |      76 |     7858 |   3944 |       0.245 |    1.0 |        6.99e-2 |    0.879 |   0.033 |
| Emerald   | split    | uniform | 31184 |     200 |    12559 |   1927 |       0.122 |    1.0 |        2.83e-2 |    1.041 |   0.033 |
| Emerald   | split    | cosine  | 31184 |     118 |    10825 |   5325 |       0.320 |    1.0 |        1.02e-1 |    0.970 |   0.028 |
| Emerald   | geometry | uniform | 23269 |     136 |    11706 |   1994 |       0.129 |    1.0 |        3.01e-2 |    0.304 |   0.014 |
| Emerald   | geometry | cosine  | 23269 |      83 |     9824 |   5180 |       0.325 |    1.0 |        1.02e-1 |    0.306 |   0.021 |
| Emerald   | combined | uniform | 31978 |     235 |    12688 |   1853 |       0.121 |    1.0 |        2.68e-2 |    0.467 |   0.015 |
| Emerald   | combined | cosine  | 31978 |     125 |    10971 |   5144 |       0.316 |    1.0 |        9.96e-2 |    0.430 |   0.015 |
| Emerald   | combined | squared | 31978 |     132 |     9166 |   7786 |       0.410 |    1.0 |        1.44e-1 |    0.948 |   0.042 |

## Comparison with random trials inside concavities

The comparison uses the [previous capture](visibility-mip-results/regions-1440p.jsonl) of the best-facing of 64 random proposals. Both experiments used 16,384 jobs per scene. The new rows use both seam changes. Their candidate locations, support and weighting differ from the earlier sampler. The uniform row isolates the weighting effect within the new sampler. The effective link count is the reciprocal of the sum of squared probabilities over unordered links. A lower count indicates a more concentrated distribution. The earlier rejection sampler has no comparable recorded probabilities.

| Scene     | Method     | Visible | Distinct visible | Strong | Median cosine product | Draw ms | Effective links |
| --------- | ---------- | ------: | ---------------: | -----: | --------------------: | ------: | --------------: |
| Reference | Best of 64 |   10993 |             1193 |      0 |                 0.010 |   2.643 |               — |
| Reference | uniform    |   16379 |             3275 |    441 |                 0.061 |   0.028 |            3295 |
| Reference | cosine     |   16383 |             2488 |   1771 |                 0.199 |   0.023 |            1544 |
| Reference | squared    |   16384 |             2408 |   3422 |                 0.257 |   0.029 |             865 |
| Bistro    | Best of 64 |   16119 |             8657 |   6549 |                 0.339 |   0.640 |               — |
| Bistro    | uniform    |   16234 |            13629 |   1404 |                 0.094 |   0.014 |           45084 |
| Bistro    | cosine     |   16216 |            11874 |   4712 |                 0.275 |   0.023 |           23315 |
| Bistro    | squared    |   16223 |             9629 |   7840 |                 0.411 |   0.031 |           11206 |
| Emerald   | Best of 64 |   16346 |             6073 |   7661 |                 0.395 |   0.432 |               — |
| Emerald   | uniform    |   16149 |            12688 |   1853 |                 0.121 |   0.015 |           31978 |
| Emerald   | cosine     |   16259 |            10971 |   5144 |                 0.316 |   0.015 |           18149 |
| Emerald   | squared    |   16252 |             9166 |   7786 |                 0.410 |   0.042 |           10620 |

## Independent visibility measurements

This table asks a different question. Given a fixed segment, how often can the maps decide it? The original [four segment groups](visibility-mip-e2e.md) each contain 16,384 inputs. Local clear and local missed are for the local group alone. The remaining columns cover all 65,536 segments. Clear and blocked errors mean missed occlusions and false occlusions. Added counts newly clear votes relative to Original, including Added wrong. Lost counts originally clear votes no longer accepted. GPU milliseconds cover classification alone. The aligned pair validation above uses a different workload and endpoint convention.

| Scene     | Rule     | Local clear | Local missed | Clear | Clear errors | Blocked errors | Added | Added wrong | Lost | Classify ms |
| --------- | -------- | ----------: | -----------: | ----: | -----------: | -------------: | ----: | ----------: | ---: | ----------: |
| Reference | original |        9862 |           45 | 26593 |           51 |              0 |     0 |           0 |    0 |       0.293 |
| Reference | split    |        9984 |           47 | 26717 |           53 |              0 |   124 |           2 |    0 |       1.163 |
| Reference | geometry |        9869 |           45 | 26600 |           51 |              0 |     7 |           0 |    0 |       0.267 |
| Reference | combined |        9991 |           47 | 26724 |           53 |              0 |   131 |           2 |    0 |       0.451 |
| Bistro    | original |        1569 |           53 | 17666 |           54 |              0 |     0 |           0 |    0 |       0.133 |
| Bistro    | split    |        1706 |           64 | 17803 |           65 |              0 |   137 |          11 |    0 |       0.342 |
| Bistro    | geometry |        1567 |           52 | 17664 |           53 |              0 |     0 |           0 |    2 |       0.136 |
| Bistro    | combined |        1705 |           63 | 17802 |           64 |              0 |   138 |          11 |    2 |       0.322 |
| Emerald   | original |        2900 |          206 | 17174 |          210 |              0 |     0 |           0 |    0 |       0.140 |
| Emerald   | split    |        2975 |          220 | 17249 |          224 |              0 |    75 |          14 |    0 |       0.312 |
| Emerald   | geometry |        2905 |          206 | 17179 |          210 |              0 |     8 |           3 |    3 |       0.129 |
| Emerald   | combined |        2990 |          225 | 17264 |          229 |              0 |    93 |          22 |    3 |       0.553 |

## What to take forward

- Geometry-only continuity increased support from 502 to 1,026 links in Reference, 25,316 to 32,214 in Bistro, and 15,519 to 23,269 in Emerald. Joining surfaces still requires the two edge height checks. A change in material or object alone no longer implies a geometric hole when this option is enabled.
- With both changes, the three candidate pools contained 3,295, 45,084 and 31,978 links. Squared weighting produced 3,422, 7,840 and 7,786 strongly facing visible draws, respectively. Plain cosine preserved greater endpoint diversity. Evaluate both under actual GI sampling before choosing a default. Repeated connections supply correlated information. These links typically span one projected pixel, and the map has no support for many longer connections.
- Reusing the squared map took 0.029–0.042 ms per 16,384 draws. Building that map took another 0.948–1.219 ms per changed geometry state, beyond the shared mip construction. Whole-frame performance depends on how many times the map is reused. The earlier best-of-64 comparison came from another run. Clock variation precludes a precise speedup claim.
- The combined sampler yielded zero, 161 and 132 blocked draws under squared weighting. For arbitrary queries the combined rule increased false clear answers from 51 to 53, 54 to 64 and 210 to 229. On Emerald the split alone added 75 clear answers and 14 of them were wrong. Keep the split optional and use independent verification when an occlusion error is unacceptable. The angle score alone cannot establish visibility.

The [conservative rasterization follow-up](visibility-mip-conservative.md) checks the entire directed link population against the BVH, including links missed by random draws.

## Use and reproduction

After rendering a frame with multiview geometry, the [diagnostic API](../src/visibility/mips.ts) accepts these options.

```ts
const batch = await renderer.queryVisibilityMips(inputs, {
  build: {
    shared: true,
    multi: true,
    fused: true,
    packed: true,
    geometricSeams: true,
  },
  splitIntervals: true,
  regions: { alignment: 'cosine', seed: 42 },
});
const { from, to, probability } = batch.results[0].pair ?? {};
```

The input array length sets the job count. The map chooses both endpoint indices, independently of the supplied positions. For another draw sequence change the seed. The caller must handle an empty candidate set. Use `regions.alignment` with `'uniform'`, `'cosine'` or `'squared'`. For ordinary visibility classification omit `regions` and supply actual segment endpoints. Both changes to visibility testing are opt-in. No production renderer settings or lighting weights were changed.

The [benchmark](../scripts/support/mip-region-experiment.mjs) ran on an RTX 3070 with full source scenes, 2560×1440, eight layers, 0.75 layer scale, all 30 projections, secondary depth 128, seed 42 and a 64 MiB lighting pool cap. GPU times are medians over five measurements, each averaging 16 repetitions. The [raw results](visibility-mip-results/alignment-1440p.jsonl) include timings and per-group errors. The GPU tests include a flat wall, a concave corner across different objects, a real depth discontinuity, empty and nonempty distributions, index invalidation and the probability of the sampled direction.

```powershell
$env:MIP_EXPERIMENT = 'alignment'
$env:MIP_WIDTH = '2560'
$env:MIP_HEIGHT = '1440'
node scripts/benchmark-visibility-mips.mjs reference bistro-exterior emerald-day
node node_modules/vitest/vitest.mjs --run tests/visibilityMips.spec.ts
```
