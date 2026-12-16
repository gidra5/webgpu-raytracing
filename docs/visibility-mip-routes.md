# Selecting visible surface pairs and routing visibility queries

The most useful result was in choosing the second endpoint. Maintaining a running depth bound produced many more visible pairs than a strict common-tile test. The resulting pairs are still approximate. The test also exposed a large difference between two conventions for offsetting rays near the target.

For arbitrary input queries, the fastest consistent case was a known front crossing. A single G-buffer triangle with an exact finite intersection test and fallback was enough for those segments. General surface-to-surface queries still frequently need BVH traversal. No production defaults changed.

## Choosing the endpoints

This experiment gives the GPU 16,384 seed points on the forward camera surface. The [selection shader](../src/visibility/mipPairs.ts) reprojects each seed onto that grid and chooses a second pixel up to 32 pixels away along a row or column. It picks the farthest eligible endpoint over the four directions, with a fixed direction order for ties. A valid connection requires both camera-facing geometric normals to have cosine above 0.05 toward the other point. Invalid, empty or alpha-tested cells stop that scan. Flat patches cannot connect to themselves under this rule. The result is a pair of front-grid indices, not a visibility decision for the input segment.

This is a test of pair generation for lighting. No visibility trace participates in selection. We reconstruct the selected endpoints and run BVH traversal separately to evaluate them. A directionally restricted, farthest-point choice does not sample the full lighting integral. These proposals would need an appropriate sampling distribution and weights before use in GI.

- **Facing** keeps just the facing and valid-run requirements.
- **Concave** additionally requires continuity and the matching directional concavity bit of the smallest common mip tile. The tile includes pixels away from the chosen row or column. A seam anywhere in the tile can invalidate it.
- **Horizon** uses the fact that the projected line is straight in angular coordinates and height `h = -1/z`. A candidate at step `j` has slope `(h[j] - h[0])/j`. To pass in front of all previous cell centers, this slope must be below the minimum seen so far, starting at the first surface's tangent. The candidate's own tangent must point back toward the first surface.
- **Interval** updates the same running bound using both ends of each intermediate cell's tangent plane, with a small clearance margin. This accounts for sloped surfaces between cell centers. A single raster sample can still miss real geometry in the cell.

The selector reads resident plane equations. Only the concavity variant needs the higher levels, although this harness builds the same maps once for all four. Timing covers the selection dispatch on existing maps, excluding CPU seed preparation, validation and readback. BVH time is for the smaller batch of selected pairs, and is particularly sensitive to GPU clock changes and small dispatch sizes. Visibility rates count seed attempts, including possible repeated points.

**Blocked** uses the renderer's original ray offset convention. Both endpoints are displaced along their normals, then the ray travels parallel to its original direction. Its actual end can be laterally displaced from the intended target. **Start**, **Interior** and **End** split the first BVH hit at the 1% and 99% marks of that segment. **Aligned blocked** instead traces directly from the displaced start to the displaced end. This changes the validation segment. Both columns use the same proposals and neither supplies feedback to the selector. Counts under the two conventions should not be subtracted to identify individual self-hits.

| Scene     | Rule     | Proposed | Visible | Blocked | Blocked / proposed | Visible / seeds | Median px | Select ms | BVH ms | Aligned blocked | Start | Interior | End |
| --------- | -------- | -------: | ------: | ------: | -----------------: | --------------: | --------: | --------: | -----: | --------------: | ----: | -------: | --: |
| Reference | facing   |     1565 |    1489 |      76 |              4.86% |           9.09% |        32 |     0.308 |  1.043 |              24 |     0 |       24 |  52 |
| Reference | concave  |       13 |      13 |       0 |              0.00% |           0.08% |         2 |     1.536 |  0.183 |               0 |     0 |        0 |   0 |
| Reference | horizon  |     1565 |    1512 |      53 |              3.39% |           9.23% |        32 |     1.522 |  0.508 |               0 |     0 |        0 |  53 |
| Reference | interval |     1558 |    1509 |      49 |              3.15% |           9.21% |        32 |     2.573 |  0.402 |               0 |     0 |        0 |  49 |
| Bistro    | facing   |     6852 |    4836 |    2016 |             29.42% |          29.52% |        30 |     0.306 |  2.721 |            1881 |    59 |     1820 | 137 |
| Bistro    | concave  |      411 |     409 |       2 |              0.49% |           2.50% |         2 |     4.066 |  1.365 |               1 |     0 |        1 |   1 |
| Bistro    | horizon  |     6481 |    6226 |     255 |              3.93% |          38.00% |        24 |     0.345 |  1.151 |              69 |    10 |       59 | 186 |
| Bistro    | interval |     6338 |    6145 |     193 |              3.05% |          37.51% |        23 |     0.333 |  1.040 |              12 |     4 |        9 | 180 |
| Emerald   | facing   |     5604 |    4029 |    1575 |             28.10% |          24.59% |        26 |     0.259 |  0.777 |            1445 |    28 |     1415 | 132 |
| Emerald   | concave  |      306 |     300 |       6 |              1.96% |           1.83% |         1 |     0.262 |  0.289 |               3 |     0 |        3 |   3 |
| Emerald   | horizon  |     5106 |    4756 |     350 |              6.85% |          29.03% |        20 |     1.220 |  1.450 |             170 |     1 |      168 | 181 |
| Emerald   | interval |     4961 |    4697 |     264 |              5.32% |          28.67% |        19 |     0.303 |  1.401 |              90 |     1 |       88 | 175 |

### Pair selection findings

Across 49,152 seeds, using the aligned validation ray for every method, facing alone yielded 10,671 visible pairs out of 14,021, the strict concavity mask 726 of 730, the center horizon 12,913 of 13,152 and the interval bound 12,755 of 12,857. The horizon selected the most visible partners. The interval rule traded 158 of those visible-pair counts for 137 fewer blocked proposals in aggregate. It had a 99.21% visible share among proposals and a 25.95% visible yield per seed. The concavity condition was slightly more selective by blocked fraction but had only 1.48% visible yield. It largely chose adjacent pixels.

The offset matters for the nontangent pairs selected here. With the original convention 404 of 506 interval failures had a first intersection in the final 1% of the segment. With aligned endpoints there were 0, 12 and 90 blocked proposals in Reference, Bistro and Emerald respectively. The original Emerald test also had 88 interior hits. This rules out endpoint handling as the entire explanation. A projected row only has one surface sample per pixel. In particular the depth limits cannot rule out a blocker between adjacent raster samples. Even the strict concavity mask admitted some blocked pairs. These results do not justify switching offset conventions for arbitrary, potentially grazing segments.

I would test a short list of promising directions per seed, with bounds for each interval and separate handling of silhouette gaps. Compare useful contribution per unit time against the current GI sampler. In this experiment the selector may read 128 leaves for one seed. Pair precision alone says little about the resulting variance or cost in an integrator.

## Answering arbitrary input segments

These are the same [four groups and timing boundaries](visibility-mip-e2e.md) as the earlier end-to-end comparison. Each mixed batch contains 65,536 queries in four equal groups. The GPU classifies, compacts, traces deferred segments and writes answers at their original indices. **Ready** spans this entire interval, **Rebuild** includes any mip construction and **BVH** measures an independent full traversal. Speedup is BVH divided by Ready. Every row uses its own control. Times are milliseconds. The geometric G-buffer is available to all variants.

- **resident** uses stored 16-byte equations, the early continuity check, same-cell reuse and verified blockers plus probes for side-only clear votes.
- **guard** accepts a clear vote only if the entire projected chord lies in front of the camera layer. The shader walks cells up to 32 pixels per axis. Inside each cell the difference between chord and plane is affine, so testing both interval ends suffices for that plane. Empty, invalid or marginal intervals defer. Subpixel geometry can still be absent.
- **bypass** goes directly to the fallback queue if either projected displacement exceeds 32 pixels. It skips all mip classification for those segments. **routed** combines guard and bypass.
- **front** tests the actual triangle stored at the midpoint of the projected segment using the original finite ray interval and material checks. It defers every miss. **chord** tries the camera clearance walk on a miss before deferring. Neither builds mipmaps. They use about 0.1 MiB of layout data in this harness versus 342.8 MiB for the resident layouts, plus the same compaction scratch.

False clear counts missed blockers and false block counts erroneous occlusions. Local clear is the number of local pairs accepted as clear without BVH traversal. It distinguishes a successful clearance rule from a policy that merely defers more often.

| Scene     | Route    | Classify | Queue | Fallback | Ready | Rebuild |   BVH | Speedup | Traced | False clear | False block | Local clear |
| --------- | -------- | -------: | ----: | -------: | ----: | ------: | ----: | ------: | -----: | ----------: | ----------: | ----------: |
| Reference | resident |    0.124 | 0.010 |    0.224 | 0.359 |   3.081 | 0.227 |    0.63 | 34.29% |          51 |           0 |        9862 |
| Reference | guard    |    0.156 | 0.010 |    0.218 | 0.384 |   3.178 | 0.228 |    0.60 | 44.46% |           0 |           0 |        3541 |
| Reference | bypass   |    0.113 | 0.009 |    0.229 | 0.352 |   3.156 | 0.227 |    0.64 | 34.86% |          45 |           0 |        9862 |
| Reference | routed   |    0.121 | 0.009 |    0.218 | 0.368 |   3.108 | 0.228 |    0.62 | 44.51% |           0 |           0 |        3541 |
| Reference | front    |    0.037 | 0.007 |    0.255 | 0.297 |   0.297 | 0.228 |    0.77 | 73.99% |           0 |           0 |           0 |
| Reference | chord    |    0.260 | 0.016 |    0.779 | 1.056 |   1.056 | 0.705 |    0.67 | 39.42% |           0 |           0 |        6262 |
| Bistro    | resident |    0.122 | 0.010 |    1.909 | 2.056 |   5.943 | 2.233 |    1.09 | 47.82% |          54 |           0 |        1569 |
| Bistro    | guard    |    0.127 | 0.010 |    1.961 | 2.100 |   6.147 | 2.174 |    1.04 | 49.61% |           0 |           0 |         399 |
| Bistro    | bypass   |    0.111 | 0.009 |    1.933 | 2.063 |   5.940 | 2.274 |    1.10 | 47.83% |          53 |           0 |        1569 |
| Bistro    | routed   |    0.117 | 0.010 |    1.958 | 2.099 |   6.153 | 2.179 |    1.04 | 49.62% |           0 |           0 |         399 |
| Bistro    | front    |    0.043 | 0.009 |    2.188 | 2.239 |   2.239 | 2.301 |    1.03 | 73.36% |           0 |           0 |           0 |
| Bistro    | chord    |    0.101 | 0.008 |    1.900 | 2.009 |   2.009 | 2.203 |    1.10 | 44.25% |           0 |           0 |        2691 |
| Emerald   | resident |    0.118 | 0.010 |    1.461 | 1.600 |   5.572 | 1.442 |    0.90 | 48.40% |         210 |           0 |        2900 |
| Emerald   | guard    |    0.125 | 0.010 |    1.462 | 1.601 |   5.679 | 1.439 |    0.90 | 52.18% |           0 |           0 |         468 |
| Emerald   | bypass   |    0.111 | 0.010 |    1.442 | 1.578 |   5.537 | 1.417 |    0.90 | 48.47% |         206 |           0 |        2900 |
| Emerald   | routed   |    0.142 | 0.010 |    1.529 | 1.694 |   5.730 | 1.491 |    0.88 | 52.19% |           0 |           0 |         468 |
| Emerald   | front    |    0.041 | 0.008 |    1.513 | 1.562 |   1.562 | 1.418 |    0.91 | 73.12% |           0 |           0 |           0 |
| Emerald   | chord    |    0.103 | 0.007 |    1.437 | 1.548 |   1.548 | 1.451 |    0.94 | 46.80% |           1 |           0 |         862 |

### Routing findings

- Testing a single front triangle gave 3.79×, 3.99× and 2.91× on the deliberately front-crossing groups with zero disagreements. It can only certify blockage. It did not consistently help on arbitrary mixed batches.
- Adding the chord guard to resident maps reduced the 315 missed blockers to zero on these inputs. Untraced local clearance decisions fell from 14,331 to 4,408. It was more cautious and did not improve overall time.
- Bypassing wide segments reduced mixed classification by 0.007–0.011 ms per scene and left 304 missed blockers. After fallback, the difference in total time was small.
- The standalone chord and midpoint test needed no map build and had one missed blocker in Emerald's camera-aligned free group. It saved 0.194 ms on the mixed Bistro batch and lost 0.097 ms on Emerald. Its free-space speedups come from segments projecting to one pixel. This distribution is a poor proxy for arbitrary connections.

### Independent 16,384-query batches

The mixed timing cannot be decomposed by summing smaller batches. The GPU schedules different numbers of workgroups and small launches can have a disproportionate cost.

| Scene     | Route    | Group    |  Traced | Ready |   BVH | Speedup | False clear | False block |
| --------- | -------- | -------- | ------: | ----: | ----: | ------: | ----------: | ----------: |
| Reference | resident | local    |  39.48% | 0.207 | 0.096 |    0.47 |          45 |           0 |
| Reference | resident | broad    |  97.69% | 0.275 | 0.189 |    0.69 |           6 |           0 |
| Reference | resident | crossing |   0.00% | 0.035 | 0.077 |    2.20 |           0 |           0 |
| Reference | resident | free     |   0.01% | 0.086 | 0.059 |    0.68 |           0 |           0 |
| Reference | routed   | local    |  78.06% | 0.218 | 0.096 |    0.44 |           0 |           0 |
| Reference | routed   | broad    |  99.98% | 0.292 | 0.190 |    0.65 |           0 |           0 |
| Reference | routed   | crossing |   0.00% | 0.037 | 0.078 |    2.10 |           0 |           0 |
| Reference | routed   | free     |   0.01% | 0.092 | 0.059 |    0.64 |           0 |           0 |
| Reference | front    | local    |  99.50% | 0.135 | 0.094 |    0.70 |           0 |           0 |
| Reference | front    | broad    |  96.45% | 0.218 | 0.188 |    0.86 |           0 |           0 |
| Reference | front    | crossing |   0.00% | 0.031 | 0.117 |    3.79 |           0 |           0 |
| Reference | front    | free     | 100.00% | 0.138 | 0.082 |    0.60 |           0 |           0 |
| Reference | chord    | local    |  61.28% | 0.480 | 0.251 |    0.52 |           0 |           0 |
| Reference | chord    | broad    |  96.41% | 0.636 | 0.630 |    0.99 |           0 |           0 |
| Reference | chord    | crossing |   0.00% | 0.037 | 0.145 |    3.88 |           0 |           0 |
| Reference | chord    | free     |   0.00% | 0.045 | 0.115 |    2.55 |           0 |           0 |
| Bistro    | resident | local    |  89.52% | 0.707 | 0.609 |    0.86 |          53 |           0 |
| Bistro    | resident | broad    |  99.96% | 1.829 | 1.718 |    0.94 |           1 |           0 |
| Bistro    | resident | crossing |   0.04% | 0.187 | 0.540 |    2.88 |           0 |           0 |
| Bistro    | resident | free     |   1.77% | 0.657 | 0.675 |    1.03 |           0 |           0 |
| Bistro    | routed   | local    |  96.66% | 0.732 | 0.645 |    0.88 |           0 |           0 |
| Bistro    | routed   | broad    | 100.00% | 1.808 | 1.748 |    0.97 |           0 |           0 |
| Bistro    | routed   | crossing |   0.04% | 0.173 | 0.561 |    3.25 |           0 |           0 |
| Bistro    | routed   | free     |   1.77% | 0.637 | 0.686 |    1.08 |           0 |           0 |
| Bistro    | front    | local    |  96.00% | 0.634 | 0.609 |    0.96 |           0 |           0 |
| Bistro    | front    | broad    |  97.41% | 1.826 | 1.719 |    0.94 |           0 |           0 |
| Bistro    | front    | crossing |   0.04% | 0.144 | 0.575 |    3.99 |           0 |           0 |
| Bistro    | front    | free     | 100.00% | 0.747 | 0.705 |    0.94 |           0 |           0 |
| Bistro    | chord    | local    |  79.58% | 0.714 | 0.605 |    0.85 |           0 |           0 |
| Bistro    | chord    | broad    |  97.40% | 1.847 | 1.718 |    0.93 |           0 |           0 |
| Bistro    | chord    | crossing |   0.04% | 0.144 | 0.534 |    3.70 |           0 |           0 |
| Bistro    | chord    | free     |   0.00% | 0.031 | 0.664 |   21.48 |           0 |           0 |
| Emerald   | resident | local    |  80.70% | 0.728 | 0.637 |    0.87 |         206 |           0 |
| Emerald   | resident | broad    |  99.71% | 1.420 | 1.315 |    0.93 |           4 |           0 |
| Emerald   | resident | crossing |   0.06% | 0.238 | 0.637 |    2.67 |           0 |           0 |
| Emerald   | resident | free     |  13.14% | 0.894 | 0.684 |    0.76 |           0 |           0 |
| Emerald   | routed   | local    |  95.54% | 0.709 | 0.622 |    0.88 |           0 |           0 |
| Emerald   | routed   | broad    |  99.99% | 1.314 | 1.272 |    0.97 |           0 |           0 |
| Emerald   | routed   | crossing |   0.06% | 0.240 | 0.639 |    2.67 |           0 |           0 |
| Emerald   | routed   | free     |  13.14% | 0.938 | 0.686 |    0.73 |           0 |           0 |
| Emerald   | front    | local    |  94.61% | 0.627 | 0.621 |    0.99 |           0 |           0 |
| Emerald   | front    | broad    |  97.80% | 1.454 | 1.298 |    0.89 |           0 |           0 |
| Emerald   | front    | crossing |   0.06% | 0.223 | 0.649 |    2.91 |           0 |           0 |
| Emerald   | front    | free     | 100.00% | 0.750 | 0.719 |    0.96 |           0 |           0 |
| Emerald   | chord    | local    |  89.35% | 0.673 | 0.618 |    0.92 |           0 |           0 |
| Emerald   | chord    | broad    |  97.79% | 1.453 | 1.298 |    0.89 |           0 |           0 |
| Emerald   | chord    | crossing |   0.06% | 0.222 | 0.651 |    2.93 |           0 |           0 |
| Emerald   | chord    | free     |   0.00% | 0.030 | 0.704 |   23.77 |           1 |           0 |

### Timing limitations

Short batches showed substantial timing variation. The GPU varied its clock speed, and some scene loading and the start of Emerald selection overlapped a Reference repeat. On Reference, even the independent mixed BVH control varied from about 0.23 to 0.71 ms between layouts. Treat individual selector times as observations, especially for tiny output batches. Use the paired BVH ratio for routing and avoid inferring throughput from differences of a few hundredths of a millisecond. A first [Reference repeat](visibility-mip-results/routes-reference-first.json) is included for comparison. It predates the extra closest-hit and aligned checks and gave the same selection and rejection counts.

## Reproduce

Use the full source assets with the RTX 3070 and Chrome. The benchmark uses 2560×1440, eight layers, layer scale 0.75, 30 projections, secondary depth 128, seed 42 and a reduced 64 MiB lighting pool. The selectors use only the forward front grid. Routing uses the owning camera and its side planes where applicable. These are diagnostic workloads independent of the active GI pipeline. All selection and query timings are GPU timestamps, with five measurements of 16 repetitions each. The [raw results](visibility-mip-results/routes-1440p.jsonl) include per-group counts, timing samples and examples of blocked pairs.

```powershell
$env:MIP_EXPERIMENT = 'routes'
$env:MIP_WIDTH = '2560'
$env:MIP_HEIGHT = '1440'
node scripts/benchmark-visibility-mips.mjs reference bistro-exterior emerald-day
node node_modules/vitest/vitest.mjs --run tests/visibilityMips.spec.ts
```

The [benchmark](../scripts/support/mip-experiments.mjs) passes the same seeds to every selector. The [query API](../src/visibility/mips.ts) accepts `selectPairs` with `'facing'`, `'concave'`, `'horizon'` or `'interval'`. The input's first endpoint determines the seed pixel. The second endpoint is ignored. A successful proposal returns `pair.from`, `pair.to` and `pair.distance` in front-grid cells. The visibility field stays null until a separate validation query. For existing segments use `frontOnly: 'triangle'` or `frontOnly: 'chord'` with `fallback: 'unknown'`, or add `guardClear` and/or `bypassLong` to the mip configuration. These controls are opt-in.
