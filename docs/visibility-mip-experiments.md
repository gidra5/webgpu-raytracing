# Visibility mipmap experiments

These experiments use the existing rasterizer, eight layers scaled by 0.75, all 30 projections, and secondary depth 128. Each run compares the same 65,536 segments against BVH any-hit. See [map construction and segment groups](visibility-mips.md). The production visibility path and sample storage are unchanged.

## Build experiments

Reference, RTX 3070, 2560×1440. GPU milliseconds are column medians of five warm runs, each averaging 16 consecutive repetitions. The last time column measures the GPU interval from the start of the build to the end of a single batch of queries. All timings exclude shader compilation, transfer to the CPU and the existing G-buffer build. Storage includes all persistent map buffers and tile descriptors. No BVH fallback is included.

| Build         | Extract | First dispatch | Remaining levels | Build | Query | GPU interval |    MiB |
| ------------- | ------: | -------------: | ---------------: | ----: | ----: | -----------: | -----: |
| baseline      |   2.138 |          1.055 |            0.571 | 3.766 | 0.156 |        3.925 | 379.88 |
| addressed     |   1.967 |          0.949 |            0.505 | 3.417 | 0.155 |        3.606 | 384.74 |
| fused         |   0.000 |          5.917 |            0.587 | 6.493 | 0.159 |        6.660 | 379.88 |
| direct        |   0.000 |          4.934 |            0.601 | 5.527 | 0.361 |        5.889 | 152.25 |
| shared        |   1.971 |          0.883 |            0.525 | 3.387 | 0.154 |        3.545 | 384.74 |
| packed        |   2.145 |          0.926 |            0.428 | 3.496 | 0.149 |        3.649 | 341.83 |
| multi         |   2.044 |          1.039 |            0.052 | 3.143 | 0.157 |        3.302 | 384.42 |
| addressFused  |   0.000 |          4.648 |            0.549 | 5.183 | 0.159 |        5.344 | 381.15 |
| addressDirect |   0.000 |          3.680 |            0.552 | 4.220 | 0.335 |        4.556 | 153.52 |
| sharedFused   |   0.000 |          2.701 |            0.552 | 3.256 | 0.189 |        3.443 | 381.15 |
| sharedDirect  |   0.000 |          2.102 |            0.535 | 2.636 | 0.375 |        3.010 | 153.52 |
| sharedPacked  |   0.000 |          2.109 |            0.457 | 2.567 | 0.382 |        2.936 | 115.47 |
| sharedMulti   |   0.000 |          2.203 |            0.051 | 2.254 | 0.372 |        2.628 | 153.19 |
| combined      |   0.000 |          2.289 |            0.047 | 2.335 | 0.370 |        2.704 | 115.14 |

### Reading the comparisons

- **Addressing** replaces a grid search per reduction invocation with a descriptor for each 8×8 workgroup. The extraction shader also uses the known grid and pixel to address native geometry. The extra descriptors cost 4.86 MiB in the addressed baseline.
- **Fusion** computes the leaf equations during the first reduction and keeps them for queries. **Direct** additionally omits the leaf buffer and derives query endpoints from the G-buffer. In isolation, both repeat the equation calculation for adjacent cells. Dropping the extraction dispatch alone was a regression.
- **Shared** loads a 16×16 area and a one-cell halo into workgroup memory. It requires tiled addressing. Compare shared with addressed, and sharedDirect with addressDirect. Reusing equations during direct construction saves 1.58 ms, much more than sharing already materialized leaves.
- **Multi** reduces up to three levels inside an 8×8 workgroup with barriers. Compare multi with addressed. Its first dispatch also builds levels two and three. Every level must remain available for random queries, so this reduces rereads and dispatches, while still writing all the nodes.
- **Packed** changes the 32-byte upper node into a 24-byte record. Bounds on gradients round outward to FP16, with saturated extrema treated as unbounded. Depth and masks stay full precision. Compare sharedPacked with sharedDirect, and combined with sharedMulti. Compression reduces allocation more consistently than runtime.
- **sharedMulti** uses shared direct construction and three-level reduction. **combined** adds packing. The first sweep favored sharedMulti by 0.08 ms. In a follow-up, combined took 2.34 ms versus 2.42 ms for sharedMulti. That reversal makes it hard to distinguish the two by speed. The packed variant uses 115.14 MiB versus 153.19 MiB.
- **resident** retains the leaf equations while fusing the first pass, sharing the tile and reducing multiple levels. In the follow-up it built in 2.90 ms and queried in 0.175 ms, versus 2.34 ms and 0.367 ms for combined. At these rates, the crossover is about three 65,536-segment batches per rebuild. That estimate assumes linear query cost. Reusing a stationary map favors resident leaves.

All 14 configurations in the first sweep agreed on visibility and conflict flags for every segment. This checks equivalence on the measured inputs only. The follow-up recorded resident and tiledPacked (addressed, multi-level reduction with packed gradients) alongside the two direct finalists and the baseline. GPU clocks varied on short 512×384 runs, so the smaller scenes are used primarily for correctness. The raw files include those timings.

## Visibility tests

Each group has 16,384 segments. A decision is either visible or blocked. Other results need a fallback. False visible (FV) means the segment hit a blocker in the BVH. False blocked (FB) means the BVH found a clear segment. Error is conditional on deciding. These probes are deliberately different workloads. Combining near-camera control rays with general surface connections would hide low decision rates on the latter.

1. **votes** uses the original plane votes. Conflicts defer.
2. **witness** verifies a crossing against the finite triangles stored at the two projected endpoints of the crossing layer. It uses the BVH's triangle predicate and segment interval without traversing the tree. A verified hit takes priority over competing clear votes. An unverified crossing forces deferral unless another plane proves a hit.
3. **camera** adds a requirement that the owning view's camera plane support any clear decision.
4. **agreement** further requires a second clear vote from a side plane.
5. **probe** starts from witness. For side-only clear decisions, it tests the camera's front triangles at five equally spaced positions along the segment. A hit can disprove clearance. A miss cannot prove it.

### Local surface pairs

All rows except Reference 1440p use 512×384. The same 33×33 pixel neighborhood subtends a smaller angle at high resolution. The aspect ratio also changes.

| Scene           | Policy    | Decided |  FV |  FB |  Error |
| --------------- | --------- | ------: | --: | --: | -----: |
| Reference       | votes     |  45.75% | 357 |   1 |  4.78% |
| Reference       | witness   |  45.75% | 357 |   0 |  4.76% |
| Reference       | camera    |   0.39% |   0 |   0 |  0.00% |
| Reference       | agreement |   0.23% |   0 |   0 |  0.00% |
| Reference       | probe     |  45.75% |  97 |   0 |  1.29% |
| Bistro          | votes     |   7.15% | 166 |  27 | 16.47% |
| Bistro          | witness   |   6.62% | 166 |   0 | 15.31% |
| Bistro          | camera    |   0.94% |   0 |   0 |  0.00% |
| Bistro          | agreement |   0.73% |   0 |   0 |  0.00% |
| Bistro          | probe     |   6.62% |  62 |   0 |  5.72% |
| Emerald         | votes     |  16.24% | 540 |   7 | 20.56% |
| Emerald         | witness   |  15.96% | 540 |   0 | 20.65% |
| Emerald         | camera    |   0.12% |   0 |   0 |  0.00% |
| Emerald         | agreement |   0.12% |   0 |   0 |  0.00% |
| Emerald         | probe     |  15.96% | 260 |   0 |  9.94% |
| Reference 1440p | votes     |  60.52% |  97 |   1 |  0.99% |
| Reference 1440p | witness   |  60.52% |  97 |   0 |  0.98% |
| Reference 1440p | camera    |   0.29% |   0 |   0 |  0.00% |
| Reference 1440p | agreement |   0.13% |   0 |   0 |  0.00% |
| Reference 1440p | probe     |  60.52% |  45 |   0 |  0.45% |

### Where the local clear votes went wrong

The inspection shader traces the closest BVH hit for the same segment. At that hit position it checks for the same instance and triangle in every layer at the projected cell of each eligible plane. An absent identity is evidence of a coverage or correspondence gap. It does not prove that no neighboring triangle represents the surface. The last column counts hits within the last 1% of the ray. Categories overlap.

| Scene           | Original FV | Only side planes voted clear | Exact hit absent | Hit near B |
| --------------- | ----------: | ---------------------------: | ---------------: | ---------: |
| Reference       |         357 |                          357 |               17 |        232 |
| Bistro          |         166 |                          166 |              119 |          3 |
| Emerald         |         540 |                          540 |              360 |         27 |
| Reference 1440p |          97 |                           97 |               13 |         34 |

### Other groups

Each cell gives decisions / false visible / false blocked out of 16,384 segments. Unknowns require another test.

| Scene           | Policy |        Broad |      Crossing |            Free |
| --------------- | ------ | -----------: | ------------: | --------------: |
| Reference       | votes  | 371 / 42 / 0 |  6769 / 0 / 0 |  16381 / 0 / 20 |
| Reference       | probe  |  369 / 5 / 0 | 16383 / 0 / 0 |   16361 / 0 / 0 |
| Bistro          | votes  |   31 / 6 / 1 | 15728 / 0 / 2 |  16004 / 0 / 48 |
| Bistro          | probe  |   23 / 3 / 0 | 16359 / 0 / 0 |   15956 / 0 / 0 |
| Emerald         | votes  | 129 / 27 / 0 | 12377 / 0 / 0 | 14296 / 1 / 134 |
| Emerald         | probe  | 125 / 16 / 0 | 16352 / 0 / 0 |   14160 / 1 / 0 |
| Reference 1440p | votes  | 378 / 36 / 0 |  5534 / 0 / 0 |   16383 / 0 / 0 |
| Reference 1440p | probe  |  378 / 6 / 0 | 16384 / 0 / 0 |   16383 / 0 / 0 |

### Endpoint experiment

The original segment offsets both ends along their normals, then projects the displaced endpoint onto a ray parallel to the original. The alternative aims directly from one displaced endpoint to the other. This changes the reference segment too. For almost tangent pairs the offsets may lie on opposite sides of a surface, creating a real crossing along the new segment. In Reference at 512×384, 4,691 of 6,035 aligned misses across all groups lay within one percentage point of the midpoint. Keep alignment off. A better next test would handle grazing pairs using a consistent sidedness rule or defer them.

| Scene           | BVH answers changed across all groups | Local FV before | Local FV aligned |
| --------------- | ------------------------------------: | --------------: | ---------------: |
| Reference       |                                 17049 |             357 |             5770 |
| Bistro          |                                  4720 |             166 |              680 |
| Emerald         |                                  2106 |             540 |             1085 |
| Reference 1440p |                                 17576 |              97 |             7736 |

## Recommendation

For one query batch per geometry rebuild, use **combined** in further experiments. It has the smallest measured footprint and was within 0.09 ms of the fastest build in both comparisons. For repeated stationary batches, benchmark **resident**. These are diagnostic options only. No normal renderer settings changed.

For visibility, use **verified blockers** as the first integration candidate. An intersection with a finite triangle on the open segment is useful even if another projection misses it. As a next step, compact unresolved segments and measure fallback BVH cost on the actual ray distribution. This experiment did not measure hybrid frame speed.

For approximate clear decisions, **probe** is the best of these tests for retaining local coverage. On Reference 1440p it cost 0.383 ms versus 0.373 ms for votes per 65,536 queries with sharedMulti maps. All 1,160 original local false clear answers came solely from side-plane votes. Testing five front-layer triangles caught many of them but cannot certify the gaps between probe positions. The next targeted experiment should concentrate probes at depth transitions and around the endpoints. For missing hit identities, compare a one-cell neighborhood and a fallback before changing rasterization.

Across all four runs (262,144 total segments), votes produced 1,272 missed blockers and 241 false blocks. Witness removed every observed false block. Probe cut misses to 495 and kept 21,110 of 65,536 local pairs decidable, versus 21,244 originally. Agreement made no observed errors, but answered only 199 local pairs. These totals are for sizing the failure corpus, not a prediction of acceptance or error on real lighting jobs.

### Regression cases and next tests

Use the zero-based indices below with the corresponding JSONL case file. A record contains both positions, optional normals, expected BVH result, failed policies, raw votes and the nearest blocker when present. Votes use two bits per plane kind, camera first, then the four side planes. Values 0, 1 and 2 mean abstain, clear and blocked. The represented mask uses one bit per plane kind.

| Scene and index       | What it isolates                                                                                                                | Outcome                                                                     |
| --------------------- | ------------------------------------------------------------------------------------------------------------------------------- | --------------------------------------------------------------------------- |
| Reference 512, 6      | A side plane voted clear. The hit at 99.84% is represented in the camera and a side layer.                                      | Front probes found it.                                                      |
| Reference 512, 259    | Two side planes voted clear. The camera stores the hit at 1.81% of the segment.                                                 | Five probe positions still missed it. Test depth-guided subdivision near A. |
| Bistro 512, 1324      | The blocker at 18.75% has no matching identity at the projected cells.                                                          | Probes missed it. Test neighboring coverage and a BVH fallback.             |
| Bistro 512, 3530      | The blocker at 12.75% exists in two projections, but the side plane that voted clear lacks it.                                  | Probe adaptively where the camera is discontinuous.                         |
| Bistro 512, 49270     | A purported crossing on a free-space control.                                                                                   | Finite-triangle validation changed the answer to unknown.                   |
| Emerald 512, 63677    | Even the camera classified this free-space control as clear. The actual blocker at 46.82% was absent from every projected cell. | Camera and probe missed it. Agreement deferred.                             |
| Reference 1440p, 4278 | An unrepresented blocker at 0.19% of the segment.                                                                               | This remains a false visible result.                                        |

[The GPU tests](../tests/visibilityMips.spec.ts) include two small deterministic counterexamples. Both have the same ray and background. One centers a subpixel square on the raster sample, so extrapolating its plane beyond its actual extent gives a false block. The other shifts it over the ray while leaving the center sample uncovered. This gives false visibility even on the camera axis. The agreement policy defers both. A camera vote alone cannot certify visibility.

The [case archive](visibility-mip-results/) keeps every observed error under the original endpoint convention, including failures unique to any tested policy. The endpoint-direction experiment changes the test geometry. Its full list of mismatches is stored as triples of seed index, BVH visibility and failing-policy bitmask in the measurements file, in policy array order. Its overlapping cases and a representative per additional error signature also have full coordinates. The unabridged lab files in `.cache/visibility-mips` retain all coordinates for both experiments. Replaying Reference 1440p reproduced all 134 original disagreements with no changed BVH verdicts. This corpus covers the sampled inputs, not all possible geometry or camera motion.

## Reproduce

Run on Windows with Chrome, WebGPU timestamp queries and the full benchmark scene assets available. The first command runs the individual variants, including the two extra resident controls added in the follow-up. The lab runs repeat the finalists and the accuracy tests. GPU timestamps exclude the extra inspection pass, closest-hit diagnostics and fixture serialization.

```powershell
$env:MIP_WIDTH='2560'
$env:MIP_HEIGHT='1440'
$env:MIP_EXPERIMENT='sweep'
node scripts/benchmark-visibility-mips.mjs reference
$env:MIP_EXPERIMENT='lab'
node scripts/benchmark-visibility-mips.mjs reference
$env:MIP_WIDTH='512'
$env:MIP_HEIGHT='384'
node scripts/benchmark-visibility-mips.mjs reference bistro-exterior emerald-day
node scripts/archive-visibility-mips.mjs
$env:MIP_EXPERIMENT='replay'
node scripts/benchmark-visibility-mips.mjs reference bistro-exterior emerald-day
$env:MIP_WIDTH='2560'
$env:MIP_HEIGHT='1440'
node scripts/benchmark-visibility-mips.mjs reference
node node_modules/vitest/vitest.mjs --run tests/visibilityMips.spec.ts
```

The archive command regenerates the tracked cases. To check a change against the existing corpus, run only the replay commands with matching dimensions. Each replay lists reproduced errors, new errors, changed BVH labels and deferrals. A case-only replay cannot measure coverage or regression frequency on the whole population. Rerun the full lab for that.

The diagnostic API accepts, for example,

```ts
await renderer.queryVisibilityMips(segments, {
  build: { shared: true, direct: true, multi: true, packed: true },
  policy: 'probe',
  reference: true,
});
```

A separate call with `inspect: true` instead of policy and reference returns per-plane votes and the nearest blocker. No benchmark instrumentation is needed by the ordinary renderer.

## Query cost across scenes at 1440p

The main variable is where the surface equation comes from. In [vmRead](../src/visibility/mipShader.ts), **resident** fetches a 16-byte record containing an affine height function and object identity. **sharedMulti** computes it from the geometry maps every time the query needs a leaf. This reads the primitive and instance, reconstructs a view-local plane using mesh and transform data, and checks the material. **combined** also packs higher-level gradients into half precision. The tiled build, shared memory and multi-level dispatch are construction techniques. The query does not repeat those passes.

The [query loop](../src/visibility/mipQuery.ts) visits the projected layers, often in multiple planes. Comparing the segment and tile depth ranges can avoid both endpoint reads. There are two limitations. The smallest tile for endpoints in the same pixel is the pixel itself, so computing its bounds already requires a leaf. Also, the shader requests the two endpoint equations before checking the continuity bit, even though an invalid tile cannot use them. Moving that check up and reusing a single leaf when both addresses match are possible follow-up tests. The actual number of memory transactions depends on compiler and cache behavior.

Benchmark settings were 2560×1440, 30 projections, eight layers, layer scale 0.75, secondary depth 128, full assets, diffuse geometry setup, and a 64 MiB cap on the unused lighting point pool to reduce VRAM pressure. Each scene uses 65,536 segments drawn by the same seed and group rules. All layouts within a scene use identical segments. Each measurement includes 16 back-to-back sequences of map build, query and a separate full BVH pass. Each column reports the median over five measurements in GPU milliseconds. Build + query uses the median of the sums. It excludes the original rasterization, CPU work and BVH pass. Stationary frames can reuse the maps.

Visited and range skips are mean counts of layer tiles per segment. They include empty tiles in visited and are logical counts, not a measurement of memory traffic. Changed counts mismatched decisions or conflict flags relative to the first layout measured with that policy. Probe can exit the plane loop earlier after confirming an occluder. Its five front-layer checks run only on the subset with side-only clearance.

| Scene              | Map layout  | Policy | Build | Query | Build + query |   BVH | Visited | Range skips | Changed |
| ------------------ | ----------- | ------ | ----: | ----: | ------------: | ----: | ------: | ----------: | ------: |
| Reference          | baseline    | votes  | 3.748 | 0.164 |         3.916 | 0.241 |    20.1 |         2.0 |       0 |
| Reference          | resident    | votes  | 2.777 | 0.194 |         2.985 | 0.244 |    20.1 |         2.0 |       0 |
| Reference          | sharedMulti | votes  | 2.321 | 0.400 |         2.721 | 0.239 |    20.1 |         2.0 |       0 |
| Reference          | combined    | votes  | 2.267 | 0.384 |         2.667 | 0.226 |    20.1 |         2.0 |       0 |
| Reference          | combined    | probe  | 2.262 | 0.398 |         2.674 | 0.232 |    16.2 |         1.6 |       0 |
| Reference          | resident    | probe  | 2.844 | 0.171 |         3.021 | 0.226 |    16.2 |         1.6 |       0 |
| Bistro exterior    | baseline    | votes  | 4.949 | 0.179 |         5.128 | 2.223 |    20.2 |         3.2 |       0 |
| Bistro exterior    | resident    | votes  | 3.953 | 0.211 |         4.168 | 2.293 |    20.2 |         3.2 |       0 |
| Bistro exterior    | sharedMulti | votes  | 3.348 | 0.718 |         4.052 | 2.259 |    20.2 |         3.2 |       0 |
| Bistro exterior    | combined    | votes  | 3.440 | 0.712 |         4.192 | 2.247 |    20.2 |         3.2 |       0 |
| Bistro exterior    | combined    | probe  | 3.576 | 0.706 |         4.326 | 2.491 |    16.2 |         2.7 |       0 |
| Bistro exterior    | resident    | probe  | 3.885 | 0.203 |         4.080 | 2.200 |    16.2 |         2.7 |       0 |
| Emerald Square day | baseline    | votes  | 4.859 | 0.175 |         5.033 | 1.406 |    20.2 |         2.1 |       0 |
| Emerald Square day | resident    | votes  | 3.969 | 0.204 |         4.173 | 1.471 |    20.2 |         2.1 |       0 |
| Emerald Square day | sharedMulti | votes  | 3.449 | 0.670 |         4.120 | 1.405 |    20.2 |         2.1 |       0 |
| Emerald Square day | combined    | votes  | 3.539 | 0.711 |         4.247 | 1.478 |    20.2 |         2.1 |       0 |
| Emerald Square day | combined    | probe  | 3.478 | 0.674 |         4.153 | 1.454 |    16.3 |         1.8 |       0 |
| Emerald Square day | resident    | probe  | 3.991 | 0.183 |         4.195 | 1.406 |    16.3 |         1.8 |       0 |

| Scene              | Policy | Local decisions | Local wrong | Broad decisions | Broad wrong | All decisions | All wrong |
| ------------------ | ------ | --------------: | ----------: | --------------: | ----------: | ------------: | --------: |
| Reference          | votes  |            9916 |          98 |             378 |          36 |         32211 |       134 |
| Reference          | probe  |            9916 |          45 |             378 |           6 |         43061 |        51 |
| Bistro exterior    | votes  |            1738 |         138 |               7 |           2 |         32281 |       158 |
| Bistro exterior    | probe  |            1717 |          53 |               6 |           1 |         34195 |        54 |
| Emerald Square day | votes  |            3171 |         434 |              47 |           8 |         29931 |       486 |
| Emerald Square day | probe  |            3162 |         206 |              47 |           4 |         33814 |       210 |

Each local or broad group has 16,384 segments. All decisions includes the crossing and free-space controls as well. Wrong counts only definite decisions that differ from the BVH. Tracing unknowns would need additional work. These times do not measure a hybrid renderer.

[Raw measurements](visibility-mip-results/scaling-1440p.jsonl) include individual timings and per-group counts. To reproduce on an RTX 3070 with the benchmark assets installed, run

```powershell
$env:MIP_WIDTH='2560'
$env:MIP_HEIGHT='1440'
$env:MIP_EXPERIMENT='scaling'
node scripts/benchmark-visibility-mips.mjs bistro-exterior emerald-day reference
```
