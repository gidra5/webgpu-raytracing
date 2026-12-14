# Multilayer geometry experiments

[Measured results](results.md) collects the recall tiers, paired retention and frame timings for completed runs. [Run arguments](options.json) records the settings for the scripted sweeps.

[Stack and DIRT](dirt.md) compares six-view construction on the same scenes and measures the additional cost of secondary planes.

## Relaxed depth ties and previous-frame overflow rejection

The renderer still uses Stack. On dense meshes it now groups opaque and cutout draws by material requirements, partitions triangles by longest centroid axis, and skips extra auxiliary rescans on the scaled grid. The permutation is shared across instances and maps back to original face IDs. The hardware still selects the nearest front. Changing draw order can change which coincident triangle wins. Small scenes, including Reference, retain their original draw order.

For the dense eight-layer scaled layout, **keep the first 16 accepted fragments** at each requested pixel. When the next fragment would require overflow storage, look up the deepest requested surface from the previous build at that raster coordinate. Skip the stack write if the new depth exceeds 1.5 times that depth plus 0.0001. This uses the previous tail slices while the raster pass writes slice zero. The subsequent compute pass replaces the tail. No extra prediction map or readback is needed.

No cutoff runs on a cold build, a history revision change, a relative translation over 0.25 scene units, a rotation over about 1.15 degrees or a missing previous depth. The camera test is a heuristic. Slow disocclusions can still expose geometry beyond the old limit and the first 16 fragments arrive in draw order. The method can therefore exclude useful deeper fragments. It never suppresses hardware front testing.

### Native writer results

RTX 3070, 2560 × 1440, all 30 projections, eight layers, scale 0.75, visibility diagnostics off. Three eight-step camera sweeps moved 0.2 scene units and rotated 0.04 radians each. Median and P95 use 24 moving GPU builds. Cold times exclude compilation. Overflow and one-to-one recall against sequential peeling are measured at the final pose for the requested cache centers.

| Scene   | Change                                             | Cold ms | Median ms | P95 ms | Overflow M | Deeper recall |
| ------- | -------------------------------------------------- | ------: | --------: | -----: | ---------: | ------------: |
| Emerald | Previous scaled Stack                              |   24.09 |     24.22 |  25.61 |       9.50 |       99.747% |
| Emerald | Spatial order, split materials, reduced rescanning |   19.76 |     20.38 |  20.58 |       9.50 |       99.732% |
| Emerald | Also gate overflow at 1.08×                        |   20.67 |     19.30 |  19.89 |       5.14 |       99.142% |
| Emerald | **Also gate overflow at 1.50×**                    |   20.37 | **19.42** |  19.79 |       6.41 |   **99.573%** |
| Bistro  | Previous scaled Stack                              |   11.86 |     11.78 |  12.44 |       3.15 |       99.567% |
| Bistro  | Spatial order, split materials, reduced rescanning |   11.66 |     11.06 |  12.47 |       3.15 |       99.561% |
| Bistro  | Also gate overflow at 1.08×                        |   10.94 |     10.32 |  10.72 |       1.65 |       99.428% |
| Bistro  | **Also gate overflow at 1.50×**                    |   11.00 | **10.29** |  15.65 |       2.15 |   **99.521%** |

The 1.50× cutoff costs 0.12 ms on Emerald compared with 1.08× and recovers 0.43 percentage points of deeper recall. Bistro's median improved but its P95 regressed. The benchmark tracked 1,141 MiB on Emerald and 1,115 MiB on Bistro, about 13 MiB and 12.5 MiB more than their respective controls. The extra memory includes clustered chunks in the harness. CPU preparation of the permutation took 1.47 s and 1.16 s respectively, once per upload.

The final pose had zero front coverage changes, payload mismatches on matched surfaces, ordering gaps or truncated stacks. Emerald had 29 different front IDs at exactly equal stored depth and 46 differences in stored depth of at most 29 float32 steps. Bistro had 11 exact ties and eight depth changes of at most four steps. The same changes appeared with history disabled. These checks compare stored surface depth, which can differ even if hardware depth ties. Columns `frontTies`, `frontDepth`, `frontCoverage` and `maxDepthULP` in [geometry.csv](geometry.csv) separate these cases.

### What previous-frame information helped

The separate experiments below used the clustered lab writer with reduced rescans and without material splitting. The native results above include material splitting.

| Method                                                     | Emerald ms |  Recall | Bistro ms |  Recall |
| ---------------------------------------------------------- | ---------: | ------: | --------: | ------: |
| No history                                                 |      21.32 | 99.732% |     11.90 | 99.561% |
| Apply 1.08× cutoff from first fragment                     |      18.59 | 91.082% |      9.79 | 94.634% |
| Transform previous depth and reject large projected shifts |      18.35 | 91.086% |      9.76 | 94.665% |
| Require fresh nearby fragments before rejection            |      23.19 | 99.728% |     12.28 | 99.558% |
| Order chunks front to back in 32 buckets                   |      22.86 | 99.732% |     11.00 | 99.559% |
| Combine bucket ordering and fresh confirmation             |      22.71 | 99.722% |     11.53 | 99.536% |

Transforming the previous depth at the same pixel barely improved recall. The previous surface may be from a different object after motion. Confirmation and ordering together reduced overflow on Emerald from 9.50 M to 5.28 M, but building the bucket order and counting confirmations still increased total time. The direct lookup avoids both passes. The independent split-material lab run with a separate prediction pass took 20.34 ms with the 1.50× overflow cutoff.

### Matched cache and application checks

The 512 × 384 paired replay restores a common populated cache and measures a single migration without fresh lighting or admissions. It uses the unpacked lab writer and a separate prediction pass for the same cutoff rule. On the Emerald preset the control retained 272,699 of 297,955 samples. The clustered combination lost five more, recovered none and introduced two uncovered pixels. Normalized linear HDR RMSE was 0.04075%. Bistro retained the same 288,338 of 310,517 samples as the control, with zero additional holes. The original paired turn of 0.07 radians disables history. It tests spatial order and reduced rescans. The smaller 0.005-radian turn below keeps history enabled. Neither single replay bounds long-term losses.

For the warm pair, both cameras moved 0.025 scene units and turned 0.005 radians. The harness checks that each prior pose and revision allow reuse. All rows compare with the same original Stack sample IDs within each scene. A loss counts only when no new owner retains that sample. The control kept 294,676 of 297,899 samples on Emerald and 309,264 of 310,680 samples on Bistro.

| Scene   | Method                    | Retained | Extra losses | Recovered | New holes | Normalized HDR RMSE |
| ------- | ------------------------- | -------: | -----------: | --------: | --------: | ------------------: |
| Emerald | Clustered without history |  294,670 |            6 |         0 |         1 |            0.00889% |
| Emerald | 1.08× from first fragment |  294,247 |          439 |        10 |        63 |            0.40072% |
| Emerald | 1.08× overflow only       |  294,661 |           15 |         0 |         3 |            0.01483% |
| Emerald | **1.50× overflow only**   |  294,665 |           11 |         0 |         3 |        **0.01031%** |
| Bistro  | Clustered without history |  309,264 |            0 |         0 |         0 |           <0.00001% |
| Bistro  | 1.08× from first fragment |  309,121 |          160 |        17 |         3 |            1.66794% |
| Bistro  | 1.08× overflow only       |  309,264 |            0 |         0 |         0 |           <0.00001% |
| Bistro  | **1.50× overflow only**   |  309,264 |            0 |         0 |         0 |       **<0.00001%** |

The integrated Emerald preset uses 72 warm-up frames and two eight-step sweeps with a direction reversal at 1440p. Means for the 16 moving frames are in milliseconds.

| Writer                                 | Culling | Collection | Resolve |  Geometry | Coverage classification | GPU span | Tracked MiB |
| -------------------------------------- | ------: | ---------: | ------: | --------: | ----------------------: | -------: | ----------: |
| Previous scaled Stack                  |    0.54 |      22.10 |    5.47 |     28.11 |                  228.74 |   389.34 |       5,868 |
| Clustered combination                  |    0.55 |      15.72 |    4.31 |     20.58 |                  226.93 |   386.89 |       5,878 |
| **Clustered with direct 1.50× cutoff** |    0.55 |      15.29 |    3.66 | **19.50** |                  222.02 |   385.57 |       5,878 |

The geometry pass hit the 20 ms target. The roughly 1% movement in full-frame span is small relative to frame variability. The main cost is still coverage classification. The stationary frames reused the maps at zero geometry cost. See [frame spans](spans.csv) and [pass timings](stages.csv).

## First implementation before relaxing depth ties

Stack now uses the existing cache layer scale to reduce geometry storage and fragment collection. The hardware front stays at full resolution. For each raster pixel, a table records the set of requested layers, its prefix offset into the packed tail, and its scratch slot within the current scissor. The rasterizer skips storage at pixels with no deeper requests. The resolver walks the intervening ranks for separation and stops at the last requested layer. The cache reads the same addresses. The benchmark variants and inspection counters stay outside application code.

The application keeps the user's scale, quotas, retention policy and sample budget. Visibility diagnostics, full-resolution grids and configurations with insufficient texture bindings keep dense maps. Dense scenes with at least 4,096 chunks use two inline entries per layer in the scaled path. Below eight layers they use 16 inline entries and nine overflow records per active pixel. This heuristic addresses the high overdraw in the catalog scenes. It can increase scratch memory at low layer counts.

The focused rerun compared the application's geometry writer with the previous Stack on the RTX 3070. It used three eight-step sweeps at 2560 × 1440 on the catalog scenes. The memory columns include the addressing tables, geometry maps and shared scratch. The figures exclude the validation reference.

| Scene   |   K | Scale | Previous ms | Applied ms | P95 ms | Previous MiB | Applied MiB | Requested recall |
| ------- | --: | ----: | ----------: | ---------: | -----: | -----------: | ----------: | ---------------: |
| Emerald |   8 |  0.75 |       29.41 |      24.67 |  25.37 |         1711 |        1129 |          99.747% |
| Emerald |   8 |   0.5 |       29.41 |      19.54 |  20.24 |         1711 |         687 |          99.700% |
| Bistro  |   8 |  0.75 |       17.52 |      11.80 |  12.37 |         1685 |        1103 |          99.567% |
| Bistro  |   8 |   0.5 |       17.52 |       9.27 |   9.90 |         1685 |         661 |          99.553% |
| Emerald |   2 |  0.75 |       29.11 |      20.24 |  20.58 |          717 |         933 |          99.642% |
| Bistro  |   2 |  0.75 |       20.37 |       9.44 |  10.00 |          691 |         908 |          99.537% |

All inspected fronts matched sequential peeling exactly with zero reported order gaps, payload errors or truncated chains on the new path. At two layers on Emerald the previous Stack truncated 515,029 chains at peak and achieved 88.70% requested recall. On the 512 × 384 Reference screen, eight layers improved from 3.79 to 2.95 ms at 0.75. The two-layer run regressed from 1.84 to 4.84 ms. Small-frame timings were variable. Scenes below 4,096 chunks therefore keep the dense layout for two layers, which already occupy the minimum two texture slices.

The first implementation kept original draw order and auxiliary rescans. Spatial ordering changed tie winners and the material split on its own saved less than a millisecond on Emerald. In the paired Emerald test with **identical cached radiance**, reducing rescans lost five additional samples and introduced one new hole on the scene preset. The fixed double-bin control lost 6,470 and introduced 1,844 holes. Its normalized error was 1.91% on the preset and 2.02% using diffuse shading. See the [paired captures and errors](results.md#single-migration-with-the-same-cached-radiance).

**Matched migration.** The final Emerald check at 512 × 384, eight layers and 0.75 scale restored the same cache before each migration and disabled admissions. With full rescanning the sparse writer retained exactly the same sample IDs as Stack in both runs. The scene preset kept 272,353 of 297,857 samples and diffuse kept 272,588 of 298,082. Both had zero additional holes and normalized linear HDR RMSE below 5 × 10⁻⁹ relative to Stack. This checks a single camera move with the same cached lighting. The paired test writes to unpacked output so the renderer can switch implementations without replacing bindings. The application profile exercises the packed output. Independent trajectories still exhibit substantial sampling noise.

**Integrated result.** On Emerald at 1440p, eight layers and 0.75 scale, the actual application writer averaged 28.11 ms for geometry during motion after 72 warm-up frames. Relative to the previous Stack profile, resolve fell from 9.47 to 5.47 ms, collection rose from 19.27 to 22.10 ms, and culling stayed at 0.54 ms. Tracked peak memory dropped 582 MiB. The stationary renderer skipped geometry entirely. Coverage classification alone averaged 228.74 ms during motion. The GPU span and sustained throughput moved in opposite directions by about 2%, so this run establishes no clear total frame speedup. See [matched timings](#matched-emerald-profile).

The individual screens below cover all six leads. The full cross product was stopped in favor of targeted validation. Two full-pool 1440p Reference timing attempts were interrupted after severe slowdowns and supply no benchmark timings. [Run attempts](attempts.csv) records exit codes for finished runner processes. The geometry tiers below include experiments with different quality tradeoffs.

## Experimental screens

The RTX 3070 reached the 15–20 ms geometry target on Emerald Square day **with half-scale deeper layers**. At the usual 0.75 scale, the fastest verified combination in the first isolated rerun still took 21.95 ms. Changing scale changes what the cache can retain. The faster experimental layouts below include quality tradeoffs that the application avoids.

The following runs used 2560 × 1440, eight layers, six views and 30 projections, secondary depth 128, visibility diagnostics off. Each row contains three eight-step translations with a small rotation. Timings use GPU timestamps. Separate diagnostic builds provide the stage timings and endpoint correctness checks. The median is the mean of the two central observations.

| Geometry                         | Scale | Median ms | P95 ms | Maps and other persistent MiB | Scratch MiB | Full deeper recall | Requested recall |
| -------------------------------- | ----: | --------: | -----: | ----------------------------: | ----------: | -----------------: | ---------------: |
| Stack, packing sweep             |  0.75 |     30.65 |  32.38 |                        1162.5 |       548.4 |            99.830% |          99.765% |
| Packed, Wide, reduced rescanning |     1 |     34.32 |  34.69 |                        1162.5 |       739.9 |            99.812% |          99.812% |
| Same                             | 0.875 |     25.69 |  28.08 |                         612.1 |       739.9 |            45.063% |          99.772% |
| Same                             |  0.75 |     22.91 |  23.41 |                         474.6 |       739.9 |            22.937% |          99.737% |
| Same                             |   0.5 |     18.59 |  21.79 |                         337.0 |       739.9 |             6.761% |          99.697% |

The first hardware surface was identical to sequential peeling at the inspected endpoint in each row. Requested recall compares the subset selected by the rounded cache-grid centers at that row's scale. Full recall counts all deeper samples outside the selected grid as missing. A 99.7% requested score at half scale says little about retaining work from a 0.75-scale cache.

At half scale the packed run spent 16.29 ms in fragment collection, 2.77 ms in resolve and 0.60 ms on chunk work at the inspected pose. The total of a separate stage profile can differ from the sweep median. Wider inline storage traded scratch for fewer linked hits. Skipping pixels with no deeper requests cut overflow traffic from 18.33 M records to 3.98 M. All rows submitted 22.59 M triangle slots.

### Isolated combination reruns

These are separate three-by-eight sweeps. Packed rows combine Wide, reduced auxiliary rescanning, material splitting and collection at requested centers only. The block and pool suffixes change the overflow allocation. Total memory includes extra mesh buffers for reordered draws. All rows below have zero front differences at the inspected endpoint.

| Scene                 | Configuration                                 | Scale | Median ms | P95 ms | Incremental MiB | Requested recall |
| --------------------- | --------------------------------------------- | ----: | --------: | -----: | --------------: | ---------------: |
| Emerald 1440p         | Stack                                         |  0.75 |     29.12 |  30.58 |            1711 |          99.765% |
| Emerald 1440p         | Wide                                          |  0.75 |     26.41 |  26.86 |            1852 |          99.765% |
| Emerald 1440p         | Wide, reduced rescans, split, full maps       |  0.75 |     24.20 |  24.38 |            1864 |          99.756% |
| Emerald 1440p         | Packed                                        |  0.75 |     22.27 |  22.90 |            1227 |          99.737% |
| Emerald 1440p         | Packed with two-entry blocks                  |  0.75 |     21.95 |  22.67 |            1192 |          99.737% |
| Emerald 1440p         | Packed                                        |   0.5 |     17.50 |  17.96 |            1090 |          99.697% |
| Bistro exterior 1080p | Stack                                         |  0.75 |     10.83 |  11.62 |            1000 |          99.674% |
| Bistro exterior 1080p | Packed                                        |  0.75 |      6.93 |  11.74 |             707 |          99.659% |
| Bistro exterior 1080p | Packed with two overflow slots per base pixel |   0.5 |      5.44 |   5.59 |             552 |          99.691% |

The 0.75-scale Emerald run with a two-slot overflow allowance dropped to 91.51% requested recall. The same capacity at half scale preserved 99.70%. Using three slots at 0.75 restored 99.74% in that sweep. Inspect allocation failures at every sampled pose before shrinking a pool.

### Compact scratch rerun

The isolated `verify-repeat-emerald` run used the same 1440p setup and a separate GPU validation reference. The table excludes 813.3 MiB of validation storage from every row. The earlier `verify-sparse-emerald` timings overlapped browser tests.

| Configuration                | Median ms | P95 ms | Incremental MiB | Requested recall |
| ---------------------------- | --------: | -----: | --------------: | ---------------: |
| Stack                        |     29.46 |  30.64 |            1711 |          99.765% |
| Wide                         |     26.69 |  28.23 |            1852 |          99.765% |
| Sparse 0.75                  |     22.69 |  22.94 |            1116 |          99.737% |
| Sparse 0.5                   |     17.96 |  18.77 |             674 |          99.697% |
| Sparse 0.5, four extra slots |     18.31 |  19.50 |             660 |          99.697% |

Each sparse row used material splitting, packed maps, Wide, reduced rescanning and only requested centers. Three extra slots per active pixel exhausted the pool at both scales and gave 97.49% and 97.84% requested recall respectively. Four extra slots avoided these failures in the inspected sweep. A larger pool remains worth testing under disocclusion and new scenes.

The fast half-scale result also changes the requested grid. It retains 6.76% of all full-resolution deeper records. The timing target is still open if all full-resolution geometry is required.

### Three-scene matrix

These are the independent `matrix-*-0` controls at 1440p and eight layers. Each cell shows median GPU milliseconds followed by P95 in parentheses. The full-map combination uses material splitting, Wide and reduced rescanning. Both sparse rows add compact maps, compact scratch and selective collection. No row below had a front difference, a payload mismatch, a gap or reported pool exhaustion at the checked pose.

| Configuration        |   Reference | Bistro exterior | Emerald Square day |
| -------------------- | ----------: | --------------: | -----------------: |
| Stack                | 4.59 (5.10) |   16.83 (17.42) |      29.41 (29.74) |
| Full-map combination | 4.21 (4.85) |   11.90 (12.47) |      24.47 (25.50) |
| Sparse 0.75          | 2.45 (2.75) |   11.39 (12.92) |      23.08 (24.29) |
| Sparse 0.5           | 1.83 (1.94) |     8.36 (9.03) |      17.93 (18.67) |

The half-scale configuration used 626, 648 and 674 MiB respectively. Requested recall was 100%, 99.55% and 99.70%. Full deeper recall was 15.60%, 7.01% and 6.76%. At 0.75 scale the three full recalls were 43.84%, 23.64% and 22.94%. For Emerald at half scale, the separate endpoint profile measured 0.62 ms of chunk work, 14.40 ms of collection and 2.47 ms of resolve. Collection still took the largest share.

Low layer counts expose an overflow hazard. On Emerald at 1440p with just two layers, Stack itself reported truncated chains and 88.69% requested recall. At half scale the sparse variant had 1.35 million failed allocations and 77.25% recall. Even the four-layer sparse run reported 24,830 failures. The number of surfaces projected onto a pixel can remain high as K decreases. Reducing the inline budget with K can overwhelm the overflow pool. The separate `verify-floor` sweep tests a minimum of 16 inline entries and a larger pool.

### Low-layer overflow

The follow-up uses two and four layers, two layer scales, three resolutions, two camera paths and the two catalog scenes. At 1440p with two layers and half-scale geometry, the following numbers are from the rapid-motion sweep. Requested recall was checked at disocclusion.

| Inline slots per active pixel | Extra pool records per active pixel | Bistro ms | Bistro recall | Emerald ms | Emerald recall | Emerald MiB |
| ----------------------------: | ----------------------------------: | --------: | ------------: | ---------: | -------------: | ----------: |
|                             4 |                                   5 |      8.92 |        97.02% |      16.34 |         80.55% |         535 |
|                             4 |                                   9 |      9.27 |        99.99% |      17.40 |         99.72% |         577 |
|                            16 |                                   5 |      7.35 |        99.99% |      15.64 |         99.72% |         619 |
|                            16 |                                   9 |      6.90 |        99.99% |      15.53 |         99.72% |         661 |

In 47 of 48 cases the 16-slot minimum alone avoided overflow exhaustion. The outlier was Emerald motion at 512 × 384, two layers and half scale with 298 failed reservations. The 16-slot minimum plus nine overflow records per active pixel had no observed truncation in any of the 48 cases. The extra memory is specific to this choice. At eight layers Wide already has 16 inline slots.

### Independent screens

- **Binning.** The K threshold skipped about 55 thousand of 18.33 million overflow writes. Fixed dedicated slots depleted the spill pool at 1.12 M pixels and gave 83.75% full recall. Midpoint history restored 99.83% but took about 36 ms. Rank-based grouping was slower than insertion selection on Emerald.
- **Resolve.** Small sorting networks and indirect tile partitioning did not materially beat Stack. Omitting auxiliary rescans reduced time, with a small reduction in deeper recall.
- **Overflow.** Two-entry blocks preserved quality in the initial sweep. Four- and eight-entry blocks at equal slot capacity wasted space on partially used blocks and lost records. Exclude pool truncations from qualifying results even when they appear fast.
- **Geometry scale.** R1 retains full collection and writes the requested levels. R2 packs the selected tail cells into array slices. R3 also restricts collection. The `thin` control omits all per-fragment binning and skips stack writes only at pixels with no deeper requests. This saved more time than the mask at scale 0.75.
- **Materials.** Split and mixed chunk passes each took about 28.5 ms alone. The split retained exact hardware front matches at the inspected Emerald pose. The draw count includes separate opaque, constant cutout and textured cutout draws.
- **Clustering.** Longest-axis ordering took about 27.8 ms but changed 75 front identities or depths. Morton and local surface area changed 37 and 81 respectively. These reorderings fail the exact-front requirement. Original face IDs still travel through the indirection table, but changing submission order can change hardware tie winners.

The combined uncompressed experiment with two-record blocks, material splitting, Wide and reduced rescanning reached 17.44 ms at half scale and 22.07 ms at 0.75. Treat the `screen3` series as exploratory. Part of that sweep coincided with a full-frame test. Use isolated repeat measurements for decisions.

### Temporal prediction on Emerald

At the same endpoint after 128 gentle steps, fixed slots generated 31.83 M overflow requests and retained only 81.36% of requested deeper samples. Predicting slot boundaries from reprojected surfaces made a large difference. Midpoints reduced that to 20.07 M requests, and anchoring just in front of predictions took 22.02 M. Both avoided truncation and matched Stack’s 99.765% requested recall. Midpoints took 36.18 ms median including 2.51 ms prediction at the endpoint. Stack took 29.50 ms and Wide took 26.94 ms.

The original predicted `reject0` controls used K bins. They cannot reject on K nearer occupied bins. The `tail` variant adds one more interval to make rejection reachable. The earlier controls measure mask and prediction overhead only. The corrected midpoint tail test rejected 388,686 of 33.78 million main-atlas fragments, compared with 40,276 using upper boundaries. It took 34.47 ms versus 29.61 ms for Stack. Midpoint prediction saved about 400,000 overflow writes across the three atlases. That was too little to repay prediction and extra fragment operations.

### Spatial ordering on Emerald

| Triangles per chunk | Original slots M | Original ms | Split ms | Longest-axis slots M | Longest-axis ms | Longest-axis front differences |
| ------------------: | ---------------: | ----------: | -------: | -------------------: | --------------: | -----------------------------: |
|                  16 |            16.28 |       29.23 |    28.85 |                13.23 |           28.45 |                             32 |
|                  32 |            18.96 |       28.73 |    28.65 |                14.30 |           27.69 |                             87 |
|                  64 |            22.59 |       29.03 |    28.75 |                15.52 |           28.17 |                             75 |

Material splitting preserved the inspected front at each size. Fewer triangle slots alone delivered little benefit. At 64 triangles per chunk, the main atlas accounted for 33.78 M of 38.50 M accepted fragments and 17.73 M of 18.33 M overflow writes. Overdraw in the main projection is the largest remaining opportunity here.

## Reprojection and image error

The paired benchmark freezes the camera and CPU frame state during replay. It checkpoints the writable primary and auxiliary banks, classification and offer storage, allocator and sample pages. Previous histories stay bound and unchanged. Each geometry variant receives the same checkpoint. The benchmark observes post-migration owners before any fresh job or lighting update. The full trajectory is a separate run with new jobs enabled except for three consecutive zero-admission frames around disocclusion and return.

The Reference preset short run had 313,088 canonical points. Stack, its repeat, sequential peeling and Wide with reduced rescanning retained the same 288,358. Of 176,614 optical paths, 19,601 were lost by every method. In the diffuse control, all tested configurations retained 293,925 of 309,964 samples. This included 181,980 samples eligible for first-layer presentation, with no additional losses for the combined material-split variant. The pose change was a 0.025 world-unit translation and 0.07 radian turn. Equal results on this pair cannot establish retention on other content or camera paths.

The 512 × 384 Reference captures below show the final frame after returning and resuming sampling. The error maps use the largest absolute linear RGB error in each pixel, multiplied by (10, 2, 0.3) and clamped. Bright pixels may be stochastic differences. Compare with the repeat before interpreting the variant.

| Shading         | Stack                               | Variant                                                      | Absolute error                              | Repeat error                                 |
| --------------- | ----------------------------------- | ------------------------------------------------------------ | ------------------------------------------- | -------------------------------------------- |
| Scene preset    | ![Stack preset](preset-stack.png)   | ![Wide and reduced rescanning](preset-variant.png)           | ![Preset error](preset-variant-error.png)   | ![Preset control](preset-repeat-error.png)   |
| Diffuse control | ![Stack diffuse](diffuse-stack.png) | ![Scaled collection and material split](diffuse-variant.png) | ![Diffuse error](diffuse-variant-error.png) | ![Diffuse control](diffuse-repeat-error.png) |

The matched-seed repeat differs by 94.4% normalized linear HDR RMSE on the final preset frame and 13.4% in diffuse. These noisy tests cannot demonstrate a 1% error bound. The two rows have different warm-ups and trajectories and should only be compared within rows.

### Return to the mirror room

Here is the same comparison after 32 small steps, rapid motion, disocclusion, three frames without new jobs and three recovery frames. Both renderers use the Reference preset, Replace oldest and 0.5 layer scale. The center cube and mirror outlines line up. Large parts of the upper reflection still have missing or noisy lighting in both captures.

| Stack                                   | Sparse packed-slot addressing with split draws | Absolute error                            | Repeat error                             |
| --------------------------------------- | ---------------------------------------------- | ----------------------------------------- | ---------------------------------------- |
| ![Stack after return](return-stack.png) | ![Sparse after return](return-variant.png)     | ![Sparse error](return-variant-error.png) | ![Repeat error](return-repeat-error.png) |

Only 780 of 458,262 original Stack points and 783 of 457,862 original sparse points remained after the live return. By comparison, the paired movement alone preserved the same 383,925 of 424,905 points and 206,803 of 241,365 optical paths. Median frame error was 89.01% against Stack, with 91.67% for another Stack trajectory. Glass-region error reached 108.33% versus 108.18% for the repeated control. The large variation precludes a confident 1% comparison. These measurements compare geometries under the same scale and retention policy. They do not establish equivalence between scales.

### Independent retention screen

Each of 70 variants receives identical migration inputs in a given run at 512 × 384, K = 8, scale 0.75. The preset Reference run included 246,288 optical paths. Each variant lost exactly the same 31,777 paths and preserved the same canonical sample set as Stack. The catalog scenes exposed additional losses.

| Variant                             | Extra evictions on Emerald | Recoveries | Fewer visible samples from Stack |
| ----------------------------------- | -------------------------: | ---------: | -------------------------------: |
| Wide                                |                          0 |          0 |                                0 |
| K threshold                         |                          3 |          0 |                                2 |
| K fixed slots                       |                      3,025 |        119 |                            2,173 |
| 2K fixed slots                      |                      6,301 |        188 |                            4,401 |
| Predicted midpoint slots            |                          0 |          0 |                                0 |
| K+8 sorted capacity                 |                          5 |          8 |                                0 |
| Reduced rescanning                  |                          5 |          0 |                                3 |
| Sparse 0.75 with reduced rescanning |                          5 |          0 |                                3 |

These are Emerald's preset results from `verify-pairs-emerald-day` with 297,716 starting samples. The denominator differs slightly from the live tests below. Stack preserved 272,485 samples, and its repeat preserved exactly the same set. Increasing sorted capacity maximized total retention on Emerald but changed the surviving set. Wide preserved all of Stack's survivors at this pose. Fixed 2K slots also lost 52 additional samples on the Bistro preset. The nominal highest-survival variant can still fail other requirements, such as exact front identity.

### Catalog scenes with matched camera motion

All rows below used eight layers, 512 × 384, 65,536 jobs per frame, seed 42, the scene's retention policy, six stationary warm-up frames and 32 gentle steps. The return trajectory also includes rapid motion, disocclusion, three frames without admissions and three recovery frames. The sparse geometry combines Wide, reduced rescans, material splitting and selective collection. The paired test uses the full physical maps with the same logical requests so all variants can share one cache. A separate timing run measures the compact physical layout.

| Scene   | Shading | Scale | Starting samples | Additional evictions | Recoveries | Visible losses | Original cohort left, Stack / sparse | Repeat / sparse RMSE |
| ------- | ------- | ----: | ---------------: | -------------------: | ---------: | -------------: | -----------------------------------: | -------------------: |
| Emerald | Preset  |  0.75 |          297,905 |                    4 |          0 |              2 |                      78,030 / 77,906 |      44.53% / 44.81% |
| Emerald | Diffuse |  0.75 |          297,714 |                   10 |          1 |              7 |                      77,782 / 77,838 |      44.39% / 44.42% |
| Emerald | Preset  |   0.5 |          299,367 |                    0 |          0 |              0 |                      67,933 / 67,804 |      44.32% / 44.46% |
| Emerald | Diffuse |   0.5 |          299,001 |                    0 |          0 |              0 |                      66,839 / 66,918 |      44.17% / 44.05% |
| Bistro  | Preset  |  0.75 |          310,512 |                    0 |          0 |              0 |                      78,352 / 78,258 |      74.40% / 74.41% |
| Bistro  | Diffuse |  0.75 |          310,498 |                    0 |          0 |              0 |                      78,290 / 77,963 |    103.66% / 103.71% |
| Bistro  | Preset  |   0.5 |          306,458 |                    0 |          0 |              0 |                      65,603 / 65,562 |      74.89% / 75.49% |
| Bistro  | Diffuse |   0.5 |          306,857 |                    0 |          0 |              0 |                      65,123 / 65,177 |    104.05% / 103.68% |

The additional evictions, recoveries and visible losses compare the same starting cache against Stack at the same scale. The cohort columns use separate live trajectories. At half scale the original Emerald preset cohort fell from 23.9% to 20.7% retained on return compared with 0.75. Both Stack and the experimental renderer show that difference. On Bistro those rates were about 20.5% and 18.3%. The greater history loss is a reason to avoid making half scale a default based on timing alone.

The catalog presets selected diffuse shading. No optical path records were present in those paired inputs. They do not substitute for the Reference mirror and glass test. The Bistro preview contains many dark pixels even though the sparse trajectory had 99.13% median coverage at 0.75. HDR error is high with either implementation. No additional sampling was observed in the zero-budget segments.

### Integrated timing

After 72 warm-up frames, the half-scale packed renderer took 168.93 ms per stationary frame and 280.43 ms per moving frame on Emerald at 1440p using its preset. For Bistro the corresponding figures were 131.95 and 213.60 ms. These are unfenced block throughputs. On the separate mixed motion test, coverage classification alone averaged 122.83 ms on Emerald and 100.80 ms on Bistro. The 15–20 ms target applies only to geometry construction. Reducing the cost of coverage queries and sample migration is likely more valuable for total frame rate than further tuning chunk rejection.

[Frame spans](spans.csv) separate stationary and moving 8-frame blocks when `STACK_CYCLE=1` and list the mixed sweep separately. Pass sums exclude gaps. The GPU span covers the first to last timestamp, where measured. The two throughput blocks use no timestamps and drain the queue once after 16 frames each.

### Matched Emerald profile

The `verify-control`, `verify-app` and `verify-packed` runs match the prior 72-frame warm-up protocol with two cycles of eight stationary and eight moving frames. The second movement reverses the first. Each pair uses the same scale and shading settings. Application uses the renderer directly. Packed sparse includes the experimental material split and reduced rescanning. The table gives mean milliseconds over the 16 moving frames. Memory is the renderer's peak tracked allocation during those frames.

| Shading | Scale | Renderer      | Geometry | Coverage classification | Trace | GPU span | P95 span | Sustained ms/frame | Peak MiB |
| ------- | ----: | ------------- | -------: | ----------------------: | ----: | -------: | -------: | -----------------: | -------: |
| Preset  |  0.75 | Stack         |    29.29 |                  220.32 | 29.79 |   381.98 |   447.94 |             522.46 |     6450 |
| Preset  |  0.75 | Application   |    28.11 |                  228.74 | 29.15 |   389.34 |   438.84 |             511.83 |     5868 |
| Preset  |  0.75 | Packed sparse |    22.50 |                  230.51 | 28.72 |   389.19 |   449.59 |             514.13 |     5943 |
| Diffuse |  0.75 | Stack         |    29.11 |                  236.10 | 12.04 |   376.92 |   425.39 |             496.76 |     6264 |
| Diffuse |  0.75 | Packed sparse |    22.47 |                  231.77 | 12.48 |   367.55 |   416.29 |             496.96 |     5757 |
| Preset  |   0.5 | Stack         |    28.98 |                  166.72 | 27.86 |   307.37 |   340.07 |             409.98 |     6020 |
| Preset  |   0.5 | Packed sparse |    17.38 |                  171.02 | 27.77 |   300.55 |   333.93 |             374.72 |     5071 |
| Diffuse |   0.5 | Stack         |    29.05 |                  172.71 | 13.23 |   296.64 |   331.57 |             370.13 |     5834 |
| Diffuse |   0.5 | Packed sparse |    17.52 |                  178.99 | 13.14 |   291.06 |   345.92 |             354.76 |     4885 |

At half scale, the packed preset geometry spent 0.55 ms culling and compacting, 14.36 ms collecting and 2.46 ms resolving. Its whole-frame GPU span decreased 2.2% relative to Stack at that scale. Dropping the scale from 0.75 to 0.5 on Stack alone saved about 75 ms of mean frame time, even though Stack spent nearly the same time on geometry. Fewer cache cells had a much larger effect than speeding up the geometry pass. All four stationary pairs skipped geometry entirely.

The sustained throughput blocks run later, when cache population has changed. Do not compare their frame times directly with the earlier fenced samples. The four jobs peaked at 6,684–7,251 MiB dedicated GPU memory and 1,636–1,742 MiB shared memory according to adapter-wide counters. See [adapter samples](adapters.csv) and the raw archive.

## Reproduction and data

Run from the repository root with local assets installed, Chrome with hardware WebGPU and an idle GPU. The runner executes jobs serially, saves the environment for each run, and skips completed result files. Use an unused `STACK_ROOT` to repeat a suite. The argument is a regular expression over job names.

```powershell
node scripts/benchmark-stack-lab.mjs '^(ties|reuse)-(reference|emerald-day|bistro-exterior)|packing)-[02]$'
node scripts/benchmark-stack-lab.mjs '^chunks-|^history-'
node scripts/benchmark-stack-lab.mjs '^verify-native-|^verify-hdr-emerald-day-75$|^verify-(app|matched)-emerald-day$'
node scripts/benchmark-stack-lab.mjs '^matrix-|^motion-' --list
node scripts/benchmark-stack-lab.mjs '^replay-|^profile-' --list
node scripts/report-stack-lab.mjs
npx vitest --run tests/stackLab.spec.ts
```

Use `--shard` with a replay selector to split the large runs by layer count, policy and shading. For example, `node scripts/benchmark-stack-lab.mjs '^replay-reference-512-32-75-0-8-ReplaceOldest-preset$' --shard` runs one trajectory group. Full replay matrices only export selected PNGs to bound disk use. Numeric comparisons still cover all frames.

Remove `--list` to execute the listed jobs. The first three Emerald screens were separate batches using `scripts/benchmark-raster-batches.mjs`. The combined `screen-2` reproduces their variant set. `RASTER_CHUNK_SIZE` selects 16, 32 or 64 triangles per chunk. `STACK_REPLAY=1` enables the isolated frame harness. `STACK_PACKED=1` needs a single packed variant and `STACK_TIMING=1` to compile the corresponding cache readers. Paired replay compares the same requested cells using the unpacked R3 writer so all renderer bindings and the common initial cache remain identical.

### Reading the tables

- [Raw JSON lines, gzip](measurements.jsonl.gz) include individual GPU timestamps, per-pass profiles, inspected poses, histogram counters, paired per-owner breakdowns and trajectory frames. Only completed runs without reported GPU errors are included.
- [Geometry](geometry.csv) lists GPU build times, peak tracked incremental allocations and recall. A blank metric indicates no measurement. Stage times come from the final inspected motion pose. Most large-screen correctness runs inspect only that endpoint.
- [Per-atlas diagnostics](atlas.csv) separate main, auxiliary and secondary. `extra` counts requests, `storedOverflow` counts completed writes, and `truncated` counts encounters with an exhausted chain during resolve. Fragment percentiles are computed over nonempty stacks, with the histogram clamped at 1,023 and a separate exact maximum.
- [Paired migration](paired.csv) reports retention, added losses and recoveries. The raw breakdown keys are view, plane, layer and quota. Their values are previous, lost, additional losses, additional recoveries and moves. The first short preset run predates visibility counters.
- [Full frames](frames.csv) gives matched reference comparisons and timing runs. Early captures counted dark RGB samples relative to lit pixels. Later captures also use the independent accumulation channel to distinguish absent coverage from black shading.
- [Regional image errors](regions.csv) are normalized over pixels tagged by the hardware front instance and its material. The glass and metal masks use transmission and metallic factors even for diffuse runs. The silhouette mask checks four adjacent instance IDs. The transition mask tracks changes in instance between frames, a proxy for disocclusion.
- [Pass timings](stages.csv) give integrated GPU stage measurements. Sustained throughput uses 16 submissions between queue drains. Adapter telemetry includes other activity on that adapter. Live trajectory allocations include benchmark support. The packed profile uses a separate renderer and physical layout.

[Geometry tiers](tiers.csv) use the Emerald 1440p eight-layer runs. Each cutoff is inclusive, so a candidate can win several tiers. Eligibility requires zero recorded front differences, zero order gaps, no reported pool exhaustion and no recorded payload discrepancies. Early runs with only identity and depth validation remain provisional. Geometry rankings are independent of trajectory and image validation. There is no threshold on additional evictions. The overlapping screen3 and verify-sparse-emerald runs are excluded from ranking.

The GPU check compares depth and identities exactly. A 32-bit checksum covers normals where present and all 16 visibility floats where present. Matching checksums have a small collision risk. Validation textures are reported separately and subtracted from geometry allocation. Reported GPU memory excludes scene assets, browser overhead, driver allocations and CPU readbacks. Set `BIN_GPU_COMPARE=check` to cross-check with the CPU reader. Omit the variable for CPU comparison alone.

In `verify-visibility` at 512 × 384, all 3,296 deeper payload differences in Stack across the inspected poses were confined to the quad uncertainty flag. The sparse 0.75 and 0.5 runs saw 1,352 and 197 such mismatches respectively, over fewer requested records. The sequential peel rejects neighboring lanes by the previous layer's depth before computing quad coverage. Single-pass collection builds that model before sorting. The check tracks differences in this flag separately. No other checked payload word differed on matched surfaces in that run. Earlier `verify-sparse-1` rows include flags in their payload discrepancy totals.

The per-atlas write estimate covers inserted depth/token pairs, visibility payloads and page links. It excludes memory-controller transactions, atomics, reads, clears and output maps. The largest chain in pages is a lower bound for partially filled blocks. Histograms count nonempty stack pixels, which can be fewer than the number of hardware front hits under R3. The `sparse` flag packs scratch slots for pixels needing deeper layers. Front attachments and count headers remain dense.

The paired audit records the last admission stage reached across placement attempts. `noInterval` means the projected search saw no populated interval, `depthMismatch` means cells existed but none passed the geometric acceptance test, and `noAdmission` means no quota accepted the point. `unretainedOffer` includes races for the same slot and subsequent replacement. `unclassified` includes samples outside the search domain. These counters are absent from timed shaders. They cannot attribute every loss uniquely to geometry or storage.

node scripts/benchmark-stack-lab.mjs '^reuse-(spill-emerald-day|direct-emerald-day|direct-bistro-exterior)|packing)-[02]$'
node scripts/benchmark-stack-lab.mjs '^chunks-|^history-'
node scripts/benchmark-stack-lab.mjs '^verify-native-|^verify-hdr-emerald-day-75$|^verify-(app|matched)-emerald-day$'
node scripts/benchmark-stack-lab.mjs '^matrix-|^motion-' --list
node scripts/benchmark-stack-lab.mjs '^replay-|^profile-' --list
node scripts/report-stack-lab.mjs
npx vitest --run tests/stackLab.spec.ts

```

Use `--shard` with a replay selector to split the large runs by layer count, policy and shading. For example, `node scripts/benchmark-stack-lab.mjs '^replay-reference-512-32-75-0-8-ReplaceOldest-preset$' --shard` runs one trajectory group. Full replay matrices only export selected PNGs to bound disk use. Numeric comparisons still cover all frames.

Remove `--list` to execute the listed jobs. The first three Emerald screens were separate batches using `scripts/benchmark-raster-batches.mjs`. The combined `screen-2` reproduces their variant set. `RASTER_CHUNK_SIZE` selects 16, 32 or 64 triangles per chunk. `STACK_REPLAY=1` enables the isolated frame harness. `STACK_PACKED=1` needs a single packed variant and `STACK_TIMING=1` to compile the corresponding cache readers. Paired replay compares the same requested cells using the unpacked R3 writer so all renderer bindings and the common initial cache remain identical.

### Reading the tables

- [Raw JSON lines, gzip](measurements.jsonl.gz) include individual GPU timestamps, per-pass profiles, inspected poses, histogram counters, paired per-owner breakdowns and trajectory frames. Only completed runs without reported GPU errors are included.
- [Geometry](geometry.csv) lists GPU build times, peak tracked incremental allocations and recall. A blank metric indicates no measurement. Stage times come from the final inspected motion pose. Most large-screen correctness runs inspect only that endpoint.
- [Per-atlas diagnostics](atlas.csv) separate main, auxiliary and secondary. `extra` counts requests, `storedOverflow` counts completed writes, and `truncated` counts encounters with an exhausted chain during resolve. Fragment percentiles are computed over nonempty stacks, with the histogram clamped at 1,023 and a separate exact maximum.
- [Paired migration](paired.csv) reports retention, added losses and recoveries. The raw breakdown keys are view, plane, layer and quota. Their values are previous, lost, additional losses, additional recoveries and moves. The first short preset run predates visibility counters.
- [Full frames](frames.csv) gives matched reference comparisons and timing runs. Early captures counted dark RGB samples relative to lit pixels. Later captures also use the independent accumulation channel to distinguish absent coverage from black shading.
- [Regional image errors](regions.csv) are normalized over pixels tagged by the hardware front instance and its material. The glass and metal masks use transmission and metallic factors even for diffuse runs. The silhouette mask checks four adjacent instance IDs. The transition mask tracks changes in instance between frames, a proxy for disocclusion.
- [Pass timings](stages.csv) give integrated GPU stage measurements. Sustained throughput uses 16 submissions between queue drains. Adapter telemetry includes other activity on that adapter. Live trajectory allocations include benchmark support. The packed profile uses a separate renderer and physical layout.

[Geometry tiers](tiers.csv) use the Emerald 1440p eight-layer runs. Each cutoff is inclusive, so a candidate can win several tiers. Eligibility requires zero recorded front differences, zero order gaps, no reported pool exhaustion and no recorded payload discrepancies. Early runs with only identity and depth validation remain provisional. Geometry rankings are independent of trajectory and image validation. There is no threshold on additional evictions. The overlapping screen3 and verify-sparse-emerald runs are excluded from ranking.

The GPU check compares depth and identities exactly. A 32-bit checksum covers normals where present and all 16 visibility floats where present. Matching checksums have a small collision risk. Validation textures are reported separately and subtracted from geometry allocation. Reported GPU memory excludes scene assets, browser overhead, driver allocations and CPU readbacks. Set `BIN_GPU_COMPARE=check` to cross-check with the CPU reader. Omit the variable for CPU comparison alone.

In `verify-visibility` at 512 × 384, all 3,296 deeper payload differences in Stack across the inspected poses were confined to the quad uncertainty flag. The sparse 0.75 and 0.5 runs saw 1,352 and 197 such mismatches respectively, over fewer requested records. The sequential peel rejects neighboring lanes by the previous layer's depth before computing quad coverage. Single-pass collection builds that model before sorting. The check tracks differences in this flag separately. No other checked payload word differed on matched surfaces in that run. Earlier `verify-sparse-1` rows include flags in their payload discrepancy totals.

The per-atlas write estimate covers inserted depth/token pairs, visibility payloads and page links. It excludes memory-controller transactions, atomics, reads, clears and output maps. The largest chain in pages is a lower bound for partially filled blocks. Histograms count nonempty stack pixels, which can be fewer than the number of hardware front hits under R3. The `sparse` flag packs scratch slots for pixels needing deeper layers. Front attachments and count headers remain dense.

The paired audit records the last admission stage reached across placement attempts. `noInterval` means the projected search saw no populated interval, `depthMismatch` means cells existed but none passed the geometric acceptance test, and `noAdmission` means no quota accepted the point. `unretainedOffer` includes races for the same slot and subsequent replacement. `unclassified` includes samples outside the search domain. These counters are absent from timed shaders. They cannot attribute every loss uniquely to geometry or storage.

node scripts/benchmark-stack-lab.mjs '^ties-audit-|^(ties|reuse)-app-emerald-day|packing)-[02]$'
node scripts/benchmark-stack-lab.mjs '^chunks-|^history-'
node scripts/benchmark-stack-lab.mjs '^verify-native-|^verify-hdr-emerald-day-75$|^verify-(app|matched)-emerald-day$'
node scripts/benchmark-stack-lab.mjs '^matrix-|^motion-' --list
node scripts/benchmark-stack-lab.mjs '^replay-|^profile-' --list
node scripts/report-stack-lab.mjs
npx vitest --run tests/stackLab.spec.ts
```

Use `--shard` with a replay selector to split the large runs by layer count, policy and shading. For example, `node scripts/benchmark-stack-lab.mjs '^replay-reference-512-32-75-0-8-ReplaceOldest-preset$' --shard` runs one trajectory group. Full replay matrices only export selected PNGs to bound disk use. Numeric comparisons still cover all frames.

Remove `--list` to execute the listed jobs. The first three Emerald screens were separate batches using `scripts/benchmark-raster-batches.mjs`. The combined `screen-2` reproduces their variant set. `RASTER_CHUNK_SIZE` selects 16, 32 or 64 triangles per chunk. `STACK_REPLAY=1` enables the isolated frame harness. `STACK_PACKED=1` needs a single packed variant and `STACK_TIMING=1` to compile the corresponding cache readers. Paired replay compares the same requested cells using the unpacked R3 writer so all renderer bindings and the common initial cache remain identical.

### Reading the tables

- [Raw JSON lines, gzip](measurements.jsonl.gz) include individual GPU timestamps, per-pass profiles, inspected poses, histogram counters, paired per-owner breakdowns and trajectory frames. Only completed runs without reported GPU errors are included.
- [Geometry](geometry.csv) lists GPU build times, peak tracked incremental allocations and recall. A blank metric indicates no measurement. Stage times come from the final inspected motion pose. Most large-screen correctness runs inspect only that endpoint.
- [Per-atlas diagnostics](atlas.csv) separate main, auxiliary and secondary. `extra` counts requests, `storedOverflow` counts completed writes, and `truncated` counts encounters with an exhausted chain during resolve. Fragment percentiles are computed over nonempty stacks, with the histogram clamped at 1,023 and a separate exact maximum.
- [Paired migration](paired.csv) reports retention, added losses and recoveries. The raw breakdown keys are view, plane, layer and quota. Their values are previous, lost, additional losses, additional recoveries and moves. The first short preset run predates visibility counters.
- [Full frames](frames.csv) gives matched reference comparisons and timing runs. Early captures counted dark RGB samples relative to lit pixels. Later captures also use the independent accumulation channel to distinguish absent coverage from black shading.
- [Regional image errors](regions.csv) are normalized over pixels tagged by the hardware front instance and its material. The glass and metal masks use transmission and metallic factors even for diffuse runs. The silhouette mask checks four adjacent instance IDs. The transition mask tracks changes in instance between frames, a proxy for disocclusion.
- [Pass timings](stages.csv) give integrated GPU stage measurements. Sustained throughput uses 16 submissions between queue drains. Adapter telemetry includes other activity on that adapter. Live trajectory allocations include benchmark support. The packed profile uses a separate renderer and physical layout.

[Geometry tiers](tiers.csv) use the Emerald 1440p eight-layer runs. Each cutoff is inclusive, so a candidate can win several tiers. Eligibility requires zero recorded front differences, zero order gaps, no reported pool exhaustion and no recorded payload discrepancies. Early runs with only identity and depth validation remain provisional. Geometry rankings are independent of trajectory and image validation. There is no threshold on additional evictions. The overlapping screen3 and verify-sparse-emerald runs are excluded from ranking.

The GPU check compares depth and identities exactly. A 32-bit checksum covers normals where present and all 16 visibility floats where present. Matching checksums have a small collision risk. Validation textures are reported separately and subtracted from geometry allocation. Reported GPU memory excludes scene assets, browser overhead, driver allocations and CPU readbacks. Set `BIN_GPU_COMPARE=check` to cross-check with the CPU reader. Omit the variable for CPU comparison alone.

In `verify-visibility` at 512 × 384, all 3,296 deeper payload differences in Stack across the inspected poses were confined to the quad uncertainty flag. The sparse 0.75 and 0.5 runs saw 1,352 and 197 such mismatches respectively, over fewer requested records. The sequential peel rejects neighboring lanes by the previous layer's depth before computing quad coverage. Single-pass collection builds that model before sorting. The check tracks differences in this flag separately. No other checked payload word differed on matched surfaces in that run. Earlier `verify-sparse-1` rows include flags in their payload discrepancy totals.

The per-atlas write estimate covers inserted depth/token pairs, visibility payloads and page links. It excludes memory-controller transactions, atomics, reads, clears and output maps. The largest chain in pages is a lower bound for partially filled blocks. Histograms count nonempty stack pixels, which can be fewer than the number of hardware front hits under R3. The `sparse` flag packs scratch slots for pixels needing deeper layers. Front attachments and count headers remain dense.

The paired audit records the last admission stage reached across placement attempts. `noInterval` means the projected search saw no populated interval, `depthMismatch` means cells existed but none passed the geometric acceptance test, and `noAdmission` means no quota accepted the point. `unretainedOffer` includes races for the same slot and subsequent replacement. `unclassified` includes samples outside the search domain. These counters are absent from timed shaders. They cannot attribute every loss uniquely to geometry or storage.

node scripts/benchmark-stack-lab.mjs '^(screen|packing)-[02]$'
node scripts/benchmark-stack-lab.mjs '^chunks-|^history-'
node scripts/benchmark-stack-lab.mjs '^verify-native-|^verify-hdr-emerald-day-75$|^verify-(app|matched)-emerald-day$'
node scripts/benchmark-stack-lab.mjs '^matrix-|^motion-' --list
node scripts/benchmark-stack-lab.mjs '^replay-|^profile-' --list
node scripts/report-stack-lab.mjs
npx vitest --run tests/stackLab.spec.ts

```

Use `--shard` with a replay selector to split the large runs by layer count, policy and shading. For example, `node scripts/benchmark-stack-lab.mjs '^replay-reference-512-32-75-0-8-ReplaceOldest-preset$' --shard` runs one trajectory group. Full replay matrices only export selected PNGs to bound disk use. Numeric comparisons still cover all frames.

Remove `--list` to execute the listed jobs. The first three Emerald screens were separate batches using `scripts/benchmark-raster-batches.mjs`. The combined `screen-2` reproduces their variant set. `RASTER_CHUNK_SIZE` selects 16, 32 or 64 triangles per chunk. `STACK_REPLAY=1` enables the isolated frame harness. `STACK_PACKED=1` needs a single packed variant and `STACK_TIMING=1` to compile the corresponding cache readers. Paired replay compares the same requested cells using the unpacked R3 writer so all renderer bindings and the common initial cache remain identical.

### Reading the tables

- [Raw JSON lines, gzip](measurements.jsonl.gz) include individual GPU timestamps, per-pass profiles, inspected poses, histogram counters, paired per-owner breakdowns and trajectory frames. Only completed runs without reported GPU errors are included.
- [Geometry](geometry.csv) lists GPU build times, peak tracked incremental allocations and recall. A blank metric indicates no measurement. Stage times come from the final inspected motion pose. Most large-screen correctness runs inspect only that endpoint.
- [Per-atlas diagnostics](atlas.csv) separate main, auxiliary and secondary. `extra` counts requests, `storedOverflow` counts completed writes, and `truncated` counts encounters with an exhausted chain during resolve. Fragment percentiles are computed over nonempty stacks, with the histogram clamped at 1,023 and a separate exact maximum.
- [Paired migration](paired.csv) reports retention, added losses and recoveries. The raw breakdown keys are view, plane, layer and quota. Their values are previous, lost, additional losses, additional recoveries and moves. The first short preset run predates visibility counters.
- [Full frames](frames.csv) gives matched reference comparisons and timing runs. Early captures counted dark RGB samples relative to lit pixels. Later captures also use the independent accumulation channel to distinguish absent coverage from black shading.
- [Regional image errors](regions.csv) are normalized over pixels tagged by the hardware front instance and its material. The glass and metal masks use transmission and metallic factors even for diffuse runs. The silhouette mask checks four adjacent instance IDs. The transition mask tracks changes in instance between frames, a proxy for disocclusion.
- [Pass timings](stages.csv) give integrated GPU stage measurements. Sustained throughput uses 16 submissions between queue drains. Adapter telemetry includes other activity on that adapter. Live trajectory allocations include benchmark support. The packed profile uses a separate renderer and physical layout.

[Geometry tiers](tiers.csv) use the Emerald 1440p eight-layer runs. Each cutoff is inclusive, so a candidate can win several tiers. Eligibility requires zero recorded front differences, zero order gaps, no reported pool exhaustion and no recorded payload discrepancies. Early runs with only identity and depth validation remain provisional. Geometry rankings are independent of trajectory and image validation. There is no threshold on additional evictions. The overlapping screen3 and verify-sparse-emerald runs are excluded from ranking.

The GPU check compares depth and identities exactly. A 32-bit checksum covers normals where present and all 16 visibility floats where present. Matching checksums have a small collision risk. Validation textures are reported separately and subtracted from geometry allocation. Reported GPU memory excludes scene assets, browser overhead, driver allocations and CPU readbacks. Set `BIN_GPU_COMPARE=check` to cross-check with the CPU reader. Omit the variable for CPU comparison alone.

In `verify-visibility` at 512 × 384, all 3,296 deeper payload differences in Stack across the inspected poses were confined to the quad uncertainty flag. The sparse 0.75 and 0.5 runs saw 1,352 and 197 such mismatches respectively, over fewer requested records. The sequential peel rejects neighboring lanes by the previous layer's depth before computing quad coverage. Single-pass collection builds that model before sorting. The check tracks differences in this flag separately. No other checked payload word differed on matched surfaces in that run. Earlier `verify-sparse-1` rows include flags in their payload discrepancy totals.

The per-atlas write estimate covers inserted depth/token pairs, visibility payloads and page links. It excludes memory-controller transactions, atomics, reads, clears and output maps. The largest chain in pages is a lower bound for partially filled blocks. Histograms count nonempty stack pixels, which can be fewer than the number of hardware front hits under R3. The `sparse` flag packs scratch slots for pixels needing deeper layers. Front attachments and count headers remain dense.

The paired audit records the last admission stage reached across placement attempts. `noInterval` means the projected search saw no populated interval, `depthMismatch` means cells existed but none passed the geometric acceptance test, and `noAdmission` means no quota accepted the point. `unretainedOffer` includes races for the same slot and subsequent replacement. `unclassified` includes samples outside the search domain. These counters are absent from timed shaders. They cannot attribute every loss uniquely to geometry or storage.
```
