# Reflections of sparsely sampled surfaces

Reference room, Overview camera, 640×360, 128 stationary frames, seed 42, 65,536 fixed jobs per frame, 5% connection jobs and shared GI enabled. Both runs evaluate the same Gaussian mixture at the hit and shade direct light locally. The second run uses absolute support to choose between the mixture and fresh tracing.

[Offline reference](../references/reference/overview.png)

| Region | Always reuse | Choose by support |
| --- | ---: | ---: |
| Full frame | 3.65% | 3.15% |
| Reflected cube | 10.17% | 5.79% |
| Reflected floor | 8.01% | 6.68% |
| Glass Suzanne | 3.42% | 3.22% |
| Torus in glass | 4.27% | 4.18% |

Values are RGB RMSE as a percentage of display range. Average each 2×2 group in linear RGB to match the 320×180 reference, then apply the ACES approximation and sRGB transfer to both images. The reference averages two 1,024-sample traces with seeds 42 and 31337. Regions in top-left pixel coordinates (x, y, width, height) are (231,94,50,18), (224,116,96,24), (135,96,54,22) and (180,95,42,32) in table order.

The repeated bands largely disappear, but the floor's mean linear RGB drops from 93.2% to 90.0% of the reference. The average over the reflected cube changes from 105.4% to 100.5%. This single seed and camera cannot establish convergence. Wall time for frames 9–128 including captures at frames 32 and 128 was 27.16 s and 42.56 s respectively. These are single observations including readback and browser overhead. They are unsuitable for isolating GPU pass costs.

The GPU tests in `tests/cacheRadiancePrefix.spec.ts`, `tests/cacheEmissionFloor.spec.ts` and `tests/specularPropagation.spec.ts` cover absolute support, weighted conditional RGB and propagation through a mirror and glass with all scene lighting disabled.

## Camera translation with new lighting disabled

Reference room, 320×180, camera at (8.408539, 0, −0.9) facing −Z. Seed 42, 16,384 fixed jobs for 48 frames, shared GI, 5% connection jobs, EMA disabled. Set the lighting budget to zero, move +0.25 on X four times, then hold the last pose.

The fraction of pixels with positive alpha in the linear capture measures coverage in a fixed mirror region (68, 23, 248, 78 in top-left coordinates). This includes sky hits. It does not measure radiance accuracy or cache hit rate.

| Translation | Old | Unbounded | Bounded |
| --- | ---: | ---: | ---: |
| +0.25 | 0% | 94.9% | 92.8% |
| +1.00 | 0% | 93.3% | 91.2% |

The extra coverage from unbounded lookup includes streaks on the rightmost reflected cube and the floor. Bounded lookup leaves holes when a suitable receiver patch is unavailable. See [the unlit scene test](../../../tests/specularPropagation.spec.ts) for a separate check that the observed RGB actually comes from the hidden receiver after the translation.

## One bounce after translation

Reference room, 320×180, seed 42, one bounce, fixed 16,384 jobs, path connections at 0%, EMA disabled. The camera faces +X from (3.9, 0, −4.4). After 48 warm-up frames, move to (3.9, 0, −4.05) with zero jobs for one frame, then resume sampling for 110 stationary frames. The control uses the previous stochastic cache exit at the terminal vertex. The new version queries the bounded receiver neighborhood there.

Select pixels with no representative point (0xffffffff in the presentation inverse map), positive alpha and linear Rec. 709 luminance above 0.01 on the move frame. At each later checkpoint count those now backed by a stored point (index below 0xfffffffe). Measure how many of them have zero luminance. The two runs have separate warm-ups and slightly different sample populations.

| Checkpoint | Old lookup, black / stored | New lookup, black / stored |
| --- | ---: | ---: |
| First stationary frame | 1,196 / 9,587 (12.48%) | 115 / 9,610 (1.20%) |
| After 110 stationary frames | 1,423 / 32,620 (4.36%) | 30 / 32,814 (0.09%) |
| Mirror band, rows 55–100 from the top, after 110 frames | 928 / 11,189 (8.29%) | 4 / 11,275 (0.04%) |

This measures discontinuity when a patch takes over from a display estimate. A dark observation can be legitimate. These counts do not establish agreement with ground truth or diagnose evictions elsewhere in the cache.

Restricting the comparison to the same screen coordinates meeting both conditions in both runs gives 25,207 pixels after 110 frames. All have positive alpha in both captures. Among them, 1,182 are black in the control and 21 are black after the change. In the mirror band the respective counts are 797 and 3 out of 9,440. Point IDs and random choices may differ between runs.

## One-bounce transport to hidden surfaces

In the same +X view, start stationary at (3.9, 0, −4.05). With two layers the cube's far face had 1,640 live patches after 192 frames. All received further observations between frames 64 and 192. All had been initialized facing into the cube, so a reflection from outside failed the side check. With four layers the same failure affected all 1,653 far-face patches. The [hemisphere fix](../../gi-accumulation.md#receivers-behind-a-mirror-or-glass) preserves the raster side. A continuous zero-weight observation also keeps its continuous classification.

The following comparison isolates the scheduling change after both fixes. Use 320×180, four layers, one bounce, seed 42, path connections at 0%, EMA disabled, 16,384 jobs per frame. Both runs use the same pose and budget. Count changes in observation count for live pool entries with the same slot, birth and anchor X at frames 64 and 192. Report the 10th, 50th and 90th percentiles over those patches. The floor region is behind the cube at Y = −2.286782, 9.31 < X < 12.652757, |Z + 4.05| < 0.85.

| Region | Ordinary scheduling | Receiver feedback |
| --- | ---: | ---: |
| Cube, far face | 12 / 16 / 22 | 19 / 30 / 42 |
| Floor behind cube | 9 / 13 / 22 | 15 / 28 / 50 |
| Cube, near face | 21 / 28 / 37 | 18 / 24 / 31 |

Counts measure where the renderer spends its work. They do not measure independent samples or prove convergence. The [GPU regression](../../../tests/specularPropagation.spec.ts) isolates indirect light in an unlit fixture, verifies that a hidden rear surface keeps updating and checks the RGB carried through glass and a mirror.

### Smaller job budget

Repeat with 1,300 jobs per frame, clearing receiver requests before each control frame. This is about the same number of jobs per pixel as 65,536 jobs at 2300×1300. The small viewport changes the spatial footprint and cache pressure. These are totals for live patches at frame 192, including their first observation.

| Region | Patches, control → feedback | Observations, control → feedback |
| --- | ---: | ---: |
| Cube, far face | 426 → 820 | 760 → 2,765 |
| Floor behind cube | 94 → 140 | 140 → 430 |
| Cube, near face | 5,549 → 5,559 | 23,000 → 22,221 |

The reflected cube and floor remain noisy. The improvement in stored observation counts does not imply an equal improvement in displayed reflections. Previously accumulated mirror observations still have to be refreshed.
