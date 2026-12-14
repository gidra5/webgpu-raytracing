# Cached sample visibility on Emerald Square day

See the [coverage classification overview](overview.md) for current full-frame profiles, individual experiments, accuracy and remaining work.

This report measures the original compacted diffuse classifier. The [integrated visibility reuse results](integrated.md) cover the current stationary, rotation and zoom paths and explain the cost of fallback traversal. The approximate raster shortcuts remain benchmark experiments. Measurements use Emerald Square day at 1920 × 1080 on an RTX 3070, with eight layers, 30 projections, layer scale 0.75 and 65,536 jobs per frame.

[Follow-up experiments on visibility reuse](reuse.md) cover rotation, translation, zoom, clipping and dynamic occlusion.

## Production compacted BVH

The first compute pass clears the old display destination of each retained point and appends a 32-bit handle for each valid in-view query. It writes the indirect dispatch dimensions on the GPU, including zero work for an empty list. The second pass reads those handles and runs the same subpixel BVH and layer selection as before. This keeps the expensive traversal lanes occupied even when most cache cells have no eligible points. Both passes reuse the existing admission scratch space. The renderer copies 12 bytes to its cache indirect argument buffer without a CPU readback.

This applies to full diffuse classification in the shared point cache. Keep First still classifies only fresh points after admission. GI, optical records and diagnostic paths keep their existing classifiers.

### Complete renderer

| Camera | Original frame GPU span | Compacted frame GPU span | Time saved | Original sustained ms/frame | Compacted sustained ms/frame |
| --- | ---: | ---: | ---: | ---: | ---: |
| Moving | 443.45 ms | 356.01 ms | 19.7% | 526.20 | 410.53 |
| Still | 291.63 ms | 241.36 ms | 17.2% | 351.16 | 288.85 |

These are two independent application runs without comparison passes. Both use 72 warm-up frames, the same seed and the same camera path. The GPU span covers the first to last timestamp per frame, averaged over 16 frames per camera state. Sustained time measures wall time per submitted frame in a separate 16-frame loop per state, including the final queue drain. Both runs ended with 4,700,781,232 tracked GPU bytes. Separate runs can populate slightly different caches. Use the paired results below for correctness. BVH traversal remains the largest cost.

[Full frame measurements](production-frames.csv)

### Same-point comparison

| Camera | Original BVH | Pack | BVH on packed points | Combined | Time saved |
| --- | ---: | ---: | ---: | ---: | ---: |
| Moving | 290.19 ms | 1.59 ms | 192.33 ms | 193.92 ms | 33.2% |
| Still | 228.33 ms | 1.34 ms | 174.14 ms | 175.47 ms | 23.1% |

The compacted path won all 28 timed frames. On all 32 frames, **107,865,571** in-view classifications matched the original layer or hidden result, with no front false positives or false negatives. The four HDR captures had zero new holes and a maximum normalized RMSE of 6.41 × 10⁻⁹, comparable to 6.24 × 10⁻⁹ on the repeated control. These timings sum the classifier compute passes only.

[Decisions](production-rates.csv) · [Frame timings](production-times.csv) · [HDR comparisons](production-images.csv)

## Earlier experiments

1. **Stationary camera.** Preserve the display layer or hidden result for each unchanged canonical point. After the first measured frame, GPU time fell from 231.94 to 13.52 ms on the same stationary frames. All 107,840,587 decisions, including moving frames, agreed with the BVH in this test. Avoid reading old results on a camera change.
2. **Moving camera.** First compact every in-view query and run the existing BVH on that list. In the second sweep this reduced mean time from 298.31 to 200.24 ms. It won on all 14 timed moving frames and matched all 107,859,166 BVH decisions over 32 frames. The extra dispatch packs work from sparse cells into consecutive invocations. The test measures the combined effect of compaction and separating traversal from cell processing.
3. **Approximate option.** Counting distinct nearer hits across all eight layers and their 3×3 neighborhoods, then dispatching the BVH for uncertain samples, took 87.41 ms in motion. It assigned 96.31% of BVH layer hits correctly. It promoted 793,187 non-front samples to the front, missed four front samples and had 3.22% mean normalized HDR error. Use this only if that error is acceptable. The front-only false negative count hides errors in deeper layers.
4. **Strict raster shortcut.** The uniform cross with a verified target and compacted fallback was the only tested approximate shortcut below 1% HDR error in each of the four captures. It still produced 14,036 false positives and took 206.53 ms during movement. Compacting all queries was faster on average in the same run.

These experiments used separate trajectories for the two sweeps with the same scene, camera commands and seed. Compare each variant with the BVH in its own table. Small timing differences can reflect GPU variation. See the [paired comparison](integrated.md) for measurements of the combined implementation.

## Main sweep

The first four approximate variants are cumulative. The other rows name the rule they build on. Cross, Vote, Object and Plane drop uncertain points in this sweep. The second sweep tests fallback instead. A dash means no independent image capture.

| Variant | Change | Moving ms | Still ms | Front FP % | Front FN % | Correct layer % | HDR error % |
|---|---|---:|---:|---:|---:|---:|---:|
|BVH|Full classification|279.013|226.619|0|0|100|0|
|Id|Same triangle and instance at pixel center|2.011|1.541|5.177|20.931|59.471|19.880|
|Coplanar|Id + same instance on a coplanar triangle|2.138|1.772|5.280|18.409|61.368|15.899|
|Across|Coplanar + compatible depth and normal on another instance|2.343|1.962|5.282|18.383|61.388|15.855|
|Neighbors|Across + any neighbor with matching face and instance|2.604|2.049|19.341|6.150|70.588|11.240|
|Cross|Center and four axial neighbors match|1.923|1.611|0.061|58.549|31.177|41.108|
|Vote|Five of nine match the triangle and instance|2.038|1.650|1.390|38.218|46.469|27.110|
|Object|Five of nine match only the instance|2.079|1.607|35.910|13.479|65.076|13.926|
|Plane|Five of nine match the instance and plane|3.190|2.586|1.596|33.672|49.888|20.900|
|Target|Vote + verify target intersection, side and alpha|2.084|1.633|1.369|38.218|46.469|27.110|
|Block|Target + test competing front triangles|2.470|2.032|0.297|38.224|46.464|26.977|
|Prefilter|Block + skip candidates whose plane is behind the point|2.708|2.280|0.297|38.224|46.464|26.977|
|CheckedNeighbors|Neighbors + target and blocker tests|4.170|3.540|2.231|6.182|70.565|9.305|
|CenterBlock|Id + target and blocker tests|2.831|2.346|1.034|20.947|59.459|19.529|
|Lookup|First matching ID down the eight scaled layers|3.268|2.604|5.177|20.931|72.198|19.880|
|Rank|Count distinct nearer hits along the eight layers|6.247|5.232|11.279|17.399|72.228|19.646|
|Rank9|Rank using a 3×3 neighborhood per layer|39.317|33.473|2.842|4.968|91.122|11.377|
|Rank9Plane|Rank9 + plane-depth prefilter|44.694|38.302|2.842|4.968|91.122|11.377|
|Hybrid|Any matching ID or plane majority, verify target and blockers, BVH on uncertainty|255.087|209.536|2.215|0.000|99.419|2.654|
|HybridPlane|Hybrid + plane-depth prefilter|267.761|212.376|2.215|0.000|99.419|2.654|
|HybridRank|Rank9Plane + BVH on uncertainty|212.453|160.355|2.842|<0.001|96.316|3.230|
|Queue|Hybrid with compacted BVH fallback|170.027|154.341|2.215|0.000|99.419|—|
|QueueRank|HybridRank with compacted BVH fallback|89.326|69.371|2.842|<0.001|96.316|—|
|Reuse|Reuse previous classification on static frames, trace new samples and changes|305.601|26.122|0.000|0.000|100.000|—|

## What changed in the first sweep

The reference made 107,840,587 decisions. Comparing in-view cached samples on the same frames yielded the following findings.

- **Reuse.** The static classifier had no mismatches, including hidden samples. The first measured frame populated its history and cost 189.95 ms. Subsequent timed stationary frames averaged 13.52 ms. The prototype paid for checking and updating its history on moving frames. Avoid that read on camera changes and reuse the existing destination and validity fields where possible.
- **Surface compatibility.** Accepting same-instance coplanar faces recovered 2.52 percentage points of front recall at a cost of 0.13 ms in motion. Relaxing across instances recovered only another 0.03 points. Using object ID alone had a 35.91% front false positive rate.
- **Neighborhood checks.** Checking the target face alone had little effect on majority acceptance. Testing rival triangles lowered the majority rule’s false positive rate from 1.37% to 0.30%. With broad neighbor acceptance, local verification lowered it from 19.34% to 2.23%. However, the verified neighbor rule still missed 6.18% of front samples and lost support at an average of 79,101 pixels per paired image.
- **Depth rank.** Searching all eight layers for the first matching ID helped assign deeper samples but left front visibility essentially unchanged. Counting distinct blockers across neighboring cells in every layer improved correct-layer recall to 91.12%. Missing blockers can still promote deeper samples, even when the target itself intersects exactly.
- **Plane prefilter.** Skipping triangle tests using an estimated plane intersection left the aggregate decisions unchanged for the majority and rank rules. It increased moving cost in both cases. Extra geometry reads appear to outweigh any savings in this implementation.
- **Compaction.** Moving the uncertain queries into their own dispatch cut moving time from 255.09 to 170.03 ms for the broad front hybrid and from 212.45 to 89.33 ms for the multilayer hybrid. The inline and compacted versions had identical confusion matrices on every measured frame. In motion, the compacted front hybrid sent 30.78% of queries to the BVH, spending 164.52 ms there. The multilayer version sent 6.65% and spent 43.92 ms there. Its local pass cost a further 45.40 ms.

## Compacted fallback sweep

Every shortcut here sends uncertain samples to a separate BVH dispatch. QueueAll is the exact control. QueueWide repeats the first sweep’s Queue and QueueRank repeats its compacted multilayer test. QueueNoPlane removes the plane-depth prefilter. The queue fraction includes both positive and negative fallback results.

| Variant | Change | Moving ms | Still ms | Front FP % | Front FN % | Correct layer % | HDR error % |
|---|---|---:|---:|---:|---:|---:|---:|
|BVH|Full classification|298.313|219.612|0|0|100|0|
|QueueAll|Queue every query for full BVH classification|200.243|184.043|0.000|0.000|100.000|<0.001|
|QueueId|Accept center ID matches|175.697|158.064|5.152|0.000|98.656|3.242|
|QueueCross|Uniform cross + target verification|206.530|182.454|0.050|0.000|99.987|0.469|
|QueueVote|Triangle majority + target and blocker tests|201.455|176.877|0.297|0.000|99.922|1.308|
|QueuePlane|Plane majority + target and blocker tests|205.859|174.696|0.349|0.000|99.908|1.413|
|QueueCenter|Center ID + target and blocker tests|191.178|164.848|1.033|0.000|99.729|1.695|
|QueueWide|Any matching ID or plane majority, verify target and blockers|172.447|154.772|2.209|0.000|99.420|2.748|
|QueueLookup|First matching ID among eight layers, BVH if absent|110.591|76.566|5.152|3.578|91.461|6.833|
|QueueNoPlane|Rank9 + compacted fallback, no plane prefilter|87.412|69.669|2.837|<0.001|96.309|3.222|
|QueueRank|HybridRank with compacted BVH fallback|96.414|75.976|2.837|<0.001|96.309|3.222|

The uniform cross skipped 30.72% of queries. Its maximum image error was 0.71%. Triangle-majority verification skipped 45.85% but reached 1.84% image error. The wider neighbor shortcut skipped 69.59% and averaged 2.75% image error. The multilayer rank test only needed fallback on 6.32% of queries, although its local tests cost 39.64 ms in motion before 47.77 ms of traversal.

## Measurements

- Main sweep [error rates and counts](sweep-rates.csv), [per-frame timings](sweep-times.csv), [paired images and coverage metrics](sweep-images.csv).
- Compacted fallback [error rates and counts](guards-rates.csv), [per-frame timings](guards-times.csv), [paired images and coverage metrics](guards-images.csv).
- [WGSL checks](../../../scripts/support/coverage-checks.wgsl) and [benchmark setup](../../../scripts/support/coverage-sweep.mjs).

## Method

Run from the repository root on an idle GPU with Chrome, the project dependencies and the Emerald Square day assets installed.

```powershell
node scripts/benchmark-coverage.mjs --production
node scripts/coverage-results.mjs --production
node scripts/benchmark-coverage.mjs --inline
node scripts/benchmark-coverage.mjs --native
node scripts/coverage-results.mjs --native

# Earlier experiments
node scripts/benchmark-coverage.mjs
node scripts/coverage-results.mjs
node scripts/benchmark-coverage.mjs --guards
node scripts/coverage-results.mjs --guards
```

The production comparison writes to `.cache/coverage-production`. The full renderer runs write to `.cache/coverage-inline` and `.cache/coverage-native`. The earlier experiments’ full results, including per-frame 9 × 9 matrices, are in `.cache/coverage-sweep/results.json` and `.cache/coverage-guards/results.json` after running both commands. Both directories also include frame 12 images and amplified absolute difference maps. The benchmark uses a private Vite plugin. The benchmark-only comparisons and their buffers are absent from the production renderer. The sweep targets the diffuse Emerald preset, 1920 × 1080, eight layers, layer scale 0.75, all 30 projections, 65,536 jobs per frame and seed 42. It warms up for 72 frames and then alternates eight stationary frames with eight frames translating and rotating, first outward and then returning. The classifier uses raster data from the display camera for retained points from every storage location.

The regular BVH classifier supplies the reference at each sample's subpixel ray. Every rule processes the same retained points before fresh admission. A separate pass compares their actual resulting destinations, then the exact classification is restored before scheduling. Counts include repeated visits on different frames. An entry in row i, column j of the 9 × 9 matrix counts a BVH result i and alternative result j. Indices 0–7 are display layers and 8 means no assignment. The front false positive rate divides false front assignments by all BVH non-front queries. The front false negative rate divides missed front assignments by all BVH front queries. Correct-layer recall divides exact layer matches by all BVH-assigned samples. A rule returning only front or absent cannot get any deeper layers right.

The timing columns average GPU timestamp intervals on 14 stationary and 14 moving frames. Test order reverses on alternate frames. The four frames with extra HDR rendering are excluded from timing. The queue variants add the costs of the classifier and indirect fallback dispatches. Timestamps exclude benchmark diagnostics, buffer clears and copies between passes, including copying 12 bytes of dispatch arguments. The queue holds one 32-bit source index per fallback. The benchmark reserves 12,582,912 entries each for the queue, a visibility history word and the reference, 144 MiB in total plus counters. The runner checks the high-water index and queue capacity. Reuse starts with no saved classifications on the first measured frame. It tests a static scene with fixed lens, projection, materials and layout. A persistent renderer would also need invalidation on changes to those inputs.

For frames 7, 12, 23 and 28 the benchmark replays presentation after normal sampling on identical data. Normalized HDR error is the mean across these frames of the square root of summed RGB squared error divided by summed reference RGB energy. The reference and each candidate include fresh-pixel composition. The repeat control restores the reference layer choices and recomposes the image. The first sweep skips separate image replays for the compacted dispatches and stationary reuse. The second sweep includes compacted dispatches in the replays. The replay isolates immediate display errors and does not measure changes in subsequent job scheduling, long-term accumulation or evictions.

## Rules

Same-plane checks require an absolute normal dot above 0.9999 and a point-to-plane distance below twice the position tolerance. The cross-instance check uses 0.999 and a distance limit of the larger of twice the tolerance and 0.0001 times camera depth. Tolerance is the larger of 0.0001 scene units and 0.000002 times the world-position magnitude. All local intersection tests use the same triangle and alpha acceptance code as the primary BVH path. A near tie with another surface counts as uncertainty. The plane prefilter skips a possible blocker only if the ray intersects its plane beyond the target plus a margin adjusted for grazing angle.

Rank requires a valid target intersection and its ID somewhere in the candidate set. It counts distinct nearer intersection depths with a separation of 0.00001. A missed target, near tie or eight blockers yields uncertainty. The approximate versions drop uncertain points. HybridRank and QueueRank use the full BVH on them. Even these hybrids can count too few blockers when the raster grids miss a thin surface.
