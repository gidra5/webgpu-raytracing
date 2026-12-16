# Conservative rasterization for visibility mipmaps

**The nearest-depth guard removed all observed blocked links but discarded 79–97% of valid directions and added over 20 ms on each large scene.** The experiment targets the forward camera front layer used to generate aligned links. It leaves the raster G-buffer, the other projections and production lighting unchanged. [Raw measurements](visibility-mip-results/conservative-1440p.jsonl) include the full populations, individual timings and query categories.

## What changed

The ordinary G-buffer samples pixel centers. A small occluder between centers can be entirely absent. Extrapolating the visible triangle across the square can also extend the triangle past its true edge. The two errors require different handling.

The [coverage pass](../src/visibility/mipCoverage.ts) builds a second map during a mip rebuild. A GPU thread projects each triangle instance after clipping against the near plane. It intersects the closed triangle with each horizontal pixel strip and visits every square between the left and right extents. The raster includes both sides and the full silhouette of cutouts. It excludes the primitive already represented at that cell center. Geometry with the same triangle index in a different instance still counts.

The map uses a single atomic maximum per touched square to store a positive bound. It needs 14.06 MiB at 2560 × 1440. The three variants use different bounds.

- **Depth** bounds the maximum reciprocal depth of additional geometry over the square, capped at the nearest vertex. This can reject a whole chord because an unrelated surface is near one corner.
- **Relative** measures how far the additional triangle can protrude in front of the center plane at the same coordinates. The difference is affine, so maximizing it over the square is cheap. But extrapolating both planes outside their actual triangles can be particularly wasteful at a crease.
- **Clipped** tightens the relative bound by maximizing over the intersection of the triangle and square. It checks the maximizing corner and the endpoints of clipped edges. It ignores excursions below a relative tolerance of 2 × 10⁻⁶ of the nearest vertex reciprocal depth. For nearly degenerate projections it uses the vertex bound instead. This variant also splits large footprints into 32 × 32 jobs in a bounded buffer of about 1 MiB. On saturation the original workgroup processes the whole triangle. The maximum operation makes partial duplicate work harmless.

[Chord testing](../src/visibility/mipQuery.ts) walks the front pixels covered by a segment in projected coordinates, for up to 32 pixels on either axis. Reciprocal depth varies linearly, so both ends of each interval bound clearance from the center plane. The extra map can veto clearance. A veto routes an arbitrary query to unknown and can trigger the existing exact fallback. In [alignment construction](../src/visibility/mipAlignment.ts) it drops the candidate before building the weight prefix. Sampling the resulting distribution has no visibility test. Stationary queries reuse the coverage buffer.

The original mip hierarchy still proposes links and classifies segments. This experiment guards its positive decisions. It does not certify every layer or view. Non-forward clear votes are deferred when conservative mode is selected. The center plane, numerical tolerance, endpoint offsets, clipping and the distinction between the proposed chord and the actual offset ray all limit what can be inferred from zero observed errors.

## Measurement

Reference, Bistro exterior and Emerald Square day use the full source scene at 2560 × 1440 with eight layers, 0.75 layer scale, all 30 projections, secondary depth 128, seed 42 and a 64 MiB lighting pool cap. The ordinary classifier uses geometric seams, two intervals and the probe policy. **Chord** adds only the front walk. This isolates the effect of the conservative raster from the effect of requiring a front-side chord.

For each configuration the benchmark enumerates every nonzero alignment link in both directions, reconstructs its two pixel-center endpoints and checks each normal-offset segment independently against the BVH. It verifies that every guarded link belongs to the control and has unchanged BVH truth. Strong links have both facing cosines at least 0.5. Retention is relative to the control's visible population in that scene. Separate draws use squared cosine weighting with replacement. Sampling can return the same few strong links repeatedly, which is why the population counts matter.

| Scene     | Guard    | Directed links | Blocked | Visible retained | Strong retained | Blocked draws | Strong visible draws |
| --------- | -------- | -------------: | ------: | ---------------: | --------------: | ------------: | -------------------: |
| Reference | Control  |           6590 |       2 |           100.0% |    166 (100.0%) |             0 |                 3422 |
| Reference | Chord    |           6590 |       2 |           100.0% |    166 (100.0%) |             0 |                 3422 |
| Reference | Depth    |           1352 |       0 |            20.5% |     120 (72.3%) |             0 |                 5568 |
| Reference | Relative |            334 |       0 |             5.1% |        6 (3.6%) |             0 |                 6220 |
| Reference | Clipped  |            344 |       0 |             5.2% |        6 (3.6%) |             0 |                 5833 |
| Bistro    | Control  |          90168 |     930 |           100.0% |   8156 (100.0%) |           161 |                 7840 |
| Bistro    | Chord    |          89670 |     924 |            99.4% |   8154 (100.0%) |           146 |                 7842 |
| Bistro    | Depth    |           8006 |       0 |             9.0% |    2612 (32.0%) |             0 |                10113 |
| Bistro    | Relative |           2114 |       0 |             2.4% |      466 (5.7%) |             0 |                 9509 |
| Bistro    | Clipped  |           4598 |       0 |             5.2% |      758 (9.3%) |             0 |                 9616 |
| Emerald   | Control  |          63956 |     835 |           100.0% |   7354 (100.0%) |           132 |                 7786 |
| Emerald   | Chord    |          63808 |     787 |            99.8% |   7354 (100.0%) |           103 |                 7792 |
| Emerald   | Depth    |           2188 |       0 |             3.5% |      452 (6.1%) |             0 |                 8686 |
| Emerald   | Relative |           1066 |       0 |             1.7% |       18 (0.2%) |             0 |                 3163 |
| Emerald   | Clipped  |           2314 |       1 |             3.7% |       80 (1.1%) |             5 |                 4611 |

## Timings and arbitrary segments

GPU milliseconds are medians of five measurements. The two rebuild columns time one construction per measurement. **Mips** sums the ordinary first and subsequent reductions. **Extra raster** includes the large-tile dispatch when present. Timestamp pairs bracket compute passes only, so the buffer clear, compilation, CPU work and readback are excluded. The other timed columns average eight repetitions per measurement. **Index** builds the link map and prefix. **Draw** generates 16,384 directed proposals. **Classify** evaluates 65,536 arbitrary segments. BVH reference validation is separate.

The mixed query set has 16,384 segments each for local surface pairs, broad surface pairs, front crossings and free space. Clear counts include erroneous clears. All reported blockers passed a finite-triangle witness test and matched the BVH. Remaining queries are undecided. There is no exact tracing of undecided segments in the reported times.

| Scene     | Guard          |    Mips | Extra raster |  Index |  Draw | Classify | Clear | False clears | Verified blockers |
| --------- | -------------- | ------: | -----------: | -----: | ----: | -------: | ----: | -----------: | ----------------: |
| Reference | Control        | 172.039 |        0.000 |  6.929 | 0.013 |    2.217 | 26724 |           53 |             16473 |
| Reference | Chord          | 173.540 |        0.000 |  7.045 | 0.013 |    2.653 | 19995 |            0 |             16473 |
| Reference | Depth          |  28.602 |       38.300 | 10.485 | 0.014 |    0.269 | 19849 |            0 |             16473 |
| Reference | Relative       | 152.044 |       55.103 |  0.488 | 0.014 |   55.814 | 19931 |            0 |             16473 |
| Reference | Control repeat |  30.046 |        0.000 |  0.475 | 0.015 |    1.591 | 26724 |           53 |             16473 |
| Reference | Clipped        |  27.986 |        4.526 |  0.454 | 0.014 |    0.394 | 19943 |            0 |             16473 |
| Bistro    | Control        |   3.868 |        0.000 |  0.437 | 0.016 |    0.321 | 17802 |           64 |             16568 |
| Bistro    | Chord          |  10.287 |        0.000 |  5.060 | 0.024 |    0.633 | 16503 |            0 |             16568 |
| Bistro    | Depth          |   4.282 |       22.221 |  7.790 | 0.037 |    0.352 | 16337 |            0 |             16568 |
| Bistro    | Relative       |   3.895 |       30.770 |  0.467 | 0.015 |    0.304 | 16394 |            0 |             16568 |
| Bistro    | Control repeat |  28.069 |        0.000 |  0.517 | 0.016 |   70.553 | 17802 |           64 |             16568 |
| Bistro    | Clipped        |  26.862 |       41.428 |  0.467 | 0.015 |    0.303 | 16435 |            0 |             16568 |
| Emerald   | Control        |   3.931 |        0.000 |  0.484 | 0.015 |    0.315 | 17264 |          229 |             16763 |
| Emerald   | Chord          |  90.637 |        0.000 | 10.634 | 0.042 |    0.320 | 14704 |            0 |             16763 |
| Emerald   | Depth          |   3.928 |       23.626 | 10.612 | 0.015 |    0.314 | 13645 |            0 |             16763 |
| Emerald   | Relative       |   3.936 |       29.827 |  0.737 | 0.015 |    0.313 | 13653 |            0 |             16763 |
| Emerald   | Clipped        |   3.839 |       26.194 |  0.440 | 0.013 |    0.310 | 13719 |            0 |             16763 |

## Interpretation

**Keep this diagnostic opt-in.** The nearest-depth guard removed every BVH-blocked directed link in the three tested views. It retained only 20.5%, 9.0% and 3.5% of previously visible directions. For Emerald, the squared sampler drew 8,686 strong visible pairs from only 452 distinct strong directions. This is much less spatial variety than the control's 7,354 strong directions. A high count of strong draws does not establish improved light transport.

The two populations answer different questions. For mixed segments, the chord walk already eliminated all observed false clears by declining many positive answers, including long segments. The extra raster contributed no further accuracy on that particular set. A separate [GPU regression](../tests/visibilityMips.spec.ts) puts an occluder at a location deliberately missed by the center sample. The chord walk alone incorrectly reports clear. All three supplements return unknown and the exact fallback returns blocked. The test also checks a patch whose extrapolated plane crosses the chord while the finite triangle misses it.

On the alignment map, the walk alone left 924 of Bistro's 930 blocked directions and 787 of Emerald's 835. Conservative coverage is valuable here. The clipped version still accepted one BVH-blocked direction on Emerald, sampled five times. The reverse direction passed BVH validation. The map assigns one symmetric weight before choosing the direction, whereas endpoint offsets and open-segment limits are applied during ray validation. This asymmetry warrants further investigation before assuming exactness.

The extra cost comes from a second projection of every triangle instance, including around 2.83 million in Bistro and 10 million in Emerald. This implementation uses compute rasterization and includes no extra scene-level chunk culling. These measurements apply to this implementation. Tiling and tighter clipping changed together in the third configuration, so the individual effects are not isolated.

The RTX 3070 was under memory pressure. In the first Reference run the ordinary mip pass alone ranged from about 28 to 174 ms between configurations. Other passes also had large outliers. Treat the timings as observations under these conditions, especially for Reference. The two large scenes both showed around 4 ms ordinary mip reduction alongside over 20 ms for the depth supplement. The data do not support calling this a cheap addition.

The next comparison worth running is to verify the short list of eligible links once at index construction. A compact BVH pass over candidate directions could preserve the visible population and remove repeated visibility checks during sampling. It would need to account for asymmetric results in the direction weights. This alternative has not been timed here.

## Reproduction

Use the diagnostic API after rendering a frame. Pick `'depth'`, `'relative'` or `'clipped'` for the extra pass. Omit `conservative` for the original storage. To test the front walk alone, omit `conservative` and set `guardClear: true`. For ordinary queries omit `regions` and supply real segments. Use `policy: 'probe'` and `fallback: 'unknown'` for exact checking of undecided queries. This fallback cannot catch a mistaken positive clearance.

```ts
const result = await renderer.queryVisibilityMips(inputs, {
  build: {
    fused: true,
    shared: true,
    multi: true,
    packed: true,
    geometricSeams: true,
    conservative: 'depth',
  },
  splitIntervals: true,
  regions: { alignment: 'squared', seed: 42 },
});
```

```powershell
$env:MIP_EXPERIMENT = 'conservative'
$env:MIP_WIDTH = '2560'
$env:MIP_HEIGHT = '1440'
$env:MIP_LAYERS = '8'
$env:MIP_RUNS = '5'
$env:MIP_REPEATS = '8'
$env:MIP_VARIANTS = 'all'
node scripts/benchmark-visibility-mips.mjs reference bistro-exterior emerald-day
node node_modules/vitest/vitest.mjs --run tests/visibilityMips.spec.ts
npm run typecheck
```

Use `MIP_VARIANTS=plain` to skip the clipped variant, or `tiles` to repeat just the control and clipped variant. Reference and Bistro measured the latter in a second run with the same link population check. Emerald ran all variants together.
