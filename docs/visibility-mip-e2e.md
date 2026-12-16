# End-to-end segment visibility

**Keep direct BVH for general visibility.** With the maps already available, the resident hybrid was 0.68×, 1.06× and 0.92× as fast as direct BVH on the mixed Reference, Bistro and Emerald workloads respectively. Including a fresh map build made every mixed configuration slower than direct traversal. Only the deliberately front-crossing group showed a consistent win, even when restricted to verified blockers. These synthetic results do not establish an integrated frame-rate improvement.

## What is timed

The [benchmark](../scripts/support/mip-experiments.mjs) runs all the way from a GPU buffer of world-space segments to a resolved answer for each input in its original order. It is independent of production shading. The map path is opt-in. Camera presentation and GI have not been switched to this path.

1. The first dispatch classifies each segment and stores its vote.
2. A reset, a [parallel compaction pass](../src/visibility/mipFallback.ts), and a one-workgroup dispatch prepare the remaining work. Each nonempty workgroup reserves one contiguous range of unresolved segment IDs.
3. Indirect BVH any-hit traversal traces those segments and writes the answer to the original index. There is no CPU readback or separate restore pass between these stages.
4. After the measured interval, the reference dispatch evaluates every segment directly through BVH any-hit. Both paths use the same normal offsets and open interval. The benchmark checks every traced result against this control. It also checks the entire blockers-only path and rejects unresolved outputs.

**Reuse** spans the start of classification through the end of the indirect dispatch, including GPU gaps. **Rebuild** starts at the first map construction pass instead. Both come from timestamps within the same command sequence, so reuse measures the query portion with a freshly built map. It does not simulate a long idle interval. **BVH** is the separate direct traversal time. **Speedup** is BVH divided by reuse. Values below 1 mean a slowdown. These are GPU visibility costs, excluding existing rasterization, CPU encoding, allocation, compilation, upload, readback, and lighting.

## Configurations

All runs use the RTX 3070 in Chrome, 2560×1440, 30 projections, eight layers scaled by 0.75, secondary depth 128, full source geometry, seed 42, and a 64 MiB lighting pool cap. The four groups use the [original segment generator](visibility-mips.md) and 16,384 segments each. The mixed run concatenates all four groups in that order. Synthetic groups are intentionally different from one another. Their mix does not estimate the ray distribution of a particular renderer. Timings are column medians of five warm measurements, each averaging 16 repetitions. See [raw stage timings and counts](visibility-mip-results/e2e-1440p.jsonl).

All configurations use shared tiles, three levels per reduction, and packed upper gradients. The fallback index buffer and indirect arguments add about 256 KiB per mixed batch beyond the map allocation. By default in this experiment, a finite-triangle witness validates a crossing, five front probes check side-only clear votes, and only unknowns go to the BVH. This accepts approximate clear decisions.

- **direct** reconstructs equations from the original geometry when needed. **early** checks tile continuity before reading endpoint equations. **reuse** reuses the leaf already loaded for same-cell bounds. **both** enables both changes. All remaining variants start from both.
- **depth** reconstructs a point on the plane from its full-resolution raster location and stored depth. This uses the existing normal on the forward maps. The packed secondary atlas provides only depth and primitive identity, so it still obtains the normal from the mesh. The log-depth side raster can introduce approximation through interpolation.
- **triangle** precomputes a 16-byte camera-relative plane for every triangle instance on each map rebuild. The other views permute and flip normal components. Per-instance offsets preserve shared mesh indexing. The precomputation time is included.
- **resident** retains full 16-byte equations per leaf. **compact** stores two half-precision slopes and a 32-bit intercept per leaf. The intercept compensates the slope error at cell center. Overflow slopes use the direct lookup. Mip reduction sees full precision and instance identities before packing.
- **exact** uses the resident maps and accepts only verified finite-triangle blockers. All other answers come from the BVH. **agreement** permits a clear vote only with both camera and side support. Agreement is still approximate.

## Mixed batches

Times are milliseconds. **Queue** includes counter reset, compaction and indirect argument generation. **Traced** is the percentage sent through the fallback BVH. **False clear** counts missed blockers, **False block** counts rejected clear segments. **Changed** counts segments with a different answer or fallback decision relative to direct.

| Scene     | Layout    |   MiB | Build | Classify | Queue | Fallback | Reuse | Rebuild |   BVH | Speedup | Traced | False clear | False block | Changed |
| --------- | --------- | ----: | ----: | -------: | ----: | -------: | ----: | ------: | ----: | ------: | -----: | ----------: | ----------: | ------: |
| Reference | direct    | 115.1 | 2.243 |    0.387 | 0.010 |    0.211 | 0.609 |   2.851 | 0.251 |    0.41 | 34.29% |          51 |           0 |       0 |
| Reference | early     | 115.1 | 2.286 |    0.189 | 0.010 |    0.232 | 0.430 |   2.733 | 0.247 |    0.57 | 34.29% |          51 |           0 |       0 |
| Reference | reuse     | 115.1 | 2.296 |    0.380 | 0.010 |    0.210 | 0.607 |   2.889 | 0.246 |    0.41 | 34.29% |          51 |           0 |       0 |
| Reference | both      | 115.1 | 2.262 |    0.180 | 0.010 |    0.219 | 0.414 |   2.677 | 0.242 |    0.59 | 34.29% |          51 |           0 |       0 |
| Reference | depth     | 115.1 | 2.203 |    0.182 | 0.010 |    0.219 | 0.412 |   2.609 | 0.247 |    0.60 | 36.38% |          44 |           0 |    3304 |
| Reference | triangle  | 115.5 | 3.034 |    0.277 | 0.017 |    0.434 | 0.735 |   3.772 | 0.428 |    0.58 | 34.29% |          51 |           0 |       0 |
| Reference | resident  | 342.8 | 2.778 |    0.137 | 0.010 |    0.211 | 0.362 |   3.132 | 0.245 |    0.68 | 34.29% |          51 |           0 |       0 |
| Reference | compact   | 229.0 | 2.491 |    0.127 | 0.010 |    0.227 | 0.366 |   2.858 | 0.247 |    0.67 | 34.47% |          51 |           0 |     165 |
| Reference | exact     | 342.8 | 2.702 |    0.120 | 0.010 |    0.241 | 0.373 |   3.088 | 0.247 |    0.66 | 75.00% |           0 |           0 |   26675 |
| Reference | agreement | 342.8 | 2.731 |    0.121 | 0.010 |    0.242 | 0.374 |   3.119 | 0.230 |    0.61 | 60.60% |           0 |           0 |   17243 |
| Bistro    | direct    | 115.1 | 3.564 |    0.693 | 0.010 |    1.925 | 2.627 |   6.252 | 2.171 |    0.83 | 47.82% |          54 |           0 |       0 |
| Bistro    | early     | 115.1 | 3.384 |    0.221 | 0.010 |    1.967 | 2.186 |   5.602 | 2.209 |    1.01 | 47.82% |          54 |           0 |       0 |
| Bistro    | reuse     | 115.1 | 3.624 |    0.687 | 0.010 |    1.933 | 2.638 |   6.227 | 2.206 |    0.84 | 47.82% |          54 |           0 |       0 |
| Bistro    | both      | 115.1 | 3.406 |    0.198 | 0.010 |    1.955 | 2.166 |   5.572 | 2.245 |    1.04 | 47.82% |          54 |           0 |       0 |
| Bistro    | depth     | 115.1 | 2.985 |    0.205 | 0.010 |    1.988 | 2.203 |   5.233 | 2.307 |    1.05 | 48.03% |          48 |           0 |     694 |
| Bistro    | triangle  | 158.3 | 2.624 |    0.154 | 0.010 |    1.962 | 2.128 |   4.739 | 2.207 |    1.04 | 47.82% |          54 |           0 |       0 |
| Bistro    | resident  | 342.8 | 3.874 |    0.122 | 0.010 |    1.950 | 2.083 |   5.953 | 2.216 |    1.06 | 47.82% |          54 |           0 |       0 |
| Bistro    | compact   | 229.0 | 3.664 |    0.131 | 0.010 |    1.942 | 2.084 |   5.731 | 2.207 |    1.06 | 47.63% |          50 |           0 |     161 |
| Bistro    | exact     | 342.8 | 3.920 |    0.121 | 0.010 |    2.130 | 2.263 |   6.213 | 2.279 |    1.01 | 74.90% |           0 |           0 |   17746 |
| Bistro    | agreement | 342.8 | 3.925 |    0.121 | 0.010 |    2.125 | 2.258 |   6.217 | 2.241 |    0.99 | 72.96% |           0 |           0 |   16477 |
| Emerald   | direct    | 115.1 | 3.580 |    0.667 | 0.010 |    1.459 | 2.138 |   5.727 | 1.442 |    0.67 | 48.40% |         210 |           0 |       0 |
| Emerald   | early     | 115.1 | 3.470 |    0.199 | 0.010 |    1.426 | 1.637 |   5.107 | 1.412 |    0.86 | 48.40% |         210 |           0 |       0 |
| Emerald   | reuse     | 115.1 | 3.459 |    0.672 | 0.010 |    1.436 | 2.119 |   5.573 | 1.446 |    0.68 | 48.40% |         210 |           0 |       0 |
| Emerald   | both      | 115.1 | 3.492 |    0.193 | 0.010 |    1.405 | 1.610 |   5.123 | 1.392 |    0.86 | 48.40% |         210 |           0 |       0 |
| Emerald   | depth     | 115.1 | 3.082 |    0.199 | 0.010 |    1.520 | 1.725 |   4.804 | 1.529 |    0.89 | 49.76% |         191 |           0 |    1143 |
| Emerald   | triangle  | 267.7 | 3.324 |    0.157 | 0.010 |    1.426 | 1.594 |   4.924 | 1.447 |    0.91 | 48.40% |         210 |           0 |       0 |
| Emerald   | resident  | 342.8 | 4.020 |    0.118 | 0.010 |    1.464 | 1.594 |   5.603 | 1.470 |    0.92 | 48.40% |         210 |           0 |       0 |
| Emerald   | compact   | 229.0 | 3.777 |    0.120 | 0.010 |    1.492 | 1.618 |   5.408 | 1.486 |    0.92 | 48.41% |         209 |           0 |      19 |
| Emerald   | exact     | 342.8 | 3.989 |    0.116 | 0.010 |    1.620 | 1.748 |   5.690 | 1.440 |    0.82 | 74.96% |           0 |           0 |   17402 |
| Emerald   | agreement | 342.8 | 3.958 |    0.116 | 0.010 |    1.506 | 1.633 |   5.585 | 1.446 |    0.89 | 69.76% |           0 |           0 |   13998 |

## Query distribution

Here each row times an **independent batch of 16,384 segments**. Local connects points within a 16-pixel neighborhood when possible, broad connects random visible surface points, crossing spans 90% to 110% of front depth along a camera ray and free spans 40% to 80%. Wrong counts either direction of error. Each timing is in milliseconds. Individual batch costs cannot be added to predict mixed time because the GPU sees a different batch size, work distribution and degree of parallelism.

| Scene     | Policy   | Group    |  Traced | Reuse |   BVH | Speedup | Wrong |
| --------- | -------- | -------- | ------: | ----: | ----: | ------: | ----: |
| Reference | resident | local    |  39.48% | 0.206 | 0.095 |    0.46 |    45 |
| Reference | resident | broad    |  97.69% | 0.259 | 0.190 |    0.73 |     6 |
| Reference | resident | crossing |   0.00% | 0.035 | 0.077 |    2.16 |     0 |
| Reference | resident | free     |   0.01% | 0.088 | 0.061 |    0.70 |     0 |
| Reference | exact    | local    |  99.99% | 0.190 | 0.115 |    0.61 |     0 |
| Reference | exact    | broad    | 100.00% | 0.277 | 0.191 |    0.69 |     0 |
| Reference | exact    | crossing |   0.00% | 0.036 | 0.077 |    2.11 |     0 |
| Reference | exact    | free     | 100.00% | 0.143 | 0.050 |    0.35 |     0 |
| Bistro    | resident | local    |  89.52% | 0.705 | 0.611 |    0.87 |    53 |
| Bistro    | resident | broad    |  99.96% | 1.862 | 1.771 |    0.95 |     1 |
| Bistro    | resident | crossing |   0.04% | 0.172 | 0.538 |    3.13 |     0 |
| Bistro    | resident | free     |   1.77% | 0.641 | 0.692 |    1.08 |     0 |
| Bistro    | exact    | local    |  99.58% | 0.703 | 0.611 |    0.87 |     0 |
| Bistro    | exact    | broad    |  99.99% | 1.822 | 1.721 |    0.94 |     0 |
| Bistro    | exact    | crossing |   0.04% | 0.174 | 0.554 |    3.18 |     0 |
| Bistro    | exact    | free     | 100.00% | 0.800 | 0.682 |    0.85 |     0 |
| Emerald   | resident | local    |  80.70% | 0.725 | 0.634 |    0.88 |   206 |
| Emerald   | resident | broad    |  99.71% | 1.418 | 1.262 |    0.89 |     4 |
| Emerald   | resident | crossing |   0.06% | 0.241 | 0.671 |    2.79 |     0 |
| Emerald   | resident | free     |  13.14% | 0.917 | 0.687 |    0.75 |     0 |
| Emerald   | exact    | local    |  99.77% | 0.716 | 0.635 |    0.89 |     0 |
| Emerald   | exact    | broad    | 100.00% | 1.323 | 1.299 |    0.98 |     0 |
| Emerald   | exact    | crossing |   0.06% | 0.239 | 0.656 |    2.74 |     0 |
| Emerald   | exact    | free     | 100.00% | 0.797 | 0.690 |    0.87 |     0 |

## What the stage timings show

- **Check continuity before loading equations.** With on-demand geometry, classification fell from 0.387 to 0.189 ms on Reference, 0.693 to 0.221 ms on Bistro, and 0.667 to 0.199 ms on Emerald. None of the 196,608 mixed queries changed answer or fallback status. An overlapping tile that fails continuity cannot certify the segment. Previously both endpoint equations could be fetched from irregular mesh memory just to discard them. Using an existing same-cell equation alone had little effect. After the continuity change it shaved 0.009, 0.023 and 0.006 ms respectively.
- **Fallback cost depends strongly on the segments left over.** The approximate resident policy sends 47.82% of Bistro to traversal. It keeps 99.96% of the broad group and 89.52% of the local group in that queue. The 16,384 broad segments alone take 1.771 ms through the direct BVH. The mixed fallback takes 1.950 ms versus 2.216 ms for all 65,536 original segments. Cheap camera-aligned segments supply most of the reduction in count. The measurements isolate the workload mix, but do not separately measure lane utilization, cache locality or queue ordering within traversal.
- **The small Bistro advantage needs significant reuse.** In the mixed resident case, saving 0.133 ms per 65,536 queries takes about 30 such batches to cover one build at these medians. This extrapolation assumes the same distribution and unchanged maps. The five paired measurements varied from 0.99× to 1.12×. The verified-blocker policy was within noise of parity even before a rebuild.
- **Treat the Reference triangle timing cautiously.** The direct BVH control in those five measurements ranged from 0.255 to 0.823 ms. The triangle variant remained slower than its paired control throughout. The magnitude of that row's absolute timings is unreliable.
- **Equation storage trades memory for a smaller classification step.** Triangle precomputation cost 0.509 ms for Bistro and 1.168 ms for Emerald. It lowered total map build time versus on-demand equations in both large scenes and preserved all decisions. Its memory increment over direct increased from 43.2 to 152.6 MiB. Compact leaves saved 113.8 MiB versus resident in every scene, with similar query timings but 165, 161 and 19 changed decisions. Reconstructing from raster depth kept storage at 115.1 MiB and changed 3,304, 694 and 1,143 decisions. Neither approximation consistently sped up mixed queries.
- **Most wrong answers concern nearby surface pairs.** Of the resident policy's 315 missed blockers across all three scenes, 304 came from local queries. On Emerald, 206 of 16,384 local queries were falsely clear. Only 2,900 local queries received an untraced clear answer, so 7.1% of those clear answers were wrong. Neither the verified-blocker policy nor the agreement policy had errors in these batches. Agreement can still miss geometry absent from all of its raster projections.
- **A narrower fast path is worth testing.** On crossing segments, the verified policy handled all but 0–0.06% without traversal. With maps already built, it delivered 2.11×, 3.18× and 2.74×. Those segments deliberately pass through a sampled front point, so the obvious next control is to test the G-buffer's finite front triangle directly, with BVH fallback on a miss. This could avoid building a hierarchy for the workload where it performed best. For local and broad pairs, the priority is finding more reliable clear decisions or bypassing the classifier for likely deferrals.

## Reproduction

From the repository root in PowerShell, with the source scene assets installed, run

```powershell
$env:MIP_EXPERIMENT = 'e2e'
$env:MIP_WIDTH = '2560'
$env:MIP_HEIGHT = '1440'
node scripts/benchmark-visibility-mips.mjs reference bistro-exterior emerald-day
node node_modules/vitest/vitest.mjs --run tests/visibilityMips.spec.ts
```

The benchmark writes one JSON file per scene under `.cache/visibility-mips`. Set `MIP_VARIANTS` to a comma-separated subset to isolate options. Include `direct` first for a comparable Changed column. The tests exercise a partial workgroup, all and zero deferred segments, camera invalidation, and both five- and thirty-projection layouts.

For the verified-blocker policy, after rendering a multiview frame, use

```ts
const run = await renderer.queryVisibilityMips(segments, {
  build: { shared: true, fused: true, multi: true, packed: true },
  earlyContinuity: true,
  reuseLeaf: true,
  policy: 'witness',
  fallback: 'blockers',
});
```

Each result exposes `visibility` and `traced`. To reproduce the approximate resident variant, use `policy: 'probe'` and `fallback: 'unknown'`. Setting `reference: true` adds the full BVH control for validation.
