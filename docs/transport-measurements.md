# Sample transport measurements

> See the [current renderer architecture](architecture.md) for active settings and frame order. This page includes earlier experiments and configuration names.

Measured on 2026-11-30 using the available RTX 3070 / NVIDIA Ampere adapter, Chrome 158.0.8127.37, Windows D3D12. Results and PNGs are under `.cache/captures/transport-validated/`; the discarded initial point-connection predictor measurements remain separately under `.cache/captures/transport-benchmark/`.

## Comparison setup

Both the bundled reference scene and full-source Bistro exterior were rendered at **64×36**, one geometric layer, N=8, and reference depth 4. This small resolution measures estimator behavior and costs; it is not a source-detail or image-quality showcase. Each reference image averages 64 independent 16-sample batches externally, for 1024 nominal samples per pixel. The renderer itself still retains only its configured finite N.

Three seeds were measured per method, separately targeting **250 ms render wall time** and **100,000 closest/visibility queries**. Compilation is triggered by a warm-up frame before restarting history. Driver warm-up and garbage collection can still affect timings. Budgets stop at whole-frame boundaries and can overshoot substantially: Bistro frames take about 250–270 ms, so its wall trials contain very few frames. Ray counts include independent pilots, primary geometry, visibility, and reference continuations; equal query counts do not imply equal BVH traversal work.

The uniform reference uses the same experimental record format and full-scene evaluator, with guide learning disabled and verification=1. It is not the production renderer's disabled-transport performance. Finite methods and Metropolis consistency use verification minimum 0.25 with uncertainty-based full verification. The prediction-only flow trial uses zero verification and is deliberately approximate.

## Results

Linear-HDR MSE is averaged over the three seeds against the Monte Carlo reference, which has its own finite sampling error. These are small research trials, not confidence bounds or a universal ranking.

| Method                         | Reference MSE, ray budget | Bistro MSE, ray budget | Bistro average frame, ray trial (ms) | Bistro MSE, wall budget |
| ------------------------------ | ------------------------: | ---------------------: | -----------------------------------: | ----------------------: |
| Uniform reference              |                  0.101774 |               0.631490 |                               252.53 |                3.256395 |
| Score mixture, finite-correct  |                  0.507038 |               0.891598 |                               266.21 |                3.617419 |
| Deterministic, finite-correct  |                  0.131764 |               0.548934 |                               265.04 |                3.178662 |
| Metropolis, finite-correct     |                  0.139645 |               0.696294 |                               265.16 |                8.042389 |
| Metropolis, consistency        |                  0.147604 |               0.700470 |                               266.87 |                8.042389 |
| Deterministic, prediction only |                  0.450634 |               6.320878 |                               127.43 |               14.007649 |

Tracked GPU allocation was approximately **14.0 MiB** for the small reference scene and **2788.2 MiB** for full Bistro, across these variants. Geometry/textures dominate Bistro memory at this resolution. Loading and larger fixed/moving-camera captures are recorded separately by the capture command.

Uniform sampling was better on the reference scene at these budgets. Deterministic transport was slightly better on Bistro at the ray threshold; the trial is too small to establish a robust advantage. Narrow score mixtures are expensive in six dimensions and have high weight variance with small populations. Removing verification reduced ray costs but produced large image error. The experiment stays disabled by default.

The initial unrelated cached-point predictor was especially poor in full-scene mode: its connection could differ from the reference ray's direction, adding control-variate variance. Following the actual first segment and reusing compatible endpoint radiance reduced that error substantially. Retained-layer mode still uses explicit point-to-point connections and is tested against a CPU transport-matrix entry. High capacities use bounded refinement submissions to avoid long GPU jobs; timing trials above used N=8.

## Reproduce

```powershell
$env:BENCH_WALL_MS='250'
$env:BENCH_RAYS='100000'
$env:BENCH_REFERENCE_FRAMES='64'
$env:BENCH_OUTPUT='.cache/captures/transport-validated'
npm run benchmark:transport -- reference bistro-exterior
```

Other overrides: `BENCH_WIDTH`, `BENCH_HEIGHT`, `BENCH_SEEDS`, and `BENCH_PROFILE`. Results include per-seed frames, actual budgets, query breakdowns, memory, signed error, variance, and a retained-sample probe. Fixed- and moving-camera captures additionally expose the actual records, verification probabilities, and sampler state through `CAPTURE_SETTINGS` and `renderer.inspectSamples()`.
