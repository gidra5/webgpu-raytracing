# Stationary accuracy measurements

See the [interactive transport evaluation](../transport-roadmap.md) for measured GPU budgets, live connection counts, movement and return tests, sparse-correction variance and equal-time comparisons. The stationary runs below also document earlier stages of development.

Each reference averages two independent seeds, 42 and 31337, in linear RGB. The offline path tracer bypasses the patch cache, connections, reconstruction and image correction. It reads one camera sample per pixel per frame and accumulates the mean on the CPU in double precision. All runs use the preset camera, full geometry, 320 × 180 and eight lighting vertices. The tracer and cache share material, traversal, texture and finite-depth assumptions. Their agreement cannot rule out a shared bias.

## Offline references

| Reference room, Overview | Emerald Square dusk, Overview |
| --- | --- |
| ![Room](references/reference/overview.png) | ![Dusk](references/emerald-dusk/overview.png) |

| Infinite reflections · Reflective room | Looking into mirror room |
| --- | --- |
| ![Repeated reflections along the parallel mirrors](references/reference/reflective.png) | ![Blue cube and the mirrored walls from the entrance](references/reference/mirror-room.png) |

In **Scene → Camera preset**, choose **Reflective room** to look along the repeated reflections or **Looking into mirror room** to face the cube from the entrance. The picker and capture scripts share [the same poses](../../src/scene/referenceViews.json). The tracer uses Russian roulette after 24 ideal interfaces and caps the chain at 128. The independent seeds differed by 2.03% display RMSE for the infinite reflections and 2.13% for the entrance. Both images retain some Monte Carlo noise.

Each scene and camera frame has one display image. The original room views and [current dusk preset](dusk-lighting/README.md) each use 2,048 samples per pixel. Accuracy measurements use the matching linear RGB checkpoints before tone mapping. The tables below include historical experiments with different lighting.

### Optical stress tests

Choose **Reference room → Scene → Camera preset** to jump to a sealed chamber beneath the main room. The scene picker also offers each chamber on its own. The images below use the combined room. The standalone versions use the same geometry and cameras, but the smaller set of lights changes the sampling distribution.

| Caustics · Glass sphere | Caustics · Curved mirror | Kaleidoscope · Mirrors and glass |
| --- | --- | --- |
| ![A sphere focuses light into its shadow](references/reference/caustics-glass.png) | ![A cylindrical mirror creates a bright curve on the tiled floor](references/reference/caustics-mirror.png) | ![Colored facets repeat through the mirror tunnel](references/reference/kaleidoscope.png) |
| `caustics-glass` | `caustics-mirror` | `kaleidoscope` |

- **Glass sphere.** Look for a compact bright spot inside the shadow on the checkerboard. Rays from the offset softbox refract twice through a sphere with index 1.5.
- **Curved mirror.** A shield blocks the direct path from the strip light to the focus. A semi-cylindrical reflector directs light around it. Watch for missing or overly broad caustics in the shadow.
- **Kaleidoscope.** Three mirrors enclose three air-separated glass wedges. A single triangular emitter mosaic at the far end supplies every repeated motif. Missing outer copies, black bands and smeared boundaries can reveal problems with long chains.

| View | Total samples per pixel | Display RMSE between seeds | Relative linear RGB RMSE between seeds |
| --- | ---: | ---: | ---: |
| Glass sphere | 2,048 | 4.84% | 8.79% |
| Curved mirror | 16,384 | 5.90% | 22.27% |
| Kaleidoscope | 2,048 | 3.92% | 3.94% |

These differences measure noise between two independent offline runs, each using half the listed sample count. The curved mirror had 15.85% display disagreement at 2,048 total samples. Even the longer capture retains visible noise in the indirect light. Small differences against these images can arise from reference noise alone.

In a 640 × 360 standalone check in Chrome on an RTX 3070, all three scenes completed 32 interactive frames with seed 20250802. The glass focus appeared as a cluster of bright samples. The mirror floor remained mostly dark with scattered points along the expected curve. The kaleidoscope already showed the repeated motifs, with noisy edges. The scene verification command checks for successful rendering and nonempty output. Use the longer captures to judge convergence.

Run `npx vitest --run tests/opticalStress.spec.ts tests/dielectric.spec.ts` for the geometry probes and GPU material tests. The [probes](../../tests/opticalStress.spec.ts) check closed glass meshes, transmission through the sphere, a reflected path around the shield and a mixed path with six transmissions and at least four reflections. Run `npm run assets:verify -- caustics-glass caustics-mirror kaleidoscope` to exercise the three standalone scenes in the interactive renderer.

## Emerald Square dusk

The runs below used the earlier diffuse preset with sky intensity 1,000 and exposure 8. The [current metallic/roughness preset and published comparisons](dusk-lighting/README.md) use a separate capture series. Compare only images made with matching lighting and shading.

The independent 2,048-sample runs disagree by **0.350%** in relative linear RGB RMSE and **0.628%** in display RMSE. Mean luminance differs by **0.020%**. The historical comparison target averages all 4,096 samples per pixel. Neither seed had an exposed luminance outlier against the other. Dark areas can still have sampling error.

### Reference sampler at equal camera sample counts

| Samples per seed | Original relative RMSE | Resampled + Sobol relative RMSE | Original bright display differences | Resampled + Sobol bright display differences |
|---:|---:|---:|---:|---:|
| 4 | 43.65% | 29.42% | 2,453 | 2,736 |
| 16 | 22.74% | 10.77% | 1,242 | 722 |
| 64 | 12.02% | 3.77% | 994 | 162 |
| 128 | 17.65% | 2.36% | 714 | 49 |
| 256 | 9.89% | 1.47% | 559 | 22 |
| 512 | 7.00% | 0.86% | 365 | 4 |

Resampling evaluates more candidates per hit. It stratifies the emitter CDF, shifts a low-discrepancy sequence on the chosen triangles and selects one shadow ray with probability proportional to the maximum RGB contribution. It also combines mesh-light and BSDF proposals with balance weights. No radiance clamp or denoiser is applied to create these references. At 512 samples per seed the two methods' mean luminances differ by 0.017%. Rare very bright samples can make error nonmonotonic, as the original 128-sample result illustrates.

### Isolating the two changes

| At 512 samples per seed | Relative linear RGB RMSE | Display RMSE | Bright differences | HDR outliers |
|---|---:|---:|---:|---:|
| Area, white noise | 7.00% | 4.40% | 365 | 3 |
| Area, Sobol | 6.01% | 4.23% | 328 | 2 |
| Resampled, white noise | 4.06% | 1.75% | 24 | 0 |
| Resampled, Sobol | 0.86% | 1.31% | 4 | 0 |

With these two seeds, light selection accounts for most of the reduction in bright specks. Sobol helps further, especially on high-energy pixels. These are equal-sample comparisons. The resampled estimator uses extra candidate evaluations.

The original high-sample captures used a development shader switch. Replaying both seeds with the current sampler setting produced byte-identical 4- and 8-sample linear RGB checkpoints on this machine. This checks the beginning of the sequence. Different devices and compilers may round differently.

### Dusk renderer at 512 frames

| Estimate | Relative RGB RMSE | Mean luminance difference | Display RMSE | Excess bright pixels |
|---|---:|---:|---:|---:|
| Previous cache, 16 frames | 58.69% | +1.22% | 11.47% | 572 |
| Previous cache, 128 frames | 61.68% | +1.68% | 11.00% | 657 |
| Previous cache, 512 frames | 63.23% | −1.63% | 10.71% | 517 |
| Previous image correction | 3.26% | −0.28% | 3.22% | 139 |
| Resampled cache | 64.04% | −5.60% | 10.09% | 260 |
| Resampled image correction | **1.05%** | **+0.018%** | **1.23%** | **3** |

The new pair comes from the same frame. The controls were separate runs. With 65,536 adaptive jobs per frame and seed 137, the cache alone clearly fails to converge to the reference in this test. Low average signed error hides large positive and negative local errors. The full-rate image probes use an extra 57,600 primary traces per frame and a 25% directional guide mixture at eligible vertices. The resampled probes also use nested film strata. Neither adaptive run enables shared GI or path connections. The comparison tests the samplers and patch cache in isolation and predates the subsequent change to non-GI refinement priority.

### Camera footprint accumulation

The [patch diagnostics](emerald-dusk-full-320x180/patch-errors.json) follow the displayed representative at each power of two. With current refinement priorities, median evidence among representatives grew from about 2 at frame 4 to 119 at frame 512. At that last checkpoint the 100 worst of 57,600 pixels contributed 87.9% of squared linear RGB error. Pixel (196, 102) had evidence 116 and red 5.003. The independent references gave 0.346 and 0.348 there. Additional lighting observations at a fixed anchor cannot recover the fraction of the pixel covered by an emitter.

The optional [camera footprint estimator](../gaussian-patches.md#camera-footprint-accumulation) integrates full camera outcomes alongside patch updates. At the same pixel its red estimate was 0.347. These tests use 65,536 scheduled jobs per frame, no shared GI, no connection jobs, no extra image probes and the resampled mesh light estimator. They compare equal dispatch sizes. Camera traces and refinement have different costs.

| Estimate | Relative RGB RMSE | Mean luminance difference | Display RMSE | Excess bright pixels | HDR outliers |
|---|---:|---:|---:|---:|---:|
| Cache alone, 512 frames | 61.27% | −5.02% | 10.09% | 230 | 19 |
| Camera footprints, 16 frames | 20.94% | +0.98% | 7.07% | 400 | 10 |
| Camera footprints, 128 frames | 5.14% | −0.08% | 2.95% | 27 | 0 |
| Camera footprints, 512 frames | 1.60% | +0.11% | 1.53% | 3 | 0 |
| Camera footprints, seed 917, 512 frames | 1.47% | +0.068% | 1.55% | 4 | 0 |
| Camera footprints, seed 917, 1,024 frames | **0.986%** | **+0.026%** | **1.13%** | **0** | **0** |

Seed 137 was used unless specified. The 1,024-frame run averaged about 582 complete camera trials per pixel. A zero count under these thresholds still allows visible noise in the shadows. These results measure stationary camera integration. The raw patch gather has substantial persistent error.

See [dusk measurements](emerald-dusk-full-320x180/metrics.json) for checkpoint details.

## Reference room

The two reference seeds disagree by **4.73%** in linear RGB and **1.27%** on display. Bright specular details remain uncertain at this sample count. The room is a harder control and this reference is provisional. At 8,192 jobs per frame, the raw cache and corrected image have 32.45% and 6.63% relative error respectively. This capture preceded the nested film strata and the material-aware guide. Repeating the commands tests the latest implementation. See [room measurements](reference-full-320x180/metrics.json).

### Material-conditioned connections

The first conditioned 512-frame run allocated 12% of the 8,192 jobs to connections with 1,024 path slots. Its raw estimate had **55.67%** relative linear error, **7.13%** display RMSE and **48** HDR outliers. The corrected image had **4.75%**, **1.42%** and **7** respectively. Averages can conceal severe local errors. Mean luminance was within 0.35% of the reference for both. The previous run used a 5% connection budget and different film sampling and refinement priorities. These results cannot attribute the difference to material conditioning alone. The experiment enables connections without measuring how many of them are specular. The graph residual control is off in both runs. See [material constraints](../gaussian-patches.md#material-constraints) for the model used.

### Direction-dependent changes

The follow-up keeps 8,192 jobs, 12% for connections and 1,024 slots. The graph now treats reverse links and external cluster inputs separately and remembers changes to the delivered RGB product. All three captures below used seed 137 for 512 frames. The first and third are from the same frame. The middle uses half the tracing jobs for camera integration with no extra image probes, about 32 camera trials per pixel. The full correction adds 512 trials per pixel.

| Estimate | Relative RGB RMSE | Mean luminance difference | Display RMSE | HDR outliers |
|---|---:|---:|---:|---:|
| Patch gather | 53.60% | +0.30% | 7.48% | 60 |
| Camera footprints | 16.85% | −0.09% | 3.52% | 21 |
| Full correction | 4.70% | −0.06% | 1.41% | 2 |

The difference between the two corrected room runs is small compared with reference uncertainty. A stationary image cannot validate response to movement. The GPU graph fixture separately tests an isolated glossy receiver whose incident light stays constant while its gain changes and then returns to its original value.

### Retaining mirror and glass connections

A graph can fill with diffuse and glossy paths without retaining a single perfect reflection or refraction. We read the event codes at both endpoints of each live join, including the new segment of each composed path. The [counts at each checkpoint](reference-full-320x180/connection-counts.json) exclude repeated counting of descendant joins. An individual join can touch both reflection and transmission.

All three runs used the same camera, seed 917, 8,192 jobs per frame, a 12% connection share, 1,024 slots, camera footprint integration and no extra image probes. The first control disables the new proposal with a development flag. The second takes two pair proposals from recently admitted camera hits when eligible. The third also favors strong links from each optical class and keeps a second specular hit in an ordinary lighting slot. That can reduce remaining lighting depth by one.

| Links touching perfect reflection or transmission | Frame 16 | Frame 64 | Frame 128 | Frame 512 | Linear RGB RMSE at 512 | Display RMSE | HDR outliers |
|---|---:|---:|---:|---:|---:|---:|---:|
| Original proposals, throughput | 0 | 0 | 0 | 0 | 18.84% | 3.53% | 28 |
| Traced proposals, throughput | 29 | 3 | 0 | 0 | 18.68% | 3.52% | 26 |
| Traced proposals, material-balanced | 203 | 176 | 100 | 100 | 18.70% | 3.53% | 27 |

At frame 512 the balanced run retained 71 joins touching reflection and 40 touching transmission, including 11 touching both. The number of composed nodes fell from 997 to 914 compared with traced proposals alone. The graph contains more types of optical interactions, with no clear benefit in image error at this budget. Keep throughput as the default. A previous implementation that saved an additional private vertex and shifted the observation array hung twice during startup on D3D12. The current implementation uses the existing second slot. Both 512-frame captures completed on this machine. That does not rule out device loss at other settings.

Repeating with seed 137 retained 97 of these links at frame 512 and gave 16.69% linear RGB RMSE, 3.53% display RMSE and 22 HDR outliers. The earlier seed 137 camera-footprint control had 16.85% linear RGB RMSE. Variation across seeds exceeds the observed improvement. The graph proposal and retention comparison uses the uncorrected camera-footprint image so an independent full-rate image estimator cannot hide the effect.

## Measurement conventions

* Relative error is the Euclidean norm of all linear RGB differences divided by the norm of the target. Display RMSE is per channel on [0, 1] after exposure, ACES and sRGB transfer. Exposure is 256 for current dusk, 8 for historical dusk and 1 for the room.
* Bright display differences count pixels whose tone-mapped luminances differ by more than 0.25 between seeds. The stricter HDR outlier test requires over four times the target luminance and an exposed excess greater than 1. Both directions are counted in sampler comparisons. These tests also flag edges and changes in subpixel coverage.
* Zero weight includes sky pixels. It cannot by itself diagnose a coverage hole. Camera-cache frames use the current patch estimates without an additional running average. Corrected frames use the signed image estimator. At a 100% probe rate it reduces to averaging one guided camera trace per pixel per frame. A good corrected result does not establish convergence of the raw cache.
* Times in the JSON are elapsed capture times including warm-up, compilation, transfers and sometimes other test activity. The offline harness also changed its submission size for large scenes. Do not infer a GPU speedup from these numbers.

## Reproduction

Use Chrome with hardware WebGPU and the prepared full scenes. Run from the project root with dependencies installed. Each process starts a temporary Vite server and closes its own browser. The harness writes local HDR checkpoints and settings into `.cache/convergence`. The comparison writes numeric results. Use `--publish overview` with a pair of offline seeds to replace the shared Overview reference. Other camera frames use their own stable name. See the [current dusk commands](dusk-lighting/README.md#repeat-the-comparison) before publishing dusk. The commands below refresh the local linear inputs without publishing new images.

```powershell
$env:EXTRA_RUNS='[{"mode":"ris","seed":31337,"frames":1024}]'
node scripts/measure-convergence.mjs reference ris 42 1024
node scripts/measure-convergence.mjs emerald-dusk ris 42 1024
$env:EXTRA_RUNS=$null
```

### Mirror cameras

Run the following to regenerate the mirror and optical stress references. Each camera has its own linear checkpoints in `.cache/convergence`. Only the averaged PNG for each view goes into the reference gallery.

```powershell
try {
  foreach ($view in 'reflective', 'mirror-room', 'caustics-glass', 'caustics-mirror', 'kaleidoscope') {
    $n = if ($view -eq 'caustics-mirror') { 8192 } else { 1024 }
    $env:EXTRA_RUNS='[{"mode":"ris","seed":31337,"frames":' + $n + '}]'
    $env:CAMERA_FRAME=$view
    $series="reference-$view-full-320x180"
    node scripts/measure-convergence.mjs reference ris 42 $n
    if ($LASTEXITCODE) { throw "Capture failed for $view" }
    $env:OUT=".cache/convergence/$series"
    node scripts/compare-convergence.mjs --publish $view $series "ris-42-$n" "ris-31337-$n"
    if ($LASTEXITCODE) { throw "Comparison failed for $view" }
  }
} finally {
  $env:EXTRA_RUNS=$env:CAMERA_FRAME=$env:OUT=$null
}
```

For [interactive quality measurements](../transport-optimization.md#reference-checks-in-the-full-resolution-profiler), set `PROFILE_OPTICAL_QUALITY=1` and set `PROFILE_OPTICAL_POSE` to a view ID from the loop.

## Archived experiments

These commands describe the earlier implementation. The current harness rejects `LEGACY_DUSK=1` because the old material override was removed. Use the [current comparison](../transport-optimization.md) for new measurements.

```powershell
$env:LEGACY_DUSK='1'
$env:EXTRA_RUNS='[{"mode":"reference","seed":31337,"frames":512}]'
node scripts/measure-convergence.mjs emerald-dusk reference 42 2048
$env:EXTRA_RUNS='[{"mode":"ris","seed":31337,"frames":2048}]'
node scripts/measure-convergence.mjs emerald-dusk ris 42 2048
$env:EXTRA_RUNS='[{"mode":"ris-verify","seed":31337,"frames":8}]'
node scripts/measure-convergence.mjs emerald-dusk ris-verify 42 8
foreach ($seed in 42,31337) {
  foreach ($n in 4,8) {
    $dir = '.cache/convergence/emerald-dusk-full-320x180'
    if ((Get-FileHash "$dir/ris-$seed-$n.f32").Hash -ne (Get-FileHash "$dir/ris-verify-$seed-$n.f32").Hash) { throw 'Replay mismatch' }
  }
}
$env:EXTRA_RUNS='[{"mode":"area-sobol","seed":31337,"frames":512},{"mode":"ris-white","seed":42,"frames":512},{"mode":"ris-white","seed":31337,"frames":512}]'
node scripts/measure-convergence.mjs emerald-dusk area-sobol 42 512
$env:EXTRA_RUNS='[{"mode":"ris","seed":31337,"frames":1024}]'
node scripts/measure-convergence.mjs reference ris 42 1024
$env:EXTRA_RUNS=$null
$env:SETTINGS='{"residuals":{"imagePercent":100,"bounces":8}}'
node scripts/measure-convergence.mjs emerald-dusk corrected 137 512
$env:SETTINGS='{"meshLightSampling":3,"residuals":{"imagePercent":100,"bounces":8}}'
node scripts/measure-convergence.mjs emerald-dusk resampled 137 512
$env:SETTINGS='{"meshLightSampling":3,"rayBudget":{"enabled":true,"fixed":8192},"residuals":{"imagePercent":100,"bounces":8}}'
$env:VITE_DISABLE_TRACED_PAIRS='1'
node scripts/measure-convergence.mjs reference resampled 137 512
$env:SETTINGS='{"meshLightSampling":3,"rayBudget":{"enabled":true,"fixed":8192},"pathCache":{"percent":12,"capacity":1024},"residuals":{"imagePercent":100,"bounces":8}}'
node scripts/measure-convergence.mjs reference constrained 137 512
$env:PATCH_PROBES='1'
$env:SETTINGS='{"meshLightSampling":3,"residuals":{"imagePercent":0,"bounces":8}}'
node scripts/measure-convergence.mjs emerald-dusk probes 137 512
node scripts/patch-errors.mjs emerald-dusk-full-320x180 probes 137 2048
$env:SETTINGS='{"meshLightSampling":3,"rayBudget":{"enabled":true,"integrateFilm":true},"residuals":{"imagePercent":0,"bounces":8}}'
node scripts/measure-convergence.mjs emerald-dusk footprint 137 512
$env:PATCH_PROBES=$null
node scripts/measure-convergence.mjs emerald-dusk footprint 917 1024
$env:SETTINGS='{"meshLightSampling":3,"rayBudget":{"enabled":true,"fixed":8192,"integrateFilm":true},"pathCache":{"percent":12,"capacity":1024},"residuals":{"imagePercent":0,"bounces":8}}'
$env:EXTRA_RUNS='[{"mode":"coupled","frames":512,"seed":137,"settings":{"meshLightSampling":3,"rayBudget":{"enabled":true,"fixed":8192,"integrateFilm":false},"pathCache":{"percent":12,"capacity":1024},"residuals":{"imagePercent":100,"bounces":8}}}]'
node scripts/measure-convergence.mjs reference footprint 137 512
$env:EXTRA_RUNS=$null
$env:PATCH_PROBES='1'
$env:SETTINGS='{"meshLightSampling":3,"rayBudget":{"enabled":true,"fixed":8192,"integrateFilm":true},"pathCache":{"percent":12,"capacity":1024},"residuals":{"imagePercent":0,"bounces":8}}'
node scripts/measure-convergence.mjs reference inventory 917 512
$env:VITE_DISABLE_TRACED_PAIRS=$null
node scripts/measure-convergence.mjs reference tracepairs 917 512
$env:SETTINGS='{"meshLightSampling":3,"rayBudget":{"enabled":true,"fixed":8192,"integrateFilm":true},"pathCache":{"percent":12,"capacity":1024,"retention":"material-balanced"},"residuals":{"imagePercent":0,"bounces":8}}'
node scripts/measure-convergence.mjs reference balanced 917 512
node scripts/measure-convergence.mjs reference balanced 137 512
$env:PATCH_PROBES=$null
$env:SETTINGS='{"residuals":{"imagePercent":0}}'
node scripts/measure-convergence.mjs emerald-dusk adaptive 137 512
$env:SETTINGS=$null
node scripts/compare-convergence.mjs emerald-dusk-full-320x180 ris-42-2048 ris-31337-2048 reference-42-2048 adaptive-137-16 adaptive-137-128 adaptive-137-512 corrected-137-512 resampled-raw-137-512 resampled-137-512 probes-137-512 footprint-137-16 footprint-137-128 footprint-137-512 footprint-917-512 footprint-917-1024
node scripts/compare-convergence.mjs --publish overview reference-full-320x180 ris-42-1024 ris-31337-1024 resampled-raw-137-512 resampled-137-512 constrained-raw-137-512 constrained-137-512 coupled-raw-137-512 coupled-137-512 footprint-137-512 inventory-917-512 tracepairs-917-512 balanced-917-512 balanced-137-512
$env:LEGACY_DUSK=$null
```
