# Validation and measurements

Validation machine: Windows, NVIDIA GeForce RTX 3070 (8 GiB), Chrome 158.0.8127.37, NVIDIA driver 32.0.16.2124. WebGPU reports NVIDIA / Ampere. Timestamp queries are available. Results are specific to this machine and browser; software BVH traversal has no real-time performance guarantee.

## Repeatable checks

```sh
npm run fmt:check
npm run typecheck
npm run build
npm run test -- --run
npm run verify:app
npm run verify:app -- --bistro
npm run assets:verify -- reference sponza fox
npm run capture -- reference --motion
```

## Sampling integration, 2026-12-03

Validated FAST with its IS-FAST UniformCircle lens bank, STBN, stratified, scrambled Sobol, Roberts R256 and white noise on NVIDIA/Ampere, Chrome 158.0.8127.107. `sampling:prepare` rebuilt both packs from the pinned source/cache and reproduced their hashes; `sampling:verify`, formatting, type checking and production builds passed. Redistribution notices are emitted as ordinary files in the build.

The broad browser/GPU run passed 117 of 119 checks. Its two failures were corrected: the standalone pixel-gate fixture needed the new sampling declarations/binding, and canonical neighboring R256 coordinates gave weak short-budget pair projections. The R256 coordinate permutation spreads exponents while retaining the full basis; the existing distribution bounds were retained. The final targeted run passed all 13 sampler, pixel-gate, UI and scene checks. The sampling lifecycle regression also passed after specialization/resource staging changes. Logs are `.cache/sampling-full-tests.log`, `.cache/sampling-final-checks.log` and `.cache/sampling-final-focused.log`; the full 17-minute suite was not repeated after those focused corrections.

Checks cover exact CPU/GPU Sobol and R-sequence agreement (including indices near the u32 limit), canonical R1/R2 constants, native lens/hemisphere domains, histogram/moment bounds, 1% pixel selection, fallback at insufficient texture limits, atlas release, resize/history-clock separation, reproducible restarts, UI invalidation/reset and a 320×240 panel with all disclosures open. Existing GI, transport, materials, reconstruction and reprojection cases passed in the broad run.

`.cache/sampling-benchmark-final.json` records 20 variants each for reference and Sponza preview: six backends in ordinary tracing and GI with coherence off/on, a blue-noise shared-base hybrid, and the one-bounce timing baseline. Resolution was 128×72, seed 20250802, N=4, two layers, full pixel coverage, 16 warm-up frames, eight timed frames plus one profiled/captured frame after restarting the epoch, and separate 500 ms wall-time runs. All 40 variants finished without GPU validation errors, invalid GI updates or nonfinite radiance. Fixed-frame PNGs and wall-time linear RGBA32F files are beside the JSON. These are low-budget comparisons, not clean converged scene renders.

Reference two-bounce mean radiance ranged from 0.68261 to 0.68453 across the six sources (under 0.3% spread). This is a useful brightness sanity check, not an image-error or unbiasedness proof. Short timings included large outliers and disagreement between timed and wall-time windows; they do not justify a backend speed ranking. Sponza coherent GI was usable with every source, including the FAST shared-base hybrid. Existing coherence defaults remain until longer, isolated timing and image-error measurements support a change.

Tracked reference GPU allocation was 7.70 MiB for ordinary procedural sampling, 15.70 MiB with FAST and 23.70 MiB with STBN; original-path GI totals were 27.10, 35.10 and 43.10 MiB respectively. The sampling uniform/table is 33,824 bytes; native atlases account for the additional 8/16 MiB. These are tracked allocation sizes rather than reported total VRAM capacity.

Offline scalar diagnostics in `.cache/sampling-analysis/analysis.json` selected 0.9964% (FAST) and 0.9979% (STBN) at a 1% threshold. Low/high spatial power ratios were 0.28/0.47 versus 0.98 for white noise at 1%, and 0.028/0.032 versus 1.03 at 50%. These describe the prepared masks, not the error spectrum after path tracing, reprojection or coherent-GI transforms.

A separate 320×180 FAST lens capture used aperture radius 0.05, focus distance 20, two bounces, N=24 and 24 stationary frames, followed by 36 scripted movement frames. No renderer errors occurred; movement retained history revision 8 throughout. Captures and resolved-seed/atlas-hash metadata are under `.cache/sampling-lens-motion`. Stationary median wall frame was 8.1 ms with 245.5 MiB tracked allocations on this run.

The browser suite contains 96 tests in 20 files. It covers ray visibility/cutouts, reflected layouts, GPU BVH intersections against brute force, transformed/deformed meshes, materials, environment sampling, lifecycle, animation, settings, and UI behavior. Sample-history tests additionally verify complete-record retention under all three policies, order-independent priority sampling, capacities 1–64, color reconstruction and variance, perspective/orthographic projection, visibility/layer reassignment, and repeated camera round trips without record drift. GI tests cover one-bounce progressive interreflection, sparse-walk positivity/convergence, finite-value/overflow rejection, capacity-safe reprojection and in-view retention losses, the independent-reference alternative, mode invalidation/pause, physical-reference pair preconditioning, backward sweeps, signed atomic contention, visibility reuse, intermediate admission/provenance, primary-only reconstruction, full-depth secondary initialization, retained roots at multiple depth layers, batched partial edge tiles, and skipping full Keep-first admissions while updates continue. The earlier color-filter regression reference remains in test support. GPU failures fail these checks; a usable browser alone does not establish GPU support.

Additional quality regressions cover complete rendering of partial edge tiles, retaining texture detail on distant large surfaces, preserving RGB in images whose alpha is unused, and deferring settings/camera edits until a submitted frame completes. Material fixtures check sRGB decoding, normal maps, metallic/roughness behavior, emission, cutout visibility/shadows, cutout emission, and consistent environment energy across bounce counts with MIS. HDR sampling uses conditional/marginal CDFs with continuous texel sampling and matching solid-angle densities; visible backgrounds retain a separate filtered image up to 4096 pixels wide.

Renderer fixtures use `tests/support/appState.ts` to pin full resolution, four initial path vertices, GI disabled, and Replace-oldest retention before each fixture applies its own settings. UI fixtures share that baseline. This keeps pixel coordinates, material support, and reset expectations independent of interactive changes to the app's defaults; settings-isolation checks still compare against the real defaults.

The application check uses real pointer lock, keyboard movement, native settings inputs, all tabs, and 1280×720 / 375×667 viewports. It enables GI with movement Off, edits connection probability, reads GI statistics through the panel, and checks switching between original-path GI and the transport experiment. It verifies that quarter resolution actually commits and select controls have exact accessible names. It also checks rigid, skeletal, and morph playback, seeking, changed geometry, and resumed convergence after pausing. The optional Bistro check exercises its imported ambient motion and camera tour.

Capture output lives in `.cache/captures`. JSON sidecars record the camera, seed, settings, dimensions, actual texture size, asset profile, triangle count, tracked GPU allocations, loading time, frame timings, and errors. New sidecars distinguish rendered frame count, samples per frame, and retained capacity; `retainedSampleProbe` includes the center pixel's actual records and derived statistics. The default fixed seed is 20250802. `--motion` adds a deterministic camera path and history-revision measurements. Set `CAPTURE_WIDTH`, `CAPTURE_HEIGHT`, `CAPTURE_FRAMES`, `CAPTURE_OUTPUT`, `CAPTURE_PROFILE`, and `CAPTURE_SETTINGS` to reproduce another configuration. `CAPTURE_GPU_STAGES=1` logs diagnostic submission boundaries.

## GPU limits and memory reporting

The current suite passes **95 tests in 20 files** after removing the texture and
history allocation caps (`.cache/gpu-memory-tests.log`, 359.67 seconds). GPU tests
verify the high-performance adapter request and equality of requested/device
limits with all advertised adapter limits, including inherited alignment getters.
They check live allocation totals, category sums, releases, texture array/layer
addresses and texture sampling across sizes. Pure fixtures cover 3D mip depth,
packed formats, multisampling, array splitting and binding limits. UI fixtures
separate tracked-allocation shares from actual per-resource device limits and
verify that the retired controls are absent. An injected allocation failure checks
that the previous scene remains usable and newly created resources are released.

[GPU memory reporting](gpu-memory.md) explains the categories, cached accounting,
size-grouped material images, and unavailable total-VRAM/residency measurements.
Type checking, production build and formatting also pass. The build retains its
existing large bundled scene chunk warning. Performance recordings below predate
uncapped source-sized texture uploads; they are historical matched comparisons.

After refining allocation notifications and texture retries, 23 targeted tests
pass across five files (`.cache/gpu-memory-final-tests.log`, 29.11 seconds).
The added retry fixture brings the suite to 96 cases. It forces an array allocation
failure, verifies smaller successful arrays retain their 4×4 source dimensions,
checks updated array/layer addresses, and verifies the failed attempt is released.
Lifecycle checks require displayed totals to update after resizing before another
frame is rendered. Allocation/release notifications coalesce into one microtask.

The final application rerun passes at 1280×720 and 375×667
(`.cache/gpu-memory-final-app.log`). It requires displayed and live totals to match,
checks category sums and device-limit values, verifies the retired controls are
absent, and exercises GI/transport switching, reprojection and animated examples.
Reviewed screenshots are `.cache/captures/ui-memory-{1280,375}.png` and
`ui-memory-limits-{1280,375}.png`; the panel scrolls within the viewport.

Full-source Bistro then loads in 84.0 seconds and renders with no invalid or
negative GI updates (`.cache/gpu-memory-bistro.json`). Its 406 images occupy five
size-grouped arrays, retaining 2048-pixel source maps and using 4800.4 MiB including
mipmaps. The driver rejected the original large array and the loader successfully
retried it as smaller allocations. Tracked totals are 5366.9 MiB without GI and
5454.8 MiB with Keep-first GI at 320×180, one layer and N=4. Geometry/instances use
325.5 MiB, acceleration 68.3 MiB and environments 144.0 MiB. Warm medians are
215.1 ms versus 395.8 ms (1.84×). This is a short eight-warmup/twelve-frame check,
not a universal speed bound. Capture PNGs are saved beside the report.

The browser advertises 2,147,483,648 bytes per buffer and 2,147,483,644 bytes per
storage binding on this machine, despite the card's 8 GiB physical capacity.
The highest-limit request matches those values; they are not aggregate VRAM caps.

## GI performance upgrade

The complete suite passes all 89 tests in 19 files after these changes
(`.cache/gi-performance-complete-tests.log`, 257.99 seconds). Type checking,
production build, formatting and whitespace checks also pass. The build retains
the existing large bundled scene chunk warning.

The final application rerun also passes at 1280×720 and 375×667, including the
native coherence toggle without a history reset, GI/transport switching,
reprojection-only mode, Panini lens reuse and all three animated examples
(`.cache/gi-performance-complete-app.log`).

The final scripted-motion benchmark preserves history revisions and reports zero
invalid/negative updates in both scenes. Room timings are 13.8 → 18.0 ms and
Sponza 137.3 → 148.4 ms using their final sampling defaults
(`.cache/gi-performance-complete-motion.json`).

[GI performance](gi-performance.md) records the workload, reproducible command,
per-stage timings and remaining limits. With N=4, full pixel coverage, Samples per
frame 1, walk/reference budget 1 and Keep-first GI, matched 640×360 medians
are 6.3 → 9.4 ms in the reference room and 21.3 → 37.9 ms in Sponza. The room uses
independent directions; Sponza uses coherent root BRDF/environment coordinates.
Continuous replacement is costlier: 12.4 and 59.3 ms with coherent directions.
Neither lighting observations nor retained capacity were reduced for these runs.

Full-source Bistro at 320×180/one layer measures 222.7 ms for one ordinary bounce,
572.9 ms for two, and 561.4 ms for progressive GI. It remains above the desired 2×
one-bounce ratio. Its final profile uses 8 GI root passes and 2 commit passes,
versus 60 of each before sharing the small city tiles within bounded passes.
The report is `.cache/gi-performance-bistro-grouped.json`.

All measured warmed frames create zero compute pipelines; ping-pong changes only
bindings. Regression fixtures also exercise entry-point/override-constant cache
keys, partial city tiles, deterministic light-visibility invalidation and
short/long walk transitions. GPU BVH comparisons cover oblique/axis-parallel rays,
finite shadow distances, transformed instances and deformed/refitted triangles.
The coherent sampler's 8,192-frame test checks each pixel's moments, all 16 cells
of a 4×4 histogram, neighbor correlation, and the f32 upper-bound edge case.

## Progressive GI stability and reprojection

The renderer now uses native WGSL `f32` camera transforms and inverse projections for every camera mode. The raster depth-bin diagnostic, its shaders/tests/projected-instance metadata, four auxiliary textures, and the float-blending capability requirement have been removed. Reactive camera uniforms allocate one buffer each. Ray-traced sample layers, visibility validation, lens coordinates, and GI remain active.

The four retired `r32float` textures represented 16 bytes per pixel per depth layer (about 28.1 MiB at 1280×720 with two layers). The projected-vertex buffer is gone, and packed GPU instance records shrink from 160 to 144 bytes. Older capture memory/timing figures below predate this cleanup. The current native-math suite passes all 84 tests, including transformed/deformed mesh intersections, all camera/lens cases, record preservation, settings/UI, and lifecycle checks.

Camera parameters now live under `camera`, and path depth/new samples under `gi.bouncesDepth` / `gi.samplesPerBounce`. Boundary migration preserves older flat capture JSON. UI checks verify all G-buffer allocation controls are in Render, Bounces/Samples per frame remain in GI when shared accumulation is disabled, and combined probability/sample-count edits preserve history.

GPU fixtures cover all four projections with an open lens, plus pinhole fisheye/Panini. They retain exact positions, lens coordinates, radiance, identities, and learning counts while translating the camera, check each destination against an independent CPU inverse mapping, and require zero visibility rejections for the unoccluded fixture. Layout reflection checks both lens and pinhole strides, including candidates/staging. Folded/nonfinite nonlinear camera domains are rejected before allocation.

A stochastic GPU fixture verifies probability zero preserves all stationary records, probability 0.25 updates a subset without changing skipped destinations, and probability zero still reprojects records during motion. Restoring probability one while moving produces both GI observations and newly admitted primary samples without a history reset. Application checks additionally edit these controls through native inputs at desktop/narrow sizes and verify reprojection-only mode publishes no new paths.

`pixelSampling.spec.ts` measures each of 192 pixels over 4,096 fixed-seed frames at probability 0.25. The former hash reused the seed stream's temporal multiplier, partially cancelling the frame progression: one pixel was selected only 578 times instead of roughly 1,024. A distinct hash multiplier removes that correlation. The GPU regression now requires every pixel's count to stay between 850 and 1,200; the old implementation fails that check. Logs are `.cache/pixel-frequency-before.log` and `.cache/pixel-frequency-after.log`.

### Single-writer GI publication regression

After the native-math cleanup, the application sequence exposed another device hang in the one-point GI walk. That case now uses a dedicated kernel with the same gather, step schedule, and correction, without the multi-node walk's private arrays. All 18 GI renderer regressions passed again after this change (`.cache/native-f32-root-tests.log`). The real application check passes at both viewport sizes, including GI/transport switching, reprojection-only preservation, lens reuse, and all three animation examples (`.cache/native-f32-root-fixed-app.log`). This records the observed workaround; it does not establish the underlying driver/compiler cause. The check now records every uncaptured WebGPU validation error so the first failure cannot be hidden by later invalid-command-buffer errors.

The full application sequence reproduced `DXGI_ERROR_DEVICE_HUNG` in the original GI update pass after switching modes and resizing to the 375×667 viewport (94×167 internal resolution), at both one and two samples per frame. Primary preparation and seed initialization finished first. A fixed seed reproduced it, including with the other GPU workload paused. Pre-pass readback found valid object/triangle indices and expected GI parameters. Reducing to one tile, bounding CAS retries, and explicitly rebinding GI buffers did not resolve it; those diagnostic trials were reverted.

Single-node walks now stage their correction with atomic stores, avoiding the unnecessary floating-point CAS loop. There is exactly one invocation per pixel/layer bucket and it updates only its own root, so this preserves the previous correction and contributor count. Radiance still commits in a separate pass after frozen-field reads. Longer walks retain shared accumulation. Bounds/finite guards reject invalid publications explicitly.

The complete two-sample application sequence then passed: desktop/narrow settings, GI updates with zero invalid/negative counters, reprojection-only preservation, Panini lens reuse with GI disabled, and all three animation examples. Output is `.cache/camera-app-single-writer-publication.log` and `.cache/captures/app-results.json`. This establishes removal of the observed hang without attributing its low-level cause to a particular driver/compiler defect. Failed-run logs and isolated 94×167 captures remain under `.cache/camera-app-*.log` and `.cache/captures/gi-narrow-*`.

The final rerun with the corrected pixel hash also passed (`.cache/camera-app-verified.log`). Fixtures explicitly pin full pixel coverage so changing the interactive startup probability does not leave their expected samples empty. The panel accepts 0.01 and other fractional probabilities without an artificial input step restriction.

`verify:app` uses two samples per frame after editing the native control. `VERIFY_SAMPLES_PER_FRAME` optionally selects another count, and `VERIFY_GPU_STAGES=1` prints submission boundaries.

The long-walk artifact reproduced as **finite negative radiance**, not NaNs in the image readback. The former rule multiplied a residual by 1/q before damping it; with q=1/16 and alpha=1, stored radiance 1 and an observation of zero produced -15. Unobserved records also published zero deltas and advanced their counters. Progressive updates now publish one convex correction per actually observed unique node, without dividing by q, and advance only genuinely observed records. The independent complete-path comparison retains its previous weighting/preconditioner.

The matched stress capture uses the reference scene at 64×64, Bounces=1, two layers, N=4, Keep first, walk length 16, layer probability 1, observation budget 1, visibility cache 8, gain/offset 1/1, exponent 0.51, and seed 893. Both runs execute the same observation budget. After 96 frames:

| Measurement                       | Before        | After |
| --------------------------------- | ------------- | ----- |
| Pixels with a channel below -1e-6 | 1,775 / 4,096 | 0     |
| Nonfinite pixels                  | 0             | 0     |
| Minimum linear channel            | -1,969,989    | 0     |
| Maximum linear channel            | 111,596.625   | 3     |

Results are `.cache/gi-speckles-before.json` and `.cache/gi-speckles-after.json`. A further 36-frame moving-camera stress run also has zero negative/nonfinite pixels, zero invalid updates, and no history-revision changes. It counted 1,144,619 in-view projected record events, 1,123,547 retained events, **20,696 retention evictions**, 376 visibility rejections, 372 out-of-view events, and 21,348 fresh primary records. These are cumulative events over the camera path, not simultaneous allocation counts. Details are `.cache/gi-speckles-with-motion.json`.

The controlled orthographic test translates by one pixel and preserves every in-view record bit-for-bit, including its GI learning count. A subsequent half-pixel shift keeps all remaining points in view but produces retention evictions when buckets merge. This distinguishes capacity loss from failed visibility/projection and global history resets. The hard per-pixel cap remains a limitation; preserving every record during arbitrary compression requires extra overflow/world-space storage.

Read GI statistics to distinguish in-view lookup misses, outside-view misses, wrong-side matches, invalid updates, negative records, and reprojection/retention outcomes. Being inside the viewport is not sufficient for the current exact-object/triangle/side, same-pixel lookup. Invalid observations are skipped, overflow marks a whole staged correction invalid, and nonfinite carried seeds are discarded/retried. The GPU atomic fixture injects NaN and overflow, verifying NaN-publication rejection, finite atomic storage, and the overflow-rejection flag consumed by commit. Existing corrupted finite radiance should be cleared once with **Restart GI and samples** after updating.

All 80 browser tests passed after these changes, including a noisy sparse-observation solve against an independent dense solution and the actual long-walk/reprojection GPU fixtures. Type checking, production builds, and formatting checks passed. The live application check passed at 1280×720 and 375×667, verifies the new invalid/negative-radiance counters, and still exercises keyboard/pointer-lock handling, transport switching, and rigid/skinned/morph playback. The latest report is `.cache/captures/app-results.json`.

## Earlier progressive one-bounce GI capture

The original-path accumulator now defaults to progressive cached gathering when GI is enabled. One update traces a BRDF connection and uses the endpoint's frozen reflected radiance in `direct + T(cached radiance) - stored radiance`. The GPU regression lights a front wall indirectly, then verifies return illumination raising the directly lit side wall above its direct-only value, with Bounces fixed at 1. The independent complete-path alternative, mode-change invalidation, pause, and actual radiance-cache reads are checked separately. The uniform HDR environment fixture also exercises progressive one-bounce MIS.

The earlier 77-test browser run passed after introducing progressive gathering and explicit fixture settings. Its real application check passed at 1280×720 and 375×667, including rigid, skeletal, and morph playback. This capture predates the sparse-update correction above.

A 128-frame reference capture at 320×180, Bounces=1, two layers, N=8, Keep first, observation budget 2, and eight visibility neighbors completed without renderer errors. Median wall time was **73.6 ms**, final GPU span **67.5 ms**, and tracked allocation **440.7 MiB**. The last frame recorded **40,686 radiance-cache hits**, 20,060 uncached terminal endpoints, 90,456 observation paths, and zero rejected candidates. A further 36-frame camera path completed without errors or history-revision changes. Files are `.cache/captures/gi-progressive/reference.{png,json}`, `reference-motion.json`, and motion PNGs.

The same 128-frame setup with progressive gathering disabled is under `.cache/captures/gi-one-bounce-independent/`. It has zero radiance-cache hits and refines direct-only lighting. The center probe is approximately `(0.218, 0.218, 0.218)`, versus `(0.577, 0.534, 0.526)` with progressive indirect illumination. The two modes estimate different lighting targets, so their timings are not an equal-quality performance comparison. See [GI accumulation](gi-accumulation.md) for finite-cache reconstruction and offscreen fallback limits.

```powershell
$env:CAPTURE_OUTPUT='.cache/captures/gi-progressive'
$env:CAPTURE_WIDTH='320'
$env:CAPTURE_HEIGHT='180'
$env:CAPTURE_FRAMES='128'
$env:CAPTURE_SETTINGS='{"resolutionScale":1,"gi":{"bouncesDepth":1,"enabled":true,"progressive":true,"referencesPerPath":2},"gBuffer":{"layers":2,"samples":8,"policy":2}}'
npm run capture -- reference --motion
```

## Independent-reference GI captures

The GI implementation and estimator are documented in [gi-accumulation.md](gi-accumulation.md). A complete 75-test browser run passed after the batching/admission changes. Type checking, formatting, and production builds passed. The earlier real application check passed at both viewport sizes, including all three animation samples and the optional full-source Bistro animation/tour checks. UI captures are `ui-gi-{1280,375}.png`; the full report is `app-results.json`.

The following measurements precede progressive gathering and use independent complete paths (`gi.progressive = false` when reproducing them now). The fixed-camera GI reference uses 320×180, two geometric layers, N=8, Keep first, one new primary path per pixel/layer, walk length 4, reference budget 2, eight visibility neighbors, and seed 20250802. Before submission batching, 64 frames used **440.7 MiB**, with warmed median wall time **551.5 ms** and final GPU span **540.5 ms**. Scene loading reported **4.41 s**; the first GI frame took **13.59 s**, including cold compilation.

The final frame counted 311,048 closest-hit queries, 391,533 shadow queries, 90,382 reference paths, 85,730 pair updates, and 52,482 visibility-cache hits. The center bucket held eight distinct positions: four primary reconstruction records and four secondary GI nodes. All had committed updates; only the primary records contributed to its image mean. A further 36-frame scripted movement completed with no errors or history-revision changes, with median wall time **575.0 ms**.

Files are under `.cache/captures/gi/`: `reference.png`, `reference.json`, `reference-motion.json`, and three motion PNGs. Atomic accumulation and concurrent candidate admission mean fixed inputs are not a promise of bitwise-identical GPU populations/images. Finite primary reconstruction and Monte Carlo noise remain visible.

After batching submissions and skipping impossible stationary Keep-first admissions, the same 64-frame capture has median wall time **99.2 ms**, final GPU span **92.7 ms**, and unchanged **440.7 MiB** allocation. Loading reported **3.19 s**, with **7.89 s** for the first GI frame; early frames still pay full-depth initialization for newly admitted secondary nodes. The final frame counted 90,384 reference paths, 85,728 pair updates, 222,791 closest-hit queries, 391,550 shadow queries, and **zero rejected candidates**. The previous final frame rejected 34,407 candidates. Thirty-six camera-motion frames completed without renderer errors or history-revision changes. Updated images/sidecars are under `.cache/captures/gi-batched/`.

A separate matched profile after 24 warmup frames measures three ordinary frames before/after these changes:

| Measurement                               | Before       | After        |
| ----------------------------------------- | ------------ | ------------ |
| Wall time, median                         | 557.9 ms     | 101.9 ms     |
| Queue submissions/frame                   | 181          | 10           |
| Sum of compute-pass GPU durations, median | 94.2 ms      | 73.7 ms      |
| Rejected secondary candidates/frame       | about 34,000 | 0            |
| Physical reference paths/frame            | about 89,000 | about 89,000 |

The renderer's GPU span crosses queue submissions and includes idle gaps; it is not the sum of active compute durations. Per-tile GPU pass boundaries remain, with several passes encoded per submission. Combining all tile dispatches inside a single GI pass regressed this profile and was reverted. Original measurements are `.cache/gi-cost-profile-before-batching.json`; updated measurements are `.cache/gi-cost-profile-after-batching.json`. These short, machine-specific profiles establish the measured improvement without changing the full-path residual estimator. Large city scenes retain conservative ray-job bounds.

A full-source Bistro exterior GI smoke capture also completed: **2,829,226 triangles**, 128×72, one layer, N=4, Keep first, four visibility neighbors, reference budget 1, and eight frames. Loading reported **90.21 s** and tracked GPU allocation was **2790.6 MiB**. The first frame took **24.88 s** including cold compilation; median wall time after the first two frames was **762.1 ms**, with a final GPU span of **686.2 ms**. The last frame recorded 9,115 reference paths, 7,521 pair updates, and 3,189 visibility-cache hits. No renderer error was reported. Output is `gi/bistro-exterior.{png,json}`. This deliberately small and short capture verifies large-scene compatibility; it is noisy and unsuitable for judging source texture/geometry quality or steady-state convergence.

The post-batching Bistro smoke run also completed without renderer errors at the same settings and allocation: **89.77 s** loading, **28.75 s** first frame, **791.4 ms** median after the first two frames, and **610.7 ms** final GPU span. Its final frame counted 9,115 reference paths, 7,520 pair updates, and **zero rejected candidates**. Output is `gi-batched/bistro-exterior.{png,json}`. These eight-frame city runs include pending secondary initialization and do not establish a steady-state speed improvement.

```powershell
$env:CAPTURE_OUTPUT='.cache/captures/gi'
$env:CAPTURE_WIDTH='320'
$env:CAPTURE_HEIGHT='180'
$env:CAPTURE_FRAMES='64'
$env:CAPTURE_SETTINGS='{"resolutionScale":1,"gi":{"bouncesDepth":4,"enabled":true,"progressive":false,"referencesPerPath":2},"gBuffer":{"layers":2,"samples":8,"policy":2}}'
npm run capture -- reference --motion
```

## Retained-sample history capture

The current reference capture uses 320×180, two depth layers, N=16, four surface iterations, one new path per frame, and the fixed seed 20250802. Forty rendered frames retained exactly 16 center-pixel records, born in frames 25–40, with distinct positions and normalization weight 1. The run used 198.1 MiB of tracked GPU allocations and had a warmed median wall-frame time of 12.0 ms. A subsequent 36-frame camera path completed without errors or history resets, with median wall-frame time 34.4 ms. Movement performs per-record visibility queries, so it is more expensive than the stationary path.

Files: `.cache/captures/reference.png`, `reference.json`, `reference-motion.json`, and `reference-motion-{000,017,035}.png`. The prior reference PNG/JSON were preserved as `reference-before-sample-history.*`. GPU tests, rather than these images alone, establish bit-for-bit record preservation through repeated camera/layer round trips.

A full-source Bistro exterior smoke capture also completed without errors: 2,829,226 unique triangles, 320×180, one layer, N=4, four rendered frames. Loading took 52.82 s, tracked GPU allocation was 2805.8 MiB, and the capture-reported warmed median wall-frame time was 2384.2 ms. Its center probe retained four distinct records from frames 1–4. Output is under `.cache/captures/sample-history/bistro-exterior.*`. This short, noisy capture verifies large-scene compatibility; the software traversal performance limitation remains.

## Reference appearance and baseline

The baseline and catalog timing tables below were recorded before the bounded individual-sample history change. They describe the earlier color-history renderer and are not current sample-history performance claims. See [sample-history.md](sample-history.md) for the current storage, policies, and validation model.

Representative frames were extracted from `research/chrome_cNkNWjSR9b_1754164912.mp4`, and the August 2025 history was inspected. The named reference preset retains the room composition, red wall, bright white surfaces, smooth yellow Suzanne, direct shadows, and independent emission/exposure. It does not restore the historical exposure/transport defects. Current transport retains its ray-visibility and temporal validation fixes; projection uses native `f32` math.

A read-only snapshot of the original checkout (`b4b94de`) was benchmarked at 640×360 for 32 frames. Its loading time was 2046 ms, tracked GPU allocations were 158.6 MiB, and warmed median wall-frame time was about 32 ms. Its old camera coordinates and shading/exposure behavior differ, so this is an allocation/workload baseline rather than a visually equivalent speed comparison. The final reference capture at the same resolution uses 51.4 MiB of tracked GPU allocations, has a warmed median wall-frame time of 17 ms (14.2 ms GPU span), and took 3634 ms to load with cold pipelines. It uses 64 samples. This expanded implementation loads more slowly in this check; the camera/shading/settings differ, so it is not a controlled speed comparison. The baseline script and JSON remain available under `scripts/benchmark-baseline.mjs` and `.cache/captures/baseline.json`.

GPU allocation totals count live renderer buffers/textures, including mips, rather than total process RAM or driver residency. Wall-frame times include submission/readback overhead and shader compilation in early frames. GPU timestamps span the active pass sequence; bounded submissions can include queue idle time between batches. Do not compare captures collected concurrently with asset preparation or another GPU test as isolated performance measurements.

## Source detail and large scenes

The old Emerald captures were 640×360 reduced previews. Their geometry was deliberately decimated to roughly 263,000 instanced triangles, prepared images were capped at 512 pixels, and the previous runtime texture budget reduced many images to 256 pixels. These captures are unsuitable for judging source detail.

The source profile now retains 9,996,068 instanced triangles for Emerald day/dusk (2,691,019 unique triangles for day), 2,829,226 for Bistro exterior, and 1,043,077 for Bistro interior. Prepared source images are capped at 2048 pixels. Runtime now retains prepared source detail in size-grouped arrays, without a texture-size control or application memory budget; Render → GPU memory reports actual allocations and device limits. Reduced previews remain explicitly selectable.

Large assets take substantial time and browser memory to parse into the current CPU scene representation. Large scene switches release the previous scene before loading another; a failed load restores the bundled scene. Rendering uploads shared meshes once and traces primary visibility directly, without a projected raster expansion. Large ray workloads use small tiles and queue fences to avoid the Windows GPU watchdog.

Preparation now checks PNG chunk integrity and verifies that image hashes survive the glTF round trip. Older prepared Emerald and Bistro files contained damaged image/JSON data. The static BVH cache is now a separate binary sidecar: Bistro’s JSON chunk fell from about 286 MiB to 1.6 MiB, with a 75 MiB BVH file. Checksums cover both prepared scene and acceleration downloads, and damaged data fails before upload. All 1,296 PNGs in the four prepared Bistro/Emerald source scenes were subsequently checked.

## Shared-node and grazing-layer regressions (2026-12-02)

The final browser run passed all **106 tests in 20 files**, including both new reprojection regressions and shared-node reduction. Type checking, production build, and formatting checks passed. The local full-suite log is `.cache/shared-gi-final-tests.log`.

Original-path GI now resolves equal exact positions on the same oriented instance/triangle to one node. A controlled GPU test merges three initial estimates (two identical camera references and a different lens reference in another pixel), checks their weighted mean, applies concurrent observations with one shared counter increment, and verifies that reprojection preserves the estimate and counter. Ordinary/GI inspection no longer returns observation identities. Layout fixtures check optional lens/reservoir columns, odd sizes, the node hash, eight-byte neighbor entries, and staging offsets.

A separate GI-disabled regression reproduces a deeper sloped surface entering an empty foreground bucket inside one mesh. The earlier curvature allowance used full candidate displacement, letting depth behind a grazing surface enlarge its own tolerance. The corrected check measures the footprint on the anchor tangent plane using the candidate's camera ray. The fixture fails before the correction and passes afterward, preserves the deeper layer, and refills the foreground with its correct material when sampling resumes. No extra visibility ray is required. Existing projection/lens and overlapping-layer fixtures also pass.

That is distinct from missing reprojection coverage. A second GI-disabled fixture places two visible objects inside one pixel footprint. After a small movement, the jittered anchor switches objects while the old point stays visible in that pixel. Approximate object matching wrongly discarded it. Empty buckets now retry their candidates with exact layer checks; the fixture preserves the original point/radiance and rejects the deeper layer, even at rendering probability zero. Populated buckets retain the fast approximate path. Strict stochastic rendering still governs fresh observations.

At 320×180, N=4, two layers, seed 20250802, eight fill frames and a translation of (0.08, 0.02, 0), the reference-room audit compared approximate gathering against exact visibility. The empty-bucket retry reduced empty primary pixels from 346 to 264. Of pixels that exact visibility could fill but approximate matching left empty, none remained empty after the retry. These counts are one deterministic view, not a guarantee of complete coverage under arbitrary motion; bounded searches, finite points, disocclusion, and genuine sampling gaps remain. Local audit output is `.cache/reprojection-coverage.json`.

## Practical limits

Noise decreases through progressive sampling; increased geometry/texture detail does not remove Monte Carlo noise. Animation clears history whenever geometry or lighting changes and converges after pausing. Reduce resolution or use the explicit preview profile for interactive playback; no fixed real-time target is assumed.

Supported glTF features and preparation approximations are documented in [assets.md](assets.md). Alpha blending is represented as cutouts, UV set 0 is supported, and specialized transmission/volume/unlit materials are outside this implementation. CPU deformation/refitting and uniform-size texture-array layers remain straightforward implementations with significant memory/performance costs. Three.js remains an assessment, without a runtime dependency.

## Recorded review captures

These fixed-camera review captures are available in `.cache/captures` with JSON sidecars. City captures use eight samples and retain visible Monte Carlo noise. Some city runs overlapped other validation or preparation work; their timings are observations rather than isolated comparisons. The source catalog additionally passed four-frame smoke checks at 320×180 with checksummed binary caches (`smoke-binary-results.json`), followed by corrected scan-view checks at 640×360.

| Scene           | Resolution | Samples | Load (s) | GPU allocations (MiB) | Median wall frame (ms) |
| --------------- | ---------- | ------- | -------- | --------------------- | ---------------------- |
| reference       | 640×360    | 64      | 3.63     | 51.4                  | 17.0                   |
| bistro-exterior | 1280×720   | 8       | 48.44    | 2875.0                | 33040.3                |
| emerald-day     | 1280×720   | 8       | 52.97    | 2489.4                | 37390.1                |
| emerald-dusk    | 1280×720   | 8       | 52.13    | 2511.0                | 26239.6                |
| sponza          | 1280×720   | 32      | 18.75    | 651.0                 | 465.7                  |

The supplied `catalog-emerald-day.png` and `catalog-emerald-dusk.png` paths now point to the 1280×720 source-geometry captures. Classic scan captures were replaced with upright, fully framed views. All 13 catalog entries loaded and rendered; rigid, skinned, morph, and Bistro clip playback were checked separately.
