# WebGPU ray tracing with Solid

A custom WebGPU path tracer with layered visibility, retained sample histories, retained-position reprojection, glTF scenes, CPU animation, and a compact Solid 1.x settings panel. The default reference room is based on the project's August 2025 recording. Research notes and recordings remain under `research/`.

## Run

Use Node 22 or later, npm, and a browser/GPU with WebGPU support. Missing capabilities are reported in the panel. GPU timestamps are optional.

```sh
npm ci
npm run dev
```

Open `http://localhost:3000/webgpu-raytracing/`. Click the canvas to capture the mouse; Escape or right-click releases it. Move with WASD/arrow keys, Space/Ctrl, and Shift for faster movement. Editing settings does not capture the mouse or move the camera.

The panel has Scene, Camera, Render, Memory, and Debug tabs. Native disclosures keep advanced controls compact. Section resets use the selected scene's defaults. Numeric edits commit on change/blur; BVH settings use an explicit Apply button. Pause animation to accumulate a stationary image. Lower resolution scale for expensive scenes or playback.

Camera-ray peels and base sample retention live in **Render → Multiview cache → Viewport observations and sample retention**. **Memory** shows allocation categories and usage against actual device limits. The renderer requests the high-performance adapter and its highest supported limits; manual texture/history budgets are removed. Total available VRAM is not exposed by WebGPU. [GPU memory reporting](docs/gpu-memory.md) explains the accounting. **Render → GI accumulation** contains Bounces and Samples per frame, including when shared GI is disabled. **Quality and sampling → Pixel rendering probability** independently decides which pixels trace or refine each frame. Skipped pixels still reproject retained samples; zero stops fresh lighting samples. Guided reconstruction traces visibility for pixels without samples and estimates their displayed color from compatible neighbors. Their raw sample history stays empty until sampling resumes.

**Render → Reconstruction** selects None, Box, Tent, Gaussian, Bilateral, À-trous, SVGF, or A-SVGF. The section shows parameters for the selected method, including spatial kernels, edge weights, variance, hole filling, wavelet passes, temporal history, and adaptive gradient probes. Reset reconstruction restores the scene defaults. Parameter edits reset reconstruction history while keeping traced samples. SVGF adds surface-checked temporal accumulation and variance-guided filtering; A-SVGF adapts history blending using sparse shading replay with matching random numbers, following [Schied et al. (2018)](https://www.momentsingraphics.de/HPG2018.html). For diffuse materials, Split diffuse irradiance separates material-demodulated direct lighting from a signed indirect residual. Direct lighting uses variance-guided filtering; indirect diffuse has independent geometry-only passes. Albedo and emission are restored before EMA and hole filling. The split uses a cached direct-light control variate; direct shadow queries are refreshed when retained geometry changes or GI receives new updates. These are full-resolution irradiance fields, not Q2RTX’s directional spherical-harmonic representation. A-SVGF defaults to one gradient probe per 3×3 tile, adding up to two reference paths per tile per frame. Filtering runs in linear HDR before exposure and tone mapping, independently for each depth layer. Pixel color EMA is a separate optional pass between denoising and hole filling. EMA samples expresses the smoothing span n, with rate 2 / (n + 1). More samples retain more history; 1 uses only the current color at full render probability. The base current-frame color weight is 2 / (n + 1) multiplied by pixel render probability. For example, 99 samples corresponds to rate 0.02. Existing settings retain the raw emaRate field for compatibility. Reproject EMA history follows camera movement and rejects mismatched surfaces. EMA during movement is available with or without reprojection. The unscaled choice uses the base rate with reprojection, or discards history without reprojection (rate 1 on any camera movement, including clearing missing pixels). Scale rate instead interpolates from the probability-scaled stationary rate to 1 as each surface moves across the screen; Movement for full replacement (px) sets the per-frame displacement that discards all history. Unknown geometry or invalid projections use rate 1 while moving. The scaled mode uses geometry anchors to measure displacement. With reprojection on, it blends reprojected, surface-validated history using the movement-adjusted rate; with reprojection off, it reads history at the same screen pixel. EMA resets on reconstruction resets, skips missing observations, and never accumulates spatially filled colors. The separate Fill unsampled pixels toggle runs a geometry-guided hole-filling pass after denoising. It also works with denoising set to None, preserves pixels with valid radiance, and is off by default. Infer geometry from immediate neighbors optionally replaces visibility rays with a consensus surface from the immediate 3×3 neighborhood. Object identity, normals, and plane depths must agree; missing or ambiguous support falls back to tracing. This is an approximation that can miss thin occluders. Hole-filling pass count, initial spacing, spacing multiplier, and kernel radius are independent controls. Switching filters preserves retained samples; raw linear captures and diagnostic views remain available. With denoising, pixel EMA, and hole filling all off, the original output is used without reconstruction allocations. Confidence comes from the source population: unchanged records do not add evidence, overlapping populations use their accumulated estimate once, and disjoint populations combine using weighted effective counts. GI confidence measures actual update evidence, not independent Monte Carlo samples. For fresh noisy-frame comparisons, choose Replace oldest retention and pixel rendering probability 1; Keep first freezes populated sample lists.

**Render → Stochastic bloom** adds diffraction from the camera’s aperture texture in linear HDR before exposure and tone mapping. Enable Reservoir PSF for bright-image importance sampling with spatial and temporal reservoir reuse across camera motion, or Aperture Pair for the Monte Carlo cosine estimator with optional variance reduction. Camera → Lens and focus accepts a custom aperture image shared with depth of field. Strength, diffraction scale, threshold, sample count, and temporal history are adjustable. Bloom preserves traced samples and leaves raw captures and diagnostics independent. [Stochastic bloom](docs/stochastic-bloom.md) describes the estimators, normalization, history, and costs.

**Render → Motion blur** samples actual shutter-time camera poses, animated transforms, skinning/morph deformation, visibility, and lighting with fresh finite-depth paths at the configured bounce count. The effect defaults off; **Sample true motion blur** defaults on when enabled. Set True shutter samples (1–16) and Shutter frame rate; 180° at 60 fps exposes 1/120 second centered on the timeline pose. Animation is evaluated across the exposure even while timeline playback is paused. Manual camera motion extrapolates the last two poses; animated cameras use the clip evaluator. Geometry, lights, and camera poses return to the center after sampling. More true samples cost additional path traces and animation/BVH updates.

The motion-vector approximation is a control variate: `beta * proxyMean + mean(true(t) - beta * proxy(t))`. Uniform continuous shutter times are stratified independently of path RNG. The proxy is constant within equal temporal bins, so the mean of all Control variate taps is its exact integral. Missing geometry, rejected depth connections, and offscreen taps use the center color in both terms. Signed residuals are retained until display; radius, depth threshold, and tap count affect variance rather than the expected true exposure. Control variate strength 0 gives ordinary shutter sampling; disable true sampling for the inexpensive approximate preview. Bloom processes the resulting HDR exposure before exposure/tone mapping. Traced sample history and raw center-frame linear captures remain independent of the effect.

**Render → Sample transport (experimental)** adds score-guided, deterministic, and Metropolis sample movement, transported lighting predictions, residual verification, and shared diffuse GI. Start at half resolution: its richer records use more memory. [Sample transport](docs/sample-transport.md) explains update rules, correctness modes, retained-layer versus full-scene targets, diagnostics, and limitations.

The separate **GI accumulation** disclosure works with movement Off on the original path tracer. Progressive cached gathering propagates indirect lighting across frames even at one bounce; disable it for independent finite-depth path references and pair preconditioning. Both modes retain a bounded visibility cache, intermediate-hit admission, and per-point step schedules. [GI accumulation](docs/gi-accumulation.md) describes controls, sampling, memory, and reconstruction/convergence limits.

**Coherent GI rays** improves traversal by sharing randomized directions among nearby pixels. Large scene presets enable it; the reference room uses independent directions to avoid structured noise. It changes sampling correlation, preserves per-pixel PDFs and history, and can be toggled in the GI section. [GI performance](docs/gi-performance.md) documents matched benchmarks and remaining costs.

The small reference scene is bundled. To add downloaded scenes:

```sh
npm run assets:fetch -- all
npm run assets:prepare -- all
```

This reuses the existing Bistro and Emerald archives when present. Preparation can take several minutes and substantial disk space. See [scene preparation, sources, and deployment](docs/assets.md) for individual IDs, pinned tools, attribution, source/preview profiles, prepared texture resolution, and the Windows DDS conversion requirement. Source geometry is the default; select Reduced preview explicitly for a smaller scene. Material textures are grouped by size and retain prepared source detail within device limits.

## Checks and captures

```sh
npm run fmt
npm run fmt:check
npm run typecheck
npm run build
npm run test -- --run
npm run verify:app
npm run benchmark:gi
npm run assets:verify -- reference sponza fox
npm run capture -- reference
npm run capture -- reference --motion
```

Tests use Playwright with installed Google Chrome in headless mode. Install Chrome if needed with `npx playwright install chrome`. `CHROME_CHANNEL` can select another installed Playwright browser channel. GPU tests require a usable WebGPU adapter; a browser launch alone does not establish GPU support. `npm run test:unit` runs the logic/UI subset without GPU initialization. `verify:app` checks the actual panel at desktop/narrow sizes and playback of all three animated examples; prepare those assets first.

Captures use a fixed resolution, camera, seed, and rendered frame count. Retained capacity N is independent of frame count and is set through `CAPTURE_SETTINGS` or the UI. `--motion` additionally captures scripted camera movement. Set `CAPTURE_WIDTH`, `CAPTURE_HEIGHT`, `CAPTURE_FRAMES`, `CAPTURE_OUTPUT`, `CAPTURE_PROFILE` (`full` or `preview`), `CAPTURE_SETTINGS` (a settings JSON object), or `RENDERER_URL` to override the defaults. Captures start an isolated development server automatically. Results, timings, and images are written under `.cache/captures`. [Validation notes](docs/validation.md) describe the checks, available GPU, measurements, and remaining approximations.

Captures use full pixel coverage unless `CAPTURE_SETTINGS.pixelRenderProbability` explicitly overrides it, independently of interactive startup preferences.

Render → Quality and sampling selects prepared FAST/importance-sampled FAST, STBN, stratified, scrambled Sobol, Roberts R-sequences, or white-noise sampling. [Sampling](docs/sampling.md) describes domains, reproducible epochs, asset preparation, memory, and the coherent-GI comparison commands. Patterns are prepared offline; there is no runtime noise optimizer. `npm run sampling:verify` checks the bundled packs.

Prettier is configured for source, tests, scripts, and docs. The recommended VS Code extension and format-on-save settings are checked in under `.vscode/`. Generated/downloaded assets, recordings, and research notes are excluded from bulk formatting. Use npm and `package-lock.json` for dependency changes.

## Code map

| Location                   | Responsibility                                                                                                    |
| -------------------------- | ----------------------------------------------------------------------------------------------------------------- |
| `src/index.tsx`            | Solid mount/cleanup, one animation loop, scene selection                                                          |
| `src/UI.tsx`, `src/ui.css` | Accessible tabs/disclosures and small native field helpers                                                        |
| `src/store.ts`             | Typed editable settings, validation/invalidation, separate runtime state and camera math                          |
| `src/render.ts`            | Renderer lifecycle, pass setup, readable frame orchestration, atomic scene replacement                            |
| `src/geometryMaps.ts`      | Shared native primary/auxiliary depth peeling, cached render bundles and geometry-map ownership                   |
| `src/gpu.ts`               | Device creation, tracked resource ownership, bindings/pipeline helpers, timestamps                                |
| `src/scene/`               | Catalog, reference preset, independent glTF loading, texture uploads, CPU deformation, mesh/instance acceleration |
| `src/multiview/`           | Six-view coordinate mapping, conservative fragments, sparse tiles, retention, paged allocation and diagnostics    |
| `src/shaders/`             | WGSL functions for materials, lighting, traversal, sample retention, reprojection, and reconstruction             |
| `scripts/`                 | Reproducible acquisition/conversion, asset serving, captures, end-to-end verification                             |
| `tests/`                   | GPU fixtures, independent references, animation/settings/UI checks                                                |
| `research/`                | Preserved experiments, notes, and reference recordings                                                            |

## Lifecycle and frame flow

```ts
const renderer = await createRenderer(canvas);
await renderer.loadScene(scene);
renderer.setSettings({
  exposure: 1,
  camera: { fov: Math.PI / 2 },
  gi: { bouncesDepth: 4, samplesPerBounce: 1 },
  pixelRenderProbability: 1,
});
renderer.resize();
await renderer.renderFrame(time);
await renderer.dispose();
```

Device creation and DOM access happen explicitly during application startup, not during module imports. A renderer owns its GPU allocations; each scene owns its upload layout, resources, and reactive scope. Replacement, resize, and disposal destroy obsolete allocations. Rendering and scene mutations are serialized so an in-flight readback is not destroyed by a switch.

Each frame evaluates animation, updates affected geometry/normals and bounds, gathers retained sample records, traces fresh paths, and reconstructs color before tone mapping/presentation. The default diffuse route uses the six-view cache described below. Disable it to compare the original single-view gather, whose additional per-sample visibility checks remain optional. The experimental transport route retains its original history path. [Sample history](docs/sample-history.md) documents configurable per-pixel/layer capacity, oldest/first/reservoir retention policies, variance diagnostics, and memory costs. Diffuse shading is the default for cross-view reuse; metallic/roughness shading remains available with history resets on movement. Display-only changes preserve records; geometry and lighting changes clear incompatible radiance. Camera movement and cache layout changes preserve the sampling clock and migrate representable cache points.

The ordinary pinhole perspective path builds primary geometry maps with native raster depth peeling, including backfaces and alpha cutouts. Rescue planes share that raster implementation. Cached maps provide geometric anchors; exact jittered lighting observations and per-sample presentation visibility still use ray tracing. Lens/custom-projection, GI and separate six-view/transport paths keep their existing geometry-query fallback. See [primary raster geometry and disocclusion](docs/sample-history.md#primary-raster-geometry-and-disocclusion).

Diffuse sample reprojection supports perspective, orthographic, fisheye, and Panini cameras, including aperture sampling. Lens records retain their original aperture coordinates. Projection uses native WGSL `f32` vectors and matrices. Camera settings are grouped under `camera`; path depth and samples per frame are `gi.bouncesDepth` and `gi.samplesPerBounce`. Older flat capture JSON is migrated at the settings boundary. Changing samples per frame or pixel rendering probability preserves history. The multiview cache reprojects stored positions through the current projection and retained aperture coordinates; the original renderer clears incompatible history when projection/lens settings change. The separate transport experiment retains its pinhole perspective/orthographic restriction.

Mesh BLAS data is shared by instances and static topology is cached in a separate, checksummed binary sidecar during preparation. Scene downloads are checked against prepared-file hashes. Instance transforms carry world/inverse matrices; local ray directions keep their original length so intersection distances remain world-space distances. Animation refits stable mesh/TLAS topology instead of rebuilding static geometry.

Lighting stays linear until display. Base-color/emissive images are decoded from sRGB; normal and metallic/roughness images remain data textures. GGX metallic/roughness, punctual lights, environment/emissive sampling, cutouts, and double-sided materials are supported. Reference materials remain diffuse. Emission has its own physical multiplier and is independent of exposure.

## Extending settings or rendering

Add editable values to `RendererSettings`/defaults and numeric validation in `store.ts`, then classify the effect: display, controls, history, resource recreation, or acceleration rebuild. Add the control to its existing UI category and scene-default reset keys. Keep counters, timings, camera input, loading state, and derived matrices in runtime state. Confirm the setting changes actual renderer behavior and add a focused regression when correctness warrants one.

Put scene conversion and animation in `src/scene`, reusable shader logic in `src/shaders`, and pass ordering in `render.ts`. Type checking also rejects unused imports, locals, and parameters. Tests that need CPU reference algorithms keep them under `tests/support` rather than application code.

## Three.js investigation

[The migration assessment](docs/threejs-assessment.md) compares asset/animation reuse, hybrid rendering, and full `WebGPURenderer` adoption. It maps the current passes/resources and Solid lifecycle, including the required node/TSL shader adaptation. Three.js remains investigation-only in this implementation.

[The local Mogwai/Falcor comparison](docs/mogwai-comparison.md) records native city-scene measurements and explains hardware tracing, software BVH traversal, submission scheduling, and sampling differences.

[The Node desktop assessment](docs/native-desktop-assessment.md) covers direct native windows without Electron, the historical Node/Dawn RT example, native WGSL ray queries, Slang/DXR, and a Falcor backend. It separates native rendering from hosting the Solid settings UI. `npm run native:probe` optionally checks native DXR support through a Node addon on Windows; its C++ build prerequisites are separate from the browser application.

Original related work: [gnikoloff/webgpu-raytracer](https://github.com/gnikoloff/webgpu-raytracer).

## Six-view scene cache

The diffuse renderer retains finite surface observations in six exclusive camera-relative angular domains. Each has XY, XZ± and YZ± planes. Auxiliary rays only discover geometry, with the same BVH and alpha-cutout rules as ordinary tracing. Viewport camera rays, configured camera peels and existing GI walks supply all lighting observations. GI observations can populate offscreen cache regions; secondary views never launch their own lighting paths.

Each retained point has one storage bucket. Geometry fragments have conservative depth intervals over transformed cells; separated surfaces cannot be combined to make room. Layer zero has dense addressing, deeper layers use 8×8 occupancy masks and compact cell records, and payloads are allocated from occupied-record pools. The viewport and GI use transient dense worksets. Two pages per cache pool respect device buffer limits; allocations and replacements are staged between frames. A recoverable layout failure keeps the previous usable cache. The shared route requires 16 storage bindings per compute stage and reports a fallback explanation on smaller devices.

Retained observations have a reprojection grace capacity of **2N** per cell by
default. Fresh observations cannot grow a cell beyond its nominal N; replacement
policies can refresh a full or overfull cell without increasing its count. Set
the reprojection capacity multiplier to 1 for the strict-cap comparison. Grace
payloads allocate on demand and may increase memory and processing cost. Geometry
and layer-separation rules still apply to every observation.

Final assembly uses count/scan/scatter/gather worklists and exact point projections into half-open viewport pixels. It checks visibility along each retained point’s actual display-camera ray; a cache layer is not a visible camera layer. Fragment footprints do not spread radiance into neighbors. With coarse cache grids, Keep first, or zero rendering probability, persistent holes are possible and are left empty. Existing optional reconstruction filters remain a separate display operation.

Viewport classification rejects clipped points before reading radiance or GI
state and shares each finite point's exact visibility result across gather and
composition. Resolved layout descriptors are reused until configuration changes;
geometry discovery updates descriptors without rebuilding or repacking samples.
Sample migration still runs when the camera-relative bins change.

**Render → Multiview cache** holds nested view disclosures and plane rows. New view-layout edits require **Apply cache layout**. The existing camera-ray peel count is independent of each plane’s cache layers. Base N defaults to **1**; per-view capacity 0 inherits it. The default depth axis is D=128, limited to the shorter viewport dimension; b=4 world units. Back axes use half the forward resolution, and side XY buffers are square at one quarter of the shorter viewport dimension. Depth layers scale resolution, capacity and initial occupancy reservations by 0.5 per layer. Occupancy estimates grow when exceeded; capacities and layer counts are hard limits. Debug offers view/plane/layer radiance and depth previews, and the panel reports occupancy, retained counts, rejection reasons and allocation by layer. Scene switches preserve the chosen controls and disclosures.

The transformed-cell normal metric is the default. World-ray alignment is available for comparison. Both try XY when accepted, then ranked finite auxiliary projections, with a best-finite fallback. Cached GI state is shared by exact position, triangle and oriented side; neighbor references are remapped when records move. The viewport working set schedules updates independently of cache capacity, cycling among retained points so larger per-view caches can fill and continue learning. PBR and sample transport use their existing renderer and report that the shared cache is inactive.

This first implementation keeps sparse allocation and retention management on the CPU, with compact GPU readbacks. Visibility, exact-pixel worklists, lighting and GI evaluation remain on the GPU. CPU migration and rebuilding currently dominate frame time in the reference benchmark, especially during movement. It is a correctness implementation, not a performance replacement for the original route.

Run the reproducible comparison with:

```sh
npm run benchmark:multiview
```

It writes stationary/moving PNGs, fixed-frame and warmed wall-time comparisons for both normal metrics and the original renderer, GPU identification, per-layer occupancy, persistent empty-pixel counts and memory reports to `.cache/multiview`. Set `BENCH_FRAMES`, `BENCH_MOVING`, `BENCH_WALL_MS`, `BENCH_POLICY` (0 Replace oldest, 2 Keep first), or `BENCH_OUTPUT` to customize it. First-frame times include shader compilation and should be interpreted separately from warmed measurements. End-to-end wall time includes CPU migration and readbacks; the frame GPU interval excludes geometry preparation. The existing pass profiler can include cache passes with `BENCH_MULTIVIEW=1`; its default remains the original single-view renderer.

Run `npm run profile:renderer` for separate CPU sampling, per-pass GPU timestamps,
and nested cache wall-time scopes. See [profiling workloads and interpretation](docs/profiling.md).
Detailed per-layer cache statistics are opt-in under Debug → Diagnostic views.

The [renderer issue register](docs/renderer-issues.md) tracks confirmed defects,
reported problems, dependencies and validation. `npm run benchmark:renderer`
runs the fixed three-browser forward-five-plane acceptance workload and reports
failed performance/readback gates explicitly.
