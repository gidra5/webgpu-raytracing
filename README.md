# WebGPU ray tracing with Solid

A WebGPU path tracer with a Solid settings panel. The interactive renderer learns directional RGB radiance on surfaces, reuses it across frames and checks the resulting image with independent paths. Start with the [current architecture](docs/architecture.md), [transport equations](docs/gaussian-patches.md) or [current performance and accuracy experiments](docs/transport-optimization.md).

## Run

Use Node 22 or later, npm, and a browser/GPU with WebGPU support. Missing capabilities are reported in the panel. GPU timestamps are optional.

```sh
npm ci
npm run dev
```

Open `http://localhost:3000/webgpu-raytracing/`. Click the canvas to capture the mouse; Escape or right-click releases it. Move with WASD/arrow keys, Space/Ctrl, and Shift for faster movement. Editing settings does not capture the mouse or move the camera.

The application normally loads scenes and renders in a dedicated worker using an OffscreenCanvas. Solid and input handling stay on the UI thread. The worker owns parsing, acceleration preparation, texture upload, CPU animation, GPU resources and its frame loop. It accepts the newest input at frame boundaries; stale camera updates do not accumulate. Status updates are throttled, and large scene data stays in the worker. Scene replacement still pauses rendering while the UI remains interactive. This does not reduce the GPU cost of tracing or cache processing.

Cold cache shaders compile asynchronously before use, with progress in the panel header. This can still take tens of seconds on the available GPU, especially for presentation. Changing shader configuration may require preparation again. The first frame no longer submits all those cold cache kernels for synchronous native compilation together.

**Debug → Measurements → Renderer execution** shows the active thread. `?main-thread=1` selects the direct renderer for comparison or browsers without worker support. Development capture/profiling URLs keep the direct backend by default so existing GPU tools can inspect resources; add `&worker` to `?capture&manual=1` to exercise the worker proxy instead. The canvas must be reloaded when switching execution modes.

The panel has Scene, Camera, Render, Memory, and Debug tabs. Native disclosures keep advanced controls compact. Switching scenes keeps your renderer settings, including surface normals, GI, sampling, resolution, depth layers, budgets and reconstruction. Each scene supplies its camera pose, field of view, movement speed, focus distance, environment, sun and exposure. **Scene → Reset all settings** restores the shared renderer defaults and the current scene’s lighting and camera. Section resets use the same defaults for their own controls. Numeric edits commit on change/blur; BVH settings use an explicit Apply button. Pause animation to accumulate a stationary image. Lower resolution scale for expensive scenes or playback.

**Render → Sampling → Mesh light sampling** selects area-light next-event estimation, a mixture of area and BRDF proposals, or resampled area lighting with multiple importance sampling. **Visibility RR** can skip a fraction of shadow rays using signed corrections. Legacy captures that requested analytic diffuse lighting or ratio shadows load with traced lighting.

The renderer uses the authored materials, including diffuse surfaces, metals and glass. Choose normals under **Scene → Surface shading**. The renderer starts paused by default. Use the header button to start or pause rendering. Pausing keeps GPU allocations resident.

Under **Render → Reprojection**, choose the number of depth layers and the own, neighbor and grace capacities of each cell. Adaptive cells fill available slots and then refine compatible Gaussian patches. Keep first, Replace oldest and Uniform reservoir apply only to ordinary viewport history. The [Memory tab](docs/gpu-memory.md) reports tracked allocations and device limits. WebGPU cannot report total free VRAM.

**Render → Reconstruction** filters the displayed surface in linear HDR. Options include spatial filters, SVGF, A-SVGF and gradient-domain reconstruction. Pixel EMA and hole filling affect the displayed estimate and do not create cache observations. Inspect stored samples separately using the cache-layer debug view. See [gradient-domain presentation](docs/gaussian-patches.md#gradient-domain-presentation).

**Camera → Stochastic bloom** adds diffraction from the camera’s aperture texture in linear HDR before exposure and tone mapping. Enable Reservoir PSF for bright-image importance sampling with spatial and temporal reservoir reuse across camera motion, or Aperture Pair for the Monte Carlo cosine estimator with optional variance reduction. Camera → Lens and focus accepts a custom aperture image shared with depth of field. Strength, diffraction scale, threshold, sample count, and temporal history are adjustable. Bloom preserves traced samples and leaves raw captures and diagnostics independent. [Stochastic bloom](docs/stochastic-bloom.md) describes the estimators, normalization, history, and costs.

**Camera → Motion blur** samples actual shutter-time camera poses, animated transforms, skinning/morph deformation, visibility, and lighting with fresh finite-depth paths at the configured bounce count. Both motion blur and **Sample true motion blur** start enabled. With automatic budgeting, image residuals and control variate strength 1, stationary exposures can reuse the center image. Set True shutter samples (1–16) and Shutter frame rate; 180° at 60 fps exposes 1/120 second centered on the timeline pose. Animation is evaluated across the exposure even while timeline playback is paused. Manual camera motion extrapolates the last two poses; animated cameras use the clip evaluator. Geometry, lights, and camera poses return to the center after sampling. More true samples cost additional path traces and animation/BVH updates.

True shutter sampling keeps the adaptive perspective cache active. Individual pixels sample shutter time independently within strata. Animation uses interpolated snapshots, with shared poses as a fallback when the snapshot exceeds the storage binding limit. See [camera sampling](docs/gaussian-patches.md#camera-sampling).

The motion-vector approximation uses the control variate `beta * proxyMean + mean(true(t) - beta * proxy(t))`. Uniform continuous shutter times are stratified independently of path RNG. The proxy is constant within equal temporal bins, so the mean of all Control variate taps is its exact integral. Missing geometry, rejected depth connections, and offscreen taps use the center color in both terms. Signed residuals are retained until display; radius, depth threshold, and tap count affect variance rather than the expected true exposure. Control variate strength 0 gives ordinary shutter sampling; disable true sampling for the inexpensive approximate preview. Bloom processes the resulting HDR exposure before exposure/tone mapping. Traced sample history and raw center-frame linear captures remain independent of the effect.

**Render → GI accumulation** controls adaptive updates. Shared indirect lighting is enabled by default. With **Bounces** set to 1, a job traces to the next lighting surface and can reuse its cached indirect light. Gaussian patches merge observations by evidence and throughput weight. **Residual error EMA rate** controls error tracking. See [GI accumulation](docs/gi-accumulation.md) and [Gaussian transport](docs/gaussian-patches.md).

The app starts with one bounce and two cache layers. **Coherent GI rays** starts on and correlates nearby directions for traversal while preserving per-pixel PDFs. **Render → Performance budget** sets ray jobs, residual sampling and storage limits. **Render → Path connections** configures grouping and retention. Connections start at 0% of jobs. Shared GI remains active.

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
npm run assets:verify -- taubench-fps taubench-vr --animate
npm run capture -- reference
npm run capture -- reference --motion
```

Tests use Playwright with installed Google Chrome in headless mode. Install Chrome if needed with `npx playwright install chrome`. `CHROME_CHANNEL` can select another installed Playwright browser channel. GPU tests require a usable WebGPU adapter; a browser launch alone does not establish GPU support. `npm run test:unit` runs the logic/UI subset without GPU initialization. `verify:app` checks the actual panel at desktop/narrow sizes and playback of all three animated examples; prepare those assets first.

Captures use a fixed resolution, camera, seed, and rendered frame count. Retained capacity N is independent of frame count and is set through `CAPTURE_SETTINGS` or the UI. `--motion` additionally captures scripted camera movement. Set `CAPTURE_WIDTH`, `CAPTURE_HEIGHT`, `CAPTURE_FRAMES`, `CAPTURE_OUTPUT`, `CAPTURE_PROFILE` (`full` or `preview`), `CAPTURE_SETTINGS` (a settings JSON object), or `RENDERER_URL` to override the defaults. Captures start an isolated development server automatically. Results, timings, and images are written under `.cache/captures`. [Validation notes](docs/validation.md) describe the checks, available GPU, measurements, and remaining approximations.

Captures use the compatibility renderer with full pixel coverage unless `CAPTURE_SETTINGS.pixelRenderProbability` explicitly overrides it, independently of interactive startup preferences. Set `CAPTURE_SETTINGS.rayBudget.enabled` to `true` to capture the adaptive scheduler instead.

Render → Sampling selects prepared FAST/importance-sampled FAST, STBN, stratified, scrambled Sobol, Roberts R-sequences, or white-noise sampling. [Sampling](docs/sampling.md) describes domains, reproducible epochs, asset preparation, memory, and the coherent-GI comparison commands. Patterns are prepared offline; there is no runtime noise optimizer. `npm run sampling:verify` checks the bundled packs.

Prettier is configured for source, tests, scripts, and docs. The recommended VS Code extension and format-on-save settings are checked in under `.vscode/`. Generated/downloaded assets, recordings, and research notes are excluded from bulk formatting. Use npm and `package-lock.json` for dependency changes.

## Code map

| Location                   | Responsibility                                                                                                    |
| -------------------------- | ----------------------------------------------------------------------------------------------------------------- |
| `src/index.tsx`            | Solid mount/cleanup, independent UI/input loop and scene selection                                                |
| `src/renderer/`            | Worker ownership, typed messages, bounded input updates and runtime reporting                                     |
| `src/renderSurface.ts`     | DOM/offscreen canvas sizing with an explicit CSS viewport and pixel ratio                                         |
| `src/UI.tsx`, `src/ui.css` | Accessible tabs/disclosures and small native field helpers                                                        |
| `src/store.ts`             | Typed editable settings, validation/invalidation, separate runtime state and camera math                          |
| `src/render.ts`            | Renderer lifecycle, pass setup, readable frame orchestration, atomic scene replacement                            |
| `src/geometryMaps.ts`      | Primary and auxiliary geometry maps with [shared fragment collection](src/geometryRaster.ts)                   |
| `src/gpu.ts`               | Device creation, tracked resource ownership, bindings/pipeline helpers, timestamps                                |
| `src/scene/`               | Catalog, reference preset, independent glTF loading, texture uploads, CPU deformation, mesh/instance acceleration |
| `src/multiview/`           | Secondary-view layout, coordinate mapping, settings and inspection types                                          |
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
  gi: { bouncesDepth: 4 },
  pixelRenderProbability: 1,
});
renderer.resize();
await renderer.renderFrame(time);
await renderer.dispose();
```

Device creation and DOM access happen explicitly during application startup, not during module imports. A renderer owns its GPU allocations; each scene owns its upload layout, resources, and reactive scope. Replacement, resize, and disposal destroy obsolete allocations. Rendering and scene mutations are serialized so an in-flight readback is not destroyed by a switch.

The [frame walkthrough](docs/architecture.md#frame-order) follows the GPU stages from scene updates through presentation and image correction. [Sample history](docs/sample-history.md) also contains historical layouts and measurements.

The ordinary pinhole perspective path collects primary and rescue-plane fragments together across depth layers, including backfaces and alpha cutouts. Hardware selects the front surface and compute resolves deeper layers from a [bounded fragment stack](docs/adaptive-depth-binning.md). Cached maps provide geometric anchors; exact jittered lighting observations and per-sample presentation visibility still use ray tracing. The depth maps use a pinhole approximation for aperture sampling. See [primary raster geometry and disocclusion](docs/sample-history.md#primary-raster-geometry-and-disocclusion).

The adaptive cache reprojects perspective cameras, including aperture sampling. Orthographic, fisheye and Panini cameras use viewport history. With an aperture, each patch samples one lens position per frame and reuses it for projection and visibility. Projection uses native WGSL `f32` vectors and matrices. Camera settings are grouped under `camera`. Path depth is `gi.bouncesDepth`. Shared GI requires an active ray budget, reprojection and a perspective camera. Secondary views and planes are optional. Image residual probes default to 2% with six reference bounces, independent of the GI bounce count. Other camera modes retain ordinary tracing.

Mesh BLAS data is shared by instances and static topology is cached in a separate, checksummed binary sidecar during preparation. Scene downloads are checked against prepared-file hashes. Instance transforms carry world/inverse matrices; local ray directions keep their original length so intersection distances remain world-space distances. Animation refits stable mesh/TLAS topology instead of rebuilding static geometry.

Lighting stays linear until display. Base-color/emissive images are decoded from sRGB; normal and metallic/roughness images remain data textures. GGX metallic/roughness, punctual lights, environment/emissive sampling, cutouts, and double-sided materials are supported. The Reference room combines diffuse walls, mirrors, metals and dielectrics. Emission has its own physical multiplier and is independent of exposure.

For [reflection and refraction stress tests](docs/convergence/README.md#optical-stress-tests), open **Reference room → Scene → Camera preset** and choose **Caustics · Glass sphere**, **Caustics · Curved mirror** or **Kaleidoscope · Mirrors and glass**. Each chamber is also available separately in the scene picker without downloading assets.

## Extending settings or rendering

Add editable values to `RendererSettings`/defaults and numeric validation in `store.ts`, then classify the effect: display, controls, history, resource recreation, or acceleration rebuild. Add the control to its UI category and section reset keys. Keep scene overrides limited to lighting and camera values. Keep counters, timings, camera input, loading state, and derived matrices in runtime state. Confirm the setting changes actual renderer behavior and add a focused regression when correctness warrants one.

Numeric lighting controls use `lightingParameters.ts`: visibility-check probability, sun direction/intensity, environment intensity, normals mode, ordinary path bounce count and exposure update uniforms. Their existing history invalidation still applies. GI bounce changes remain specialized because they change private path-record layouts. Structural choices can require first-use compilation. Compute modules retain only each entry point's transitive declarations and used bindings; explicit dynamic-buffer layouts are preserved for dispatch offsets. Device-local LRU caches retain up to 96 compute and 24 render variants, with fresh resource bindings on reuse and shared in-flight compute compilation. Browser/driver shader caching can also accelerate revisiting configurations, independently of these application caches.

Put scene conversion and animation in `src/scene`, reusable shader logic in `src/shaders`, and pass ordering in `render.ts`. Type checking also rejects unused imports, locals, and parameters. Tests that need CPU reference algorithms keep them under `tests/support` rather than application code.

## Three.js investigation

[The migration assessment](docs/threejs-assessment.md) compares asset/animation reuse, hybrid rendering, and full `WebGPURenderer` adoption. It maps the current passes/resources and Solid lifecycle, including the required node/TSL shader adaptation. Three.js remains investigation-only in this implementation.

[The local Mogwai/Falcor comparison](docs/mogwai-comparison.md) records native city-scene measurements and explains hardware tracing, software BVH traversal, submission scheduling, and sampling differences.

[The Node desktop assessment](docs/native-desktop-assessment.md) covers direct native windows without Electron, the historical Node/Dawn RT example, native WGSL ray queries, Slang/DXR, and a Falcor backend. It separates native rendering from hosting the Solid settings UI. `npm run native:probe` optionally checks native DXR support through a Node addon on Windows; its C++ build prerequisites are separate from the browser application.

Original related work: [gnikoloff/webgpu-raytracer](https://github.com/gnikoloff/webgpu-raytracer).

## Secondary-view scene cache

The Gaussian cache uses [adaptive ray scheduling](docs/ray-scheduling.md). **Render → Performance budget → Ray jobs** sets the number of sampling/GI jobs dispatched per frame, either per internal pixel or as a fixed count. Each selected cache-point update finishes within one GPU invocation; no unfinished paths persist. GPU hierarchies prioritize coverage, GI refinement and discovery. The default fixed budget is 65,536 jobs. Enabling automatic balancing lets the controller reduce dispatch sizes to meet the time and memory targets. Geometry and cache maintenance remain outside that lighting budget.

Enable **Secondary views** under **Render → Reprojection** to retain observations in Back, Right, Left, Up and Down camera-relative directions. **Secondary rescue planes** independently adds XZ± and YZ± planes to each enabled direction. Rasterization and compute generate the geometry layers. Viewport camera rays and GI continuations supply lighting observations. Secondary projections support perspective rendering with GI enabled or disabled. Other modes use their existing viewport renderer.

With GI enabled, primary and secondary bounce observations can be retained in every enabled view and plane. GI lookups, neighbor proposals and updates use that shared population. Evolved radiance and update counts travel with each surviving point during reprojection.

Every point owns one cache cell. Cells keep separate own, neighbor and inherited-only grace groups. Layer zero uses dense addressing; deeper layers use sparse occupancy and allocated records. Migration, admission, retention and presentation run on the GPU. The former CPU-managed multiview backend and experimental GPU builders have been removed.

**Render → Reprojection → Secondary view layout** configures enabled directions, relative or absolute base resolutions, and layers per additional view. Forward keeps the viewport and rescue-plane settings. Default D is 128, limited to the shorter viewport dimension; Back uses half the primary axes, and sides use quarter-resolution square XY grids. All directions share the quotas under Reprojection. Layout changes require **Apply cache layout**.

Adaptive presentation projects points into pixel lists and checks visibility as it gathers each pixel. Storage overlap does not spread colors into neighboring display pixels. Finite capacities, coarse grids and limited layers can discard samples; with rendering probability zero, genuine empty pixels stay empty. Debug's cache preview reads retained observations on demand. See [sample storage and frame flow](docs/sample-history.md).

Run `npm run benchmark:multiview` to compare primary-only history, Forward rescue planes and secondary views. It writes captures, frame measurements and memory reports to `.cache/multiview`. Controls include `BENCH_FRAMES`, `BENCH_MOVING`, `BENCH_WALL_MS`, `BENCH_POLICY` and `BENCH_OUTPUT`. First-frame measurements include shader compilation.

Run `npm run profile:renderer` for CPU sampling, GPU pass timestamps and wall-time scopes; see [profiling](docs/profiling.md). [Earlier measurements and the issue register](docs/renderer-issues.md) retain the history of the removed backend.
