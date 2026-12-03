# WebGPU ray tracing with Solid

A custom WebGPU path tracer with layered visibility, retained sample histories, retained-position reprojection, glTF scenes, CPU animation, and a compact Solid 1.x settings panel. The default reference room is based on the project's August 2025 recording. Research notes and recordings remain under `research/`.

## Run

Use Node 22 or later, npm, and a browser/GPU with WebGPU support. Missing capabilities are reported in the panel. GPU timestamps are optional.

```sh
npm ci
npm run dev
```

Open `http://localhost:3000/webgpu-raytracing/`. Click the canvas to capture the mouse; Escape or right-click releases it. Move with WASD/arrow keys, Space/Ctrl, and Shift for faster movement. Editing settings does not capture the mouse or move the camera.

The panel has Scene, Camera, Render, and Debug tabs. Native disclosures keep advanced controls compact. Section resets use the selected scene's defaults. Numeric edits commit on change/blur; BVH settings use an explicit Apply button. Pause animation to accumulate a stationary image. Lower resolution scale for expensive scenes or playback.

All G-buffer allocation settings live in **Render → Sample history**. **Render → GPU memory** shows allocation categories and usage against actual device limits. The renderer requests the high-performance adapter and its highest supported limits; manual texture/history budgets are removed. Total available VRAM is not exposed by WebGPU. [GPU memory reporting](docs/gpu-memory.md) explains the accounting. **Render → GI accumulation** contains Bounces and Samples per frame, including when shared GI is disabled. **Quality and sampling → Pixel rendering probability** independently decides which pixels trace or refine each frame. Skipped pixels still reproject retained samples; zero stops fresh lighting samples. Guided reconstruction traces visibility for pixels without samples and estimates their displayed color from compatible neighbors. Their raw sample history stays empty until sampling resumes.

**Render → Reconstruction** selects None, Box, Tent, Gaussian, Bilateral, À-trous, SVGF, or A-SVGF. The section shows parameters for the selected method, including spatial kernels, edge weights, variance, hole filling, wavelet passes, temporal history, and adaptive gradient probes. Reset reconstruction restores the scene defaults. Parameter edits reset reconstruction history while keeping traced samples. SVGF adds surface-checked temporal accumulation and variance-guided filtering; A-SVGF adapts history blending using sparse shading replay with matching random numbers, following [Schied et al. (2018)](https://www.momentsingraphics.de/HPG2018.html). This implementation filters combined radiance and defaults to one gradient probe per 3×3 tile, adding up to two reference paths per tile per frame. Filtering runs in linear HDR before exposure and tone mapping, independently for each depth layer. Bilateral, À-trous, SVGF, and A-SVGF use geometry-only anchors to fill unsampled pixels without averaging across object boundaries or treating missing radiance as black. Switching filters preserves retained samples; raw linear captures and diagnostic views remain available. None keeps the original output and allocates no reconstruction resources. For fresh noisy-frame comparisons, choose Replace oldest retention and pixel rendering probability 1; Keep first freezes populated sample lists.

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
| `src/gpu.ts`               | Device creation, tracked resource ownership, bindings/pipeline helpers, timestamps                                |
| `src/scene/`               | Catalog, reference preset, independent glTF loading, texture uploads, CPU deformation, mesh/instance acceleration |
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

Each frame evaluates animation, updates affected geometry/normals and bounds, gathers retained sample records, traces fresh paths, and reconstructs color before tone mapping/presentation. After camera movement, the ordinary renderer projects current surfaces into the previous frame and gathers nearby samples; additional per-sample visibility checks are optional and default off. The experimental transport route retains forward projection. [Sample history](docs/sample-history.md) documents configurable per-pixel/layer capacity, oldest/first/reservoir retention policies, variance diagnostics, and memory costs. Diffuse shading is the default for cross-view reuse; metallic/roughness shading remains available with history resets on movement. Display-only changes preserve records; geometry/lighting changes and explicit camera resets clear them.

Diffuse sample reprojection supports perspective, orthographic, fisheye, and Panini cameras, including aperture sampling. Lens records retain their original aperture coordinates. Projection uses native WGSL `f32` vectors and matrices. Camera settings are grouped under `camera`; path depth and samples per frame are `gi.bouncesDepth` and `gi.samplesPerBounce`. Older flat capture JSON is migrated at the settings boundary. Changing samples per frame or pixel rendering probability preserves history; changing projection/lens settings clears incompatible history. The separate transport experiment retains its pinhole perspective/orthographic restriction.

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
