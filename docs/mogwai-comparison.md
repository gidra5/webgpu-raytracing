# Comparison with the installed Mogwai/Falcor renderer

Inspected and measured on 2026-11-30, Windows / NVIDIA GeForce RTX 3070 (8 GiB).

These measurements predate the bounded individual-sample history implementation. They remain a historical performance investigation; current storage and reconstruction are documented in [sample-history.md](sample-history.md).

The installed renderer is `E:/Projects/2026-dissertation/Reservoir-Splatting-Reproduction/build/windows-vs2022/bin/Release/Mogwai.exe`: Falcor 8.0, commit `e71e900`, with local Reservoir Splatting modifications. It uses Direct3D 12 / DXR. Mogwai is the application hosting the render graph; the relevant rendering implementations are Falcor's `PathTracer` and the project's `ReservoirSplatting` pass.

## Measured workload

A separate headless run used the installed, unmodified executable and full ORCA FBX scenes. It ran the ordinary `PathTracer` pass at 640×360, 1 path per pixel, three secondary surface bounces, Russian roulette enabled, alpha testing enabled, and shader execution reordering disabled. Primary visibility used `VBufferRT`. There was no denoiser, accumulator, reservoir reuse, or frame dumping during the timed frames. After 24 warmup frames, 32 frames were rendered; the profiler returned 31 recorded frames because capture is collected at frame boundaries.

| Native Falcor scene | Mean GPU frame (ms) | Median GPU frame (ms) | Scene import (s) |
| ------------------- | ------------------: | --------------------: | ---------------: |
| Bistro exterior     |                4.33 |                  4.40 |            13.06 |
| Emerald Square day  |                3.61 |                  3.55 |            17.92 |

These establish that hardware tracing renders the full city scenes efficiently without relying on denoising or reservoir reuse. They are **not a controlled speed ratio** against the browser renderer. Native FBX and prepared glTF import differ in cameras, materials, lights, texture storage, and integration details. The bounce conventions are approximately aligned: Falcor starts from a separate primary visibility buffer, while our loop includes the primary surface in its four surface iterations. Import timings exclude first-frame shader compilation, acceleration construction, and warmup and should not be compared directly with our complete loading measurements.

Fresh, sequential browser captures at 640×360 used full prepared geometry, 1 path per pixel, four surface iterations, one depth layer, and 1024-pixel material textures. The first two frames were excluded from steady-state averages. Bistro exterior averaged **8,605 ms wall time** over six remaining frames. Emerald day averaged **4,602 ms wall time** over four remaining frames. These are short diagnostic runs, not a statistically controlled benchmark against the different native camera/material pipeline.

For Emerald, an additional timestamp probe measured all 240 compute passes separately. Their summed GPU execution averaged **4,319 ms**, while the span between the first pass beginning and last pass ending averaged **4,598 ms**. Approximately 279 ms lay between passes. Thus CPU/submission gaps alone do not explain the multi-second frame: most of its span is inside compute passes. Those passes still contain only four workgroups each, so this does not establish full GPU occupancy or isolate BVH traversal from shading. The probe overrides normal compute timestamps, resolves its own query buffer after each frame, and excludes that extra readback from reported wall time. Its results are under `.cache/mogwai-comparison/web`.

Raw profiler records, the native benchmark script, and diagnostic screenshots are in `.cache/mogwai-comparison`. The script loads scenes from the Falcor checkout and leaves its source files unchanged.

## Why the execution cost differs

### Hardware traversal is the fundamental difference

Our renderer already uses the GPU and already shares mesh BLAS data between instances under a TLAS. However, [`src/shaders/bvh.ts`](../src/shaders/bvh.ts) walks both hierarchies in WGSL, and [`src/shaders/rayIntersect.ts`](../src/shaders/rayIntersect.ts) performs box and triangle intersection arithmetic on ordinary shader cores. Every ray carries traversal stacks and competes with shading for execution and memory resources.

Falcor submits native acceleration structures to DXR. Its stock `Source/RenderPasses/PathTracer/TracePass.rt.slang` calls `TraceRay`; its custom Reservoir Splatting implementation uses `SceneRayQuery`, backed by `RayQuery.TraceRayInline` in `Source/Falcor/Scene/RaytracingInline.slang`. The RTX GPU accelerates hierarchy traversal and triangle intersection using dedicated ray-tracing hardware. Alpha testing and material shading still require shader execution.

The [browser WebGPU specification](https://www.w3.org/TR/webgpu/) exposes render and compute pipelines without a standard native ray-tracing acceleration-structure/query interface. Changing the Solid.js UI or adopting Three.js's WebGPU renderer would not give the current software path tracer access to DXR. A native backend can change this constraint. A rasterized browser renderer can change the workload, but would use a different visibility and lighting algorithm.

### Our city submission fallback adds synchronization

[`src/render.ts`](../src/render.ts) enables bounded submissions above 500,000 unique faces and 256 instances. Its 16×16 workgroups are dispatched in 32×32-pixel tiles. Each tile becomes a submission followed by `await device.queue.onSubmittedWorkDone()` before the next tile is encoded/submitted.

That means 240 tile submissions/completion waits at 640×360, or 920 at 1280×720, for the affected city scenes. Falcor keeps the image workload in GPU dispatches instead of draining the queue after every tile. Our fallback was introduced after actual Windows GPU watchdog/device-hung failures. It protects stability, but it is a conservative implementation choice, not a WebGPU requirement or a completed performance design.

Each tile dispatch contains only **four workgroups** for a single depth layer. Because the queue is drained before another tile arrives, there are very few groups available to occupy the GPU's many multiprocessors. This limits parallelism even during the measured compute-pass time; short gaps between submissions would not establish that the fallback is inexpensive. The cost is both underutilization while computing and synchronization between tiles. Larger bounded batches should be evaluated for occupancy as well as watchdog duration.

The original frame timestamp spans the first compute pass through presentation. With tile fences, it includes gaps between submissions, so it cannot be interpreted as pure shader execution time. Per-pass timestamps are needed to distinguish compute execution from submission gaps. A single end-of-frame readback also currently blocks the next frame.

### Acceleration quality and memory layout matter

Our mesh and instance hierarchies use binary longest-axis centroid median splits. This is understandable and correct but does not optimize expected traversal cost with SAH, spatial splits, or a wider/compressed layout. The shader stores 33-entry traversal stacks, fetches relatively large node/triangle records, and tests child bounds before testing a popped node again. City geometry has long surfaces, overlapping instances, and foliage cutouts that make a simple hierarchy expensive.

Falcor uses native driver acceleration construction, static BLAS compaction, and opaque-geometry flags so opaque candidates can skip alpha-testing callbacks. Its exact driver hierarchy and build heuristics are opaque; we have not established a specific SAH algorithm or a `PreferFastTrace` policy. Our likely register/local-memory pressure and divergence need dedicated profiling before their individual contribution can be quantified.

Our textures also occupy a common square RGBA8 array: every image has the same dimensions and full mip chain, including originally small or narrow images. This simplifies binding but increases allocation and bandwidth costs. It contributes to the memory/detail tradeoff seen in earlier previews. It is separate from the principal hardware-traversal difference.

### One sample still traces multiple rays

In [`src/shaders/pathtracing.ts`](../src/shaders/pathtracing.ts), 1 spp means one entire path per pixel **per depth layer**, not one intersection query. Four surface iterations can issue four closest-hit queries plus environment, emissive, and punctual-light shadow queries. [`src/shaders/lighting.ts`](../src/shaders/lighting.ts) loops over every punctual light and selects an emissive triangle from a global power/area CDF. Actual counts depend on visibility, scene lighting, and early termination.

Imported scenes default to one depth layer, but extra layers multiply path work and repeat primary traversal to peel preceding surfaces. A resolution scale of 0.5 halves both dimensions, giving one quarter as many pixels; device pixel ratio still affects the physical canvas size. Comparable benchmarks need actual canvas dimensions, layer count, path depth, lights, alpha behavior, static/animated state, and a warmed camera view, rather than matching only the spp label.

### Sampling efficiency is graph-specific

The installed `scripts/ReservoirSplatting.py` enables temporal and spatial reservoir resampling by default. Our history filtering blends reprojected radiance; it does not implement that sample/path reuse. Reuse can improve quality for each newly generated sample, but also performs selection/reconnection work and is not simply free ray reduction.

That graph's SVGF denoiser is optional and defaults off (`RESTIR_DENOISE=0`); accumulation also defaults off. The ordinary `scripts/PathTracer.py` graph accumulates frames but has no denoiser. We should not attribute the observed native performance to DLSS, an always-enabled denoiser, or SER on this GPU. The stock path tracer uses a light-BVH emissive sampler; the custom reservoir pass defaults to power sampling, so that distinction must also be preserved.

## Recommended sequence

1. Profile per-dispatch GPU execution, submission gaps, traversal counts, and ray types at a fixed source-scene camera. Keep shader compilation and asset loading outside steady-state measurements.
2. Replace unconditional per-tile completion waits with measured, bounded batches and asynchronous scheduling. Retain a watchdog-aware fallback and verify device stability before raising limits.
3. Improve the software BVH builder using a binned surface-area heuristic (SAH) for both meshes and instances, then measure node visits and triangle tests. Reduce traversal data and redundant box loads before adding more rendering features.
4. Sample large punctual-light sets and improve emitter selection; avoid evaluating every light per surface. Consider rasterized primary visibility for an interactive browser mode, while preserving the path-traced mode for correctness/research.
5. Improve texture packing/compression and profile shader occupancy. Consider wavefront scheduling only when measurements justify its additional buffers, queues, and code complexity.
6. If efficient full-city path tracing is the overriding goal, retain Falcor or add a native hardware-ray-tracing backend. Keep Solid.js as a UI if useful. A Three.js migration can simplify assets, animation, and raster rendering, but cannot by itself remove the browser hardware-tracing limitation.

The native advantage is real, but the browser implementation also has avoidable costs. The current measurements do not justify assigning a percentage of the total gap to each cause.

The follow-up [Node desktop assessment](native-desktop-assessment.md) investigates hardware tracing while retaining Solid.js, including a locally executed Node/DXR capability probe and native WGSL versus Slang/DXR options.
