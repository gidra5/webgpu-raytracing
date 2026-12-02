# Node desktop runtime and hardware ray tracing

Investigated on 30 November 2026, Windows / NVIDIA GeForce RTX 3070.

## Conclusion

A Node-based desktop application can keep the Solid.js UI and control a native hardware-ray-tracing renderer. The GPU backend is what removes our software-traversal limitation. Packaging the existing browser renderer in Electron, or replacing browser WebGPU with the ordinary Node Dawn bindings, does not by itself do that.

Start the investigation with **Node plus a native window and swapchain**. Electron is optional and is a UI-hosting decision, independent of hardware tracing. Compare **native Rust `wgpu` with WGSL ray queries** for the smallest shader migration against **C++ / Slang / DXR** for a backend closer to the installed Falcor implementation. Also study the historical Node/Dawn RT binding below as a third implementation approach. Keep Falcor as the measured baseline and an optional backend to reuse directly. Select after a small rendering and presentation prototype, rather than after a full port.

Reaching Falcor's general performance range becomes technically plausible because the renderer can use native acceleration structures and RT hardware. Matching its measured frame times remains unproven: tree construction, scheduling, shading, light sampling, texture storage, animation uploads, and presentation all still matter. See [the local measurements](mogwai-comparison.md).

## What was verified locally

`npm run native:probe` builds a small Node-API addon using the installed Visual Studio C++ tools and Windows SDK, then queries native DXR capabilities. It uses cached Node development headers and downloads nothing. Build products and results go to `.cache/native-rt-probe`, outside the application build.

Observed result:

```json
{
  "node": "v25.9.0",
  "api": "Direct3D 12",
  "adapter": "NVIDIA GeForce RTX 3070",
  "raytracingTier": "1.1",
  "supportsHardwareRT": true,
  "supportsInlineRayQueries": true
}
```

This is a capability/interop probe, **not an implemented ray tracer or performance benchmark**. It creates a native device from a Node-loaded addon and calls `CheckFeatureSupport(D3D12_FEATURE_D3D12_OPTIONS5)`. It dispatches no rays, creates no desktop window, and does not validate Electron texture sharing or Vulkan `wgpu` features. The Microsoft software adapter also reports a ray-tracing tier; the probe explicitly excludes software adapters from hardware-support results.

The probe uses Node-API 8 with cached Node 22 headers/library and was successfully loaded by Node 25.9.0. This exercises the stable C API rather than V8 internals. Production Electron binaries still need builds and smoke checks for their chosen platform/runtime. [Node-API ABI documentation](https://nodejs.org/api/n-api.html#implications-of-abi-stability), [DXR feature query](https://learn.microsoft.com/en-us/windows/win32/api/d3d12/ns-d3d12-d3d12_feature_data_d3d12_options5)

Sources: [`scripts/native-rt-probe.mjs`](../scripts/native-rt-probe.mjs) and [`research/native-desktop/probe.cpp`](../research/native-desktop/probe.cpp). Prerequisites are Windows x64, Visual Studio C++ Build Tools with a Windows SDK, and cached `node-gyp` development headers with x64 `node.lib`. Missing prerequisites fail the optional command; they are not requirements for the browser app. The probe rebuilds each run, returns JSON, and exits with code 2 when no hardware-RT adapter is available.

## Runtime and backend options

Native windowing, the graphics backend, and the settings UI can be selected independently. A Node-loaded addon can own a GLFW/SDL/Win32 window and present directly to its swapchain. Electron is not needed for that arrangement.

| Route                                      | Hardware ray tracing                                                     | Reuse and work                                                                                                           | Assessment                                                                                   |
| ------------------------------------------ | ------------------------------------------------------------------------ | ------------------------------------------------------------------------------------------------------------------------ | -------------------------------------------------------------------------------------------- |
| Electron + existing browser WebGPU         | No new RT interface                                                      | Reuse almost everything; inherit software traversal                                                                      | Useful packaging, insufficient for this performance goal                                     |
| Node + Dawn `webgpu` package               | Standard WebGPU bindings do not supply the required RT API               | Good offscreen compute portability; DOM/presentation code still changes                                                  | Do not confuse a native Vulkan/D3D12 implementation of WebGPU with native RT access          |
| Electron/Node + custom Rust `wgpu` bridge  | Experimental native ray queries; pinned v30.0.2 documents Vulkan support | Retain WGSL math, materials, and temporal helpers; replace device orchestration and intersection backend                 | First candidate for retaining our renderer; prove API coverage and presentation              |
| Electron/Node + C++ / Slang / D3D12 DXR    | Native acceleration structures and inline queries or RT pipelines        | Port WGSL to Slang/HLSL; implement a small renderer backend and bridge                                                   | Strong Windows candidate, closest API/shader ecosystem to Falcor                             |
| Node controlling a Falcor renderer process | Already demonstrated by the installed native renderer                    | Reuse native loading, materials, acceleration, animation, and passes; build interactive control/presentation integration | Shortest route to reuse Mogwai's renderer, larger engine dependency and algorithm adaptation |

The current [Dawn Node package](https://github.com/dawn-gpu/node-webgpu) exposes WebGPU. Its use of native backends does not add an acceleration-structure interface to that API. The historical custom binding below does expose RT; it is a different codebase and API from the current package despite sharing the npm name `webgpu`.

### Existing example: Node + GLFW + Dawn RT

The user-supplied [WebGPU-Path-Tracer](https://github.com/maierfelix/WebGPU-Path-Tracer) is a concrete example of rendering without Electron. Its package starts `node index.mjs`. The [entry point](https://github.com/maierfelix/WebGPU-Path-Tracer/blob/9c5a554f9683ea0f2f44a7a02803d85109c90cc1/index.mjs) creates `WebGPUWindow`, selects Vulkan, requests the custom `ray_tracing` extension, submits GPU commands, presents the swapchain, polls window events, and schedules another iteration with `setImmediate`.

The [window implementation](https://github.com/maierfelix/webgpu/blob/94beacb7163b83641310f872bef9499505bb35e4/src/WebGPUWindow.cpp) is a C++ Node addon using GLFW. Its [swapchain wrapper](https://github.com/maierfelix/webgpu/blob/94beacb7163b83641310f872bef9499505bb35e4/src/GPUSwapChain.cpp) calls native Dawn presentation. Rendering goes directly to a native window; it does not transfer frames through a browser canvas.

Hardware RT comes from [a custom Dawn fork](https://github.com/maierfelix/dawn-ray-tracing), whose README describes Vulkan ray tracing and DXR implementations. The tracer's [RT pass](https://github.com/maierfelix/WebGPU-Path-Tracer/blob/9c5a554f9683ea0f2f44a7a02803d85109c90cc1/passes/RayTracingPass.mjs) uses custom acceleration-container, shader-binding-table, ray-tracing-pipeline, and dispatch APIs. Its [ray-generation shader](https://github.com/maierfelix/WebGPU-Path-Tracer/blob/9c5a554f9683ea0f2f44a7a02803d85109c90cc1/shaders/shading/ray-generation.rgen) is GLSL with `GL_EXT_ray_tracing` and `traceRayEXT`, not modern WGSL.

This establishes the architecture we want: JavaScript orchestration with native windowing and native RT access. It does not establish a drop-in dependency for our current renderer. The [Node binding repository](https://github.com/maierfelix/webgpu) is explicitly marked deprecated/unmaintained. GitHub reported inspected heads from 2020: tracer `9c5a554` (27 April), binding `94beacb` (10 June), and Dawn RT `cfd8511` (15 September). This investigation inspected their source; it did not build or run those historical binaries with the current Node/GPU driver.

Reusing this implementation would require pinning/rebuilding its historical dependency set, or rebasing its native RT API and bindings onto current Dawn. Its `"webgpu": "latest"` dependency is not reproducible today and must not be assumed to resolve the original RT-enabled addon. Treat it as a valuable implementation reference while comparing that maintenance burden against a focused `wgpu` or DXR bridge.

### Candidate A: native `wgpu`, preserving WGSL

The upstream [v30.0.2 feature definition](https://github.com/gfx-rs/wgpu/blob/v30.0.2/wgpu-types/src/features.rs#L1049-L1060) marks `EXPERIMENTAL_RAY_QUERY` as native-only, experimental, and supported on Vulkan. It is not a browser feature or a guarantee of a DX12 implementation in this release. Pin both the backend and shader compiler to a tested release; the upstream experimental API warns of breaking changes and bugs.

Its [ray-scene shader example](https://github.com/gfx-rs/wgpu/blob/v30.0.2/examples/features/src/ray_scene/shader.wgsl) uses `enable wgpu_ray_query`, an acceleration-structure binding, ray-query iteration, and primitive/instance/barycentric results. That is a close match for our compute path tracer's intersection boundary. WGSL source reuse is therefore a credible architectural inference, not a tested port of our shaders.

Use a small Rust library exposed through Node-API, or a Rust renderer process controlled by Node. Bind the Rust `wgpu` API directly. The inspected [`wgpu-native` C extension header](https://github.com/gfx-rs/wgpu-native/blob/trunk/ffi/wgpu.h) does not establish a complete BLAS/TLAS creation/build/query bridge; selecting a library with “wgpu” in its name is insufficient. A custom Node API is still necessary.

The first prototype must explicitly query the Vulkan adapter's ray-query support, build mesh and instance acceleration structures, and validate opaque and alpha-cutout intersections. Our successful DXR probe is not evidence that this particular `wgpu` path has been validated locally.

### Candidate B: C++ / Slang / DXR

Start with inline `RayQuery` in a compute shader so the path loop can remain structurally similar to ours. Build native mesh BLASes and an instance TLAS, use stable IDs to recover material/geometry attributes, and let DXR replace the hand-written traversal and intersection code. A later dedicated ray-tracing pipeline is optional, not a prerequisite for RT hardware.

[`slang-rhi`](https://github.com/shader-slang/slang-rhi) provides native rendering/resource abstractions, and its [implementation matrix](https://github.com/shader-slang/slang-rhi/blob/main/docs/api.md) lists acceleration structures and ray-tracing pipelines on D3D12 and Vulkan. Feature coverage differs across backends. It also explicitly lacks stable source/binary compatibility between revisions, so pin it and Slang together. This is a possible implementation dependency, not a Node package or a drop-in replacement for `gpu.ts`.

Slang/HLSL requires porting our WGSL declarations, bindings, helpers, and shader generation. Existing Falcor/Slang code provides useful examples, but this should not silently turn into copying an entire engine into our renderer. Direct D3D12 is also an option for a deliberately Windows-only backend, at the cost of writing more resource and synchronization code.

### Falcor as a backend

Node can launch a dedicated native process using the already working Falcor build. Add an interactive, versioned control protocol to load scenes, update camera/settings, and return status/timings. Existing Mogwai Python scripts demonstrate scene loading and frame control, but the stock executable is not already an interactive renderer service or an embeddable Node module.

A native render-graph pass could port our temporal/layered algorithms while reusing Falcor's scene and hardware tracing. This could minimize infrastructure work, but retains Falcor's build/distribution footprint and requires adapting material, pass, and identity semantics. Loading its stock `PathTracer` alone would replace our algorithms rather than preserve them.

## Solid.js and Node ownership

Use Node with a native rendering window for the initial prototype. Our existing Solid settings panel can run in a separate browser window and communicate with Node, preserving its HTML/CSS while keeping presentation entirely native. For a unified desktop window, an embedded webview or Electron can host that DOM UI. A GLFW window alone does not render the existing `UI.tsx` markup; Solid's reactive logic and its DOM view are separate reuse questions.

Keep Solid responsible for controls and lifecycle and use typed commands to the native backend. Run rendering on a dedicated native thread/process so frame completion does not block the UI/control event loop. If Electron is selected later, its [native addon](https://www.electronjs.org/docs/latest/tutorial/native-code-and-electron) and [utility-process](https://www.electronjs.org/docs/latest/api/utility-process) mechanisms are hosting options, not prerequisites for hardware RT.

The proposed boundary remains coarse:

```text
Solid DOM UI -> typed commands -> Node -> native renderer/window
                                 settings  device and resources
                                 scene     native BLAS/TLAS
                                 camera    passes and history
                                 status    swapchain presentation
```

Retain the public lifecycle shape: create, load scene, set settings, resize, render/capture, dispose. Separate canvas presentation from backend creation instead of forcing a native renderer into `createRenderer(HTMLCanvasElement)`. One backend owns frame scheduling. Solid sends changes and receives bounded status/timing updates; it does not run a second rendering loop.

Send scene data once, camera/settings changes in small messages, and only changed deformation buffers afterward. Native code owns GPU allocations and acceleration builds. Avoid per-triangle/per-ray calls through Node or per-frame JSON serialization of geometry. Use a bounded message queue, scene-generation IDs, coalesced camera updates, and explicit shutdown/error replies so stale loads cannot overwrite a newer scene.

## Presentation must be proven separately

Use a native window/swapchain for the first hardware-RT prototype. This separates GPU tracing performance from Chromium integration and provides an honest native baseline. A unified desktop UI then needs either an integrated native viewport or GPU texture transfer to Electron.

Electron's experimental [`sharedTexture`](https://www.electronjs.org/docs/latest/api/shared-texture) API can import native shared textures and transfer them as `VideoFrame` objects. It provides frame release callbacks. This is a promising presentation path, not a verified zero-copy integration for our renderer.

On Windows, Electron's [design notes](https://github.com/electron/electron/blob/main/shell/common/api/shared_texture/README.md) describe D3D11 shared NT handles, process-local handle duplication, and lifetime/synchronization constraints. A DXR backend uses D3D12, so it still needs a tested D3D12-to-compatible-shared-texture bridge. Vulkan `wgpu` adds external-memory/backend-handle integration work. Neither backend can simply pass an arbitrary texture pointer into a DOM canvas.

Prototype two or three shared frame slots, same-adapter selection, explicit producer/consumer synchronization, and release-before-reuse. Test resizing, closing, GPU loss, DPI changes, and scene replacement with frames outstanding. Verify the negotiated format/color space and presentation orientation. A GPU copy into an interoperable texture may be acceptable; “no CPU readback” does not imply no GPU copy or no compositor cost.

Do not make PNG/JPEG transport, full-frame `readPixels`, or a CPU `ArrayBuffer` upload the normal display path. They can be useful for occasional captures, but could consume the performance gained from hardware tracing.

## Reuse and replacement map

| Existing part                                                 | Native direction                                                                              |
| ------------------------------------------------------------- | --------------------------------------------------------------------------------------------- |
| Solid UI, scene catalog, presets, settings validation         | Reuse; add backend capabilities so unsupported controls are explained                         |
| Prepared glTF, attribution, acquisition/conversion scripts    | Reuse; load once through Node/native code instead of browser fetch/image APIs                 |
| CPU animation and scene data                                  | Reuse initially; upload affected geometry, update BLAS/TLAS, and reset history before tracing |
| Software `.bvh.bin`, CPU BVH builder, WGSL traversal          | Keep for browser fallback; replace with native acceleration builds for HW RT                  |
| `pathtracing.ts`, material/lighting math                      | WGSL candidate retains much; DXR/Slang candidate ports shader source                          |
| Precision, reprojection, filtering, depth layers, diagnostics | Preserve algorithms and tests; adapt GPU layouts/bindings and hit identity mapping            |
| `gpu.ts`, most resource/pass scheduling in `render.ts`        | Replace or adapt to native backend ownership; remove city tile fences from the native path    |
| Presentation, capture, resize/disposal                        | Implement native equivalents and verify separately from tracing                               |

Native triangle/geometry indices must map back to stable object/material/triangle IDs. Alpha testing must continue candidate traversal after rejected cutouts for primary, secondary, and shadow rays. Do not mark cutout geometry opaque. Animation needs native update-capable acceleration structures or controlled rebuilds; static BLASes remain unchanged. Native acceleration caches have driver/device/layout constraints and cannot reuse the software BVH sidecar.

## Prototype and decision gates

1. **Capability:** the Node/DXR probe passes locally. Next, validate the pinned `wgpu` Vulkan adapter and experimental feature rather than assuming it follows from DXR support.
2. **Actual tracing:** render a small opaque/cutout/transformed-instance fixture with native acceleration, compare hits against our brute-force reference, and report unsupported features explicitly. Keep browser output available for comparison.
3. **Scene workload:** load the same prepared Bistro/Emerald asset, fixed camera, actual physical resolution, one layer, matched path/ray budget, static time, and no denoiser. Measure build/upload, steady GPU passes, wall time, and memory separately from warmup.
4. **Presentation:** prove a Node-owned native viewport with direct swapchain presentation first, with the existing Solid browser panel controlling it if needed. Select the unified UI host separately. If Electron is selected, prove GPU texture presentation before committing to it. Measure end-to-end latency/copies and verify keyboard/mouse focus and resize/disposal.
5. **Retained features:** port reference shading, PBR/cutouts, retained-sample layers and reprojection, and animated deformation in validated increments. Keep one canonical scene/settings representation and explicit backend differences.
6. **Choose:** favor `wgpu` if its experimental Vulkan ray-query and presentation path prove complete and maintainable; choose Slang/DXR if that route is more reliable for Windows or easier to integrate with Falcor research. Reuse Falcor directly if infrastructure reuse is more valuable than maintaining a small custom backend.

This round adds investigation, an executable native capability probe, and a concrete prototype sequence. It does not install Electron, Rust, Slang RHI, or a replacement application renderer, and does not claim Mogwai-equivalent performance.
