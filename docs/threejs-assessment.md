# Three.js within the Solid application

Assessment date: 29 November 2026; current-code mapping updated 1 December 2026. This is an architectural assessment; no Three.js runtime dependency or performance prototype has been added.

## Recommendation

Keep the custom renderer for the current research work. If asset support or animation maintenance becomes the main cost, first prototype an adapter from Three.js scene data into `SceneAsset`. Keep that adapter behind `loadScene()` so the UI, captures, and renderer tests remain useful. Consider a full renderer replacement only after deciding which temporal and ray-tracing techniques remain research requirements.

For efficient full-city path tracing, also evaluate [a Node desktop host with a native hardware-RT backend](native-desktop-assessment.md). That investigation addresses the browser tracing limitation directly; changing to Three.js's WebGPU renderer alone does not provide native ray queries. The desktop candidates retain Solid and either preserve much of our WGSL through native `wgpu`, port shaders to Slang/DXR, or reuse Falcor behind a native process boundary.

Solid itself is a small part of this migration. This project uses Solid 1.x: mount the renderer after the canvas exists, send typed settings updates explicitly, and dispose the renderer and listeners during cleanup. Keep one owner for the canvas and one animation loop. Solid's [onMount](https://docs.solidjs.com/reference/lifecycle/on-mount) and [onCleanup](https://docs.solidjs.com/reference/lifecycle/on-cleanup) document those lifecycle hooks. A future Solid major-version upgrade should be assessed separately.

## Options

| Option                         | Reuse and simplification                                                                                                             | Work that remains                                                                                                               | Main risk                                                                                                                                                     |
| ------------------------------ | ------------------------------------------------------------------------------------------------------------------------------------ | ------------------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Asset and animation adapter    | Replace independent loading/playback with Three's scene graph, `GLTFLoader`, and `AnimationMixer`; gain a larger extension ecosystem | Convert materials, instances, skins, morphs, and evaluated geometry into our packed buffers; preserve stable IDs and refit BVHs | CPU deformation and uploads remain necessary for custom ray tracing; adopting a scene graph alone does not remove them                                        |
| Hybrid renderer                | Use Three for conventional rasterization, previews, and supported materials while preserving custom ray-tracing passes               | Define a shared-device/resource contract, replace the geometry-buffer producer, and schedule both systems in one frame          | Public GPU interoperation and lifetime assumptions must be proven against a pinned Three version; separate devices cannot share GPU buffers/textures directly |
| Full `WebGPURenderer` adoption | Replace most GPU setup, raster materials, lights, skinning, and conventional post-processing                                         | Port or replace custom ray traversal, sample layers, temporal validation, and diagnostic views                                  | Largest visual/algorithmic change; no evidence yet that it improves this workload's frame time                                                                |

`GLTFLoader` returns scenes, animation clips, and cameras, and supports many extensions beyond this renderer's subset. Its image bitmaps still require explicit disposal. [GLTFLoader documentation](https://threejs.org/docs/pages/GLTFLoader.html)

`AnimationMixer` supplies clip playback, seeking, time scaling, and resource uncaching. Our renderer would still need a CPU deformation adapter or an explicit GPU deformation/readback design before its ray acceleration structures can follow Three's animated meshes. The latter is an inference from our custom CPU-built BVHs, rather than a feature supplied by the mixer. [AnimationMixer documentation](https://threejs.org/docs/pages/AnimationMixer.html)

## Pass and resource mapping

| Current code                                                      | Adapter only                             | Hybrid                                                          | Full replacement                                                                                                                              |
| ----------------------------------------------------------------- | ---------------------------------------- | --------------------------------------------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------- |
| `scene/gltf.ts`, `scene/animation.ts`                             | Replace or bridge to Three objects/clips | Same bridge shared by both renderers                            | Use Three objects and playback                                                                                                                |
| `scene/upload.ts`, `shaders/structs.ts`                           | Retain packed ABI and CPU uploads        | Retain for ray tracing; synchronize raster geometry             | Remove only if custom ray tracing is removed; otherwise retain an adapter                                                                     |
| `bv.ts`, `scene/acceleration.ts`, `shaders/bvh.ts`                | Retain                                   | Retain                                                          | Retain or replace explicitly; Three's conventional renderer is not a replacement for this software BVH                                        |
| `shaders/pathtracing.ts`, `materials.ts`, `lighting.ts`           | Retain                                   | Retain custom transport; reconcile two material implementations | Port as compute/node functions or change rendering algorithms; standard PBR raster materials do not reproduce path tracing                    |
| `shaders/sampleResolve.ts`, `sampleHistory.ts`, `reprojection.ts` | Retain                                   | Retain with explicit geometry/history handoff                   | Port native camera projection, surface IDs, sample histories, and rejection logic; ordinary post-processing does not preserve these semantics |
| `gpu.ts`, `render.ts` resource ownership                          | Retain                                   | Integrate command ordering, resize, error scopes, and disposal  | Replace most helpers with renderer-managed resources; identify every remaining raw GPU escape hatch                                           |
| Tone mapping, canvas presentation, UI                             | Retain                                   | Select one presentation/exposure owner                          | Use Three's output pipeline and rebaseline captures; preserve typed settings/UI                                                               |

## Shader adaptation

The [official WebGPURenderer migration guidance](https://github.com/mrdoob/three.js/blob/dev/manual/pages/webgpurenderer.html) describes a node/TSL material and post-processing architecture. Legacy `ShaderMaterial`, `RawShaderMaterial`, and `onBeforeCompile` customizations are not supported in the same way. Therefore migration is substantially more than swapping constructors.

Our WGSL contains explicit storage layouts, software traversal stacks, multiple depth layers, and native WGSL vector/matrix types. Evaluate reusable WGSL functions through the supported node mechanisms in a version-pinned prototype; otherwise translate them to TSL. Shader helpers that depend on global bindings require new binding and scheduling contracts even when their arithmetic can be reused. Validate generated code, numerical precision, alpha visibility, and register/storage pressure with the existing fixtures.

The renderer can fall back to WebGL 2, but that does not make this project's storage-buffer compute path portable to WebGL. A fallback would require a separate algorithm or raster-only mode. [WebGPURenderer documentation](https://threejs.org/docs/pages/WebGPURenderer.html)

## Suggested future sequence

1. Pin a Three release in an isolated prototype. Load the same prepared GLBs and compare cameras, colors, cutouts, skinning, and morph poses.
2. Implement a `SceneAsset` adapter, retaining CPU deformation and refits. Measure loading time, CPU allocation, upload volume, and frame time against this implementation.
3. Prototype a single raster visibility pass with stable triangle/object IDs. Prove resource sharing and cleanup without relying on undocumented backend internals.
4. Port one small compute/temporal fixture through TSL or supported WGSL nodes. Compare results and GPU timings on the same device.
5. Choose hybrid or full adoption only after those measurements. Rebaseline reference captures for intentional material/output changes and keep regression fixtures for retained research techniques.

Full migration might remove considerable conventional rendering infrastructure. It would retain much of the distinctive ray-tracing and temporal code unless those algorithms are deliberately retired. Performance, backend compatibility, and maintenance savings remain measurements to make, not established benefits.
