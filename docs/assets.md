# Scene library and preparation

The small reference OBJ/MTL is bundled. All other scenes are opt-in and live in `.cache`, outside Git and normal production bundles. The renderer loads prepared glTF 2.0 with `@gltf-transform/core`; Three.js is not involved.

```sh
npm run assets:list
npm run assets:fetch -- bunny sponza fox
npm run assets:prepare -- bunny sponza fox
npm run dev
# Or prepare every catalog entry:
npm run assets:fetch -- all
npm run assets:prepare -- all
```

## Catalog and attribution

| IDs                                      | Source and credit                                                                                                                         | Preparation                                       |
| ---------------------------------------- | ----------------------------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------- |
| `reference`                              | Existing project scene, including Blender Suzanne                                                                                         | Bundled OBJ/MTL; named reference preset           |
| `bistro-exterior`, `bistro-interior`     | Amazon Lumberyard Bistro, distributed by [NVIDIA ORCA](https://developer.nvidia.com/orca/amazon-lumberyard-bistro)                        | Bistro v5.2 FBX and DDS                           |
| `emerald-day`, `emerald-dusk`            | NVIDIA Emerald Square, distributed by [ORCA](https://developer.nvidia.com/orca/nvidia-emerald-square)                                     | Emerald Square v4.1 FBX and DDS                   |
| `san-miguel`                             | Guillermo M. Leal Llaguno, [McGuire Computer Graphics Archive](https://casual-effects.com/data/)                                          | San Miguel 2.1 real-time OBJ, courtyard camera    |
| `sponza`                                 | Crytek Sponza, glTF distribution from [Khronos Sample Assets](https://github.com/KhronosGroup/glTF-Sample-Assets/tree/main/Models/Sponza) | Pinned glTF, courtyard camera                     |
| `bunny`, `dragon`, `buddha`, `armadillo` | [Stanford 3D Scanning Repository](https://graphics.stanford.edu/data/3Dscanrep/)                                                          | Reconstructed PLY meshes, explicit Y-up import    |
| `taubench-fps`, `taubench-vr`            | [TauBench v1.1](https://webpages.tuni.fi/vga/publications/TauBench.html), Tampere University                                              | Eternal Valley GLBs with animated cameras         |
| `animated-cube`, `fox`, `morph-cube`     | [Khronos Sample Assets](https://github.com/KhronosGroup/glTF-Sample-Assets) and the authors credited in each asset's LICENSE/README       | Rigid motion, skeletal animation, morph animation |

The [McGuire archive](https://casual-effects.com/data/) and the user's [test-model discussion](https://www.reddit.com/r/GraphicsProgramming/comments/13pc2wv/classic_traditional_rendering_test_models/) are useful discovery references. Downloads use the exact sources in `assets/sources.lock.json`, not mutable search results. Each source retains its own license; this project's MIT license does not relicense the downloaded assets. Prepared directories contain provenance and upstream credit files where supplied. Stanford scans provide geometry without texture maps and use a neutral material. The bundled Qwantani afternoon environment is [Poly Haven CC0](https://polyhaven.com/a/qwantani_afternoon_puresky), photographed by Greg Zaal and processed by Jarod Guest; prepared copies carry `environment.attribution.json`.

### San Miguel

Run `npm run assets:prepare -- san-miguel` to download and prepare the courtyard. Source geometry uses the archive's real-time model (`san-miguel-low-poly.obj`, 5,600,390 triangles). For a smaller scene, run `npm run assets:prepare -- san-miguel --profile preview` and select Reduced preview in the Scene tab. Both profiles use directional sunlight and the cutout masks embedded in the plant textures.

The archive's `license.txt` permits research and educational use with attribution. Credit Guillermo M. Leal Llaguno for the model and Morgan McGuire, Guedis Cardenas, Michael Mara, and Nicholas Hull for the 2017 improvements. Preparation copies the license into each profile directory.

### TauBench animation stress test

Both scenes share the [2 GB TauBench v1.1 archive](https://doi.org/10.5281/zenodo.7906987). Preparation reads the GLBs directly and keeps mesh instances, skeletal animation, rigid motion, lights, and the camera on the original timeline. **Eternal Valley FPS** runs for 6 seconds. **Eternal Valley VR** adds rapid headset motion and runs for about 6.17 seconds.

```sh
npm run assets:prepare -- taubench-fps taubench-vr
npm run assets:prepare -- taubench-fps taubench-vr --profile preview
npm run assets:verify -- taubench-fps taubench-vr --animate
```

In the Scene tab, select a variant, expand Animation, and press **Play**. Leave **Follow scene camera** enabled for the benchmark path. Resume rendering if paused. Source geometry includes about 19 million instanced triangles per scene. Reduced preview removes the static clover and pebble instances and limits textures to 512 pixels, keeping the animated objects. Use source geometry for comparable workload measurements.

The `--animate` check samples the first clip at 60 Hz of scene time, regardless of rendering speed. It verifies camera motion and writes a final PNG and per-frame wall times to `.cache/captures/animation-<profile>*`. The median excludes the first two frames. Set `CAPTURE_FRAMES=12` for a short check evenly spaced over the clip, or `CAPTURE_PROFILE=preview` to measure the preview.

TauBench is by Joel Alanko, Markku Mäkitalo, Erfan Momeni Yazdi, Julius Ikkala, and Pekka Jääskeläinen ([CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/)). Prepared copies include `LICENCE.txt` and `README.txt`. Preparation removes two corrupt embedded PNG color profiles, normalizes residual near-zero scale components in FPS hide keys, and labels the clip and camera. The included [Kloofendal 48d Partly Cloudy sky](https://polyhaven.com/a/kloofendal_48d_partly_cloudy) is by Greg Zaal, Poly Haven (CC0).

## Reproducibility

`assets/catalog.json` defines scene IDs, source entry points, and renderer defaults. `assets/sources.lock.json` pins upstream revisions and SHA-256 hashes for every downloaded file and archive. Downloads stream to temporary files and are verified before use. Khronos assets use revision `e124e8d8d7330a5372bc2b4d00d39a4a9d7997ea`.

ORCA preparation reuses `Bistro.zip` and `EmeraldSquare.zip` in `E:/Projects/2026-dissertation/build/orca-downloads`. On another machine set `ORCA_ASSETS_DIR` to the directory containing those archives. Otherwise the fetch command downloads the pinned archive. `RENDERER_ASSET_CACHE` overrides the source/tool cache location; prepared scenes remain in this checkout's `.cache/prepared/scenes`.

FBX, OBJ, and PLY conversion uses Blender 4.3.2, downloaded with a pinned checksum. Set `BLENDER_PATH` to use an existing matching installation. Windows DDS conversion uses the pinned DirectXTex `texconv` release from `sources.lock.json`. ORCA DDS preparation currently requires Windows; prepared GLBs can be served on other platforms. Source `.pyscene` files are inspected as reference data and are never executed.

Conversion keeps object hierarchy, shared mesh instances, material assignments, lights, cameras, and supported animation data. It converts DirectX normal maps, reconstructs BC5 normals, connects packed metallic/roughness textures, and produces PNG/JPEG images. Bistro's duplicate analytic lights are excluded in favor of emissive geometry. The source's environment files are copied alongside the GLB. Runtime camera presets use imported cameras where available and a bounded overview otherwise.

The default `full` profile retains source geometry and caps prepared images at 2048 pixels. The explicit `preview` profile targets roughly 250,000 triangles and 512-pixel images. Shared meshes are decimated once and remain shared; instance expansion can exceed the triangle target. Run `npm run assets:prepare -- emerald-day --profile preview` for a reduced version. Source detail and preview live in separate directories and the Scene tab selects which to load. Old reduced assets are never silently presented as source geometry. Loading checks actual GPU limits. Conversion results are cached by source hash, profile, tool version, and converter content. `prepare-scene.ts` writes static mesh BVHs to `scene.bvh.bin`; primitive extras contain only small versioned descriptors. The glTF and acceleration file have SHA-256 checksums checked before loading. Transformed instance bounds are built at load time.

At runtime, material images retain prepared source detail within the device's dimension limit. Size-grouped texture arrays keep tiny maps small; array layers and sampled-texture bindings are checked against the actual device limits. Manual texture/history budgets and the texture Apply flow have been removed. Render → GPU memory reports allocation categories and device-limit usage; total available VRAM is not reported by WebGPU. Scene allocation failures release new resources and provide an actionable error. See [GPU memory reporting](gpu-memory.md). Environment lighting is averaged in linear space to at most 1024 pixels wide before importance sampling. The visible background retains up to 4096 pixels and uses independent bilinear filtering. Individual sample histories are checked against the device's texture, storage-binding and per-buffer limits; see [sample-history.md](sample-history.md).

## Native block textures

Windows preparation also writes `scene.gpu.glb` and checksummed DDS payloads under `textures/`. Add compression to existing prepared scenes without rebuilding geometry with `npm run assets:compress -- bistro-exterior emerald-day emerald-dusk`. Day and dusk have separate manifests. Preparing one leaves the other unchanged. On a compatible device the loading status shows **Uploading BC7 texture** when using the compressed arrays.

BC-capable devices request `texture-compression-bc` and load the compact GLB before image decoding. Material arrays upload BC7 blocks and complete mip chains directly, with only their actual images. Tiny constants stay uncompressed. Unsupported devices and older assets use the original GLB/image path; host both variants for this fallback.

HDR radiance uses BC6H, with a scale for values beyond the codec range. Sampling CDF/PDF tables remain lossless `f32`. Shader color decoding, material channels and normal orientation remain unchanged. Allocation accounting includes the minimum block in small mip levels. Full-detail material payloads are approximately 1,200 MiB for Bistro Exterior and 1,584 MiB for Emerald Day, excluding tiny uncompressed constants and other resources.

Compression uses the pinned DirectXTex encoder and its maximum-quality BC7 option. DirectCompute is the default; `TEXCONV_CPU=1` selects the slower CPU encoder. Source checksums and encoder settings participate in artifact cache keys. See [DirectXTex options](https://github.com/microsoft/DirectXTex/wiki/Texconv). Provenance is published after payloads finish. Runtime uploads verify checksums and release partial arrays on cancellation or failure.

## Serving and deployment

The Vite development server serves `.cache/prepared/scenes` at `/webgpu-raytracing/assets/scenes/`. The Scene tab marks unavailable assets and explains preparation commands when loading fails. Failed loads report an actionable error. Small scene replacements retain the previous scene until upload succeeds. Large source scenes are released before loading another to bound peak browser memory; if that load fails, the bundled reference scene is restored.

`npm run assets:serve` serves the same files on `http://127.0.0.1:3001/assets/scenes/` with CORS enabled. For a production build, set `VITE_SCENE_ASSET_BASE` to an HTTP(S) scene directory ending in `/`, and host the prepared directories (including `scene.bvh.bin`, environments, attribution, and provenance) plus `available.json` there. Large assets are intentionally not copied into `dist`. The optional default HDR environment is served separately by the asset server; catalog scenes carry their own HDR files.

## Adding a scene

1. Add a source entry with immutable URLs/revision and SHA-256 values, plus attribution files.
2. Add the catalog ID, archive entry point if needed, and useful camera/exposure/environment defaults.
3. Prepare it and inspect `scene.summary.json` and `provenance.json`. Confirm hierarchy, materials, cutouts, lights, and camera framing visually.
4. Run `npm run assets:verify -- <id>` and review its capture. For animation, also verify deformation, seeking, and convergence when paused.

The supported interchange subset is triangle primitives, UV set 0, metallic/roughness materials, normal/emissive/base-color textures, texture transforms/wrapping, punctual lights, cameras, skinning, morph targets, and glTF clip interpolation. Extra UV sets require offline baking. Alpha BLEND is prepared as MASK with cutoff 0.1; transmission and volumetric materials are outside this version. This approximation is recorded in material extras. The `KHR_materials_unlit` and other specialized material extensions are not implemented.

Catalog smoke checks accept `CAPTURE_WIDTH`, `CAPTURE_HEIGHT`, `CAPTURE_FRAMES`, `CAPTURE_PROFILE`, and `CAPTURE_PREFIX`. Use a distinct prefix for small smoke images so they do not overwrite high-resolution review captures.

The Stanford PLY import uses explicit forward/up axes ([Blender PLY operator documentation](https://docs.blender.org/api/4.3/bpy.ops.wm.html)). Overview cameras fit the complete bounds, movement and focus defaults follow model size, and Armadillo has a front camera/light preset. Source scan units are retained.
