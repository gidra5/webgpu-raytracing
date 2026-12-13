# Visibility boundary diagnostics

Enable **Debug → Diagnostic views → Visibility boundaries (diagnostic)**. This
requires the adaptive perspective cache with secondary planes or views enabled.
It does not change light transport, sample retention, or radiance reconstruction.

**Direct local cell models** is enabled by default under that checkbox. Disable
it to run the previous sparse hierarchy/global-query diagnostic. Only the selected
representation is allocated; changing modes releases the other one.

The direct path requires a caller-supplied plane/layer/cell address. It evaluates
that local surface/boundary model; it does not discover arbitrary occluders along
the full segment. Unknown or unsupported queries return `visibility: -1` and the
`Unknown` flag, with null filtered values/gradients. Successful local evaluations
retain both `Local` and `Incomplete` flags and remain approximations.

The canvas overlay shows cyan boundary cells and orange complex/uncertain cells
in the selected Forward depth layer. A newly built field becomes visible on the
next frame. Scripted query segments are yellow; available endpoint gradients are
green and magenta. Gradient line lengths are normalized for display.

Local models are written during geometry rasterization and reused on stationary
frames. The hierarchy comparison mode still rebuilds its separate structure.
Turning the feature off releases its model attachments and diagnostic resources.
Incremental allocations appear under Diagnostics in the Memory tab; there is no
additional memory-budget setting.

## Geometry candidate reduction

The renderer uses `depth32float` attachments without stencil. An eight-layer
build with all projections still takes 24 render passes and skips 21 fullscreen
coverage draws. Stencil variants are available in development benchmarks.

Geometry now has shared local-space bounds for contiguous chunks of at most 64
triangles. The bounds are computed once after geometry upload, and recomputed
after mesh deformation. Instances share mesh bounds and supply their current
transform; camera motion does not rebuild the mesh bounds.

For each projection, the GPU first frustum-culls these chunks and stably compacts
their instance references. A projection uses one indirect instanced draw, rather
than one draw per scene instance. The three compaction stages are filter/local
scan, group prefix, and scatter. They preserve original object/triangle order,
including depth ties. Counts remain on the GPU; no rendering readback is needed.

Large scenes also filter between peels:

1. Reduce the preceding raster output over 4×4 tiles, then build a minimum mip
   hierarchy. Forward uses occupied depth. The other five views use the minimum
   depth required to pass the next peel. Missing surfaces contribute +MAX.
2. Visit only chunks retained by the preceding peel. Project each chunk's bound
   and round inward to the range of pixel centers it could cover, allowing
   1/16 pixel plus a transform-error margin. Skip empty ranges. Query the
   enclosing hierarchy blocks (at most four texel reads).
3. Retire a chunk when its footprint is exhausted, or its farthest possible depth
   is in front of the preceding occupied depth. Conservatively retain uncertain
   near-plane bounds and borderline depths.
4. Compact survivors and update the next indirect draw. The fragment shader
   still rejects exhausted pixels and applies the per-pixel depth test.

The packed views store the next peel threshold in the unused fourth word of
`rgba32uint`. This keeps the original depth, face and instance in the first
three words. Camera projections use the existing depth epsilon. Auxiliary
projections use the previous surface's normal, its projected depth span and
the point accuracy limit. Computing the threshold at the winning surface lets
the next peel apply it before fetching material data, without reconstructing
the previous triangle's normal. Forward retains its full normal and depth.

The `temporal` benchmark mode adds conservative reuse to the initial frustum
test. At an anchor pose it marks a group of 128 chunks skippable only if every
chunk lies outside a frustum plane by more than the allowed pose change. A
world point x moves at most ‖ΔR‖F ‖x‖ + ‖Δt‖ in camera space. The test uses
a matrix difference bound of 0.04 and a translation difference bound of 0.25
world units, plus numerical padding. Crossing either bound or changing the
history revision refreshes the groups. No previous depth or occlusion decision
can suppress newly revealed surfaces. A stationary, unchanged scene still
reuses the entire G-buffer.

This is conservative chunk rejection, not an exact list of triangles contributing
to the next image. A chunk spanning several surfaces or a large depth range can
survive several peels. Some already-consumed triangles therefore remain in a
surviving chunk. Partially hidden triangles must remain eligible wherever they
can supply a later peel; simply deleting every triangle seen previously is unsafe.

The per-peel hierarchy is reused for each atlas, rather than stored per layer.
At 1440p its tiled form needs about 2.1 MiB across the three atlases. Two compact
candidate arrays per projection contain only chunk-instance indices; no persistent
transformed vertices or ray/path state is added. All this scratch is released
with the geometry maps. Small scenes use chunk culling and batched submission
without the depth hierarchy. The automatic cutoff is 4,096 instanced chunks
(~262k triangles at full chunk occupancy), a heuristic between the measured
small reference workload and the large scenes; it is not a universal crossover.

Development benchmark modes are `RASTER_MODES=legacy,chunks,depth,temporal` (or `auto`).
`legacy` retains whole-instance culling and old draw submission; `chunks` isolates
chunk frustum culling/batching; `depth` adds per-peel filtering. All use identical
atlas layouts, shaders' fragment acceptance, and depth-only attachments.
`RASTER_MOTION=1` cycles through 16 translated camera poses, one per submission.
Inspection reads the sixth pose after seeding history with the first.
For an isolated
comparison, use `PEEL_LAYERS=8`, `RASTER_LOCAL=0`, and `RASTER_INSPECT=1` with
`scripts/benchmark-raster-batches.mjs`. `RASTER_WIDTHS=128,512,2560` optionally
selects resolutions. Inspection happens after timing: it reads actual per-peel
indirect counts and hashes every geometry/identity texture layer. Hash equality
against legacy is required; it does not allocate persistent telemetry or add
rendering counters. GPU spans exclude scene loading, initial bounds construction,
compilation, inspection, cache maintenance and lighting.

RTX 3070 medians, eight layers in all six views and their auxiliary planes,
diagnostic visibility models **off**. These are full geometry-build GPU spans
using only start/end timestamps (`coarseSpanMs`), including culling, reduction,
draws, clears and inter-pass gaps:

| Scene     | Resolution |    Legacy | Chunk culling + batched draws | With per-peel depth filtering |
| --------- | ---------- | --------: | ----------------------------: | ----------------------------: |
| Reference | 128×96     |   0.87 ms |                       0.76 ms |                       1.69 ms |
| Reference | 512×384    |   1.17 ms |                       0.91 ms |                       1.56 ms |
| Reference | 2560×1440  |   3.41 ms |                       3.38 ms |                       6.26 ms |
| Bistro    | 128×96     |  33.52 ms |                      23.27 ms |                      14.46 ms |
| Bistro    | 512×384    |  34.72 ms |                      25.41 ms |                      18.96 ms |
| Bistro    | 2560×1440  |  50.80 ms |                      43.89 ms |                      41.43 ms |
| Emerald   | 128×96     |  93.84 ms |                      68.04 ms |                      36.65 ms |
| Emerald   | 512×384    |  97.38 ms |                      71.87 ms |                      50.93 ms |
| Emerald   | 2560×1440  | 134.78 ms |                     116.66 ms |                      99.04 ms |

The automatic policy selects the middle column for Reference and the final
column for these large scenes. At 1440p this reduces the large-scene geometry
build by 18.4% / 26.5%, with a much larger proportional reduction at small
resolutions. It does not make the full renderer run at 30 FPS: lighting and cache
costs are excluded, and these expensive rebuilds are reused while stationary.

Every geometry/identity texture layer matched legacy **byte-for-byte** in all
nine scene/resolution combinations, for both chunk variants. No GPU errors were
reported. The eight-layer fixture also compares the diagnostic model payloads
exactly, including exhausted layers; the multi-workgroup test checks stable
compaction with partial groups, front-chunk retirement and empty coverage.
The final six-file GPU/renderer suite passed all 17 tests; typecheck, production
build and formatting checks passed as well.

At 1440p, summed surviving chunks across projections were:

| Peel (zero-based) |  Bistro | Emerald |
| ----------------: | ------: | ------: |
|                 0 | 153,933 | 529,375 |
|                 1 | 153,690 | 518,924 |
|                 2 | 147,340 | 488,949 |
|                 3 | 133,586 | 448,143 |
|                 4 | 119,414 | 384,568 |
|                 5 | 101,554 | 336,248 |
|                 6 |  90,413 | 305,820 |
|                 7 |  82,573 | 268,039 |

The chunk-only variant submits the peel-zero population at every peel. These
are submitted chunk instances across projections, not unique triangles or
per-pixel sample counts. The GPU invokes up to 64 triangles per submitted chunk;
padding in a mesh's final chunk exits before fetching geometry. Working storage
above the legacy path adds 0.09 MiB / 11.80 MiB / 37.27 MiB for Reference / Bistro /
Emerald at this resolution, excluding shared mesh-chunk metadata (allocated in
all benchmark variants). Geometry target sizes are unchanged. Initial metadata
construction belongs to scene upload; camera rebuilds reuse it.

Raw reports: `.cache/raster-geometry-tiled-reference/results.json`,
`.cache/raster-geometry-tiled-bistro/results.json` and
`.cache/raster-geometry-tiled-emerald/results.json`. Each contains timing samples,
per-projection/per-peel candidate counts, and SHA-256 hashes by texture layer.
The earlier full-resolution hierarchy experiment is retained under
`.cache/raster-geometry-reference` and `.cache/raster-geometry-bistro`; the tiled
hierarchy reduces its memory by approximately 16× without materially changing
the measured crossover. The initial Bistro experiment also measured diagnostic
models at 1440p (257.17 / 249.28 / 242.30 ms). The following stencil experiments
use the final tiled hierarchy.

## Moving camera and tighter projected bounds

The [Deep G-buffers paper, section 2.3](https://casual-effects.com/research/Mara2016DeepGBuffer/Mara2016DeepGBuffer-extended-small.pdf)
uses an estimate of first-layer depth to generate two layers simultaneously.
Our implementation keeps sequential peels and applies the current frame's
separation threshold during chunk filtering in the packed atlas. It avoids
relying on previous-frame visibility around disocclusions.

RTX 3070, 1920×1080, depth axis 128, eight layers on all 30 projections,
visibility diagnostics off. These are median GPU times for the geometry build
over 16 camera translations per variant, with stencil disabled throughout.
The initial Emerald run overlapped the end of a separate GPU test, so the
timings are indicative. The chunk counts sum all projections and layers at
the inspected pose.

| Scene              | Original | Tighter bounds and separation | Also reuse culling | Submitted chunks before → after |
| ------------------ | -------: | ----------------------------: | -----------------: | ------------------------------: |
| Bistro exterior    | 31.37 ms |                      27.24 ms |           27.21 ms |               980,375 → 751,267 |
| Emerald Square day | 81.95 ms |                      70.30 ms |           69.30 ms |           3,253,519 → 2,548,917 |

The inspection hashes matched for every layer in both scenes after excluding
the newly populated fourth word in the packed atlas. An earlier run with
only the packed threshold saved about 1–2% on these scenes. Temporal rejection
had inconsistent timing gains, so it remains a development benchmark mode.
Raw results are under `.cache/guard01-*` and `.cache/foot02-*`.

## Stencil generation during depth reduction

The development benchmark can pack the previous peel's coverage during the
4×4 minimum-depth reduction. Each invocation writes one 32-bit word per tile
row, with one byte per pixel. An encoder copy transfers that buffer to the
stencil aspect of the matching atlas before the next render pass. That pass
loads stencil and clears depth independently. The three atlases reuse 6.42 MiB
of row-aligned buffer storage at 2560×1440. An eight-layer build replaces 21
fullscreen draws with 21 buffer-to-texture copies.

Run `node scripts/benchmark-raster-batches.mjs` with `RASTER_STENCIL_COPY=1`,
`PEEL_LAYERS=2,8`, `RASTER_WIDTHS=2560`, `RASTER_INSPECT=1`, and no
`RASTER_MODES` override. Choose `RASTER_SCENE=reference`, `bistro-exterior` or
`emerald-day`, using a separate `RASTER_OUTPUT` directory per scene. Set
`RASTER_LOCAL=0` to omit diagnostic model writes on the large scenes.

All three modes share the same attachments and depth-aware chunk filtering.
The unmasked mode clears stencil to pass every pixel. The fullscreen mode
generates coverage within each render pass. Only the copy mode writes and
copies packed bytes. Forcing depth filtering on Reference makes this comparison
more expensive than its automatic small-scene path, which skips the hierarchy.
The benchmark alternates the modes in forward and reverse order. Use
`coarseSpanMs` for comparisons because the individual pass timers exclude
encoder copies. Geometry and identity hashes are collected separately after
timing with diagnostic models disabled.

Median geometry rebuild times in milliseconds on the RTX 3070 at 2560×1440
with all views and planes enabled. Reference used 24 samples of eight builds
per mode. Each large scene used 12 samples of one build per mode.

| Scene                                 | Layers | Unmasked | Fullscreen | Packed copy |
| ------------------------------------- | -----: | -------: | ---------: | ----------: |
| Reference                             |      2 |     1.49 |       1.64 |        1.66 |
| Reference                             |      8 |     5.88 |       6.14 |        7.18 |
| Reference with visibility diagnostics |      2 |     3.29 |       3.43 |        3.45 |
| Reference with visibility diagnostics |      8 |    10.39 |       9.90 |       11.67 |
| Bistro                                |      2 |    10.49 |      10.76 |       10.65 |
| Bistro                                |      8 |    40.72 |      41.49 |       42.15 |
| Emerald                               |      2 |    27.29 |      27.50 |       27.38 |
| Emerald                               |      8 |    99.43 |      99.06 |      100.60 |

At eight layers the copy was slower than the draw in every scene, including
each six-sample block averaged by mode. At two layers the small differences
on the large scenes varied in sign between blocks. The copy stays benchmark-only.
All six comparisons with diagnostics off produced matching geometry and identity
hashes. The GPU tests also check diagnostic model equality and read back a 17×13
stencil including partially covered tiles and an exhausted peel.

Raw results live in `results.json` under `.cache/stencil-copy-reference`,
`.cache/stencil-copy-bistro-exterior`, and `.cache/stencil-copy-emerald-day`.

### Stencil comparison with local visibility models enabled

The fragment shader builds a boundary model before its final discard so all
lanes can participate in quad operations. Stencil can skip some of this work
where the previous peel was empty. Occupied pixels still run the shader, even
if their fragments subsequently fail the peel test. The extra four RGBA32F
outputs also add 64 bytes of target storage per cell, including empty cells.

The following GPU timings include model construction in the geometry pass.
Visibility queries, scene loading and light transport are excluded. The
protocol above used `RASTER_LOCAL=1`, `RASTER_WIDTHS=512,2560` and
`PEEL_LAYERS=2,4,8` with 12 samples per mode. All values are in milliseconds.

| Scene   | Resolution | Layers | Unmasked | Fullscreen | Packed copy |
| ------- | ---------- | -----: | -------: | ---------: | ----------: |
| Bistro  | 512×384    |      2 |     7.32 |       7.95 |        7.97 |
| Bistro  | 512×384    |      4 |    14.13 |      14.47 |       14.59 |
| Bistro  | 512×384    |      8 |    24.37 |      23.94 |       23.97 |
| Bistro  | 2560×1440  |      2 |    21.47 |      21.51 |       21.51 |
| Bistro  | 2560×1440  |      4 |    42.67 |      43.26 |       43.29 |
| Bistro  | 2560×1440  |      8 |   258.34 |     253.40 |      254.92 |
| Emerald | 512×384    |      2 |    19.44 |      19.57 |       19.42 |
| Emerald | 512×384    |      4 |    37.87 |      37.15 |       37.30 |
| Emerald | 512×384    |      8 |    67.85 |      64.88 |       66.02 |
| Emerald | 2560×1440  |      2 |    48.20 |      48.58 |       48.33 |
| Emerald | 2560×1440  |      4 |    97.86 |      98.18 |       97.83 |
| Emerald | 2560×1440  |      8 |  1258.39 |    1317.72 |     1247.99 |

The eight-layer 1440p runs showed substantial memory pressure. System-wide
shared adapter memory reached about 1.3 GiB on Bistro and 1.7 GiB on Emerald.
The order of the three variants varied between blocks of samples. These runs
give no reliable evidence that switching masks would resolve the slowdown.
The raw reports are in `.cache/stencil-vis-bistro-exterior/results.json` and
`.cache/stencil-vis-emerald-day/results.json`. Windows memory samples in
`.cache/stencil-vis-memory.csv` show the last **completed** result at each poll.

The follow-up used `RASTER_WIDTHS=1920`, `PEEL_LAYERS=8` and left
`RASTER_LOCAL` unset to run both variants with the same camera, depth axis
of 128 and per-peel filtering. Shared usage stayed around 200 MiB during
model builds. Median GPU times for the full 1920×1080 geometry rebuild follow.

| Scene   | Visibility models | Unmasked | Fullscreen | Packed copy |
| ------- | ----------------- | -------: | ---------: | ----------: |
| Bistro  | Off               |    31.10 |      31.29 |       32.06 |
| Bistro  | On                |    56.08 |      55.90 |       58.09 |
| Emerald | Off               |    81.26 |      81.77 |       81.93 |
| Emerald | On                |   157.90 |     153.33 |      155.91 |

With models enabled on Emerald, the fullscreen mask saved 4.57 ms (2.9%)
and beat unmasked rendering in all six interleaved blocks when averaging the
two timings per mode in each block. On Bistro the median difference was only
0.18 ms. The packed copy showed no consistent advantage over the fullscreen
mask. All four large-scene runs finished without reported WebGPU errors.
The model timings exclude readback and do not compare image hashes.

Raw reports are in `.cache/stencil-vis1080-bistro-exterior/results.json` and
`.cache/stencil-vis1080-emerald-day/results.json`. Adapter memory samples
are in `.cache/stencil-vis1080-memory.csv`.

## Raster/quad build and stencil baseline

In the historical stencil baseline each atlas uses a depth/stencil attachment. Before a deeper peel's
geometry draws, a fullscreen triangle reads the preceding peel's geometry (or
packed identity) and writes stencil 1 only where a surface exists. Cleared stencil
0 rejects exhausted pixels. Layer zero starts fully enabled. The geometry shader
only reads the stencil; it never writes it. This keeps stencil updates separate
from alpha/peel discards and quad calculations, allowing early rejection.

The coverage triangle runs inside the same render pass, disables all color and
depth writes, and adds no render pass, counter, worklist, or CPU readback. Viewport
and scissor isolation remain intact. A pixel cannot become occupied again after
an empty peel because later shaders also retain their previous-layer validity
checks. The optional `depth32float-stencil8` device feature preserves the former
32-bit depth precision when available; other devices use `depth24plus-stencil8`.

Secondary views now follow `gBuffer.layers` above their minimum of two peels.
Setting depth layers to eight therefore creates eight peels in every enabled view
and plane. At eight layers the batched layout uses 24 render passes (eight each
for Forward camera, Forward auxiliary atlas, and additional-view atlas). The
interactive default layer count is unchanged.

The eight-layer GPU fixture compares stencil-disabled serial rendering against
stencil-enabled batching in all six directions, using six nested surfaces followed
by two empty layers. Its model records match bit-for-bit. The geometry culling
fixture also compares IDs, signed auxiliary peels and alpha-discarded surfaces.

The 2/4/8-layer comparison uses `PEEL_LAYERS=2,4,8` and
`RASTER_OUTPUT=.cache/raster-peel-stencil` with
`scripts/benchmark-raster-batches.mjs`. Both modes keep batching enabled; only
the stencil coverage mask differs. Median full geometry-build GPU spans at
2560×1440, including culling and inter-pass gaps, were:

| Layers in every view | Visibility models | Unmasked | Stencil masked |
| -------------------- | ----------------- | -------: | -------------: |
| 2                    | Off               |  1.05 ms |        1.19 ms |
| 4                    | Off               |  1.90 ms |        2.00 ms |
| 8                    | Off               |  3.57 ms |        3.30 ms |
| 2                    | On                |  2.74 ms |        2.87 ms |
| 4                    | On                |  4.96 ms |        4.59 ms |
| 8                    | On                |  9.31 ms |        7.14 ms |

At eight layers with models enabled, 128×96 measured 0.97 / 0.97 ms and 512×384
measured 1.24 / 1.28 ms (unmasked / masked). Mask preparation does not pay for
itself in those smaller workloads. At 1440p it reduces the eight-layer model
build by about 23%. It does not eliminate triangle transformation, draw setup,
or attachment clears, so deeper peels still add work. A first version carrying
coverage in alternating writable stencil bits showed almost no benefit; the
retained implementation builds a read-only geometry mask from the prior peel.

Eight-layer 1440p color targets allocate about 1,101 MiB without diagnostic
models and 4,354 MiB with them; these figures exclude temporary depth/stencil
attachments, lighting records and the stable sample pool. The benchmark only
builds geometry, rather than allocating a full lighting cache. Raw results are
in `.cache/raster-peel-stencil/results.json`; the writable-stencil experiment is
retained as `.cache/raster-peel-stencil/carried-bits-results.json`.

### Full Bistro and Emerald Square

`RASTER_SCENE=bistro-exterior` and `RASTER_SCENE=emerald-day` select full prepared
assets, their catalog camera/settings, and real BC7 material arrays, including
alpha cutouts. The reference run has no material images. The large-scene protocol
uses one build per sample and eight measured samples per mode, alternating modes
after warm-up. This avoids placing eight large-scene rebuilds in one submission.
All 128×96, 512×384 and 2560×1440 / 2, 4, 8 layer combinations were measured,
with diagnostic models both off and on. No GPU errors were reported.

| Scene              | Instances | Unique triangles | Instanced triangles | Scene GPU resources before raster targets |
| ------------------ | --------: | ---------------: | ------------------: | ----------------------------------------: |
| Bistro exterior    |     1,591 |        2,829,226 |           2,829,226 |                                 1,594 MiB |
| Emerald Square day |     2,479 |        2,691,019 |           9,996,068 |                                 1,969 MiB |

Median full geometry rebuilds at 2560×1440, **diagnostic models disabled**:

| Scene   | Layers in every view |  Unmasked | Stencil masked |
| ------- | -------------------: | --------: | -------------: |
| Bistro  |                    2 |  12.07 ms |       12.29 ms |
| Bistro  |                    4 |  24.38 ms |       24.89 ms |
| Bistro  |                    8 |  48.82 ms |       49.34 ms |
| Emerald |                    2 |  32.30 ms |       32.58 ms |
| Emerald |                    4 |  65.83 ms |       66.37 ms |
| Emerald |                    8 | 133.07 ms |      132.74 ms |

With eight layers and models disabled, unmasked builds at 128×96 / 512×384 were
32.70 / 33.92 ms for Bistro and 92.90 / 96.52 ms for Emerald; stencil differences
were negligible. Layer count produces nearly linear scaling even at tiny
resolutions. This points to repeated geometry/draw work that a pixel stencil
cannot remove, rather than attributing all scene scaling to fragment shading.
These are rebuild costs; stationary frames reuse the geometry maps.

Eight-layer 1440p builds with diagnostic models enabled measured 260.06 / 255.20 ms
for Bistro and 1113.61 / 1174.61 ms for Emerald (unmasked / masked). These cases
are memory-sensitive: during Emerald, Windows GPU Adapter Memory counters reached
6,844 MiB dedicated usage, 1,688 MiB shared usage, and 8,153 MiB total committed
(independent maxima). Shared usage was around 35–104 MiB in the lighter cases.
Shared-memory pressure makes these poor isolated stencil-speed comparisons.

Scene load/preparation and upload were separate from all GPU rebuild timings:
Bistro took 50.61 s to load/prepare and 17.52 s to upload; Emerald took 58.37 s
and 21.93 s. These include full source-detail parsing, acceleration-cache loading,
and actual texture uploads, rather than a renderer's entire initialization.

Raw reports: `.cache/raster-peel-bistro/results.json` and
`.cache/raster-peel-emerald/results.json`. Emerald's system-wide Windows memory
samples are in `.cache/raster-peel-emerald/os-memory.csv`. Those include browser
and desktop usage and are distinct from the app's tracked allocations.

Independent projections now share render passes. Forward's four auxiliary
planes occupy disjoint atlas rectangles and render together per peel; Forward's
camera image retains a separate pass. All five additional views and their
auxiliary planes share a second atlas and one render pass per peel. These packed
projections use reversed depth consistently, so the entire depth attachment is
cleared once per peel. Each projection sets both viewport and scissor; unrelated
tiles cannot overwrite each other's geometry or depth. Previous-peel reads use
the same atlas coordinates in the preceding array slice.

For the benchmark's one Forward layer and two additional-view peels this reduces
55 render passes to four. With two Forward layers it uses six. Deeper peels remain
dependent on earlier peels. Instance culling remains two separate compute passes;
the number of submitted per-instance draws is unchanged. There are no CPU waits
between the rendering passes. Geometry queries and visibility snapshots translate
plane-local coordinates to their atlas tiles without a copy or gather pass.

`scripts/benchmark-raster-batches.mjs` compares serialized versus batched draws
using identical textures, shaders, projection settings and culling. Serial mode
is a development-only measurement switch and allocates no alternate buffers.
The benchmark also records the elapsed GPU span of the entire build, including
culling and inter-pass gaps; summing individual render timestamps alone excludes
those gaps. GPU warming and repeated builds reduce idle-clock distortion.

On the RTX 3070, the warmed alternating comparison measured these median times
per geometry rebuild (twenty samples per mode, eight builds per sample):

| Resolution / auxiliary depth | Visibility models | Serial raster | Batched raster | Serial full GPU span | Batched full GPU span |
| ---------------------------- | ----------------- | ------------: | -------------: | -------------------: | --------------------: |
| 128×96 / 16                  | Off               |      0.404 ms |       0.115 ms |             0.987 ms |              0.208 ms |
| 128×96 / 16                  | On                |      0.468 ms |       0.134 ms |             1.195 ms |              0.269 ms |
| 512×384 / 64                 | Off               |      0.419 ms |       0.131 ms |             0.997 ms |              0.244 ms |
| 512×384 / 64                 | On                |      0.386 ms |       0.151 ms |             0.982 ms |              0.328 ms |
| 2560×1440 / 128              | Off               |      0.707 ms |       0.476 ms |             1.250 ms |              0.672 ms |
| 2560×1440 / 128              | On                |      1.587 ms |       1.324 ms |             2.492 ms |              1.884 ms |

Full-span columns use a separate comparison with only two boundary timestamps
around the entire sample and no internal per-pass timestamp instrumentation.
Raster columns sum detailed per-pass timestamps. Rows are separately warmed comparisons; different rows can run at different GPU
clocks, so do not infer model overhead by subtracting rows. The sustained warm-up
also explains why these tiny-pass times are lower than the earlier idle-clock
capture. Both modes use the new atlases; this isolates batching rather than
claiming a timing-equivalent recreation of the old attachment layout. No GPU
errors were reported. Raw results: `.cache/raster-batches/results.json`; the
initial single-build measurements with idle-clock transitions are retained in
`.cache/raster-batches/idle-clocks-results.json`.

Enabling local visibility adds four `rgba32float` render targets to each existing
G-buffer pass: Forward, Forward auxiliary planes, and every secondary view/plane
and peel. They are four array slices of one model texture per raster atlas, so
query bindings remain small. Depth testing selects geometry, IDs, and model
outputs together. No unordered fragment storage-buffer writes are used.

The fragment shader constructs a local model from its interpolated world point,
geometric normal, barycentrics and world-space primitive vertices. World/barycentric
derivatives estimate pixel footprint and nearby finite primitive edges.
`quadSwapX`, `quadSwapY`, and `quadSwapDiagonal` exchange coverage and model values
within the fragment quad. The model and inside orientation are written immediately
with the G-buffer outputs. Invalid domain, alpha, and peel tests are accumulated
before quad operations; discard occurs afterwards so exchanges run uniformly.

**Quad semantics differ from the old neighborhood gather.** A fragment quad
contains invocations of the same primitive, including helper invocations. It does
not expose the final neighboring depth winners from other primitives. The model
therefore describes primitive-local coverage, can expose internal triangle edges,
and does not resolve cross-primitive depth discontinuities. Missing pixels stay
missing; helpers do not write framebuffer pixels. This is not a 5×5 resolved-image
gather or an object-level silhouette representation. Rendering still does not
consume these approximate diagnostic answers.

See the [WGSL quad-operation specification](https://www.w3.org/TR/WGSL/#quad-operations)
and [Chrome subgroup support](https://developer.chrome.com/blog/new-in-webgpu-134).
The implementation requests the optional `subgroups` device feature. Local raster
models also require six color attachments, 88 color bytes per sample, and enough
array layers. Unsupported configurations report the diagnostic as unavailable;
ordinary rendering and the hierarchy mode remain available.

There is no `vlBuild` or `vlGather` compute entry, raw model buffer, per-cell
construction scratch, population readback, or post-raster build dispatch. The
controller only validates layout and updates metadata; it does not wait for GPU
completion to build local models. Snapshot readbacks remain explicit diagnostics.

Each model is 64 bytes: endpoint A + signed state, endpoint B + filter support
radius, surface plane, and support center + domain radius. State 0 is empty,
1 is interior, ±2 is boundary with inside orientation, 3 is uncertain, and 4 is
unsupported cutout. Cleared render targets encode missing pixels. Scaled cache
layers directly sample their corresponding raster-center pixel. The query reads
four model texels and evaluates the existing local formula; it does not fetch
triangles or traverse a hierarchy.

For compatibility, `visibilitySnapshot().models` expands those texture records
into the previous 128-byte inspection format on the CPU. That expanded array is
not GPU construction storage. Tests verify nearest-depth and successive-peel
models with both primitive draw orders, plus scaled snapshot addressing.

Benchmark model construction now belongs to `fusedGeometryRasterGpuMs` (and the
separate culling field) in `localComparison.construction.warm`. Post-raster field
GPU time is zero, not a claim that model building is free. Compare the combined
G-buffer raster cost with the baseline raster passes. `renderFrameWallMs` includes
whole-frame preparation/compilation/work; the controller's small `wallMs` is only
metadata bookkeeping and must not be presented as model construction latency.

Before pass batching, the 128×96 reference rerun (five warm samples) measured median baseline G-buffer
raster time of 1.736 ms and fused raster/model time of 2.475 ms, about 0.739 ms
additional raster work in this run. Post-raster construction used zero GPU
dispatches. Model storage was 2,457,968 bytes (2.34 MiB including small controller
bindings), versus 8.24 MiB for the previous compute-built direct representation.
The whole warm frame median was 4.90 ms in this minimal-lighting preview; this is
not a full-resolution renderer frame-rate measurement.

For the same 4,096 supplied-address `surface` rays, median query GPU times were
0.241 ms fused local / 11.609 ms hierarchy / 0.225 ms BVH. There were 106 unknown
local answers and 287 false-visible answers among the 3,990 answered queries,
with zero false-occluded answers in that batch. Internal primitive edges are an
important accuracy limitation of the quad-local semantics. The new path reduces
construction overhead and storage; these numbers do not establish better global
visibility quality or a universal query speedup. Raw results are in
`.cache/visibility-raster-quad/results.json`.

## Batch API

The native renderer and worker client expose the same method. In a development
page, the renderer is available through `window.rendererTest.renderer`.

```js
const results = await renderer.queryVisibility(
  [{ a: [0, 0, 1], b: [0, 0, -3], radius: 0.1 }],
  true
); // Optional, separately dispatched exact BVH reference.

const field = await renderer.visibilitySnapshot();
```

That example uses hierarchy mode. In the default direct mode, also supply the
candidate address, for example `cell: { plane: 0, layer: 0, x: 10, y: 10 }` on
each query. Addresses must refer to the currently rendered geometry. They can
come from an existing connection or a separately measured candidate-discovery
step; simply projecting an endpoint is not a general visibility test.

Enable diagnostics and render a frame first. `a` and `b` are world-space points;
`radius` is a nonnegative world-space circular footprint radius. Optional
`normalA` and `normalB` apply the existing endpoint offsets; nonzero input normals
are normalized and oriented toward the segment interior, so the intended endpoint
surfaces do not occlude their own connection. Inputs must be finite in float32.

Each result includes approximate binary `visibility`, nullable
`filteredVisibility`, nearest `boundaryDistance`, nullable `signedDistance`,
nullable `gradientA`/`gradientB`, source plane/layer/cell, boundary endpoints, and
flags. With the reference argument enabled, `referenceVisibility` supplies the
existing cutout-aware, two-sided geometric BVH result. Glass interfaces count as
geometric surfaces; this is not a transmittance query.

Flags are exported as `VisibilityFlag` from `src/visibility/types.ts`:

| Bit | Meaning                                           |
| --: | ------------------------------------------------- |
|   1 | Incomplete raster coverage; set for every query   |
|   2 | Complex or uncertain cell within the footprint    |
|   4 | Degenerate segment or boundary configuration      |
|   8 | Unsupported cutout boundary within the footprint  |
|  16 | Competing distinct boundary observations          |
|  32 | Filtered visibility and gradients unavailable     |
|  64 | Addressed local model, not a global segment query |
| 128 | Outside supported local model; visibility is -1   |

A clear result does not prove visibility. Missing peels, thin/subpixel geometry,
out-of-domain geometry, and hidden boundaries can cause approximation errors.
No rendering path currently consumes these answers. Unavailable gradients are
returned as `null`, not fabricated zero vectors. Radius zero requests binary
visibility without a filtered derivative.

## Previous compute-built direct representation (historical)

The new path has one 128-byte final model per cell, a persistent 128-byte-per-cell
construction buffer, and a four-byte overlay state per cell. Buffers are reused
while the grid layout stays unchanged. They resize only when layout changes and
are released on disable or mode change. At 33,056 cells these arrays occupy about
8.2 MiB, substantially more than the sparse hierarchy's roughly 0.26 MiB. The
benchmark includes construction scratch in its storage totals.

`vlBuild` reads the existing raster geometry and four neighboring observations.
It computes a surface plane, cell bounds and supported radius. A depth/normal
discontinuity estimates a clipped boundary line from its position in the raster
grid. It does not search the anchor triangle's edges. Coplanar tessellation is
therefore independent of boundary recovery, although subpixel edge position is
only estimated. Unsupported borders, cutouts and incompatible transitions are
uncertain.

`vlGather` visits a fixed 5×5 neighborhood during construction. It propagates
compatible boundaries into a two-cell halo and extends connected collinear
segments. Competing boundaries become uncertain. Missing cells can acquire a
nearby foreground boundary model; otherwise they stay unknown. Both passes are
submitted without a population-count readback or intervening CPU allocation.
No append counters or mip hierarchy are used by this path. Build completion is
still awaited to expose diagnostic timing/status; this is not a mid-build
dependency.

`vlQuery` directly indexes the final record supplied by `cell`, intersects its
stored plane, checks its local bounds/radius, and evaluates the boundary formula.
It performs no grid/hierarchy search, original triangle test, scene-geometry
load, or per-query reconstruction of cell bounds. The local GPU test instruments
geometry helpers and verifies zero geometry reads during queries. Finite
differences test endpoint gradients, and another check verifies buffer reuse.

The model is eight vec4 words: boundary endpoints/inside/identity at words 0–3,
surface normal and plane offset at word 4, support center/radius at word 5, and
world-space bounds at words 6–7. `visibilitySnapshot().models` exposes this dense
array as 32 floats per cell; reinterpret as uint32 for identity at floats 12–15.
Identity state is 0 missing, 1 interior surface, 2 single boundary, 3 uncertain.
The overlay state is 0 interior/missing, 2 uncertain, or `cellIndex + 4` for a
boundary model. The compact `boundaries` snapshot list is for inspection and
does not use that dense cell index.

Interior local models can return opaque visibility and zero derivatives. Invalid
addresses throw; valid addresses outside model support return unknown (-1).
Boundary distance is to the addressed local boundary, not the globally nearest
edge. Original-triangle/BVH tests run only through the separate optional oracle.

## Hierarchy representation

Every plane-layer retains its own cells and hierarchy. Four-connected neighbor
tests compare depth against both local surface planes, surface identity, and
geometric normals. Coplanar triangle/UV seams are not boundaries. A cell with a
transition selects one represented triangle-edge segment, clips it to the cell,
and stores its world-space endpoints and inward surface direction. Multiple or
unreconstructable candidates become uncertain cells. There is no mesh adjacency
table, global edge gathering, or radiance-record extension.

The sparse boundary payload is 64 bytes per accepted cell. A four-byte cell entry
is zero for no boundary, two for complex/uncertain, or `recordIndex + 4` for a
boundary. Surface and boundary min/max world-space bounds (including depth) are
reduced independently over 8×8 base tiles and their mip hierarchy. Each combined
hierarchy node is 64 bytes. Empty nodes have empty bounds. Bounds enclose the
represented geometry, not unobserved parts of the scene.

`visibilitySnapshot()` returns grid descriptors, cell entries, and interleaved
16-word boundary records. Each record has endpoint A at floats 0–2, endpoint B at
4–6, inward direction at 8–10, then four uint32 identity words at 12–15 (cell,
triangle, instance, state). Reinterpret the buffer as `Uint32Array` for identities.
Snapshots and query-result readbacks occur only through the explicit diagnostic
API; ordinary rendering has no diagnostic readbacks when disabled.

For a single boundary, the query computes a finite segment–edge closest pair,
orients its separation toward the locally visible side, and evaluates circular
footprint coverage. Its endpoint derivatives are `Vprime(d) * (1-s) * n` and
`Vprime(d) * s * n`. Local orientation inconsistent with the center visibility,
complex cells, competing boundaries, or degenerate contacts invalidate that
model. Overlapping/adjacent collinear observations can represent the same local
edge; disconnected segments are not automatically merged. No side probes or
multi-boundary subray estimator run in the fast query.

## Reproducing validation

```sh
npx vitest run tests/visibilityDiagnostics.spec.ts tests/visibilityRenderer.spec.ts tests/visibilityUI.spec.tsx
node scripts/benchmark-visibility-boundaries.mjs
```

The benchmark defaults to a 128×96 reference-scene geometry preview with all
secondary views/planes, depth resolution 16, and minimal diffuse lighting work.
It is a visibility experiment, not a full-resolution lighting benchmark. Override
`BOUNDARY_WIDTH`, `BOUNDARY_HEIGHT`, and `BOUNDARY_OUTPUT` as needed. Results are
written to `.cache/visibility-boundaries/results.json`.

It reports cold and warm build latency, field submission/completion latency,
allocated bytes, binary disagreement with BVH, filtered-model availability,
nearest-boundary error against exhaustive stored-edge evaluation, and sampled
filtered visibility/gradient errors. Exact comparisons and dense footprint rays
are validation work only. Gradient references use correlated disk samples and
finite differences, so their sampling and finite-step errors also affect the
reported difference. Field timing excludes shader compilation, result readback,
and the separately dispatched BVH reference; build latency includes cold shader
compilation on first use and excludes previously submitted rendering.

## Initial reference-scene measurements

The 128×96 preview on an RTX 3070 produced 33,056 cells, 442 sparse boundary
records, and 633 uncertain cells after a small camera translation. The field
used 268,368 bytes; with the 368-query batch and overlay resources, incremental
allocations totaled 339,176 bytes. Cold build latency was 10.13 seconds including
compilation, and the warm rebuild took 96.6 ms. Five field submissions averaged
37.4 ms, with a 116.6 ms maximum. These are end-to-end submission/completion
latencies, not timestamp-query measurements of shader execution alone.

Of 368 queries, 52 binary answers disagreed with the exact BVH reference (14.1%).
All 52 were false-visible results (the field missed an occluder); there were no
false-occluded results in this batch. The complete confusion matrix was 116
correctly occluded, 200 correctly visible, 52 false-visible, and zero
false-occluded. This does not establish one-sided error for other scenes.
Filtered values were available for 104 queries; every result retained the
incomplete-coverage flag. For 32 nearest-boundary checks, the largest distance
error against exhaustive evaluation of the same stored edges was 2.04e-7 world
units. This validates hierarchy traversal of stored observations, not recovery
of missing scene boundaries.

Four sampled visibility transitions had mean absolute filtered-visibility error
0.220 and maximum error 0.533 against dense BVH footprint rays. Across their 24
endpoint-gradient components, mean absolute error was 0.952 per world unit and
maximum error was 5.493. The synthetic single-edge test validates the analytic
formula and derivatives, but these reference-scene results show that the local
model is insufficiently reliable for rendering integration yet. Keep exact
fallback for uncertain cases in any future integration; first investigate the
accepted transition models with large errors. No renderer speedup is claimed.

## Query scaling versus BVH

Set `BOUNDARY_SCALING=1` for a resolution/query-count sweep, or
`BOUNDARY_SCENE_SCALING=1` for controlled triangle/instance scaling at 128×96.
Use a separate `BOUNDARY_OUTPUT` directory for each run. These modes add opt-in
GPU pass timestamps through the benchmark profiler; ordinary rendering remains
uninstrumented. Five warmed repetitions time both kernels on the same batches.
Compilation, CPU setup, readback, field construction, and overlay work are
excluded from GPU pass times.

The reference-scene resolution sweep used the same world-space query grid with
small deterministic jitter, all views/planes, and fixed secondary depth 16.
The following two tables are the baseline **before the pruning correction**
described below. Times are mean milliseconds for **field query / BVH binary
any-hit**:

| Field resolution |   256 queries | 4,096 queries | 16,384 queries |
| ---------------- | ------------: | ------------: | -------------: |
| 128×96           | 16.58 / 0.061 | 15.21 / 0.068 |  17.61 / 0.078 |
| 256×192          | 27.17 / 0.056 | 28.24 / 0.074 |  31.82 / 0.081 |
| 512×384          | 69.70 / 0.069 | 70.37 / 0.074 |  80.37 / 0.082 |

The field computes binary visibility, nearest boundary, filtered coverage, and
gradients together; BVH computes binary visibility alone. These are not equal
output workloads, but the field is clearly not an acceleration of binary
visibility in its current form. Query time grows strongly with field resolution
and only modestly over these batch sizes; this limited sweep should not be
extrapolated to arbitrary ray distributions or much larger batches.

The current query traverses every plane-layer hierarchy, scans up to 64 cells
in each candidate base tile, and reconstructs uncertain cell bounds while
searching for a globally nearest boundary. Those are concrete opportunities to
separate and reduce work before considering rendering integration; their
individual time shares have not been measured.

The controlled scene sweep kept resolution at 128×96 and used the same 4,096
world-space queries. Each scene shares one cube mesh across its instances.
Subdivision preserves the cube's exact surfaces and silhouette; the last case
increases the number of cubes within the same overall bounds.

| Unique mesh triangles | Instances | Instanced triangle total | Field GPU ms | BVH GPU ms |
| --------------------: | --------: | -----------------------: | -----------: | ---------: |
|                    12 |        64 |                      768 |        11.23 |      0.076 |
|                 3,072 |        64 |                  196,608 |        15.35 |      0.025 |
|                 3,072 |       512 |                1,572,864 |        25.46 |      0.027 |

These are simple instanced objects, not millions of unique triangles in a
production scene. BVH timing did not grow monotonically with triangle count;
raw triangle totals alone do not predict traversal cost. This sweep establishes
neither production-scene scaling nor a crossover at which the field wins.

The tessellated cases exposed a representation failure too: zero single-boundary
records were recovered, with 670 and 2,780 uncertain cells respectively, and no
filtered query gradients were available. The coarse case retained 479 boundary
records and 183 uncertain cells. Thus the field timings in those rows include
uncertain-cell processing, and do not represent equal-quality filtered answers.
The current per-triangle boundary reconstruction needs improvement for finely
tessellated surfaces before this can be treated as a general scene representation.

## Pruning correction

The baseline query used the same maximum-float sentinel for an empty edge box
and an unknown nearest-boundary distance. Testing `boxDistance <= nearest`
therefore accepted empty nodes. Uncertain-only nodes were also searched using
that unbounded distance even though they cannot supply a nearest boundary.
With no recovered boundary records, this forced traversal of every node and
all 33,056 cells for every query: 135,397,376 leaf-cell visits for 4,096 queries.
Each uncertain cell could also reconstruct its surface bounds during the scan.

The hierarchy now distinguishes real boundary records from uncertain patches.
Empty edge nodes are rejected; real boundaries participate in nearest-distance
search, while uncertainty is checked only within the requested footprint radius.
A GPU regression test verifies that an uncertain-only field queried from far
outside its bounds performs zero cell-surface reconstructions. Single-boundary
visibility and endpoint-gradient tests still pass.

After correction, the 4,096-query reference timings were:

| Field resolution | Baseline field GPU ms | Corrected field GPU ms | Rerun BVH GPU ms |
| ---------------- | --------------------: | ---------------------: | ---------------: |
| 128×96           |                 15.21 |                  11.35 |            0.056 |
| 256×192          |                 28.24 |                  19.15 |            0.068 |
| 512×384          |                 70.37 |                  39.60 |            0.071 |

The controlled scene rerun yielded field means of 13.47, 5.95, and 8.20 ms in
the same coarse-64 / tessellated-64 / tessellated-512 order. That run was noisy:
the last field pass reached 20.50 ms, and BVH means ranged from 0.077 to 0.258 ms.
These figures support correcting the pathological uncertain-only traversal,
but do not establish a precise scene-scaling curve or a universal speedup.

Remaining query work is substantial: searching all plane-layer hierarchies for
a global nearest edge, scanning candidate 8×8 tiles, repeatedly decoding cells,
transforming/intersecting their triangles, and reconstructing uncertain-cell
bounds that were already evaluated during field construction. Coverage and
gradient arithmetic occurs after this search. A bounded-footprint query with
precomputed uncertain bounds should be evaluated separately from the global
nearest-boundary diagnostic before assessing the intended low-cost approach.

## Construction timings

The normal benchmark and both scaling modes report construction independently
of query time in a `construction` object:

- `bvh.firstCpu` and `bvh.warmCpu`: fresh BLAS construction for each unique mesh,
  followed by TLAS construction for the instances, using the existing CPU
  builders. Five repeated fresh builds report separate BLAS/TLAS/total statistics.
  These are synchronous CPU elapsed times, including possible GC/preemption.
  The first measurement is not a guarantee of cold JIT or cold caches: scene
  preparation may already have built or deserialized acceleration structures.
- `geometryBvhPackAndUploadWallMs`: a separate geometry-uploader experiment,
  including packing mesh/BVH/instance data, TLAS creation, allocation and upload
  completion. It includes shared geometry work, so it is not a pure BVH build
  number and must not be added to the fresh CPU totals as disjoint work.
- `field.cold`: the first field build on this renderer, with wall time and GPU
  stages separately. Wall time includes first-use compilation, allocations,
  command setup, the population-count readback and waits. It excludes previously
  submitted rendering. GPU time sums only classification, scatter, base-tile
  bounds and mip reduction; each stage includes its pass count.
- `field.warm`: five rebuilds after small camera translations, with wall-time,
  GPU-time, raster and culling statistics, plus the individual stage timings in
  `samples`. The last pose returns to the standard query-benchmark position.
- `initialGeometryRaster`: the first frame's geometry-map raster passes. The
  cold field itself reuses those maps; later camera rebuild samples measure
  rerasterization separately in `geometryRasterGpuMs`. Culling is reported
  separately as `geometryCullingGpuMs` in the warm samples.
- `scenePreparationWallMs` and `rendererLoadAndPipelinesWallMs`: surrounding
  startup context, deliberately not labeled as BVH construction. These contain
  overlapping categories of preparation and must not be summed with the
  standalone rebuild/upload experiments as an overall startup time.

The BVH is unchanged for camera-only motion: no BVH rebuild or refit is required.
The current visibility field rebuilds after camera movement. Mesh deformation
and object-motion refit costs are not measured by these camera sweeps. Ordinary
renderer frames receive no extra profiling work from this benchmark change.

On the reference scene (25,226 unique triangles, 15 instances), the resolution
sweep produced the following median construction times over five warm samples.
CPU builds ran in Chrome on a Ryzen 7 3800XT; GPU passes ran on the RTX 3070.

| Resolution | Fresh BLAS CPU ms | Fresh TLAS CPU ms | Field wall ms | Field GPU ms | Raster GPU ms |
| ---------- | ----------------: | ----------------: | ------------: | -----------: | ------------: |
| 128×96     |             321.7 |               0.4 |          22.0 |        10.88 |         0.262 |
| 256×192    |             309.2 |               0.2 |          22.2 |        11.67 |         0.283 |
| 512×384    |             328.0 |               0.2 |          23.3 |        13.15 |         0.307 |

The first 128×96 field build took 9.29 seconds wall time including compilation.
Warm samples had substantial tails (mean wall time 30.84 ms versus median
22.0 ms), so all samples and both statistics are retained. Initial field and BVH
costs have different reuse lifetimes; compare amortized costs for the relevant
camera/scene update pattern rather than assuming both are paid every frame.
The standalone CPU rebuild samples do not replace the loader's prepared BVHs.

## Previous compute-built direct / hierarchy / BVH comparison (historical)

Both scaling modes and the normal benchmark now compare both representations.
The original `construction.field` and query fields remain the hierarchy baseline.
`localComparison.construction` reports cold/warm direct construction with stage
timestamps. Its storage total includes both dense buffers and the cell states.

`localComparison.batches` measures five warmed runs of exactly the same A/B rays
through `vlQuery`, the hierarchy query, and BVH any-hit. `surface` samples cells
with an interior or boundary model, `boundary` samples only boundary models, and
`mixed` samples all cells, including missing/uncertain ones. Reference runs use
256 / 4,096 / 16,384 queries; controlled scene cases use 4,096. Every batch reports
unknowns, available filtered values, false-visible and false-occluded counts.
Unknown (-1) is not counted as a correct answer or a disagreement.

Addresses are sampled directly from the dense records. They are supplied inputs
to all three kernels; neither BVH results nor hierarchy results choose them.
`addressPreparationWallMs` and `localSnapshotReadbackMs` report diagnostic setup
separately. **Candidate discovery is not included in direct query time.** No BVH
fallback for unknown results is timed by the local kernel. Each row uses matched
rays across the three methods, but the selected rays change with resolution or
scene. GPU clock/scheduling variation is visible between runs, so the tables are
measurements of these batches rather than a universal throughput claim.

Final reference-scene medians, five samples; query columns are GPU milliseconds
for 4,096 `surface` queries:

| Resolution | Direct build wall / GPU ms | Hierarchy build wall / GPU ms | Direct query | Hierarchy query | BVH query |
| ---------- | -------------------------: | ----------------------------: | -----------: | --------------: | --------: |
| 128×96     |                5.10 / 3.58 |                 18.10 / 10.50 |        0.131 |          10.051 |     0.169 |
| 256×192    |              12.60 / 10.96 |                 22.20 / 12.23 |        0.134 |          10.520 |     0.163 |
| 512×384    |                6.00 / 4.26 |                 23.90 / 12.45 |        0.013 |          19.161 |     0.045 |

Fresh CPU BVH builds in those reference runs had medians of 320–330 ms; camera
motion reused the existing BVH. Direct storage occupied 8.24 / 26.71 / 94.41 MiB
at the three resolutions, including construction scratch. The 128×96 sparse
hierarchy used approximately 0.26 MiB before query-batch allocations. Direct
addressing deliberately trades memory for less construction and query work.

Controlled scene scaling at fixed 128×96, again 4,096 `surface` queries:

| Unique triangles / instances | Direct build wall / GPU ms | Hierarchy build wall / GPU ms | Fresh BVH CPU ms | Direct query GPU ms | Hierarchy query GPU ms | BVH query GPU ms |
| ---------------------------- | -------------------------: | ----------------------------: | ---------------: | ------------------: | ---------------------: | ---------------: |
| 12 / 64                      |                6.00 / 3.42 |                 42.50 / 31.30 |             0.60 |               0.134 |                 13.640 |            0.162 |
| 3,072 / 64                   |                3.10 / 1.34 |                 39.70 / 28.77 |            29.30 |               0.058 |                  5.493 |            0.115 |
| 3,072 / 512                  |                4.00 / 1.19 |                 28.20 / 18.42 |            31.70 |               0.053 |                 10.782 |            0.136 |

These are 768 / 196,608 / 1,572,864 instanced triangles, not that many unique
triangles. Direct boundary-model populations were 126 / 126 / 108. The identical
first two populations show that coplanar tessellation no longer eliminates the
boundary representation; the old tessellated cases had zero recovered boundaries.
These controlled results are not a production Bistro benchmark.

Accuracy remains a limiting factor. The reference `surface` batches had
233 / 132 / 85 unknowns and 116 / 122 / 38 binary disagreements among the answered
queries. At 128×96 that is 63 false-visible and 53 false-occluded answers out of
3,863 answered queries (3.0%). Boundary-only probes were much worse: at 128×96,
1,913 were unknown and 996 of the 2,183 answered probes disagreed with BVH (45.6%).
The controlled cube `surface` probes all landed near estimated boundaries and
had 1,655 / 1,655 / 1,900 disagreements with no unknowns. Their positions are
deliberately close to raster-estimated edges; subpixel edge error and other
occluders outside the addressed model make these poor global visibility answers.
The new lookup is substantially cheaper, but **rendering does not consume it**.
Improved boundary precision/uncertainty and a measured candidate-discovery/fallback
path are still required before claiming a useful rendering acceleration.

Raw reports are in `.cache/visibility-local-final-resolution/results.json` and
`.cache/visibility-local-final-scenes/results.json`. GPU/model/renderer/UI tests,
typecheck and production build passed. Geometry-read instrumentation and endpoint
finite differences test the local kernel; renderer tests cover mode switching,
secondary views, stale-frame rejection and release on disable.
