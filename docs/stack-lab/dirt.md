# Stack and DIRT construction on the RTX 3070

**Keep Stack for the layered cache.** On both large scenes, the six-view Stack build took less GPU time than any of the tested DIRT configurations. The small Reference room reversed that result at coarse tile sizes. DIRT is interesting as a way to find candidate triangles for ray queries. Using it to populate the cache would still require intersecting candidates and resolving surfaces.

The [AUEB downloads page](https://graphics.cs.aueb.gr/graphics/downloads.html) provides both DIRT and MMRT. The [DIRT paper](https://graphics.cs.aueb.gr/graphics/docs/papers/DIRT-HPG2016.pdf) describes six perspective views, conservative rasterization, a depth hierarchy and linked lists of triangle IDs in depth buckets. A triangle can occupy several buckets. The earlier MMRT uses a cubemap of fragments and is closer to a deep G-buffer. Neither uses Stack's extra four side projections per view.

## Same opaque triangles and camera path

Median GPU milliseconds per moving build, 24 samples per cell. The first two columns use the same eight-layer Stack writer with the extra planes off and on. The DIRT columns use the authors' original construction shaders with eight buckets per tile. **Only 1×1 matches the base raster dimensions.** Larger tiles trade fewer lists for more candidates per tile during traversal. Eight buckets and eight resolved layers answer different queries.

| Scene                        | Stack 6 | Stack 30 | DIRT 1×1 | DIRT 2×2 | DIRT 4×4 | DIRT 8×8 |
| ---------------------------- | ------: | -------: | -------: | -------: | -------: | -------: |
| Reference · 25,226 triangles |    2.00 |     2.82 |     6.88 |     2.07 |     0.74 |     0.36 |
| Bistro exterior · 2,829,226  |   11.09 |    12.46 |    28.25 |    17.36 |    14.76 |    13.99 |
| Emerald Square · 9,996,068   |   21.33 |    23.72 |   210.19 |    54.93 |    50.91 |    50.61 |

We treated cutout cards as solid in both renderers to avoid mismatched alpha sampling. On Emerald that exhausted Stack's normal overflow pool at up to 317,409 requested pixels in a moving six-view build. The table uses the **expanded** benchmark control on Emerald only. It reserves ten overflow records per compact slot instead of five, with the same 16 inline hits and history rule. A separate replay checked every pose and recorded zero truncated stacks for all Stack rows in the table. That check detects exhausted lists, and does not measure surface recall or intentional history rejection.

## How much do secondary planes cost in the renderer?

These separate runs use the original Stack pool, the scenes' actual cutout materials and normal material splitting. Both scenes had zero truncated stacks on the validation path. Compare across each row. The DIRT runs above perform different alpha work.

| Normal materials | Six views | With 24 extra planes | Added GPU time |
| ---------------- | --------: | -------------------: | -------------: |
| Bistro exterior  |   8.94 ms |             10.28 ms |        1.33 ms |
| Emerald Square   |  16.79 ms |             19.97 ms |        3.18 ms |

Differences use unrounded medians. Secondary planes are 128 texels deep at the front, 64 at the back and 32 on the other faces. Their added cost was about 15% on Bistro and 19% on Emerald.

## What drives DIRT's cost?

On Emerald at 8×8 the demo spent 32.30 ms on depth and primitive attributes, 0.10 ms building mips and 18.19 ms filling lists. At 4×4 the total was only 0.30 ms higher. Both geometry passes still emit the scene to six viewports. Using coarser tiles alone does little to reduce this cost on dense meshes.

The demo writes twelve vec4s per triangle during the depth pass, about 1.79 GiB on Emerald. The paper also allows reuse of existing vertex data. The **reuse** experiment removes that write and reads three aligned positions per triangle straight from the input buffer. It changes the GLSL in memory. For every scene and tile size the two variants agreed on every measured allocation count and the number of occupied tiles per face at the final pose. These checks do not establish hit equivalence.

| Vertex reuse    |   1×1 |   2×2 |   4×4 |   8×8 |
| --------------- | ----: | ----: | ----: | ----: |
| Reference       |  6.24 |  1.78 |  0.63 |  0.38 |
| Bistro exterior | 26.84 | 15.87 | 13.30 | 12.59 |
| Emerald Square  | 66.32 | 49.04 | 45.15 | 44.66 |

**Memory pressure matters.** Full-resolution Emerald peaked at 263.77 million allocated slots, about 1.97 GiB for the ID pool alone. The shader advances its counter once per incoming invocation and again after each inserted node, so the allocation count exceeds live entries. The demo's 1×1 result is particularly sensitive to residency. Even at 8×8 we saw 187 ms with less desktop GPU memory available versus 51 ms in the repeat. The tables use the isolated repeat for the affected runs. Avoid extrapolating the 1×1 slowdown to an idle GPU with more VRAM.

## What changed in rasterisation-based progressive photon mapping?

The [2020 PPM paper, sections 3–5](https://graphics.cs.aueb.gr/graphics/docs/papers/RasterizationPPM-preprint.pdf#page=4) uses DIRT's sparse hit lists as a spatial index for camera hits. It projects a photon's footprint onto the ordinary G-buffer for primary hits and onto cubemap faces for subsequent bounces. The latter lets the photon reach a surface seen through a reflection or refraction. Each cell can hold many camera hits. Their actual positions determine whether they receive energy. This avoids a separate spatial index for the particles.

The [published Sponza comparison, Table 1](https://abasilak.github.io/papers/journals/vc2020/paper.pdf#page=10) reports 11.1 ms for construction versus 84.2 ms for an OptiX BVH (23.7 ms) plus a photon kd-tree (60.5 ms). It measures a different workload from the comparison with original DIRT below.

### Direct comparison with DIRT

The lead author's [2019 MSc thesis, sections 5.3 and 6.2–6.3](https://graphics.cs.aueb.gr/graphics/docs/Evangelou_Thesis.pdf#page=60) describes a separate general-purpose tracer. It retains per-cell depth buckets and hierarchical traversal, moves ray queries into a compute dispatch and writes primitive ID, distance and barycentrics directly into each ray record. This lets a caller skip DIRT's per-view hit lists, shading lists and masking passes. PPM specifically uses hit lists for photon splatting, so the two designs should be distinguished.

Published averages from [Tables 6.3–6.5](https://graphics.cs.aueb.gr/graphics/docs/Evangelou_Thesis.pdf#page=61) on an RTX 2080 Ti across seven closed scenes. The authors tuned parameters per scene and measured a single bounce of incoherent rays. The results combine architectural changes and tuning.

| Thesis configuration                           | Build ms | Million rays/s |
| ---------------------------------------------- | -------: | -------------: |
| Original DIRT reimplemented in the same engine |     10.0 |             27 |
| Revised tracer, viewer-centred cube            |      3.0 |             52 |
| Revised tracer, tuned cube placement           |      2.5 |             83 |
| Two orthographic views, median split           |      1.8 |             74 |
| Two orthographic views, tuned split            |      1.8 |             82 |

### Local construction check

The [PPM authors](https://abasilak.github.io/papers/journals/vc2020/paper.pdf#page=8) tuned 12–16 bins per cell for ray tracing. They identified 256² faces as a memory compromise and 512² for higher tracing speed. We tested those settings in the **original DIRT demo shaders**, with eight bins as a control. Each run uses six equal 90° faces, the front clip range, the same moving poses and opaque world-space triangles as above. Unlike the earlier tile sweep, the face dimensions are independent of the camera resolution.

| Median GPU build ms | 8 bins | 12 bins | 16 bins |
| ------------------- | -----: | ------: | ------: |
| Bistro 256²         |  15.31 |   16.16 |   16.80 |
| Bistro 512²         |  17.78 |   19.20 |   19.69 |
| Emerald 256²        |  53.51 |   53.14 |   53.18 |
| Emerald 512²        |  54.04 |   55.28 |   57.30 |

Additional bins increased peak ID allocations in all four cases. At 512², going from eight to sixteen bins cost 1.91 ms on Bistro and 3.26 ms on Emerald. A traversal benchmark would need to establish whether fewer triangle tests recover that time. These runs exclude the thesis tracer and photon mapping. The [detailed results](dirt-cube.csv) include the pool capacities, pass medians and P95. The report checks that the final occupied cell counts agree per face across bin counts.

To reproduce this sweep after exporting both scenes with the commands below, run

```powershell
foreach ($run in Import-Csv docs/stack-lab/dirt-cube.csv) {
    python scripts/benchmark-dirt.py $run.scene 1 $run.capacity --cube $run.side --buckets $run.buckets
}
node scripts/report-dirt.mjs --cube bistro-exterior emerald-day
```

## Measurement and reproduction

[Pass medians, P95, pool sizes and validation counts](dirt.csv) include the truncated production-pool stress case for transparency. Pass medians need not sum to total medians.

- Windows, GeForce RTX 3070 8 GiB, driver 621.24, Chrome 158.0.8127.108 and OpenGL 4.6. The Python host reads GLSL directly from the [authors' demo archive](https://graphics.cs.aueb.gr/graphics/downloads/DIRTDemo.zip). It never launches the demo executable.
- Both paths use the catalog camera, 2560 × 1440 front, 1280 × 720 back and four 360 × 360 views. Each sweep moves 0.2 units along world X and turns 0.04 radians over eight steps. After warmup, three sweeps contribute eight moving builds each. The reset pose is excluded.
- WebGPU timestamps span culling through resolve using the production map encoders, 0.75 deeper-layer resolution scale and normal history gating. The OpenGL host flattens instances into one opaque world-space draw per geometry pass, with only positions supplied. It uses Stack's exported frusta and poses, the demo geometry shaders, NVIDIA conservative rasterization, RG32F max blending, four mip reductions, and R32UI heads. GL timestamps include the clears and barriers. CPU preparation, upload, compilation, validation, tracing, shading and cache migration are outside both intervals.
- Use the repository's prepared full scenes, Chrome, Python with NumPy, GLFW and PyOpenGL, and a driver supporting GL_NV_conservative_raster. Run from the repository root and keep GPU workloads separate. Per-frame JSON and raw positions stay under the ignored cache directory. The Python script rejects undersized ID pools. The commands below read the measured pool capacities from the CSV.

```powershell
New-Item -ItemType Directory -Force .cache/dirt
Invoke-WebRequest https://graphics.cs.aueb.gr/graphics/downloads/DIRTDemo.zip -OutFile .cache/dirt/DIRTDemo.zip
# SHA256 134D0439439B8D820DA37C1C54EBD93812167C6B5C94F34A16A9F204B60867D5
$runs = Import-Csv docs/stack-lab/dirt.csv
foreach ($scene in 'reference', 'bistro-exterior', 'emerald-day') {
    node scripts/benchmark-dirt.mjs $scene
    node scripts/benchmark-dirt.mjs $scene --textured
    if ($scene -eq 'emerald-day') { node scripts/benchmark-dirt.mjs $scene --expanded }
    foreach ($run in $runs | Where-Object { $_.scene -eq $scene -and $_.tile }) {
        $flags = @()
        if ($run.method -eq 'reuse') { $flags += '--reuse' }
        python scripts/benchmark-dirt.py $scene $run.tile $run.capacity @flags
    }
}
node scripts/report-dirt.mjs reference bistro-exterior emerald-day
```
