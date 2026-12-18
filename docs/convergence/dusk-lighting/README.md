# Emerald Square dusk lighting

[Emerald Square dusk](../../../assets/catalog.json) loads the supplied `night_sky.hdr` at intensity **1**, the original **5×** mesh emission multiplier and exposure **256**. The reference below uses the renderer’s metallic/roughness material model. Diffuse-only comparisons are historical.

The old preset multiplied the sky by 1,000 and used exposure 8. Lowering the sky changes the balance between the lamps and the environment. Raising exposure scales both sources before tone mapping. With materials held fixed, the displayed linear input from lamps rises 32× and the input from the sky falls to 3.2% of its old value. Material response changes separately.

## Same camera, different settings

![Current dusk preset](../references/emerald-dusk/overview.png)

The current metallic/roughness reference averages two independent 1,024 SPP runs, seeds 42 and 31337. The [archived diffuse benchmark](../README.md#emerald-square-dusk) used 4,096 SPP. The two exposure comparisons at sky intensity 1 used the same 2,048 SPP diffuse run. All use the full scene at 320 x 180, eight lighting vertices and resampled mesh lights.

## Brightness and remaining noise

The table shows median exposed linear luminance before tone mapping. Regions use top-left pixel coordinates (x, y, width, height). Compute the per-pixel RGB average across seeds first, then multiply Rec. 709 luminance by exposure.

| Region                     | Archived diffuse | Sky 1, diffuse at 8 | Sky 1, diffuse at 256 | Current preset |
| -------------------------- | ---------------: | ------------------: | --------------------: | -------------: |
| Sky (205, 0, 23, 22)       |          0.32390 |            0.000328 |               0.01049 |        0.01049 |
| Pavement (0, 157, 320, 23) |          0.01592 |            0.002785 |               0.08912 |        0.10546 |
| Trees (10, 25, 34, 20)     |          0.01042 |            0.002346 |               0.07509 |        0.07593 |

Both new runs used the requested settings and identical camera poses. All pixels had a sample and finite RGB. These [measurements](metrics.json) compare two independent runs of the same offline tracer. They estimate sampling variation and cannot detect shared systematic errors or measure interactive graph accuracy.

| SPP per seed | Relative linear RGB RMSE | Display RGB RMSE | Bright outliers |
| -----------: | -----------------------: | ---------------: | --------------: |
|           32 |                   6.259% |          29.231% |             768 |
|          128 |                   2.288% |          21.288% |             171 |
|          512 |                   0.970% |          12.236% |              21 |
|        1,024 |                   0.687% |           8.750% |               4 |

Display RMSE uses the 0–1 range after tone mapping and sRGB conversion. Bright outliers count pixels where seed 42 exceeds four times the luminance of seed 31337 and exceeds it by more than one exposed linear unit. Bright lights dominate the linear normalization. Grain remains visible in the trees and on the pavement. Treat the average as a visual comparison until independent display estimates agree more closely.

## Published comparisons

- The [NVIDIA ORCA gallery](https://developer.nvidia.com/orca/nvidia-emerald-square) includes a [dusk plaza image](https://d29g4g2dyqv443.cloudfront.net/sites/default/files/akamai/gameworks/Falcor/NewImages/EmeraldSquare3.png). The distributed `EmeraldSquare_Dusk.pyscene` loads the night map and multiplies emissive factors by five. [Falcor 4.4](https://github.com/NVIDIAGameWorks/Falcor/blob/4.4/Source/Falcor/Scene/Lights/EnvMapData.slang#L39) initializes the environment intensity to one. Exposure 256 is our display choice.
- NVIDIA Research provides a [second Emerald Square view](https://research.nvidia.com/labs/rtr/publication/junkins2026compatibility/ImageViewer/emerald/index.html) with a [full-size reference image](https://research.nvidia.com/labs/rtr/publication/junkins2026compatibility/ImageViewer/emerald/Reference.png) and a [nighttime Bistro view](https://research.nvidia.com/labs/rtr/publication/junkins2026compatibility/ImageViewer/bistroNight/index.html).
- The Area ReSTIR viewers offer [Emerald Square](https://research.nvidia.com/labs/rtr/publication/zhang2024area/imageViewer/EmeraldSquare/index.html), [Bistro exterior](https://research.nvidia.com/labs/rtr/publication/zhang2024area/imageViewer/Bistro/index.html) and [Bistro interior](https://research.nvidia.com/labs/rtr/publication/zhang2024area/imageViewer/BistroInterior/index.html). Select **Reference** in each viewer.

Use these images to inspect lighting balance and material appearance. Camera poses, lighting setups and display transforms differ. Pixel error against the published images would mix these differences with renderer error.

## Repeat the comparison

Start in a fresh PowerShell session at the repository root with the [reference suite prerequisites](../README.md#reproduction). The current lighting has its own capture directory. The retired diffuse preset is incompatible with these runs.

```powershell
$env:EXTRA_RUNS='[{"mode":"ris","seed":31337,"frames":1024}]'
node scripts/measure-convergence.mjs emerald-dusk ris 42 1024
$env:OUT='docs/convergence/dusk-lighting'
$series='emerald-dusk-pbr-full-320x180'
foreach ($n in 32,128,512) {
  node scripts/compare-convergence.mjs $series "ris-42-$n" "ris-31337-$n"
}
node scripts/compare-convergence.mjs --publish overview $series ris-42-1024 ris-31337-1024
$env:EXTRA_RUNS=$null
$env:OUT=$null
```
