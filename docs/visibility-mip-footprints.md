# Whole-footprint visibility mipmaps

This experiment implements the [triangle-list proposal](../research/Excalidraw/Drawing%202026-12-14%2010.34.06.excalidraw.md) in the visibility diagnostics. Normal rendering and center-sampled maps keep their existing pipelines. The [earlier conservative depth guard](visibility-mip-conservative.md) remains available as a separate control.

## Build and query

1. The [GPU collector](../src/shaders/footprintStack.ts) visits each triangle instance for every enabled camera and side projection. It clips at the near plane and scans all intersected cell footprints, including subpixel geometry. Side grids use the actual inverse-depth limits of each logarithmic row. Each scaled layer has its own grid. Large triangles use parallel 32 × 32 jobs, with inline processing if the tile queue fills.
2. Each list entry stores a triangle-instance token and a next pointer in eight bytes. One pool serves all the grids of a projection and is reused for the next projection. A separate dispatch consumes the lists after the writes finish. The [resolver](../src/visibility/mipFootprints.ts) uses the ordinary G-buffer identity to select the layer. A triangle covering the entire footprint or two opaque triangles joined along a shared 3D edge can certify a continuous patch. Opposite-side neighbors touching a corner do not open a hole in a flat wall.
3. For a joined patch the leaf stores both incident plane equations. The alternate record packs the orientation bit and the second triangle token into the same word, so the finite-triangle crossing test can check both halves. Their minimum or maximum determines the local height and the four directional concavity and convexity masks. Each reduction bounds depth and both gradient components and checks the incident planes along shared borders. Other fragments restrict the open depth interval around the patch. Parent intervals are intersections of their children's intervals.
4. [Queries](../src/visibility/mipQuery.ts) look up the common tile on each layer by projected position. The segment must fit inside its depth interval before that layer can certify the segment. Queries use the incident plane at each endpoint. Alignment sampling uses the front hierarchy directly. There is no extra chord walk across the pixels. The hierarchy is reused while the geometry remains unchanged.

This implementation deliberately leaves complicated footprints undecided. Examples include a missing center owner, a patch needing three or more incident triangles, cutout owners, ambiguous depth overlap and clipped owners with four projected vertices. Incomplete lists also leave a cell undecided. A cell with more than 128 records exceeds the resolver's walk limit. Allocation counters measure records that did not fit in the pool, separately from that walk limit. The implementation uses floating-point raster margins, seam tolerances and the existing directional tests. It is not a proof of visibility for arbitrary meshes.

## Usage

```ts
const build = {
  footprints: true,
  geometricSeams: true,
  addressed: true,
  packed: true,
};
const visibility = await renderer.queryVisibilityMips(segments, {
  build,
  splitIntervals: true,
  policy: 'probe',
  fallback: 'unknown',
});
const pairs = await renderer.queryVisibilityMips(seeds, {
  build,
  splitIntervals: true,
  regions: { alignment: 'squared', seed: 42 },
});
```

The default list budget is eight entries per cell of the largest projection, pooled across 256 stripes. The benchmark reserves 64 entries per largest-projection cell on Reference and Bistro, and 192 on Emerald to check allocation pressure. `footprintStats` reports total reservations, dropped reservations, drops on the forward projection across all its layers and the largest stripe population. `footprintBytes` includes the shared pool and heads, tile jobs, alternate planes and depth windows. `bytes` also includes the normal map buffers. No footprint resources are allocated for the default build.

## Measurements

The [raw runs](visibility-mip-results/footprints-512.jsonl) compare the center control (`combined`) and whole-footprint maps at 512 × 384, eight layers, 0.75 layer scaling and 30 projections. Both use geometric seams, two-interval splitting, the probe policy and squared alignment weights. Each proposed link was checked in both directions against the BVH, including the normal offsets used by the renderer. The table counts the entire set of directed candidates before drawing from the weight distribution. A strong link passed the BVH test and had a cosine of at least 0.5 at each endpoint. Drawing 16,384 times from a small set can repeatedly select the same link.

| Scene              | Center links | Blocked | Footprint links | Blocked | Strong links, center / footprint |
| ------------------ | -----------: | ------: | --------------: | ------: | -------------------------------: |
| Reference          |        1,424 |       2 |             408 |       0 |                          36 / 14 |
| Bistro exterior    |       11,190 |     428 |               4 |       0 |                        1,244 / 0 |
| Emerald Square day |        5,670 |     708 |              20 |       0 |                          392 / 0 |

The classifier used 65,536 separate segments per scene, in equal groups of local, broad, crossing and free-space queries. Unknowns remain unresolved here. The test harness checks the reference ray separately. No run reported a false blocked decision.

| Scene              | Center clear / incorrect | Footprint clear / incorrect | Footprint blocked | Footprint unknown | Local clear, center / footprint |
| ------------------ | -----------------------: | --------------------------: | ----------------: | ----------------: | ------------------------------: |
| Reference          |             24,327 / 105 |                  14,344 / 0 |            13,814 |            37,378 |                     7,628 / 281 |
| Bistro exterior    |              16,904 / 78 |                   9,263 / 0 |             5,816 |            50,457 |                         938 / 8 |
| Emerald Square day |             16,662 / 301 |                   8,018 / 0 |             7,351 |            50,167 |                       2,387 / 1 |

The next table reports median GPU milliseconds over three rebuilds. Collection includes large-triangle jobs. Total is the median of per-run sums and excludes the ordinary G-buffer, buffer clears, result copies and query work. The two large-scene processes overlapped. Timings include contention, especially for the center control, and should not be used as an isolated speed ratio.

| Scene              | Collection | Patch resolve | Mip reduction |  Total | Additional footprint buffers | List reservations |
| ------------------ | ---------: | ------------: | ------------: | -----: | ---------------------------: | ----------------: |
| Reference          |      38.09 |         19.87 |          5.67 |  63.93 |                   255.59 MiB |         1,868,333 |
| Bistro exterior    |      72.08 |         12.76 |          0.26 |  85.10 |                   255.59 MiB |       109,317,432 |
| Emerald Square day |     174.69 |          9.62 |          0.23 | 184.54 |                   690.09 MiB |       330,519,373 |

All three final runs reported zero dropped reservations. The large scenes still had almost no usable aligned pairs. A single uncertified leaf can invalidate a larger tile, and many small triangles can intersect a footprint on a reduced grid. The current test accepts only a fully covered triangle or a pair with one shared edge. Measuring how many cells fail due to larger connected patches, the list walk limit and depth overlap would distinguish those causes. Collection dominates the build cost because it projects all triangle instances across all enabled views and visits each scaled grid. Keep this path diagnostic.

## Reproduction

```powershell
$env:MIP_EXPERIMENT = 'footprints'
$env:MIP_WIDTH = '512'
$env:MIP_HEIGHT = '384'
$env:MIP_LAYERS = '8'
$env:MIP_RUNS = '3'
$env:MIP_REPEATS = '4'
$env:MIP_LIST_CAPACITY = '64'
node scripts/benchmark-visibility-mips.mjs reference bistro-exterior
$env:MIP_LIST_CAPACITY = '192'
node scripts/benchmark-visibility-mips.mjs emerald-day
node node_modules/vitest/vitest.mjs --run tests/visibilityMips.spec.ts
```
