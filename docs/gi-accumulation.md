# Shared GI accumulation

The adaptive renderer uses directional records for diffuse and metallic/roughness shading. **Render → GI accumulation → Shared indirect lighting** enables refinement of diffuse points. Reflective and transmissive packets use the optical continuation and path weighting rules. GI can be off while optical paths still advance.

## Frame order

1. Build or reuse geometry, migrate stored points and reclaim released slots.
2. Build sampling priorities. A camera cell gets one unit per free own slot. A diffuse point with n updates, residual e and age a gets (1 / sqrt(1 + n) + e + min(a / 64, 1)) / ((1 + layer) × (1 + distance)). Layer is zero based. Distance is zero on the primary grid and measured in units of the linear depth range on the other grids.
3. Run camera, discovery, diffuse refinement and optical jobs under one job allowance. Stage corrections before updating existing points and admitting new points. Repeat for subsequent batches.
4. Project retained points into pixel lists, even on frames with no lighting jobs. Check visibility while gathering each pixel, then reconstruct the selected surface.

## Directional estimates

A diffuse point keeps incident RGB along its sampled direction, the direction and sampling density, and a separate direct term. A lookup evaluates the receiver's BRDF and cosine divided by that density and adds the direct term. Exact updates require the same position, surface side and direction. Warm starts can borrow incident lighting from an established compatible nearby direction. They do not copy the neighbor's update count.

A generated point starts at zero observations. Its first observation replaces the estimate in place. Concurrent observations share two RGB correction sums, a count and an overflow flag per point. Each batch commits a single averaged update. Step gain, offset, exponent and residual error EMA rate remain adjustable. The inspector returns stored incident RGB.

## Compatibility

Scheduling requires enabled reprojection, secondary planes or secondary views, and a perspective pinhole camera without motion blur. Other modes retain ordinary tracing. The GI preference remains stored when switching to a camera outside that domain. The separate primary GI, layer-pair and experimental transport implementations have been retired.
