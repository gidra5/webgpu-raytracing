# Shared GI accumulation

Shared indirect lighting is enabled by default for the adaptive perspective cache with reprojection. Secondary planes and views are optional. **Render → GI accumulation** exposes Bounces, Pause GI updates, Coherent GI rays and Residual error EMA rate. Offline comparisons can disable shared GI programmatically.

## Frame order

1. Build or reuse geometry, migrate retained points and reclaim released slots.
2. Build sampling priorities from free space and patch information including effective observation count, residual error, age, layer and range.
3. Run camera, discovery and refinement jobs. Each job walks its sampled vertices in reverse to compute incoming radiance. Merge the observations into compatible Gaussian patches. Optional path connections and clusters have separate storage and update policies.
4. Project retained points into pixel lists and check visibility while gathering the displayed surface. A missing mirror or glass observation can use a temporary estimate at the reflected or refracted hit. A stored observation takes precedence once it becomes available. Reconstruction follows presentation.

## What one bounce means

With shared GI, one bounce traces from the starting surface to the next lighting surface. Non-emitting ideal mirror and glass interfaces between them can be traversed without using an additional lighting vertex. The renderer evaluates direct lighting at the hit and queries its cached indirect light. A sequence of these updates can carry light across more than one bounce over time. A missing receiver can still leave a path with direct lighting only. [Terminal and early lookup rules](gaussian-patches.md#one-bounce-and-the-final-lighting-vertex) explain when reuse is possible.

## Receivers behind a mirror or glass

The app starts every scene with the same rendering settings. The defaults are **two geometry layers and one lighting bounce**. The layer count controls storage along each projection. A second layer can hold the far face of a cube when its near face occupies the first. Other views and planes may also provide coverage. Extra bounces cannot create a missing storage cell.

Discovery and gap filling preserve the surface side selected by the geometry cell. If the camera lies behind that side, the initial outgoing direction follows the oriented geometric normal. Later refinements keep the stored direction. A zero-weight continuous draw still counts in the mean and remains eligible for subsequent continuous lookups.

In shared metallic/roughness GI, camera samples and front-layer refinements record where mirror, glass and predominantly metallic paths reach a lighting surface. This happens before the final cache lookup, including at one bounce and on misses in the receiver cache. Independent film trials and unrelated discovery jobs do not originate requests.

The priority buffer stores recent requests by instance, triangle and a coarse world-space neighborhood. Its width is between about 1/32 and 1/16 of the distance to the eye. Requests fade linearly over 32 frames. A fresh request raises the discovery weight of unfilled cells up to eightfold. For refinement the scheduler adds a share of the ordinary front-layer priority, with a larger share for deeper layers and auxiliary views. Existing coverage, age, error and observation weights still apply. This redistributes the fixed job budget without reserving additional rays.

The request table uses at most 1 MiB. A collision can change which region gets work. The table stores no lighting or point handles and never authorizes radiance reuse. The actual receiver still has to pass the surface and patch support checks.

## Accumulation weights

The Gaussian update replaced the former Step gain, Step offset and Step exponent schedule. Those fields remain in the settings structure for compatibility. The [patch merge](../src/shaders/gaussianPatch.ts) uses relative observation evidence for direct and transported RGB, and relative throughput weight for the joint mean and covariance. A new observation can contribute a fraction of its evidence to each compatible patch. Residual error EMA rate controls the running error used for scheduling.

See [Gaussian patches](gaussian-patches.md) for details and [the propagation test](../tests/specularPropagation.spec.ts) for an unlit mirror and glass scene.
