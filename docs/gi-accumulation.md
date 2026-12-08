# Shared GI accumulation

Enable **Render → GI accumulation → Shared indirect lighting** with sample transport off and diffuse shading. GI uses progressive BRDF gathering. Secondary planes and views participate in lookup, admission and refinement; they do not launch independent camera lighting passes.

## Lighting and updates

At **Bounces = 1**, each update includes a connection to the next surface and its lighting. Retained endpoints supply frozen reflected radiance; uncovered endpoints receive fresh direct lighting. Repeated updates propagate higher bounce orders through represented surfaces. Larger bounce limits allow longer fresh continuations. Lookup requires compatible instance, triangle and oriented side and reconstructs nearby lighting, so finite spatial resolution remains an approximation.

Next-event estimation owns direct emitter contributions. Cached continuation excludes endpoint emission already represented by NEE. BRDF weights and PDFs belong to the new connection, never to the cached endpoint's previous receiver. Environment sampling retains its MIS density.

Each selected point receives one damped stochastic update:

`R_new = R_snapshot + alpha * (observation - R_snapshot)`

where `alpha = min(1, gain / (updates + offset)^exponent)`. Concurrent observations publish signed corrections into transient atomic staging. A separate commit averages them and advances the point's learning counter once. Unsampled points do not age. The residual is not amplified by inverse selection probability.

The independent-reference mode, pair preconditioner, multi-node selection walks and visibility-neighbor caches are removed. Shared GI always uses progressive BRDF gathering with full-scene fresh continuation where retained lighting is unavailable. Old serialized settings discard `progressive`, `coverage`, `layerProbability`, `cacheSize`, `walkDepth`, `referencesPerPath` and `coupling`.

## Shared nodes and camera references

A shared point is keyed by its exact `f32` position, instance, triangle and oriented side. Hash collisions are checked against the full key. Diffuse points have no outgoing-direction key or observation identity. Fresh finite-depth seeds initialize a new point; they do not overwrite an evolved matching point.

Tracing records eligible secondary-hit radiance suffixes without camera-prefix throughput and queues them for retention. A retained exact match receives a correction rather than another independently evolving GI state. New secondary points receive a valid local estimate before lookup can use them. Completed visible camera observations may contribute even when storage rejects them.

On the sparse cache path, ownership is transient. A GPU hash chooses a canonical point for the update round, duplicate references resolve to it, and commit synchronizes their estimates. No allocation address is stored as a persistent connection or owner. Camera movement remaps geometry while preserving retained radiance and update counts. Geometry and lighting changes keep their existing invalidation behavior. Compatibility lens/projection histories retain their existing columnar ownership representation.

## Storage and error statistics

Sparse GI records use **52 bytes**, or **56 bytes with Reservoir retention**: position, triangle, radiance, packed instance/side, birth, update count, last update, flags and one `f32` residual-error statistic. Only Reservoir stores a retention priority. GI-off sparse records use 36 or 40 bytes respectively.

Every layer allocates payload for occupied sample slots. Layer-zero cell lookup remains dense; deeper cells use tile masks and compact cell handles. Own, neighbor and grace counts remain independent admission limits. Empty quota slots keep handles but no radiance/geometry payload. The adaptive scheduler checks allocation before publishing a batch and requests growth when needed; compatibility rendering retries an overflowed allocation attempt.

Normalized RGB residual error is tracked with an EMA, initialized conservatively to 1. **Residual error EMA rate** defaults to 0.1. This statistic is intended for adaptive scheduling; it does not scale the physical observation or change its BRDF/light PDF.

## Controls and resources

- **Bounces** limits fresh continuation length. **Render → Sampling** selects complete-sample or lighting-query allowances for the adaptive path, with complete shader-local jobs and no saved path payloads between frames. Samples per frame and pixel rendering probability remain controls for compatibility rendering. See [adaptive ray scheduling](ray-scheduling.md) for supported configurations and budget semantics.
- **Warm start new GI points** starts from nearby compatible retained lighting, then refines normally. It is optional and spatially approximate.
- **Coherent GI rays** correlates nearby BRDF/environment directions while preserving marginal PDFs. It can improve software traversal and produce correlated noise.
- **GI step schedule** exposes gain, offset and exponent, restricted to 0.51–1. Residual error EMA rate is independent of the radiance step.
- **Pause GI updates**, restart and explicit statistics remain available. Display-only changes preserve learning.

Deterministic directional-sun visibility is reused only at the exact retained point until geometry or lighting invalidates it. Arbitrary point-to-point visibility links are not retained. Reprojection and presentation perform their own geometric checks. Supporting points must remain represented for indirect lighting to propagate through them.

Finite capacity, replacement, visibility and interpolation errors affect convergence and image quality. The ordinary path tracer remains available with GI disabled for comparison at a fixed bounce limit. Experimental sample transport remains separate. See [retained samples](sample-history.md) for migration and admission rules, and [historical GI measurements](gi-performance.md) for the earlier implementation's timings.
