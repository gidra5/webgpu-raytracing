# Transporting samples and their lighting

> See the [current renderer architecture](architecture.md) for active settings and frame order. This page includes earlier experiments and configuration names.

> Historical experiment. This implementation has been retired. For the current renderer see [Shared GI accumulation](gi-accumulation.md).

Enable **Render → Sample transport (experimental)** after choosing diffuse shading and a pinhole perspective/orthographic camera. Start at half resolution and a small retained capacity. The ordinary path tracer remains the default.

**Render → GI accumulation** separately groups indirect-lighting controls and restart. With movement Off, standalone GI offers progressive cached gathering or independent path references. With movement enabled, this experimental transport route uses the coverage mode and reference bounce limit described below. Movement, guide learning, and verification stay in Sample transport; depth-layer count and N stay in Sample history.

The experiment preserves N records per pixel per geometric depth layer, moves their film/lighting coordinates, predicts their new lighting, and spends independent verification rays on correcting prediction error. It stores accumulated diffuse reflected radiance for sharing between surfaces. There is no per-record bounce order or dense light-transport matrix.

## Records and reconstruction

With both GI accumulation and sample movement disabled, the renderer uses [columnar sample history](sample-history.md), starting at 36 bytes per sample. Enabling sample movement uses a 320-byte record, including the actual position, geometric and shading normals, surface side, six primary coordinates, deterministic base coordinates, observation/prediction, four RGB derivative estimates, proposal score, integration weight/mass, source identity, and verification/uncertainty metadata. The two selector coordinates are categorical: drift uses only film x/y and endpoint/direction u/v; stochastic proposals still explore selectors. Standalone [GI accumulation](gi-accumulation.md) instead uses 52-byte camera references, canonical diffuse nodes, and its own staging/cache. Lens and reservoir options add columns. The paused transport experiment retains its separate identities; enabling GI with movement Off does not enter that route.

For an experimental record, `contribution` is the corrected, unweighted primary-space integrand; `weight` is its integration measure. The image is **sum(contribution × weight) / record count**, not divided by the sum of weights. Do not treat an individual PDF-weighted display contribution as outgoing radiance when connecting surfaces.

An extra 32 bytes per pixel/layer carries integrated reflected radiance, integrated direct reflection, and count. Each 8×8 tile/layer has a 784-byte independent pilot guide, and each ownership buffer has 64 bytes of diagnostic counters. All these allocations appear in the GPU memory report and count toward actual device buffer limits. No experimental storage is allocated when disabled.

`inspectSamples()` exposes the additional state and reports weighted-observation variance, effective weight sample size, verification/acceptance fractions, and cache hits. Weight ESS does not measure independence of paths or establish a confidence interval. `inspectTransport()` explicitly reads the last frame's closest/shadow query counts, pilot evaluations, observation updates, verifications, and connection/MH statistics. Capture JSON includes this snapshot.

## Three movement methods

Independent uniform pilots trace the full-scene reference integrand. Their nonnegative luminance estimates fit a 64-cell histogram over six coordinates. The guide mixes 10% uniform density with the fitted density and blends updates with the old guide. Positive multilinear interpolation supplies an estimated log-gradient; the actual piecewise-constant density supplies probabilities. Estimated scores need not be exact for density-corrected proposals to remain valid.

- **Score mixture:** freeze the population, choose an ancestor randomly, add clipped score drift and wrapped Gaussian noise, and mix with uniform exploration. Evaluate the complete actual generating mixture at each new point and replace its integration measure with 1/Q. Random ancestry permits partial updates. A flat guide uses uniform proposals directly. This can be inefficient for small N: a narrow mixture in six dimensions can have large importance-weight variance.
- **Deterministic:** keep independent uniform base coordinates. Re-evaluate a triangular conditional inverse-CDF map when the guide changes. Use the reciprocal current mapped density, equivalent to tracking the Jacobian of the old-to-new map. Independence of pilot fitting from estimation seeds is essential.
- **Metropolis:** propose local score/noise or global moves, and accept using both guide and forward/reverse proposal ratios. Newly inserted chains start from the current guide through its exact histogram CDF. Finite-correct mode carries mass through guide changes and uses mass/target density. Consistency mode omits that transient correction and assumes mixing toward the current guide. The finite-step marginal proposal density is unknown; inspection reports it as null, separately from the known guide density and mass.

Spatial movement disabled means fixed, initially uniform film coordinates and normalized conditional lighting densities. It is not implemented as a zero-variance six-dimensional Gaussian. Spatial-mode changes reset experimental sampling state.

## Transport lighting, then verify

An existing compatible record predicts a new RGB value using its observation and cached derivatives. Derivatives are regularized minimum-change secant fits between compatible, verified observations. Compatibility requires the same triangle, object, surface side, source selection, nearby world position, similar normals/base color, and unchanged camera. This first implementation conservatively rejects fits across different triangles. It does not extrapolate across a detected categorical or geometric boundary.

Direct-light prediction evaluates current unoccluded lighting, using previous verified information to predict visibility. Layers-only indirect prediction samples another retained surface point and connects it to the receiver, using the previous field's accumulated reflected radiance and the geometry/material/area/proposal factors. Full-scene prediction follows the actual sampled first segment, then reuses accumulated radiance from a nearby retained sample matching its endpoint triangle and side. A verified continuation reuses this first intersection instead of tracing it twice. Offscreen or unmatched endpoints fall back to verification.

For prediction H, reference estimate F and an independent verification draw B ~ Bernoulli(r), store:

`corrected = H + B/r * (F - H)`.

For every positive r this preserves the reference expectation conditional on H and the sampled coordinates. F may itself be a fresh Monte Carlo continuation. Signed residuals and corrected values remain signed internally; only the final displayed RGB is clamped before tone mapping. Prediction transport does not magically know new visibility, and a verification pass is not a guarantee that a noisy observation is exact.

By default **Verify uncertain predictions** treats the configured probability as a minimum: missing cache coverage or incompatible/unverified local predictions use r=1. Store and use the actual per-observation probability, chosen before the independent Bernoulli draw. Disable this policy for fixed-probability experiments. With r=1 assign the reference observation directly to avoid cancellation error. Finite-correct mode rejects r=0. Consistency mode allows zero verification but then retains field/prediction approximation error; more frames at fixed N and fixed coverage do not guarantee physical convergence.

## Sharing diffuse GI

The field iterates **R_new = D + T R_previous**, keeping reflected radiance separate from emission. Each sampled connection includes receiver diffuse reflectance / pi, both oriented cosine factors, source represented area, inverse squared distance, actual endpoint-selection probability, and visibility. Connection choices mix a local 5×5 neighborhood across depth layers with global exploration. Sample footprints come from camera-ray differentials and primary-space integration measures, divided by the source bucket's record count.

A separate publish pass integrates records into outgoing radiance for the next frame. Propagation reads only the frozen previous field and uses fresh choices; it does not repeatedly exponentiate a single noisy matrix. The finite point/patch quadrature and pixel-local field reconstruction remain approximations. Near-contact geometry can produce high-variance connection weights.

- **Full scene:** verify using independent reflected continuations through actual scene geometry, including offscreen surfaces. The reference uses the selected bounce limit, while the prediction field can contain additional reflected orders. Signed residuals account for this difference.
- **Retained layers:** direct illumination still uses scene lights. Indirect illumination is restricted to the frozen retained-surface graph, with full-scene geometry for visibility. Verification samples a fresh finite-depth path through that graph and its frozen direct-light field. Because this target itself depends on the previous estimation records, finite-correct mode refreshes all records; flow/MH start from fresh conditional base draws rather than reusing a seed correlated with the new target. Correctness is relative to this discrete approximation, not to full-scene GI.

The reference continuation counts reflected surfaces and excludes emission/environment already included in direct lighting. This prevents direct-light double counting. Geometric depth layers are never bounce layers.

## Lifecycle and controls

The Render tab separates **Sample transport (experimental)** from **GI accumulation**. With movement Off, GI runs progressive cached gathering or independent path references on the original path tracer; its controls and validation are documented separately. With movement enabled, `gi.enabled` and `gi.coverage` retain the experimental transport field described here, including its full-scene/retained-layer choices. Transport correctness/refinement/verification controls stay in the transport disclosure. Resetting GI does not change the movement method. Further transport development is paused.

Pilot learning, sample update, and field publication are separate passes sharing the two existing ownership slots. Pilot randomness is separate from estimation randomness, and pilots never read estimation colors.

High-capacity updates are split into batches of at most eight refinements per pixel, with queue fences between submissions. The previous field and guide stay frozen until every batch finishes and the new field is published. This bounds individual submissions on Windows while keeping all N records and the selected reference target.

Refinement is independent of insertion/eviction: Keep first stops admitting identities into full lists but their lighting can continue to refine. Pause freezes stationary records and guide updates without recompiling shaders. Camera movement requires new current-view observations; old records are useful proposals rather than assumed correctly weighted current-view colors. Flow/MH reinitialize base state on a changed view. New samples fill newly exposed buckets immediately.

Scene/light/geometry and integrator changes invalidate experimental observations. Method changes recreate the appropriate resources. Display edits, step/refinement budgets, guide-update rate, and verification-policy changes preserve already weighted observations; their generating densities and verification probabilities remain attached to them. Unsupported material/camera settings fail transactionally with an actionable message. Diagnostics visualize weight magnitude, residual, verification, movement, acceptance, and cache coverage.

## Validation

Run `npm run test -- --run`. `transportMath.spec.ts` checks conditional/invertible maps, Jacobians, normalized wrapped densities, finite-step Metropolis mass correction, signed residual expectations, and GPU/CPU math agreement. `transportRenderer.spec.ts` checks real records, all methods, pause/reset, both coverage targets, hard-shadow signed residuals, offscreen color bleeding, capacity extremes, resizing, and return to the ordinary renderer. Existing renderer, PBR, animation, resource-lifecycle, UI, and reprojection regressions remain applicable.

Measurements and method comparisons are recorded in [transport-measurements.md](transport-measurements.md); general regression checks are in [validation.md](validation.md). This is an experimental estimator, not a promised performance improvement or an exact full-scene radiance cache.
