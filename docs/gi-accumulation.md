# GI accumulation on the original path tracer

Enable **Render → GI accumulation → Shared indirect lighting** with **Movement method = Off**. This runs the original `sampleResolve → tracePath` integrator, followed by short GI update and commit passes. It does not select the experimental transport integrator or allocate its 320-byte records. Diffuse shading is required. Perspective, orthographic, fisheye, and Panini cameras support sample reprojection, including aperture coordinates when the lens is open.

## Progressive bounces and independent references

**Progressive cached bounces (experimental)** defaults on when GI is enabled. A residual observation gathers lighting along a fresh BRDF ray. At a retained endpoint it uses the frozen cached reflected radiance. At an uncached endpoint it keeps tracing up to the selected depth, then evaluates fresh direct lighting. In particular, **Bounces = 1** traces one connection and gathers the endpoint's lighting; it does not stop at the camera-visible surface. Repeated frames propagate further indirect bounces through the retained field.

For one-step gathering the update target is `direct + T(cached reflected radiance)`, and the residual subtracts the receiver's stored reflected radiance. BRDF weights belong to the new connection, rather than the stored endpoint. Local emission is added exactly once: when emissive surfaces are explicitly sampled, their emission is already covered by next-event estimation and is excluded from cached continuation. HDR environment sampling includes the continuation in its MIS weights.

Cached lookup requires the ray-hit object, triangle, and side, and selects a nearby retained position in its projected pixel/layer. This is a surface reconstruction approximation. Uncovered/offscreen geometry uses the finite-depth fresh fallback; it cannot accumulate unlimited offscreen bounces without a retained representation. Finite capacity, spatially varying lighting, replacement, and evolving cache values preclude a claim of independent unbiased full-path estimates. Layer connections select update nodes; their discrete selection probability is not used as a continuous BRDF PDF.

Turn progressive gathering off for the previous **independent complete-path reference** behavior. Its target is the ordinary path integrator's local radiance at the configured bounce limit. That mode does not propagate extra bounce orders across frames: at Bounces = 1 it refines local emission/direct lighting. It retains the optional pair preconditioner. Progressive mode uses uncoupled damped residual updates instead; the approximate pair hints are not a justified inverse of its cached transport operator. The strength control is therefore shown only for independent references. Changing modes clears history and update counters.

Primary preparation and secondary initialization always seed records with ordinary finite-depth paths. Only the subsequent GI observation pass reads cached lighting, after preparation and initialization have finished. It reads the frozen population and commits corrections afterward, so cache reads cannot observe concurrent initialization or partial updates.

Stored reflected radiance R excludes local emission E; displayed local radiance is E + R. Neither camera-prefix throughput nor a previous receiver's PDF is stored in R. BRDF sampling, light sampling, visibility, and throughput remain in the shared path integrator.

A mixed walk first selects nodes and connections using geometry and a frozen visibility cache. Those choices are fixed before radiance observations are drawn. With observation budget m and u unique nodes, each node is observed independently with probability q = min(1, m/u).

Progressive mode updates each observed unique node **once**, using:

`R_i_new = R_i_snapshot + alpha_i * (F_i - E_i - R_i_snapshot)`.

Unobserved nodes publish nothing and do not advance their learning counter. The probability q controls how often a node learns; the residual is not divided by q. This is asynchronous stochastic approximation: thinning reduces update frequency while preserving the fixed-point equation. With nonnegative seeds and observations and alpha in [0,1], each private proposal is a convex update. Averaging proposals at commit preserves that property, apart from floating-point roundoff. Repeated appearances in a walk do not multiply the step. Progressive mode does not perform pair preconditioning.

The former progressive rule used an inverse-probability residual and aged unobserved nodes. At q=1/16 and alpha=1, an observation of zero could turn stored radiance 1 into **-15**. These finite negative values produced black/cyan pixels and polluted subsequent cached lighting. This was not a NaN-only failure. The correction changes the update rule rather than clamping radiance to hide the problem.

The independent-reference comparison retains its previous fixed-target, weighted-observation pair scheme. Its fixed observation target is:

`Y_i = R_i_snapshot + B_i/q * (F_i - E_i - R_i_snapshot)`.

Here F is an independent complete-path observation and B is the independent observation decision. Missing observations use the snapshot value in that comparison mode. Keeping Y fixed makes its backward sweep linear in these corrected observations, including when nodes recur in a path. Its finite signed estimates and preconditioner are separate from progressive gathering.

Process pairs from the tail toward the root. For each pair, residuals are **Y_i - R_i_local**, rather than a discrete cached-lighting equation. Compute both pair corrections from the same local state:

`delta_i = (r_i + a*r_j)/(1-a*c)`

`delta_j = (c*r_i + r_j)/(1-a*c)`.

Later pairs use updated local values. In independent-reference mode, coefficients are bounded albedo/cosine hints scaled by the configured pair strength. They do not contain source-area or node-selection-PDF factors because they precondition errors; they do not evaluate a physical lighting integral. They are independent of the newly drawn radiance observations. Invalid coefficients or a channel with a\*c >= 0.95 fall back to single-node corrections.

The base step is `min(1, gain/(updates + offset)^exponent)`. For an independent-reference accelerated pair, additionally multiply by `1 - sqrt(max_channel(a*c))` to limit the preconditioner amplification. Strong coupling can make this safety limit slow. Startup preferences are defined in `src/store.ts`; the supported exponent range is 0.51–1.

## Shared rounds and visibility

Each path publishes final-minus-initial reflected radiance **once per observed unique node** in progressive mode, or once per visited unique node after the independent-reference backward sweep. Signed RGB corrections use integer-bit compare-exchange atomics. A separate commit dispatch averages contributing paths' final deltas. Damping has already been applied locally and is not applied a second time. A node's counter increases once per accepted shared commit, including genuinely observed zero-valued corrections. Nonfinite observations/publications are rejected; accumulation overflow marks the entire slot's staged correction invalid, so commit preserves the prior record and its learning count.

For walk length one, each pixel/layer invocation updates only its own selected root. Those slots have one writer, so publication uses atomic stores for its delta and contributor count one. The later commit and frozen-reader ordering are unchanged. This avoids a needless CAS retry loop and removed the observed D3D12 hang in the complete narrow-view application check. Multi-node walks continue using shared CAS accumulation.

Shared RGB is never read while it is being accumulated. Between commits, readers use the frozen shared snapshot plus their own local values. Preparation retains records and initializes pending secondary nodes at full reference depth before publishing them. The frame then relocates visibility neighbors when needed, gathers observations, and commits. Pass boundaries supply GPU ordering. Ordinary scenes use 128-pixel tiles and 8×8 ray workgroups, with command batches estimated at roughly one million path segments; those submissions share a final CPU wait. Expensive city scenes use 32-pixel tiles and a smaller 16,384-segment estimate, waiting once per batch. The separate transport experiment retains its existing city bound. These workload limits are conservative heuristics, not GPU execution-time guarantees.

One-point walks do not copy or relocate the visibility-neighbor table because they never follow its links. Switching back to a longer walk clears those links and discovers new ones, while keeping the radiance population and learning counters. The one-bounce integrator queues its single secondary suffix directly; longer paths retain backward suffix reconstruction. Preparation leaves image reconstruction to commit, which combines its update and reconstruction scans unless secondary admission changes the population.

The default visibility cache holds eight neighbors per point and can be disabled with size zero. Known-visible entries are reused; 10% of connection attempts explore new links using local/global candidates. New links use real BVH shadow/cutout tests. BRDF walks can discover retained nodes by projection and surface identity, but the actual retained-point connection is visibility-checked too. Walk selection is separate from the independently drawn radiance observations. Progressive observations perform their own visibility ray and endpoint lookup. They do not require the visibility-neighbor cache to be enabled.

Neighbor discovery writes separate atomic staging. Commit publishes entries for future rounds; other paths cannot observe partially written neighbor payloads. Identity-based remapping preserves valid links when records move between slots/pixels. Replacement invalidates links to the replaced identity. Scene geometry/light changes use existing history invalidation; opacity/resource changes also invalidate the affected history. Camera reprojection alone can preserve world-space links and update counters. Explicit camera reset still resets history.

Reprojection carries each retained record's exact position, radiance, identity, and learning count. Its destination still has a hard N-record cap: subpixel movement can merge buckets and evict in-view records even without visibility failures. Newly empty buckets receive fresh seeds. GI statistics separately count projected/retained records, retention losses, visibility rejections, records leaving the view, and fresh primaries. A capacity-safe integer-pixel translation test preserves every in-view record exactly; a half-pixel translation demonstrates retention losses while all remaining records stay in view. Guaranteeing retention under arbitrary compression requires additional overflow/world-space storage.

Radiance lookup statistics separately report in-view cache misses, outside-view misses, and side mismatches. A surface being visible does not guarantee a matching record in the queried pixel with the required object, triangle, and side. These counters distinguish that limitation from unstable radiance and invalid floating-point updates.

## Intermediate hits and image reconstruction

The same path loop optionally records per-vertex local terms and edge weights. A backward suffix reconstruction includes roulette weights and excludes the camera prefix. Projectable intermediate hits are checked against actual camera depth layers and queued in bounded staging. One candidate per pixel/layer is admitted after the round under the selected retention policy. New identities start at update count zero and become update participants in the next round.

For stationary Keep-first retention, a full bucket cannot accept another record. Admission checks the frozen previous population before performing camera visibility tests or claiming candidate staging. If every layer at the projected pixel is full, it exits immediately; otherwise it also checks the actual visible layer. This shortcut is disabled on the first frame and during camera movement, so resets and newly exposed pixels can fill. It does not read partially prepared current buckets, change random draws, or skip physical radiance observations and pair updates. Other retention policies continue admitting replacement candidates.

Secondary hits have a different sampling distribution from primary camera samples. They are available as GI nodes, but are not silently given primary pixel-reconstruction weight. Each bucket reserves at least one primary observation; secondary admission cannot evict its last primary. Image reconstruction averages primary records only. Inspection returns all records and labels their provenance; its mean/variance and linear captures use the primary reconstruction population.

Intermediate suffixes can have fewer remaining bounces than a fresh reference from that point. They are retained as provisional values, but their next preparation replaces them with a fresh full-depth local estimate before they can participate in GI. Pending secondary nodes are excluded from lookup and walk selection. This gives both modes a consistent seed; progressive gathering subsequently evolves it toward the cached transport solution. Full-depth initialization adds work beyond the ordinary observation budget. This is not a claim of finite-frame unbiased images: finite primary reconstruction, temporal sampling, and initialization still have practical error. Fixed points, stable updates, coverage, and a stationary target are needed for convergence. Continual replacement restarts local schedules and remains adaptive.

## Controls and resources

- **Bounces / Samples per frame:** `gi.bouncesDepth` and `gi.samplesPerBounce`; available in this section even when GI is disabled. Samples per frame controls new primary paths, independently of retained capacity and GI observation budget.
- **Pixel rendering probability** under Quality and sampling: a seeded Bernoulli decision shared by all depth layers of each pixel. Skipped pixels still reproject/reconstruct but receive no new primary records, secondary admissions, or GI lighting updates. Cross-pixel walks cannot publish into skipped destinations. No inverse-probability radiance factor is applied: skipping is an update-frequency decision, not a zero-light observation. Probability edits preserve history. Zero leaves newly exposed empty pixels unfilled until sampling resumes.
- **Progressive cached bounces:** accumulates additional bounce orders through retained surfaces across frames; default on. Disable for fixed-depth independent references.
- **Coherent GI rays:** shares a random translation of BRDF/environment sample coordinates on the unit torus within moving 8×8 pixel tiles. Each pixel retains its original marginal distribution and evaluated PDFs; the observation budget is unchanged. Correlated directions improve software traversal, but can produce structured noise before convergence. Scene defaults enable it above 100,000 instanced triangles and disable it in the reference room. Disable for independent directions. This affects progressive root observations only and preserves history when toggled.
- **Layer connection probability:** controls walk selection. It does not disable the independently sampled lighting gather.
- **Walk length:** at most 16 nodes. Startup preferences are defined in `src/store.ts`.
- **Reference budget/path:** expected observation budget, capped by unique visited nodes; default 1. This is additional to new primary paths and full-depth initialization of new secondary nodes.
- **Visibility neighbors/sample:** 0–32; default 8. Changes recreate GI history.
- **Pair preconditioner strength:** independent-reference mode only; 0 disables coupling while retaining reference updates; default 0.5.
- **GI step schedule:** gain, offset, and exponent, with exponent restricted to 0.51–1.
- **Pause GI updates / restart / statistics:** freeze stationary records, reset history, or explicitly read back counters.

GI records are **64 bytes**, compared with baseline 48-byte and experimental transport 320-byte records. Each ownership buffer also contains 32 bytes of atomic staging per slot, 16 bytes per neighbor entry, a four-byte remap per slot, an 80-byte candidate per pixel/layer, and 128 bytes of diagnostic counters plus alignment. Size zero retains one padding neighbor slot. All allocations appear in the GPU memory report and are checked against actual device-buffer limits. Reduce resolution, capacity, or neighbor count if allocation is rejected.

The record's final state word contains provenance and deterministic sun-visibility flags. Sun visibility is reused only at that exact retained point; its BRDF/cosine factor is still evaluated for the current surface. Geometry, lighting, and opacity changes clear incompatible history. HDR environment and emissive-light estimates keep their existing sampling/MIS behavior. Constant/zero emission avoids full surface reconstruction during cache lookup; textured emission retains its UV and footprint evaluation. These shortcuts do not reduce the lighting observation budget or increase record size.

[GI performance measurements](gi-performance.md) describes the matched continuous-tracing baseline, profiler, and remaining limits.

An open lens adds 16 bytes per retained record and per secondary candidate for the aperture coordinates and alignment (80-byte GI records, 96-byte candidates). Pinhole layouts retain their previous sizes. Movement does not suspend GI observations. Keep-first freezes new admission into full lists while existing lighting continues to learn. The original renderer uses approximate [backward gathering](sample-history.md#frame-sequence-and-exact-locations) during movement, with per-candidate visibility rays disabled by default. It preserves gathered radiance and learning counters. Visibility-neighbor links are cleared during motion because one old record can be gathered into several destination pixels; static frames rebuild these links normally.

During backward gathering, history diagnostics count candidate visits, accepted copies, optional visibility rejections, and fresh primaries. They are not counts of unique source records or an exhaustive accounting of records leaving the view. The search can miss eligible samples or copy a source into adjacent pixels; no complete round-trip recovery is promised.

The paused sample-transport experiment remains separate. Selecting a movement method uses its existing experimental route and controls; the original-path GI controls are shown when movement is off.

## Validation

`giReference.spec.ts` includes exact discrete pair algebra, noisy gathering, probability/measure examples, backward sweeps, repeated identities, contributor averaging, and physical-reference convergence despite deliberately inaccurate preconditioners. The exact discrete block solver is an independent mathematical fixture. GPU checks exercise the shared pair math and signed atomic contention.

`giRenderer.spec.ts` checks packed offsets, original-path activation without transport, emission, pause, baseline restoration, visible connections/cache reuse, counter preservation on reprojection, replacement, intermediate provenance and primary reconstruction, capacity extremes, and resizing/disposal. It also verifies ordinary/city batching with partial edge tiles, deterministic visibility invalidation, transitions between short/long walks, and continued GI updates without rejected secondary candidates after stationary Keep-first saturation. `giSampling.spec.ts` measures per-pixel moments, support, correlation and coordinate bounds across 8,192 frames. Existing baseline/material/history regressions remain applicable. Capture JSON includes GI settings, counters, and sample provenance via `renderer.inspectGI()` and `renderer.inspectSamples()`. See [GI performance](gi-performance.md) for matched timings and the profiling command.

The one-bounce regression uses two diffuse walls and a directional light that directly illuminates only the side wall. It checks indirect light on the front wall, return illumination raising the side above its direct-only value, actual radiance-cache hits, pause, and restoration of the independent one-vertex reference. The environment fixture checks that progressive one-bounce gathering preserves uniform-environment energy. Statistics distinguish **radiance-cache hits** from visibility-neighbor hits and report uncached terminal endpoints.
