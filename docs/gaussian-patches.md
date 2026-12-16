# RGB Gaussian patches

The adaptive cache represents one scattering event per patch. A camera or GI job can trace several bounces locally. The reverse walk publishes a separate observation for each sampled BSDF event. A patch stores no continuation ray, optical derivatives or wavelength. An optional separate cache connects these patches into paths. The standalone renderer for unsupported cameras still uses its ordinary image history. Visibility mipmaps remain diagnostic only.

## Layout and units

The ten random variables are two triangle barycentric coordinates, two octahedral coordinates of the incident direction, two of the exit direction, scene time in seconds, and incident linear R, G and B. Directions point from the surface toward the source and receiver respectively. Their chart uses world axes. The triangle-local coordinates work without artist UVs. Each patch retains a triangle anchor, face, instance and side for spatial indexing. The anchor follows the mesh during animation. The statistical center is independent of that anchor.

The adaptive record contains 115 32-bit words, plus four for optional shared GI. This takes 460 or 476 bytes per retained patch before allocator metadata. One word stores fractional observation weight. The upper triangle of the joint population covariance takes 55 words. The direction tag occupies the old signed PDF field in the shader header. Its sign distinguishes discrete from continuous events and its magnitude distinguishes reflection (1) from transmission (2). No per-proposal PDF survives admission.

Inspection exposes `gaussian.mean`, a symmetric `gaussian.covariance`, raw update count, fractional observation weight (`gaussian.evidence`), first and second weight sums, sample variance of the weights, effective sample count, RGB variances, average gain, and branch flags. The final three coordinates store incident light. The outgoing estimate at the patch center is `directionDirect + directionTransport`.

## Estimation

A cell fills its available slots and keeps its established patches. When the quota is full, compatible observations refine the existing mixture. An explicit refinement always includes its original receiver, even if the new trace draws a different incident direction, takes a different Fresnel branch or carries zero energy. A newly visible camera surface may reclaim an unusable front slot. Migration collisions and global pool pressure can still retire patches. The history retention selector applies only to ordinary viewport history. Paths and clusters keep their own retention policies.

Every observation admitted by the tracing jobs is shared among compatible patches in its destination cell. Compatibility requires the same instance, triangle and side, with a suitable outgoing direction in PBR mode. When creating a slot, the new patch participates as a singleton. For each component the shader evaluates a Gaussian over the seven ray and time coordinates. RGB stays out of the selection. Cholesky factorization of Σ + H gives the squared Mahalanobis distance d² and the determinant. The bandwidth standard deviations are 0.02 in barycentric coordinates, 0.25 in the incident chart, 0.05 in the outgoing chart and 1/30 second in time.

The log score is log(prior) − ½ d² − ½ log det(Σ + H), up to a common constant. The prior uses accumulated fitting weight, with observation weight for all-zero trials. Normalizing these scores with a softmax gives shares ρ summing to one. For an importance-corrected RGB throughput vector g, each patch receives fitting weight w = ρ max(g.r, g.g, g.b). W and W2 accumulate w and w². N accumulates ρ, including zero-throughput trials. The sample mass estimate is W/N. Scheduling caps the effective sample size W²/W2 at N. Predicted gap fills start at zero observations and contribute no statistical mass.

The single writer for each destination cell merges compatible observations with a weighted parallel Welford update. For t = Wb/(Wa+Wb) and the difference d between the two means, the covariance is (1−t)Ca + tCb + t(1−t)ddᵀ. The RGB average of g times incident radiance is tracked separately to preserve channel correlations. Direct lighting and this product are normalized by N. The presentation gather weights each patch by N, with a fallback weight of one for predicted cells.

The fit conditions RGB on position, one direction, and time using a regularized 5×5 LDLᵀ solve. Presentation and GI lookup condition on the exit direction. When no retained or fresh observation covers a display pixel, the final composition pass searches visible representatives in eight directions at spacings of 1, 2, 4, 8, 16 and 32 pixels. It evaluates conditional outgoing RGB at the displayed position, blending the first supported ring by regularized spatial Gaussian density and fractional observation weight. This can cross coplanar triangulation seams within the same instance and material. It does not change cache ownership, sample counts or the next frame’s coverage priority. Real observations take precedence even when black. Unobserved surfaces without compatible neighbors can remain empty. The outgoing correction uses the mean RGB gain times the change in conditional incident radiance. A singleton, a zero-mass patch, or a query outside the five-standard-deviation support falls back to the center estimate. The angular eligibility check is separate.

## Perfect mirrors and glass

With PBR tracing and shared GI off, the renderer always retains the root. It can follow non-emitting perfect mirrors and glass between stored vertices. These interfaces contribute a combined RGB multiplier to the incident segment and leave the next stored vertex available for a diffuse, glossy or emitting surface. The reverse walk applies the segment gain once before the local BSDF weight. The intermediate hits consume tracing time but allocate no patch records in that job. After 24 streamed interfaces the shader uses compensated Russian roulette. A 128-interface safety limit bounds work in closed mirror boxes.

The reference mirrors reflect 96% per hit. Even a perfect reconstruction delivers about 69% of the original linear radiance after nine reflections and about 44% after twenty. The depth of a separately cached connection tree counts nodes and is independent of the number of physical mirror intersections.

## Path connection jobs

Under **Render → Performance budget → Ray jobs**, set **Path job share (%)** above zero in adaptive mode. The global default is zero and allocates no path buffers. The glass and metal reference scene reserves 5% by default. **Path connection limit** under **Storage limits** sets the capacity (default 4,096, range 0–65,536). Changing capacity or disabling the feature releases the connection graph. The sampling budget is shared. For example, with 65,536 jobs and a 5% share, 3,276 jobs attempt connections and 62,260 jobs run the regular scheduler. The share rounds down and the number of proposals is capped at one per slot per frame. Zero total jobs pauses path work.

1. After sample admission, refresh the cached hierarchy from leaves upward. A leaf references two canonical patch slots. An internal node references two existing paths. Birth, anchor, surface and direction fingerprints guard sample reuse, and slot generations guard path reuse. Scene replacement and cache resets clear the graph. Pose changes revalidate its seams. Stationary geometry permits reuse of the tested visibility segment across camera motion.
2. A job draws two samples, two existing paths or a path and a sample. It tries up to 12 pairs for angular and hemisphere compatibility and casts at most one segment visibility ray. The new seam connects the left exit to the right entrance. Discrete events require close directional agreement. A new parent can first be used in another join on the next frame. Eight levels allow at most 256 scattering events per path.
3. For incident linear RGB L, the patch transfer is approximated by F(L) = D + G × L using the mean direct term and gain. A left child followed by a right child has gain Gᵣ × Gₗ and offset Dᵣ + Gᵣ × Dₗ. Products are componentwise. Each patch contributes one log(W/N) to the retention score. **Path retention → Log throughput per node** ranks paths by the sum divided by the number of scattering events. Existing and proposed parents protect their children through admission. A GPU merge sort pairs strongest candidates with weakest replaceable roots, using empty slots first and keeping incumbents on ties.
4. A new traced source count triggers a transfer down the graph. The left subtree receives the input and the right subtree receives the left result. Each receiving patch merges an incident RGB observation at its seam direction using the normal covariance update. The originating patch does not observe its own input. At shared children and patches, one writer wins per frame. Reused observations increase the total count but do not advance the independent trace counter. The renderer presents the resulting patches without adding a separate path image.

The graph uses 208 bytes per verified link, 304 bytes per slot for transient proposals, ranks and transfers, 272 bytes per slot for the chain solve, and a small parameter buffer. At 4,096 slots this costs about 3.1 MiB without clustering or 4.7 MiB with default clustering. Refresh, ranking and propagation scale with capacity, even when the job share is small.

This is experimental correlated reuse. Connections use existing BSDF gain estimates, a binary segment test and finite angular support. They do not recompute a new directional sampling density. The propagated RGB and retention choices can bias the image. Fingerprint collisions, bounded hash probing and competing transfers can suppress updates. The graph stores affine RGB transfers and input means. The full covariance stays on the patches.

### Connection chains

**Max connection size** defaults to 4, with a range of 2–8. It limits the number of immediate samples or nested paths in an ordered chain. A nested path takes one slot. At 2 the solver works on pairs. A value of 4 allows the same four-sample path to be evaluated in one solve. This control is independent of the total number of retained links and the cluster size.

Each accepted job adds one visibility-tested link. The cache keeps its binary references for lifetime tracking and reuse. The solver expands the tallest child first until it runs out of direct slots or reaches individual samples. This allows changes to the size limit without invalidating the visibility tests. Folded children do not also publish the same path as independent roots.

Each member maps incident light to its exit using an RGB gain G and offset D. With one-way links the chain composes the transfers in order. For a return from the next member, the cache must contain a verified connection from that member’s exit to the current member’s entrance. Where that link exists the solver averages the two incident estimates. With Y₋₁ representing the incident light at the start, each channel obeys

    Yᵢ = Dᵢ + Gᵢ × (Yᵢ₋₁ + rᵢ Yᵢ₊₁) / (1 + rᵢ)

Here rᵢ is 1 for a verified return and 0 otherwise. The final member has no return. Tridiagonal elimination and back substitution give an affine response to Y₋₁ for each member, including repeated bounces. Singular or nonfinite feedback falls back to forward composition. An already solved cluster exit supplies its radiance directly and does not enter another feedback loop at that boundary. The open-chain model includes the external input even when the first link supports a return. Its result can differ from a closed cluster.

### Hierarchical path clusters

**Cluster fully connected paths** is on by default when path jobs are enabled. **Max cluster size** defaults to 4 and limits the direct children of each cluster. A child can be an individual sample or an entire cluster. Four groups of four samples can occupy four slots in a single parent. Changing the limit repacks the hierarchy on the next active frame. Changing the cluster settings preserves verified path connections.

**Cluster storage limit** defaults to 1,024 under **Render → Performance budget → Storage limits**. Each retained top-level solution takes one slot, including its nested groups. The effective limit is at most half the path connection capacity because even a pair needs two directed links and the groups are disjoint. Each slot costs 112 bytes. The temporary graph and hierarchy use another 384 bytes per path slot, independent of the number retained. Setting the limit to zero or switching clustering off frees both buffers and keeps explicit chain propagation available.

**Cluster retention → Mutual log throughput** ranks valid groups by the mean of log(Wᵢ/Nᵢ) over member patches, with the same scalar throughput and observation count used by path retention. In a fully connected group every member occurs in the same number of reciprocal pairs. This gives the log of the geometric mean over both directions of all pairs, so a strong one-way link cannot hide a weak return as easily as with an arithmetic mean. Nested groups contribute in proportion to their member counts.

The GPU rechecks membership and recomputes the solution on each active path update. It keeps the strongest valid groups, preferring existing members on equal scores and then the smallest anchor index. Shrinking the cache preserves the strongest prefix. A lost return link can invalidate a group. Members without a retained solution use ordinary chain propagation.

The GPU builds a directed graph from the actual tested connection at each path join. It counts each ordered pair of sample anchors once, even if several longer paths use the same join. Some sample jobs try reversing an existing edge, with the same directional, surface-side and visibility checks. Two groups qualify for a merge only if all pairs across the groups have recorded connections in both directions. Each round merges disjoint mutual choices. When the child lists fit, the groups combine at the same level. Otherwise they become children of a new parent. Up to eight rounds run per active frame. Greedy matching and bounded hash probes can leave some eligible groups separate.

The lighting model averages the distinct incoming connections to each sample. Let D and G be its direct term and mean RGB gain, U the sum of incoming radiance from outside the group, d the incoming degree and S the sum of all outgoing radiances in the group. For sample i each channel satisfies

    w = G / d
    L_i = D + w (U + S − L_i) = A_i + B_i S
    A_i = (D + w U) / (1 + w)
    B_i = w / (1 + w)

Each child passes its sums of A and B up one level. The root computes the cumulative response 1 / (1 − ΣB) and the radiance S = ΣA / (1 − ΣB). This sums repeated internal bounces under the equal-weight model. Each member keeps its own exit radiance. Outside inputs use a snapshot of the donor patches. A singular or poorly conditioned channel sends the group back to explicit propagation.

A solved exit replaces the explicit transport up to that point. Member patches receive observations at the individual incoming directions once per change to membership or source trace counts. No additional cluster image is added. This approximation does not estimate solid angles or proposal densities for the graph.

### Discrete lighting changes

Call `updateLighting` on the renderer or its worker client. In a development build opened with `?capture`, the renderer is available as `window.rendererTest.renderer`. Zero-based indices refer to the loaded scene's material and punctual light arrays. Colors and emission are linear RGB. Edits before the next frame share a snapshot.

```ts
await renderer.updateLighting({
  materials: [
    { index: 0, color: [0.25, 0.6, 0.8] },
    { index: 1, emission: [8, 3, 1] },
  ],
  lights: [{ index: 0, color: [1, 0.4, 0.2], intensity: 5 }],
});
```

On the next frame, the adaptive renderer evaluates the old path graph, edits local Gaussian patches, then evaluates the same graph again. It keeps the same verified seams and writer choices. Each target receives the difference in incident radiance. The local change to the stored transport product is applied first, then the new gain multiplies the incident difference. This includes the cross term when gain and illumination both change. Centered covariance is invariant under a uniform translation. No extra observations enter the sample counts. This pass works at zero ray budget. With path jobs disabled only local corrections apply.

For a sequence of edits with sampling paused, the next replay uses the previous solve as its before-state. It preserves the same graph, external incident values and ownership until sampling, motion or a graph configuration change invalidates them. This avoids feeding corrected patches back into their own previous inputs. The cluster ranking is refreshed by the next active path job. The previous material and light buffer is transient. The graph reuses scratch fields for intermediate RGB values.

The edit pass evaluates punctual lighting at the anchor and uses a shared triangle, barycentrics and shadow query for the before/after mesh-light difference. It uses a fixed mesh proposal between scene loads, including while an existing emitter is off. The direct mesh difference is a Monte Carlo estimate. Smooth material edits use the gain ratio at the stored directions. A channel with no previous gain uses the incident mean. Nonuniform changes across a patch, environment illumination and paths outside the stored graph require further sampling. Changing scattering support or adding an emitter outside the proposal table rebuilds the scene.

Run `node node_modules/vitest/vitest.mjs --run tests/pathCache.spec.ts tests/pathRenderer.spec.ts` to exercise GPU composition, invalidation, admission, and the renderer.

## Moving occluders and the inverse BVH

Each connection contributes one straight segment, from its left child's last patch to its right child's first patch. A connection keeps its slot, sample generations and potential throughput during occlusion. In the 208-byte record, word 51 uses the former padding after the last delivered signal. Bit 0 means this segment is obstructed, bit 1 means a child path is obstructed and bit 2 marks a change during this solve. An obstructed path cannot be used for new joins. It still competes under the normal retention policy.

For geometry motion the GPU rebuilds a BVH over the current offset segments, including blocked segments. The hierarchy groups segments by midpoint in an eight-way spatial subdivision with up to four levels. Each node bounds the full segments below it. The old and new world bounds of each changed instance query that hierarchy. Each candidate must also pass a segment–box test. Overlapping queries mark a common bit, so each candidate gets at most one exact scene visibility test. A moving endpoint is covered by its own object's new bounds. A departing blocker is covered by its old bounds. More than 256 boxes are conservatively grouped, and missing or invalid bounds fall back to testing every seam. Camera-only motion and lighting changes skip the index build.

A blocked seam contributes zero across the break. The chain still solves its downstream lighting, and reverse links and cluster membership are rebuilt using open segments. The receiver compares its new combined incident signal with the previously delivered one, even if a cluster has split into chains. The motion correction is weighted by the fraction of observations supplied through paths. Repeated unchanged obstruction produces no further connectivity delta. Reopening applies the reverse change at current lighting. A changed path discards its previous velocity fit. The graph solve still runs across the allocated slots, so speedup depends on how many exact visibility tests the index avoids.

The **Inverse connection BVH** allocation is 32 bytes per segment slot and per hierarchy node plus 8 KiB for boxes. At 4,096 connections it consumes about 282 KiB. Setting path job share to zero releases it with the other path buffers.

## Animation and prediction

Adaptive patches, connections and retained cluster roots track RGB rates per second of scene time. Each color has a bivariate distribution over the change in throughput and the change in outgoing radiance. Sixteen floats store their means, two variances, covariance and a shared effective count. The first eight steps average equally. Subsequent updates give the newest observation weight 1/8. The original ten-dimensional covariance still describes the spatial and directional fit.

For each quantity the forecast starts at the old value plus its previous mean rate times the scene-time step. The radiance forecast also uses the throughput prediction error times the regularized ratio of covariance to throughput variance. The solver blends the forecast with the current estimate, reducing its influence when the rates vary. Prediction requires a consistent direction of change and a small residual. Large discontinuities discard the affected channel's trend. Reversed steps and steps outside 10 microseconds to 250 milliseconds bypass prediction and clear the model. Discrete lighting edits clear affected rates. Camera-only frames do not advance these models.

1. Before uploading new transforms or deformed vertices, save each live anchor in triangle coordinates, express both directions in the triangle frame and capture direct illumination and the BSDF at the anchor. After upload, map the patch back into world space, transforming the two direction charts and their covariance. A stable fingerprint keeps the same patch connected as it moves.
2. Evaluate paired lighting using the same random coordinates for area lights. Apply the direct difference and relative change in BSDF gain to the cached product. Predict and correct the resulting gain and outgoing light. These passes run even with zero fresh sampling jobs.
3. Recheck directions, sidedness and segment occlusion for moved geometry. Incompatible or recycled anchors retire. Occluded segments remain cached and can reopen. The bottom-up solve predicts a path's effective RGB gain and output, and each retained cluster's feedback response and summed radiance. Cluster history follows its members across ranking changes.
4. Propagate changes in the last delivered incident signal to receivers. Adjust the receiving patch's velocity moments for that same step, without counting the change as an independent trace. Ordinary sampling can then resume.

The sample inspector exposes these moments in `gaussian.gradient`. The additional 92 bytes per patch include 64 bytes of gradient statistics, six floats shared between paired measurements and residuals, and one stable fingerprint. The cache memory cap still applies. Animation adds two passes over the point pool and a graph refresh when connections are enabled. Prediction does not establish visibility. Uncached light paths, changed topology and newly revealed surfaces still need fresh observations.

## Performance budget

Enable **Render → Performance budget → Balance work automatically** on the adaptive camera cache. The default target is 30 FPS. **Tracked memory target** in the same section defaults to 6144 MiB. The existing ray budget, path job share, connection capacity, point pool limit and probe rates remain upper bounds. Set nonzero patch and image rates under **Residual sampling** to give the controller both kinds of correction. Changing the target or the allocation between jobs does not change reference depth.

The panel shows the most recently completed frame. GPU timestamps span scene updates, geometry construction, migration and reclamation, tracing and admission, patch probes, graph propagation, presentation, reconstruction, image probes and final effects. Timings include gaps between submissions. They exclude CPU preparation before submission, driver allocations, browser compositing and display synchronization. The renderer appends timestamps and statistics to the existing asynchronous feedback slot. It does not wait for stage timings. Without timestamp support the controller scales work together using wall time through completion of the feedback readback. This fallback includes queue delay and cannot attribute time to individual stages.

### Work allocation

The controller reserves 6% of the frame period for variation and estimates nonadjustable costs separately for moving and stationary frames. A moving average estimates the local time cost of each adjustable task at its configured ceiling. The controller divides the remaining time across trace jobs, patch probes, image probes and connection updates. For task fraction x, measured cost c and estimated error weight w, the local objective is to minimize the sum of w/x subject to the time limit on the sum of c times x. Each share of time is proportional to the square root of w times c until its ceiling is reached. Remaining time is redistributed. Decreases respond faster than increases.

Propagation scans the retained graph, so lowering only the proposal count can leave most of its cost intact. The controller schedules ordinary connection updates on a fraction of frames and returns unused job slots to tracing. Required edits and motion updates still run. When batches of 4096 jobs or fewer still take over a fifth of the available period on a slow frame, the controller can group several small dispatches together. It runs tracing at least once every eight frames for a positive job budget and leaves probe sampling active in between. This controls average cost and individual frames can overrun. Patch and image probabilities are passed through a uniform. The inverse-probability image estimator uses the rate actually issued for that frame.

A single workgroup samples up to 256 records per enabled residual population. **Error** estimates the magnitude of the signed mean after subtracting estimated variance of the mean. **Noise** measures residual scatter, with a first-order adjustment for sparse image sampling. Both use relative linear RGB magnitudes and a cap for dark outliers. These scheduling estimates can differ from measured reference-image error. Persistent errors increase the priority of graph updates. High image noise favors fresh camera estimates. Frequent movement discounts future reuse, and pressure shifts work away from growing the graph. Decisions only use earlier, completed observations.

### Memory and limits

The controller uses tracked renderer allocations. WebGPU does not provide a global free-VRAM reading here. It accounts for the additional point metadata and residual storage when granting growth and leaves up to 32 MiB of headroom. Point growth also pauses when smoothed migration and presentation exceed 60% of the working time target and resumes below 40%. Existing points remain eligible for normal retention and replacement.

The connection capacity drops in coarse steps under pressure. Restoring full capacity requires 25% extra headroom for that table. A capacity change rebuilds paths and clusters. When live point storage must shrink, the controller drains pending feedback and restarts the cache to avoid dangling handles. The panel counts these resets. They are separated by at least 60 submitted frames. Fixed scene data, geometry buffers, enabled residual arrays and the minimum cache can exceed the target on their own. The panel flags excess memory or nonadjustable time. Resolution, enabled effects and layer count stay under manual control.

Use `state.runtime.rays.budget` for the latest completed report, including the submitted work and per-stage milliseconds. Run `node node_modules/vitest/vitest.mjs --run --no-file-parallelism tests/budget.spec.ts tests/budgetRenderer.spec.ts tests/pointPool.spec.ts` on a WebGPU-capable machine.

## Residual sampling

In **Render → Performance budget → Residual sampling**, set either probe percentage above zero on the adaptive camera cache. Both default to zero. Each pass adds reference paths outside the main ray budget. The percentages cap the per-frame probability per eligible patch or pixel. At 100% every eligible entry is traced. Lower settings start at the requested rate, then give higher probability to large relative residuals, high variance, bright patches, image contrast and missing coverage. Each probability stays at least half the requested rate.

**Reference bounces** controls the finite depth of the BVH tracer (default 6). **Direction guiding** controls its first scattering event (default 25%, maximum 80%). A matching patch supplies a cosine lobe around its fitted incident direction, which includes graph deliveries. The reference path samples a mixture with the material BSDF and uses the mixture density in both scattering and environment weighting. Transmission, perfect mirrors and unavailable guides use the native sampler. Guide selection never substitutes cached radiance for traced lighting.

### Graph correction

A patch probe evaluates outgoing RGB at its original surface position and viewing direction. The reference and graph estimate are paired before recording the signed difference. Connections reuse a fresh probe at the terminal patch to calibrate their solved outgoing light. Each retained cluster estimates its total error from its members' fresh probes, dividing each observed difference by that member's inclusion probability. A missing member probe contributes zero for that round. Related records can therefore share a trace and have correlated errors.

The calibrated target is the mean of the paired baselines plus the mean of the differences. This keeps an old residual from being added to a newer, changed baseline. Graph updates blend this target with the current estimate using four prior observations for stability. Presentation and GI queries apply the correction at the anchor and retain the fitted local variation. Finite histories, local slopes, graph feedback and nonnegative graph constraints can leave error. A connection's measurement targets total exit radiance at its endpoint, so it does not isolate a single path's contribution.

### Image correction

After reconstruction and before bloom and tone mapping, let B be the current linear RGB control, L a fresh camera estimate, I the probe decision and p its probability. Each pixel averages

```text
B + I * (L - B) / p
```

over **all** frames at this camera pose. Skipped frames retain B in the average. Conditional on the control and sampling probability, the expectation is the reference tracer's radiance. The control can evolve as the graph learns. At 100% the output reduces to the average of the camera probes. The estimator preserves signed HDR differences, so sparse probes can cause large bright or negative transients, especially during movement. This correction targets the configured reference integrator and inherits its finite depth and other approximations.

Camera movement restarts the image average. Scene changes, animation updates, history resets and changes in reference depth invalidate both histories. Recycled patch and path identifiers invalidate their individual observations. Cluster histories follow the retained membership across rank changes.

### Statistics and cost

**Graph residual statistics** uses 64 bytes per allocated patch and path slot, plus two 64-byte records per cluster slot for ranking across frames. **Image residual statistics** uses 64 bytes per pixel plus a 16-byte corrected HDR image (281.25 MiB combined at 2560 × 1440). The Memory tab lists the offsets. Setting a rate to zero releases its resources.

Use `readResidual` and `RESIDUAL_BYTES` from `src/rays/residuals.ts` for diagnostic readback. For example, to inspect pixel index i in row-major order, use

```ts
const data = await renderer.readBuffer(
  'Image residual statistics',
  i * RESIDUAL_BYTES,
  RESIDUAL_BYTES
);
const stats = readResidual(data, 0);
```

The record reports the observation count, probe count, identity stamp, signed RGB residual mean, sample variance, paired mean baseline and their sum before graph stabilization. Patch and path counts advance on fresh observations. Image and cluster counts include skipped rounds. The latest value is the traced RGB for a patch or path and the weighted difference for an image pixel or cluster. Clusters have individual member probabilities. The scalar probability is unused there. `captureLinear()` still reads the raw gathered image.

Run `node node_modules/vitest/vitest.mjs --run --no-file-parallelism tests/residualMath.spec.ts tests/residuals.spec.ts tests/pathCache.spec.ts` to exercise changing controls, sparse probabilities, identity reuse, cluster ranking and both shading models.

## Gradient-domain presentation

Choose **Render → Reconstruction → Gradient Domain** to solve for linear RGB using a screened Poisson filter. Each covered pixel supplies an original color and up to two signed differences, toward the right and down. Each difference is shared by both endpoints. Missing observations, object boundaries, sharp normal changes and large depth jumps disconnect neighbors. Optional pixel EMA and hole filling run after the solve.

For a representative Gaussian patch on the same triangle, differentiate its conditional mean with respect to triangle coordinates and outgoing direction at fixed scene time. Multiply the incident RGB slope by mean throughput. Confidence falls with low effective sample count, large distance in the patch and uncertain temporal rates. The joint throughput and radiance rate statistics estimate uncertainty over a nominal 1/60 second. This is a spatial estimate from one representative per pixel. It does not trace shifted paths or update cached lighting.

When no usable fit exists, the filter suppresses small measured differences and preserves high contrast. **Relative contrast threshold** (0.35) controls this transition. Larger values smooth more. **Original color weight** (0.35) sets the strength of the anchor to the gathered RGB. **Poisson iterations** (8) sets the number of damped Jacobi passes. The packed difference field and two RGB scratch images require 48 bytes per displayed pixel in total, or 168.75 MiB at 2560 × 1440. Enabling EMA, hole filling, bloom or motion blur also allocates the existing two surface history buffers.

## Limitations

This is a local approximation. It uses fixed chart and angular thresholds for merging and finite bandwidths for conditioning. Octahedral seams can split a lobe. A shared scalar fitting weight and a mean-gain correction approximate spectral transport. Cache selection, clamping, visibility discontinuities and finite bounce depth can still introduce error. Scene time is the animation clock, so stationary geometry does not accumulate wall-clock variance. The implementation does not compose a graph of Gaussian transport operators or generate independent proposals from a fitted distribution.

## Checks

Run `npm run typecheck` and `node node_modules/vitest/vitest.mjs --run tests/cameraTourGI.spec.ts tests/pathCache.spec.ts tests/pathRenderer.spec.ts tests/gaussianPatch.spec.ts tests/directionalSamplesRenderer.spec.ts tests/cacheGIEmission.spec.ts tests/specularTransport.spec.ts tests/cacheReconstructionRenderer.spec.ts tests/cacheClassificationSample.spec.ts tests/cachePresentationSample.spec.ts` on a WebGPU-capable machine. The math test checks all covariance entries and both conditioning directions against known observations.
