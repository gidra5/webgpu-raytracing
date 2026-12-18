# RGB Gaussian patches

The adaptive cache represents one scattering event per patch. A camera or GI job can trace several bounces locally. The reverse walk publishes a separate observation for each sampled BSDF event. A patch stores no continuation ray, optical derivatives or wavelength. An optional separate cache connects these patches into paths. The standalone renderer for unsupported cameras still uses its ordinary image history. Visibility mipmaps remain diagnostic only.

## Camera sampling

Perspective cameras can keep the adaptive cache active with lens blur and motion blur. Aperture samples come from the camera mask. A patch draws a new lens point per frame and uses that same point for projection, the visibility ray and the conditional exit-direction query. This disables the stationary pinhole visibility shortcut for those points. The geometry grid remains pinhole based. A finite splat population can leave gaps at large blur radii.

True shutter sampling uses a random time within each stratum for each camera pixel. For animation, each stratum is divided into four intervals. Each pixel independently chooses an interval and a time inside it. The camera uses spherical rotation interpolation. Per-pixel evaluation interpolates mesh positions, transforms, normal data and lighting. Bounds include the cross term between deformation and the change in instance transform. Nonlinear tracks are approximated between interval endpoints. If the interval snapshot exceeds one storage binding, four jittered poses are shared instead. The motion-vector control variate uses the actual sampled time of each pixel. Turning off true sampling retains the approximate postprocess.

The true trace also records its first-event lighting in the displayed Gaussian when the instance, triangle, side and outgoing angle agree. The update incorporates barycentric position, both directions and actual shutter time with the RGB observations. The existing patch represents a surface, so newly revealed surfaces contribute to the image without updating an unrelated patch. The full shutter integral still uses the signed image correction. A Gaussian alone cannot predict a previously hidden surface.

## Mesh light sampling

**Resampled area + continuation MIS** considers 16 emitter samples at the first hit and eight at each later hit. Each candidate uses the scene emission CDF, a triangle sample and the receiver's BSDF. One weighted reservoir selects a candidate for a shadow ray. For a continuous continuation the light contribution divides by N times the area proposal density in solid angle plus the continuation PDF. A traced continuation reaching an emitter gets the complementary balance weight. The guided residual uses the full mixture PDF. A delta continuation keeps the entire emission and the last continuous vertex uses light sampling alone. A progressive cache lookup may replace a traced continuation, so progressive jobs use the full light proposal alone for mesh emission. Resampled light sampling always checks visibility for the selected light.

The [accuracy measurements](convergence/README.md) cover raw camera-cache output and signed image correction.

## Layout and units

The ten random variables are two triangle barycentric coordinates, two octahedral coordinates of the incident direction, two of the exit direction, scene time in seconds, and incident linear R, G and B. Directions point from the surface toward the source and receiver respectively. Their chart uses world axes. The triangle-local coordinates work without artist UVs. Each patch retains a triangle anchor, face, instance and side for spatial indexing. The anchor follows the mesh during animation. The statistical center is independent of that anchor.

All new patches take 122 words (488 bytes), including seven words for reflection and transmission moments. Shared GI adds 16 bytes for a total of 504 bytes. Allocator metadata is separate. One word stores fractional observation weight. The upper triangle of the joint population covariance takes 55 words. The direction tag occupies the old signed PDF field in the shader header. Its sign distinguishes discrete from continuous events and its magnitude distinguishes reflection (1) from transmission (2). No per-proposal PDF survives admission.

Inspection exposes `gaussian.mean`, a symmetric `gaussian.covariance`, raw update count, fractional observation weight (`gaussian.evidence`), first and second weight sums, sample variance of the weights, effective sample count, RGB variances, average gain, and branch flags. The final three coordinates store incident light. The outgoing estimate at the patch center is `directionDirect + directionTransport`.

## Estimation

A cell fills its available slots and keeps its established patches. When the quota is full, compatible observations refine the existing mixture. A novel observation beyond five Mahalanobis units from every component can reuse one of the first two core slots if both describe the same smooth event on the same face, have at least four effective observations each and are within one Mahalanobis unit in both directions. The old components merge their sufficient statistics first. The second slot keeps its physical anchor and starts the new mode with a fractional observation. Other components still participate in the normalized update. An explicit refinement always includes its original receiver, even if the new trace draws a different incident direction, takes a different Fresnel branch or carries zero energy. A newly visible camera surface may reclaim an unusable front slot. Migration collisions and global pool pressure can still retire patches. The history retention selector applies only to ordinary viewport history. Paths and clusters keep their own retention policies.

Every observation admitted by the tracing jobs is shared among compatible patches in its destination cell. Compatibility requires the same instance and side, with a suitable outgoing direction. A fresh observation on the same untextured material may cross a shared, oppositely wound edge of two coplanar triangles. Its position is expressed in the destination triangle’s chart before computing the likelihood. Accumulated records retain their own anchor identity. When creating a slot, the new patch participates as a singleton. For each component the shader evaluates a Gaussian over the seven ray and time coordinates. RGB stays out of the selection. Cholesky factorization of Σ + H gives the squared Mahalanobis distance d² and the determinant. The bandwidth standard deviations are 0.02 in barycentric coordinates, 0.25 in the incident chart, 0.05 in the outgoing chart and 1/30 second in time.

The log score is log(prior) − ½ d² − ½ log det(Σ + H), up to a common constant. The prior uses accumulated fitting weight, with observation weight for all-zero trials. Normalizing these scores with a softmax gives shares ρ summing to one. For an importance-corrected RGB throughput vector g, each patch receives fitting weight w = ρ max(g.r, g.g, g.b). W and W2 accumulate w and w². N accumulates ρ, including zero-throughput trials. The sample mass estimate is W/N. Scheduling caps the effective sample size W²/W2 at N. Predicted gap fills start at zero observations and contribute no statistical mass.

The single writer for each destination cell merges compatible observations with a weighted parallel Welford update. For t = Wb/(Wa+Wb) and the difference d between the two means, the covariance is (1−t)Ca + tCb + t(1−t)ddᵀ. The RGB average of g times incident radiance is tracked separately to preserve channel correlations. Direct lighting and this product are normalized by N. The presentation gather weights each patch by N times the regularized marginal density at its anchor and the current exit direction and time. A predicted cell uses unit evidence. A small positive weight floor keeps the reconstruction defined in the tails.

The fit conditions RGB on position, one direction, and time using a regularized 5×5 LDLᵀ solve. Presentation and GI lookup condition on the exit direction. When no retained or fresh observation covers a display pixel, the final composition pass searches visible representatives in eight directions at spacings of 1, 2, 4, 8, 16 and 32 pixels. It evaluates conditional outgoing RGB at the displayed position, blending the first supported ring by regularized spatial Gaussian density and fractional observation weight. This can cross coplanar triangulation seams within the same instance and material. It does not change cache ownership, sample counts or the next frame’s coverage priority. Real observations take precedence even when black. Unobserved surfaces without compatible neighbors can remain empty. The outgoing correction uses the mean RGB gain times the change in conditional incident radiance. A singleton, a zero-mass patch, or a query outside the five-standard-deviation support falls back to the center estimate. The angular eligibility check is separate.

## Camera footprint accumulation

In **Render → Performance budget**, enable **Accumulate camera footprints** for adaptive rendering. These camera jobs bypass the cached endpoint lookup so the film still averages independent path observations. Other jobs can keep propagating cached light. After initial coverage, every other scheduled tracing job runs a complete camera path, up to one per pixel per dispatch. Connection jobs keep their share. The remaining tracing jobs still use the adaptive priorities. There is no additional tracing dispatch. A permutation distributes trials over the viewport. Each pixel advances its own nested 2×2 through 16×16 strata with an independent digital shift per 256 trials. Camera jitter strength still controls the footprint width.

The renderer records complete RGB before admission, including sky misses. Every hit remains eligible for the Gaussian cache. The extra camera history costs 16 bytes per pixel and appears under **Cell admission and presentation scratch**. It is allocated only while enabled and clears on camera motion, scene animation, a material edit or history reset. The image residual, if enabled, still uses separate traces with its own budget.

For n camera trials with mean M and a gathered patch estimate G, display (n M + G) / (n + 1). In the absence of a patch use M directly. Before the first trial, use the standard gather and fresh fallback. The patch prior decreases in influence as the pixel converges. It is correlated with the camera trials and may be biased. This estimate integrates subpixel coverage, including contributions that cannot be admitted at a single fixed anchor. It does not improve the intrinsic accuracy of an individual patch. See the [dusk comparison](convergence/README.md#camera-footprint-accumulation).

## Statistical connections and partial visibility

The angular part of a link stores a four-dimensional mean, two symmetric endpoint covariances and a cross-covariance. The shader conditions the two leaf directions on barycentric position and scene time. At a join it conditions the donor exit on the connecting direction, maps angular displacements to the antipodal chart, and conditions the two child Gaussians on agreement there. The resulting incoming angular covariance participates in downstream patch updates. The scalar mismatch affects proposal selection only.

A smooth seam with spatial variance tests a central ray and two offsets along the dominant weighted triangle axis. The respective weights are ½, ¼ and ¼. Offsets are limited to the anchor triangle and 0.5% of the segment length. Inverse traversal expands its bounds by the same limit. This is a three-point quadrature estimate and can miss thin blockers. Partial edges contribute scaled forward transport and boundary lighting. Reciprocal feedback and complete cluster interiors require fully visible links. All explicit internal links remain available for motion and edits.

### Material constraints

[Specular Transport Representation](chatgpt-conversation://6b22e31a-72e8-83eb-a7d5-74390e35c74e) extends the same RGB patch with constraints evaluated for a particular connection. The observations stay unconstrained. A connection conditions a copy of its angular marginal, so repeatedly reading a patch cannot consume its variance. Material identity comes from the anchored triangle, and the signed event code distinguishes the sampled branch. Physical records also carry the transmission frequency and its unconditional RGB gain and RGB product. Subtracting these from the aggregate gives reflection statistics. A connection drives one branch with its incident radiance while preserving the unconnected branch's observed product. Re-evaluating a cached branch leaves the sampled Fresnel frequency unchanged.

For incoming and outgoing directions pointing away from a surface, project `wi + eta * wo` onto the two shading tangents. Reflection uses eta = 1 and transmission uses the oriented ratio of refractive indices. The derivative of the octahedral decode gives the two rows of H. For angular covariance S, residual e and constraint variance R, the local update uses

```text
K = S Hᵀ (H S Hᵀ + R)⁻¹
mean' = mean - K e
S' = S - K H S
```

The shader iterates at most four times. It relinearizes around the previous solution and always applies the update against the same input Gaussian. When the receiver is a delta interface, the renderer projects its required direction onto the donor triangle. A displaced smooth donor must be inside its triangle and within three standard deviations of the anchor. The visibility ray and the inverse hierarchy both use the displaced point. The affine RGB adjustment depends on the displacement, exit direction and scene time and is shared by chain and cluster solves.

The shader uses a small diagonal regularizer for singular distributions. A perfect interface additionally checks the actual reflected or refracted ray, including total internal reflection. For smooth pure metals the angular width is proportional to squared roughness. This is a local approximation to a glossy lobe. A mixed diffuse and glossy material still uses its empirical distribution because a smooth record does not identify a unique lobe.

| Work item | Current scope |
|---|---|
| Fixed point and time | Condition angular moments at the barycentric anchor and scene time with finite bandwidth. |
| Fixed direction and collinearity | Condition on the shared segment and join child angular distributions in opposite charts. Independent shadow vertices with their own blocker dependencies remain open. |
| Half-vector conditioning | Evaluate on path construction and bottom-up refresh. Recheck delta directions when motion invalidates a seam. |
| Light and change propagation | Reevaluate smooth metal gain for each explicit forward and reverse segment, incoming patch observation and cluster boundary. Average the internal gains per cluster receiver. Folded subpaths use an aggregate response. Motion differences use the previous delivered incident RGB and the previous gain-weighted RGB separately. During edits apply the new gain to the incident change because the local edit has already rescaled the patch. |
| Bias correction | Trace independent patch and image probes. The metal guide fuses the incident proposal with the mirror lobe and uses the same density for mixture weighting. Delta events retain their physical sampler. |
| Validation | [Reference room measurements](convergence/README.md#retaining-mirror-and-glass-connections) measure stationary retention and image error. GPU fixtures cover angular conditioning, total internal reflection and a change in glossy gain under fixed incident lighting. |
| Further work | Compare moving glass and mixed-lobe scenes against matched path traces. Measure branch changes, rejected connections, signed drift and convergence. Check behavior at octahedral chart cuts and multi-interface caustics. Preserve explicit cluster edges. |

## Perfect mirrors and glass

Adaptive jobs use shared indirect lighting by default. The reference room inherits this setting. Reproduction scripts can still explicitly disable it for independent tracing controls. Full-frame offline tracing does not use patch lookups.

After tracing a mirror or glass chain the job evaluates emission, direct light and shadows at the actual hit. When another bounce is available, the job can end early by reusing a high-confidence indirect estimate. It projects the hit into the owning view and gathers compatible patches in a 3×3 neighborhood on each plane and layer. Each candidate must match the triangle, instance, side and angular support. The Gaussian fit conditions incident RGB on the hit's barycentric coordinates, outgoing direction and scene time. A joint squared Mahalanobis distance above 25, a singleton, a synthetic fill or a fit without positive throughput weight cannot terminate a ray. The presentation fallback for isolated patches is excluded.

Each patch supplies its measured indirect RGB plus its mean gain times the predicted change in incident RGB. The mixture weights this by observation evidence times the Gaussian likelihood, including the covariance volume factor. Normalization alone gives even a single distant or broad candidate all the influence. For total unnormalized support M the job reuses the mixture with probability M/(1+M), reserving one unit for a fresh continuation. This heuristic favors retracing poorly supported queries and allows strong fits to be refreshed. On a miss, tracing continues within the lighting vertex budget. On reuse, the job publishes the preceding vertices and skips the cached endpoint to avoid counting a prediction as a new observation there. Independent film jobs bypass this lookup. This approximation can still bias the result.

### One bounce and the final lighting vertex

At **Bounces = 1**, a camera or refinement job shades the root, traces one BSDF segment and evaluates the next lighting surface. Cached indirect light at that surface can represent additional bounces from earlier frames. This works with the connection job percentage set to zero.

At the last lighting vertex there is no remaining ray to trade for a rejected lookup. The job queries the bounded receiver neighborhood described below, including single observations. It uses only the indirect term, with direct lighting and emission evaluated at the actual hit. A miss leaves that vertex with local light alone. The final lookup does not consume another bounce, publish a copy of the donor or affect independent film samples.

For a mirror or glass root, the footprint grows with the length of the specular chain. For other roots the scale comes from the distance between the receiver and the camera. This is a spatial approximation. It can blur small lighting features and miss sparsely sampled receivers. The deterministic terminal lookup and the stochastic early exit have different support requirements.

### Presentation after a camera move

Radiance observed on a mirror is tied to the eye ray. Reprojecting the same point with a different eye direction can show a different object. For a perspective pinhole pixel with neither a usable projected observation nor a fresh result, presentation re-intersects the rasterized triangle and follows the current perfect reflections and glass interfaces. This costs extra intersection queries even with the lighting budget at zero. The walk stops after 24 interfaces. It uses the sky on escape and a stable per-pixel Fresnel draw at glass.

At the receiver, presentation queries the cached RGB at the new hit. It first searches the owning view, then checks coarser neighborhoods across view boundaries. Only real records on the same instance, face and side qualify. Lambertian receivers marginalize the outgoing direction. Rough nonmetallic receivers use angular attenuation as an approximation. Glossy receivers require directional support.

A match in a coarse auxiliary grid can lie far away in the reflected image. Limit the anchor displacement perpendicular to the ray to two reflected pixels and the total displacement to eight pixel widths. Estimate a pixel width from the camera ray differential times the distance travelled. This approximation is best for flat mirrors. Curvature and refraction can change the actual footprint. Attenuate the surviving weights with distance before normalization. These estimates only feed display and never count as new observations.

See [matched mirror and glass measurements](convergence/specular-reuse/README.md) for weak matches and translation tests.

### Lighting paths

The renderer always retains the root. It can follow non-emitting perfect mirrors and glass between stored vertices. These interfaces contribute a combined RGB multiplier to the incident segment and leave the next stored vertex available for a diffuse, glossy or emitting surface. The reverse walk applies the segment gain once before the local BSDF weight. The intermediate hits consume tracing time but allocate no patch records in that job. After 24 streamed interfaces the shader uses compensated Russian roulette. A 128-interface safety limit bounds work in closed mirror boxes.

The reference mirrors reflect 96% per hit. Even a perfect reconstruction delivers about 69% of the original linear radiance after nine reflections and about 44% after twenty. The depth of a separately cached connection tree counts nodes and is independent of the number of physical mirror intersections.

## Path connection jobs

Under **Render → Performance budget → Ray jobs**, set **Path job share (%)** above zero in adaptive mode. The app starts at 5% for every scene. A zero share allocates no path buffers and leaves shared GI active. **Path connection limit** under **Storage limits** sets the capacity (default 4,096, range 0–65,536). Changing capacity or disabling the feature releases the connection graph. The sampling budget is shared. For example, with 65,536 jobs and a 5% share, 3,276 jobs attempt connections and 62,260 jobs run the regular scheduler. The share rounds down and the number of proposals is capped at one per slot per frame. Zero total jobs pauses path work.

1. After sample admission, refresh the cached hierarchy from leaves upward. A leaf references two canonical patch slots. An internal node references two existing paths. Birth, anchor, surface and direction fingerprints guard sample reuse, and slot generations guard path reuse. Scene replacement and cache resets clear the graph. Pose changes revalidate its seams. Stationary geometry permits reuse of the tested visibility segment across camera motion.
2. A job draws two samples, two existing paths or a path and a sample. It tries up to 12 pairs for angular and hemisphere compatibility. A weighted reservoir favors alignment, transfer and low joint angular mismatch. Discrete pairs reserve a compatible link immediately. Only the selected pair is tested for visibility. The new seam connects the left exit to the right entrance. Discrete events require close directional agreement. A new parent can first be used in another join on the next frame. Eight levels allow at most 256 scattering events per path.
3. For incident linear RGB L, the patch transfer is approximated by F(L) = D + G × L using the mean direct term and gain. A left child followed by a right child has gain Gᵣ × Gₗ and offset Dᵣ + Gᵣ × Dₗ. Products are componentwise. Each patch contributes one log(W/N) to the retention score. **Path retention → Log throughput per node** ranks paths by the sum divided by the number of scattering events. Existing and proposed parents protect their children through admission. A GPU merge sort pairs strongest candidates with weakest replaceable roots, using empty slots first and keeping incumbents on ties.
4. A new traced source count triggers a transfer down the graph. The left subtree receives the input and the right subtree receives the left result. Each receiving patch merges an incident RGB observation at its seam direction using the normal covariance update. The originating patch does not observe its own input. At shared children and patches, one writer wins per frame. Reused observations increase the total count but do not advance the independent trace counter. The renderer presents the resulting patches without adding a separate path image.

Two of the pair attempts can use the first two admitted vertices of a ray from the latest tracing batch. The donor is the second hit, with light traveling back to the first. Both need live handles and at least one endpoint must be a delta event. A hint still has to pass the angular, material, hemisphere and occlusion checks. Missing handles leave the usual pair search available.

**Path retention → Material-balanced throughput** is optional. At capacity K ≥ 16 it assigns floor(K / 16) buckets to joins touching ideal reflection and the same number to transmission. Transmission takes precedence when both occur. Each bucket promotes its strongest unblocked candidate or incumbent by quantized log throughput per node with a stable tie break. A promoted candidate cannot displace a pinned child. Empty buckets cost no slots. All other slots still compete by throughput, so these counts are neither minimums nor maximums on retained events. The shader reuses the writer column between dispatches.

For complete PBR traces with at least three lighting vertices, resampled mesh lighting preserves a delta hit immediately after a delta root even when path jobs are off. This keeps the camera estimator consistent across the resampled graph comparison. Material-balanced retention also requests this behavior with other mesh samplers. The second interface uses one ordinary lighting vertex. This can reduce the remaining lighting depth by one for such paths. Further delta interfaces still fold into the segment. A two-vertex budget leaves the second vertex available for lighting.

During proposal selection the graph counts current edge endpoints in a temporary hashed table. A smooth pair's score is reduced by the geometric mean of one plus the two endpoint counts. Hash collisions can reduce proposal probability for unrelated endpoints. They do not change the gain or retention score. The table reuses the parent request words before the downward solve.

The graph uses 336 bytes per verified link, 432 bytes per slot for transient proposals, ranks and transfers, 272 bytes per slot for the chain solve, and a small parameter buffer. At 4,096 slots the three arrays together use 4.06 MiB before the inverse hierarchy, clusters and residuals. Refresh, ranking and propagation scale with capacity, even when the job share is small.

This is experimental correlated reuse. Connections use existing BSDF gain estimates, a sampled visibility fraction and finite angular support. They do not recompute a new directional sampling density. The propagated RGB and retention choices can bias the image. Fingerprint collisions, bounded hash probing and competing transfers can suppress updates. The graph stores affine RGB transfers and input means. The full covariance stays on the patches.

### Connection chains

**Max connection size** defaults to 4, with a range of 2–8. It limits the number of immediate samples or nested paths in an ordered chain. A nested path takes one slot. At 2 the solver works on pairs. A value of 4 allows the same four-sample path to be evaluated in one solve. This control is independent of the total number of retained links and the cluster size.

Each accepted job adds one visibility-tested link. The cache keeps its binary references for lifetime tracking and reuse. The solver expands the tallest child first until it runs out of direct slots or reaches individual samples. This allows changes to the size limit without invalidating the visibility tests. Folded children do not also publish the same path as independent roots.

Each member maps incident light to its exit using an RGB gain G and offset D. With one-way links the chain composes the transfers in order. For a return from the next member, the cache must contain a verified connection from that member’s exit to the current member’s entrance. Where that link exists the solver averages two contributions with their respective gains G and H. V denotes the visibility fraction of the forward connection. With Y₋₁ representing the incident light at the start, each channel obeys

    Yᵢ = Dᵢ + (Gᵢ Vᵢ Yᵢ₋₁ + rᵢ Hᵢ Yᵢ₊₁) / (1 + rᵢ)

Here rᵢ is 1 for a verified return and 0 otherwise. The final member has no return. Tridiagonal elimination and back substitution give an affine response to Y₋₁ for each member, including repeated bounces. Singular or nonfinite feedback falls back to forward composition. An already solved cluster exit supplies its radiance directly and does not enter another feedback loop at that boundary. The open-chain model includes the external input even when the first link supports a return. Its result can differ from a closed cluster.

### Hierarchical path clusters

**Cluster fully connected paths** is on by default when path jobs are enabled. **Max cluster size** defaults to 4 and limits the direct children of each cluster. A child can be an individual sample or an entire cluster. Four groups of four samples can occupy four slots in a single parent. Changing the limit repacks the hierarchy on the next active frame. Changing the cluster settings preserves verified path connections.

**Cluster storage limit** defaults to 1,024 under **Render → Performance budget → Storage limits**. Each retained top-level solution takes one slot, including its nested groups. The effective limit is at most half the path connection capacity because even a pair needs two directed links and the groups are disjoint. Each slot costs 112 bytes. The temporary graph and hierarchy use another 384 bytes per path slot, independent of the number retained. Setting the limit to zero or switching clustering off frees both buffers and keeps explicit chain propagation available.

**Cluster retention → Mutual log throughput** ranks valid groups by the mean of log(Wᵢ/Nᵢ) over member patches, with the same scalar throughput and observation count used by path retention. In a fully connected group every member occurs in the same number of reciprocal pairs. This gives the log of the geometric mean over both directions of all pairs, so a strong one-way link cannot hide a weak return as easily as with an arithmetic mean. Nested groups contribute in proportion to their member counts.

The GPU compares both endpoint handles and the availability of every directed seam. Unchanged topology skips the grouping dispatches while retaining the lighting solve. When at most one sixteenth of the slots change, only affected groups are dissolved for voting. A full rebuild revisits the scores every eighth active update, on an arity change or under heavier churn. The renderer keeps all internal edges. It keeps the strongest valid groups, preferring existing members on equal scores and then the smallest anchor index. Shrinking the cache preserves the strongest prefix. A lost return link can invalidate a group. Members without a retained solution use ordinary chain propagation.

The GPU builds a directed graph from the actual tested connection at each path join. It counts each ordered pair of sample anchors once, even if several longer paths use the same join. Some sample jobs try reversing an existing edge, with the same directional, surface-side and visibility checks. By default two groups qualify for a merge only if all pairs across the groups have recorded connections in both directions. In **Allow partially connected clusters**, at least half of the cross pairs must be reciprocal. The sparse solver supports up to eight members total. The direct child limit still applies. Missing links contribute zero to the system. Each round merges disjoint mutual choices. When the child lists fit, the groups combine at the same level. Otherwise they become children of a new parent. Up to eight rounds run per active frame. Greedy matching and bounded hash probes can leave some eligible groups separate.

Small nonuniform groups solve the RGB system by elimination, with one row per receiving point and a second right hand side for the response to a unit source. Glossy groups instead solve one response per internal direction. A failed convergence test after 24 iterations returns the group to path transport. For a moving group the derivative solve uses the same directed feedback. A failed derivative solve uses the observed temporal difference.

The lighting model averages the distinct incoming connections to each sample. Let D and G be its direct term and mean internal RGB gain, U the sum of incoming radiance from outside the group weighted by each edge’s visibility and material gain, d the incoming degree and S the sum of all outgoing radiances in the group. For sample i each channel satisfies

    w = G / d
    L_i = D + U/d + w (S − L_i) = A_i + B_i S
    A_i = (D + U/d) / (1 + w)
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

## Derivative propagation

During animation, each link differentiates the same tridiagonal solve as the transport operator. For a cluster with interaction matrix T and source D, the derivative solves (I − T) dL = dD + dT L. An accompanying unit-source solve estimates the response derivative. The shader uses bounded iterations. Missing leaf observations, singular systems and large disagreements fall back to the observed time difference. The statistical trend keeps the joint gain and light velocity, variance and covariance. A connectivity change resets the previous operator.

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

### Independent quality samples

Two paths at each of 256 stratified pixels estimate linear RGB squared error against the current pose before exposure and lens effects. For independent samples A and B, the component average of (Y − A)(Y − B) removes the variance term of a single noisy reference. Do not clamp negative readings. The standard error describes variation among the sampled pixels and paths. A few rare bright pixels can dominate it. This measurement compares against the finite-depth tracer. It cannot detect errors shared by both integrators.

The scheduler measures every frame for twelve frames after configuration. When probes take more than 8% of the frame target it measures adjacent frame pairs, up to twelve frames apart. The panel identifies the last measured frame. Only freshly measured pairs with matching motion states train randomized reductions in workload, and the controller requires two standard errors of evidence before adjusting a task's weight.

### Work allocation

The controller reserves 6% of the frame period for variation and estimates nonadjustable costs separately for moving and stationary frames. A moving average estimates the local time cost of each adjustable task at its configured ceiling. The controller divides the remaining time across trace jobs, patch probes, image probes and connection updates. For task fraction x, measured cost c and estimated error weight w, the local objective is to minimize the sum of w/x subject to the time limit on the sum of c times x. Each share of time is proportional to the square root of w times c until its ceiling is reached. Remaining time is redistributed. Decreases respond faster than increases.

Propagation scans the retained graph, so lowering only the proposal count can leave most of its cost intact. The controller schedules ordinary connection updates on a fraction of frames and returns unused job slots to tracing. Required edits and motion updates still run. When batches of 4096 jobs or fewer still take over a fifth of the available period on a slow frame, the controller can group several small dispatches together. It runs tracing at least once every eight frames for a positive job budget and leaves probe sampling active in between. This controls average cost and individual frames can overrun. Patch and image probabilities are passed through a uniform. The inverse-probability image estimator uses the rate actually issued for that frame.

A single workgroup samples up to 256 records per enabled residual population. **Error** estimates the magnitude of the signed mean after subtracting estimated variance of the mean. **Noise** measures residual scatter, with a first-order adjustment for sparse image sampling. Both use relative linear RGB magnitudes and a cap for dark outliers. These scheduling estimates can differ from measured reference-image error. Persistent errors increase the priority of graph updates. High image noise favors fresh camera estimates. Frequent movement discounts future reuse, and pressure shifts work away from growing the graph. Decisions only use earlier, completed observations.

Expensive job batches can shrink in powers of two down to 256 jobs. Under overload the minimum active batch can run every eighth frame. The image probability budget retains a floor capped at the requested maximum, 1/32 and 2,048 nominal probes per frame, whichever is smallest. The per-pixel contrast and residual weights still modulate that rate. The controller reports original GPU times while limiting how strongly a single stall changes future budgets.

### Memory and limits

The controller uses tracked renderer allocations. WebGPU does not provide a global free-VRAM reading here. It accounts for the additional point metadata and residual storage when granting growth and leaves up to 32 MiB of headroom. Point growth also pauses when smoothed migration and presentation exceed 60% of the working time target and resumes below 40%. Existing points remain eligible for normal retention and replacement.

The connection capacity drops in coarse steps under pressure. Restoring full capacity requires 25% extra headroom for that table. Growth copies the existing connection records. Shrinking uses a GPU histogram to compact records in ascending height and descending log-throughput buckets, rewriting child indices. Equal scores within a bucket depend on atomic arrival order. Clusters rebuild and the per-connection residuals restart when capacity changes. Point statistics remain resident. When live point storage must shrink, the controller drains pending feedback and restarts the cache to avoid dangling handles. The panel counts these resets. They are separated by at least 60 submitted frames. Fixed scene data, geometry buffers, enabled residual arrays and the minimum cache can exceed the target on their own. The panel flags excess memory or nonadjustable time. Resolution, enabled effects and layer count stay under manual control.

Use `state.runtime.rays.budget` for the latest completed report, including the submitted work and per-stage milliseconds. Run `node node_modules/vitest/vitest.mjs --run --no-file-parallelism tests/budget.spec.ts tests/budgetRenderer.spec.ts tests/pointPool.spec.ts` on a WebGPU-capable machine.

## Residual sampling

In **Render → Performance budget → Residual sampling**, image probes default to 2% and patch probes default to zero. Set either rate to zero to disable that correction. The primary camera plane alone supports both corrections. Each pass adds reference paths outside the main ray budget. The percentages cap the per-frame probability per eligible patch or pixel. At 100% every eligible entry is traced. Lower settings start at the requested rate, then give higher probability to large relative residuals, high variance, bright patches, image contrast and missing coverage. Each probability stays at least half the requested rate.

**Reference bounces** controls the finite depth of the BVH tracer (default 6). **Direction guiding** sets the proposal mixture at smooth scattering events (default 25%, maximum 80%). On devices with at least 16 storage bindings a 1 MiB rolling index supplies four candidate handles per hashed triangle and instance. A seed-selected eighth of the pool refreshes it per frame. Every lookup validates the current surface, ownership and allocation. A weighted reservoir picks a candidate using radiance and outgoing alignment. Smaller devices can use the primary representative. The incident direction is conditioned on the exit chart. Its conditional covariance also depends on position and scene time. The sampler projects the two-dimensional covariance onto the tangent plane, including the off-diagonal term. Active connections add a 1 MiB table of scene directions sampled at both ends of a link. The shader chooses a direction proposal before evaluating direct illumination. Hash collisions can reduce sampling efficiency. Normalization onto the sphere contributes the inverse cube of the axial cosine to the density. The reference path samples a mixture with the material BSDF and uses the mixture density in both scattering and environment weighting. Transmission, perfect mirrors and unavailable guides use the native sampler. Guide selection never substitutes cached radiance for traced lighting.

### Graph correction

The first patch probe evaluates outgoing RGB at the original surface position and viewing direction. Subsequent probes split equally between that anchor and its shrinking Gaussian footprint. A chart displacement is allowed only when both signs remain inside the triangle. Subtracting the odd fitted RGB slope preserves the expectation over that symmetric footprint. Only exact anchor draws estimate parent responses, with their joint inclusion probability. The reference and graph estimate are paired before recording the signed difference. Connections reuse a fresh probe at the terminal patch to calibrate their solved outgoing light. Each retained cluster estimates its total error from its members' fresh probes, dividing each observed difference by that member's inclusion probability. A missing member probe contributes zero for that round. Related records can therefore share a trace and have correlated errors.

The calibrated target is the mean of the paired baselines plus the mean of the differences. This keeps an old residual from being added to a newer, changed baseline. Graph updates blend this target with the current estimate using four prior observations for stability. Presentation and GI queries apply the correction at the anchor and retain the fitted local variation. Finite histories, local slopes, graph feedback and nonnegative graph constraints can leave error. A connection's measurement targets total exit radiance at its endpoint, so it does not isolate a single path's contribution.

### Secondary residual transport

A guided path can stop at one well-supported smooth secondary hit. After validation against the actual triangle, instance, outgoing direction and chart position, the shader uses the stored direct and transported RGB as a local prediction C. With probability p between 0.75 and 1 it continues with the signed correction (X − C) / p. With probability 1 − p it returns C alone. The continuation uses the same material and lighting integrator, including its emitter weights. The expectation is the ordinary secondary estimate X even with an inaccurate C. Emitter hits, unresolved lobes and the independent quality probes bypass this shortcut. This estimate can still increase variance.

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

Run `node node_modules/vitest/vitest.mjs --run --no-file-parallelism tests/residualMath.spec.ts tests/residuals.spec.ts tests/pathCache.spec.ts` to exercise changing controls, sparse probabilities, identity reuse, cluster ranking and material-aware transport.

## Spatial support and camera motion

At presentation the pixel center and two half-pixel rays in the sampled lens plane define a local linear map into triangle coordinates and the outgoing direction chart. The shader adds the covariance of a uniform pixel under this map to the Gaussian conditioning system. This integrates the fitted affine response under a matched Gaussian approximation to the pixel. It falls back to the visible anchor at a triangle crossing, a near-parallel plane intersection, or an angular chart discontinuity. A visible projected anchor is still required. This does not certify visibility across the entire footprint.

The update step rotates which pair of core components may be coalesced. A redundant pair can free a slot for a new mode without dropping the two previous sufficient statistics. A reseeded component starts a new identity for links and correction histories. Cross-triangle sharing requires a common planar edge and a shared untextured material.

## Gradient-domain presentation

Choose **Render → Reconstruction → Gradient Domain** to solve for linear RGB using a screened Poisson filter. Each covered pixel supplies an original color and up to two signed differences, toward the right and down. Each difference is shared by both endpoints. Missing observations, object boundaries, sharp normal changes and large depth jumps disconnect neighbors. Optional pixel EMA and hole filling run after the solve.

For a representative Gaussian patch on the same triangle, differentiate its conditional mean with respect to triangle coordinates and outgoing direction at fixed scene time. Multiply the incident RGB slope by mean throughput. Confidence falls with low effective sample count, large distance in the patch and uncertain temporal rates. The joint throughput and radiance rate statistics estimate uncertainty over a nominal 1/60 second. This is a spatial estimate from one representative per pixel. It does not trace shifted paths or update cached lighting.

When no usable fit exists, the filter suppresses small measured differences and preserves high contrast. **Relative contrast threshold** (0.35) controls this transition. Larger values smooth more. **Original color weight** (0.35) sets the strength of the anchor to the gathered RGB. **Poisson iterations** (8) sets the number of damped Jacobi passes. The packed difference field and two RGB scratch images require 48 bytes per displayed pixel in total, or 168.75 MiB at 2560 × 1440. Enabling EMA, hole filling, bloom or motion blur also allocates the existing two surface history buffers.

## Limitations

This is a local approximation. It uses fixed chart and angular thresholds for merging and finite bandwidths for conditioning. Octahedral seams can split a lobe. A shared scalar fitting weight and a mean-gain correction approximate spectral transport. Cache selection, clamping, visibility discontinuities and finite bounce depth can still introduce error. Scene time is the animation clock, so stationary geometry does not accumulate wall-clock variance. Path nodes compose conditional angular moments and affine RGB responses separately. For smooth donors the local solve conditions RGB on triangle position, exit direction and time. The shader maps the connecting angular covariance into the opposite chart and carries its RGB cross moments and the six entries of its symmetric RGB covariance through the proposal scratch space. The seam stores a chart displacement and its previous radiance adjustment. A motion step takes a secant of that adjustment and differentiates the chain solve and cluster feedback equations. New and obstructed links discard the old adjustment. This omits nonlinear dependencies between scattering gain and angular spread.

## Checks

Run `npm run typecheck` and `node node_modules/vitest/vitest.mjs --run tests/cameraTourGI.spec.ts tests/pathCache.spec.ts tests/pathRenderer.spec.ts tests/gaussianPatch.spec.ts tests/directionalSamplesRenderer.spec.ts tests/cacheGIEmission.spec.ts tests/specularTransport.spec.ts tests/cacheReconstructionRenderer.spec.ts tests/cacheClassificationSample.spec.ts tests/cachePresentationSample.spec.ts` on a WebGPU-capable machine. The math test checks all covariance entries and both conditioning directions against known observations.
