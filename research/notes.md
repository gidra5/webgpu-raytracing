jitter as well doesnt seem to work?

how exactly back reprojection pixel footprint works.
we can make use of anisotropic filtering for reprojection. when we hit a surface, we generate samples as if we were sampling texture for that surface. that gives us a set of points for the uv map. but we can unmap it back to world space and reproject the whole set. then the values we get are the values we use for filtering. We basically use shared surface coordinates as a common domain between the projections to accurately sample stuff.

[11/29/2026 11:12 PM] Roman Храновський: the reprojection should interpolate world pos, instead of uv that is then projected. That way it reproduces the perspective correct interp, while not breaking the light calculations.

node electron webgpu rt

ssrt, maybe we can implement additional rt routine in screen space and use it to improve bvh traversal?

Random tournament selection for importance sampling. kindof like resampling importance sampling?

gi tonemapping

smarter retention policy - keep the most converged. merge others in some way. Maybe do the thing reservoir sampling does with picking representative

good for static scene. for dynamic need to transport the samples. reuse, resample
Flow matching and mean flow
Transport should move samples towards high frequency areas, while for static samples it should effectively move importance weight to its probability density, so that the whole term is approaching the target integral
Dithering kind of does exactly the type of transport we need

in general need to review gi handling

Higher order gi prop, and sidepaths. Maybe even 0 bounce gi? Like we can simply pick new points in the cache and start evaluating their contributions, without explicit bounces. Instead propagation is purely through connecting samples. Also stochastic, but required to pick fixed counts
And edge sampling instead of fully connected graphs.
Extend diffuse gi to general radiance function terms

Make use of different layer representation structure. Like every even layer is at frontface hemisphere of normals, while others are backface normals. Then secondary planes also try to align surfaces with their direction, now constraining sample normals even more. Then depths are sorted.

scene memory usage. compress textures. maybe that compression can also be applied to gbuffers?

Sampling prioritization. Sample in "high variance" points and pixels
Apply more sofisticated aggregation into final frame. Reproject old frames and stuff

stronger RR survival rate settings

Treat layers as a list of cached samples sorted by depth bins, rather than pre rendered sparse texture?

[12/4/2026 9:21 AM] Roman Храновський: fxaa+taa+sample cache antialiasing
[12/4/2026 9:24 AM] Roman Храновський: lens flare and diffraction
[12/4/2026 9:27 AM] Roman Храновський: beam tracing?
[12/4/2026 9:32 AM] Roman Храновський: decompose changes - camera movement through reprojection, object animation through surface point tracking, light changes somehow?

tracking radiance space and time derivatives and second derivatives. deriving distributional derivatives from scene changes. temporal gradient is better estimated with forward projection, as we would not need to reevaluate new sample at old scene, instead its old sample at new scene. Reusing random numbers from prev frame may improve estimate by introducing covariance

how exactly we currently implemented layer separation.
some worklists are still allocated it seems even when old cpu multiview is not enabled?

firefly rejection

analytic area lights

bloom seems to work but breaks down in movement and creates fireflies

motion blur approximation works, but not the sampled one. on a static scene there should be no issues, especially if there are already enough samples to cover the screen. simple reprojection into desired time should allow to reuse all samples. Maybe we can even find all relevant samples and average them to get the estimate. 

Ray time. Instead of generating whole scenes at specific time, we store time corresponding to the ray in it, and as we traverse the bvh interpolate the instances
Flight time? 
Postprocessing applies motion blur and bloom, but since they are camera effects, they should be done at camera raygen step

backface presentation is implemented in a strange way.

TLAS and BLAS?

We can also importance sample different scene times by picking corresponding time and object and tracing the ray to it at that time. Or rather NEE it 

Visibility probes. Generate small depth cubemaps at predefined points and use them as visibility hints. For individual objects generate inwards depth cubemaps with ortho projection, or radial projection. they should be conservative.
Cache visible objects, triangles, points and sample them

russian roulette for visibility checks. didnt quite work out

use cheaper simple depth tests. if the sample within span of the primary view first layer depth map, then it is probably visible

implement presentation gather as rasterization pass
how does depth peeling work currently?

decouple input processing and presentation from frame rendering and preparation. One buffer is presented with immediate input response, while next frame is asynchronously prepared.
azdo - make sure we have almost zero driver overhead with indiect instanced dispatches. would be great if we move more work to gpu, ideally so that it can work on its own (AZDO approach with indirect calls and stuff)
lets also consider optimizing execution divergence, maybe try some wavefront rendering.

train predicting masked samples?

besides the whole-scene gbuffer structure being large, the scenes themselves are quite big and with $5*6*4$ passes over the whole scene that would addup to something like 100b triangles per sec. This can be amortized though culling, lod, etc.

[12/8/2026 7:31 AM] Roman Храновський: I want to play around with the code, can you tell me where is the relevant snippets for this?  
[12/8/2026 5:53 PM] Roman Храновський: during changes, if we have estimate of derivative, we can try to adjust its weight so that the variance (which is the error in unbiased estimator) is equal to actual approximation error of truncating the taylor series. we can use an upper bound for easier estimation. then from that derive equivalent n and update. If error increased a lot, it will drop significantly, but if estimated error is small compared to variance, we might save most of the effective samples  
[12/8/2026 6:02 PM] Roman Храновський: multilayer and multiview approach described in a paper offsets them to cover the whole space. but we could instead make use of the gap to construct the maps at different distances and updating them at different rates for example, or making them have different resolutions.

presentation doesnt seem to properly gather samples

https://chatgpt.com/c/6b1950ba-6488-83eb-8e2e-96e845642e73
add jacobian and hessian propagation.
![[Pasted image 20261209155648.png]]

![[Pasted image 20261209155750.png]]
![[Pasted image 20261209155926.png]]![[Pasted image 20261209155959.png]]![[Pasted image 20261209160008.png]]

[12/8/2026 11:48 PM] Roman Храновський: rendering equation can be decomposed into  
1. continuous part (diffuse, glossy, rough)  
2. singular part, like reflection and refraction, sometimes retroreflection  
Physically, every event either reflection or refraction, and other kinds of scattering are microgeometry induced. But either way there are these 3 terms you could say - continuous, reflection, refraction. The rendering equation is sum of these 3. We can express it as a linear operator and then invert.  
And light transport matrix is basically a finite, discrete realization of that operator right? Yet it seems to be useful only for diffuse lighting and complete chains of singular parts that connect diffuse surfaces.  
[12/8/2026 11:50 PM] Roman Храновський: basically L=E+CL+RL+TL => L=(I-(C+R+T))^-1E  
[12/8/2026 11:51 PM] Roman Храновський in reply to Roman Храновський:  
> ‎⁨basically L=E+CL+RL+TL => L=(I-(C+R+T))^-1E⁩  
Can we similarly to LTM represent reflection and refraction transport as matices?  
[12/9/2026 1:24 AM] Roman Храновський: We can extend samples with specific directions they traced, which could be picked deterministically for reflection or refraction. What is important is to interpret reflections as operators that accumulate through composition rather than addition. Then we can define them by how they transform the input.  
To fix connectivity issue, we also maintain higher order data, so that we can effectively transport the samples that missed the target to it.  
Effectively we would do beam tracing?  
[12/9/2026 1:26 AM] Roman Храновський in reply to Roman Храновський:  
> ‎⁨We can extend samples with specific directions they traced,...  
That way we can keep our iterative solver, reprojectability and transport interpretation

instead of above, we keep using simple single bounce samples, but then introduce operation that aggregates them into longer chains and drops paths we cant reproject into animated scene. Basically building a Segment tree with efficient constant time retrieval of throughput for light propagation.

how does layer resolution scaling work? because depth peeling kind of relies on the fact that pixels align and one fragment at the front is followed by another at the back. but with different resolutions sample points dont align, so it should be harder to properly decide what layer it is and at what distance, right?

use adjacent layers as heuristic for mutually visible cells. then for any point we can first check if they are within adjacent layers in any of the planes. and then extending this to arbitrary samples? Or even better, partition the gbuffer into convex subspaces, then if we can efficiently query it, we can quckly verify if two points a mutually visible through being in this shared region. We can even allow some deviation into concavity and check visibility statistically.

spatial reprojection from secondary planes. check what layer each sample is in, the intersect ray with pereceding layer triangles, if not obstructed, we can reuse. thats kind of forward reprojection for presentation. maybe that would be easier that backward reprojection into presentation layer

inverse bvh to check if object obscures a ray as it moves. made over path space structure

our matrix method propagates light. differential rendering propagates changes. we can merge these and as scene changes, causing path graph to change, we start to propagate derivative information and applying it to existing radiosity so that we can account for the changes. Or instead we can propagate deltas directly instead of derivatives. But thats more useful for discontinuous changes, like connectivity or disappearance of light.

we can do so much more https://chatgpt.com/c/6b2019f5-b918-83eb-9a5f-8681cd0a5ec7
https://chatgpt.com/c/6b1fed32-dacc-83eb-b9b2-3a1cd7be06df

That "conservative" gbuffer sounds quite useful. Maybe we can construct it for every pixel during original gbuf attribute render, and then be much more confident in occlusion decisions. I think we need to check its cost in different situations as well.

uv gradient fill disabled with cache fill?

as we reproject, we adjust samples based on taylor terms. but that is an approximation, and to adjust it we can retrace adjusted path and update the values accordingly, then iterate as usual fixing more and more of the path prefix.

testing on different gpus to see how it scales with more cores and memory (bandwidth). testing multigpu setups

sample virtualization - to cache as much samples as we can, maybe we could virtualize them in some sense.

differential rendering and gradient domain rt. We can use image space gradients to reconstruct target image with much higher quality, although that may require screened Poisson solver for L2 or L1 loss? In L2 case this doesnt even introduce bias, although L1 does, while being better looking 

blue noise seems to work better now, but there is still some scanline like sampling at the begining, although not as pronounced. It kind of first samples bottom pixels and them moves on to top ones

profiling

visibility cache and stuff

I remember DIRT also uses this kind of approach, but without secondary planes. If i remember correctly, they have a reference impl for it somewhere, maybe we can compare it with ours to see how it performs?

every cell needs to maintain accumulated color, use for reconstruction and stuff

throw in stochastic RR checks to preserve accuracy in expectation. false positive and false negative rates might be useful to separate. success rate ema can control rate of adjustment. might be useful to adjust this rate based on actual observed changes

check only samples in cells at the edge of layers. the inner ones are guaranteed to not meaningfully contribute?

lets simplify pipeline a bunch.

1. migration pipeline opt pass
	1. compact migration retries - batch with indirect calls.
2. sample visibility classification
	1. do we even need it? kind of, for accurate presentation gather
	2. how precise we need it?
	3. what are artifacts from imprecise ones?
	4. gbuffer for cheap visibility. relatively efficient, but fails at the edges, with both false positives and false negatives. False positives are mostly samples from deeper layers incorrectly promoted to the front
		1. "Uniform five-pixel neighborhood" agreement skips substantial work with relatively small error
		2. "triangle/object majority" was much better at cost of more error.
		3. Coplanarity can validate gbuffer fragment use?
		4. "+ local intersection checks" helps maintain accuracy
		5. all errors in the above variants a false positive by construction
		6. Plane-depth rejection before triangle intersection
		7. Use deeper raster layers as evidence
		8. Compact uncertain queries
		9. However, we could relax triangle equality to **surface compatibility**:
			1. Same triangle and instance → accept.
			2. Different triangle, same instance, coplanar surfaces → accept.
			3. Different instance, sufficiently similar depth and normal → potentially accept.
			4. Otherwise → reject or inspect neighboring fragments.
		10. "Verify target and potential blockers" seems to be relatively accurate and cheap
		11. search all layers helps 
		12. additionally intersecting their trianges basically the same result, but costlier
		13. also including 3x3 nighbors helps substantially, at very high cost
		14. "Plane-depth rejection" somehow didnt help, which is strange
		15. Multilayer neighborhood + fallback seems to combine both accuracy and perf reasonably well
		16. conservative rasterization can help detect overlapping triangles for gbuffer
		17. alternatively, Construct a narrow volume extending from the camera to surface and Traverse the BVH with expanded bounding boxes to establish whether any other triangle could intersect that volume.
	5. stable samples cache paper has some useful heuristics
	6. Use G-buffer geometry to accelerate traversal itself
	7. certify uniform regions during G-buffer construction. Then only thin geometry may fail, but that is addressable by other cheap raster checks
	8. Reuse the classification of freshly generated camera samples
	9. If we find a triangle from the G-buffer, intersect it with the actual sample ray and establish that it is strictly in front of the sample, **we have a witness of occlusion**. Other geometry missing from our representation cannot invalidate that occlusion.
	10. false negatives (hidden when visible) are inaccurate for presentation, but can be ok if we have many samples to choose from, which is the case for edges
	11. , while false positives 
	12. we can probably ignore subpixel detail, it either needs to be importance samples, or can be mitigated with higher resolution, if we manage good perf. At 2K differences might already be imperceivable. Or to be more precise, subpixel fragments dont matter if they are disconnected. If they are, then its most certainly object edge (in which case neighborhood ibject id check is enough), or concavity on the object itself (in which case triangle id check is enough)
	13. any hit tracing only in most useful cases
	14. we already do caching of visibility results across stationary and rotating frames
	15. translating and animated frames are limited in reuse
	16. migration and classification might be merged

| Check                       | What makes it exact                                                                                                                           |
| --------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------- |
| Same triangle ID            | The raster ray coincides with the sample ray, or the whole intervening region has certified constant visibility, with matching hit semantics. |
| Same object                 | Requires additional proof of which surface of the object is visible.                                                                          |
| Coplanar triangles          | Requires verified target coverage and absence of closer geometry.                                                                             |
| Uniform neighborhood        | Requires proof that no unrepresented blocker enters the neighborhood.                                                                         |
| Target intersection failure | Exact rejection when intersection and acceptance rules agree with the reference.                                                              |
| Verified nearer blocker     | Exact front rejection when sufficiently separated and accepted under identical rules.                                                         |
| No verified nearer blockers | Exact front acceptance only with a complete candidate set.                                                                                    |
| Number of distinct blockers | Exact rank when the candidate set is complete and the original peeling semantics are reproduced.                                              |