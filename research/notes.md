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
Stochastic gi accumulation. Not every pixel is required to do the accumulation pass
Higher order, and sidepaths. Maybe even 0 bounce gi? Like we can simply pick new points in the cache and start evaluating their contributions, without explicit bounces. Instead propagation is purely through connecting samples. Also stochastic, but required to pick fixed counts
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

migrate to ray based pipeline, instead of frame based. Currently we trace one ray for each pixel, but as we now have quite comprehensive scene representation, we can instead choose specific points directly and simply create new samples or improve old ones, prioritizing noisy surfaces directly. Potentially as we converge visible surfaces, we can move on to deeper obstructed layers.
This also allows us to directly express ray budget instead of scaling it with resolution always. Additionally it allows us to avoid depth layers walking, we can simply pick it directly.

stochastically collect samples during presentation - randomly stop collecting before full count, as few available ones might already be enough

blue noise sampling broke it seems, at least in a few first frmaes. it currently fills pixels in a vertical like manner.

train predicting masked samples?

besides the whole-scene gbuffer structure being large, the scenes themselves are quite big and with $5*6*4$ passes over the whole scene that would addup to something like 100b triangles per sec. This can be amortized though culling, lod, etc.

[12/8/2026 7:31 AM] Roman Храновський: I want to play around with the code, can you tell me where is the relevant snippets for this?  
[12/8/2026 5:53 PM] Roman Храновський: during changes, if we have estimate of derivative, we can try to adjust its weight so that the variance (which is the error in unbiased estimator) is equal to actual approximation error of truncating the taylor series. we can use an upper bound for easier estimation. then from that derive equivalent n and update. If error increased a lot, it will drop significantly, but if estimated error is small compared to variance, we might save most of the effective samples  
[12/8/2026 6:02 PM] Roman Храновський: multilayer and multiview approach described in a paper offsets them to cover the whole space. but we could instead make use of the gap to construct the maps at different distances and updating them at different rates for example, or making them have different resolutions.

presentation doesnt seem to properly gather samples

add toggle to enable directional samples. that would also extend jacobian and hessian to 4d input coords. Samples with same position but different direction are now distinct, and can be merged only when both are equal. this is not exactly compatible with current GI propagation, so lets implement it gi propagation off

for reflective and refractive samples, add additional transform, that would estimate how directions are transformed into outgoing in the neighborhood.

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


how does layer resolution scaling work? because depth peeling kind of relies on the fact that pixels align and one fragment at the front is followed by another at the back. but with different resolutions sample points dont align, so it should be harder to properly decide what layer it is and at what distance, right?


uv gradient fill disabled with cache fill?

as we reproject, we adjust samples based on taylor terms. but that is an approximation, and to adjust it we can retrace adjusted path and update the values accordingly, then iterate as usual fixing more and more of the path prefix.

whats useful is that we dont really need to keep full paths to identify their contributions. its enough to keep track of outgoing ray, throughput and light contributions and statistical weight. Because even if multiple paths contribute effectively the same light because of same out ray and light path info, the weight of that contribution depends on how many paths share the same parameters. That means we can actually keep the sample representation finite, instead of arbitrarily deep depending on the specific path.

testing on different gpus to see how it scales with more cores and memory (bandwidth). testing multigpu setups


now lets optionally also track path sample end ray jacobian and hessian, similar to how we added them for radiance. Then use them for reprojection - as we move, directions change smoothly, we can apply taylor to compute their corresponding ray

sample virtualization - to cache as much samples as we can, maybe we could virtualize them in some sense.