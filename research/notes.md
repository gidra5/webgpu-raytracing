jitter as well doesnt seem to work?

we can make use of anisotropic filtering for reprojection. when we hit a surface, we generate samples as if we were sampling texture for that surface. that gives us a set of points for the uv map. but we can unmap it back to world space and reproject the whole set. then the values we get are the values we use for filtering. We basically use shared surface coordinates as a common domain between the projections to accurately sample stuff.

[11/29/2026 11:12 PM] Roman Храновський: the reprojection should interpolate world pos, instead of uv that is then projected. That way it reproduces the perspective correct interp, while not breaking the light calculations.

js blocks rendering, ui becomes unresponsive during scene load

node electron webgpu rt

ssrt

Random tournament selection for importance sampling. kindof like resampling importance sampling?

what do these do
walkDepth: 1,
referencesPerPath: 1,

gi tonemapping

smarter retention policy - keep the most converged. merge others in some way. Maybe do the thing reservoir sampling does with picking representative

good for static scene. for dynamic need to transport the samples. reuse, resample
Flow matching and mean flow
Transport should move samples towards high frequency areas, while for static samples it should effectively move importance weight to its probability density, so that the whole term is approaching the target integral
Dithering kind of does exactly the type of transport we need

stochastic layers? so we are not just deciding rendering probability for primary view sampling, but also for the other views maybe?

in general need to review gi handling
Stochastic gi accumulation. Not every pixel is required to do the accumulation pass
Higher order, and sidepaths. Maybe that would be enough for 1 bounce gi accumulation. Maybe even 0 bounce? Also stochastic, but required to pick fixed counts
And edge sampling instead of fully connected graphs.
Extend diffuse gi to general radiance function terms

Sampling prioritization. Sample in "high variance" points and pixels
Apply more sofisticated aggregation into final frame. Reproject old frames and stuff

stronger RR survival rate settings

i dont quite see the difference from coherent gi rays

lets also consider optimizing execution divergence, maybe try some wavefront rendering.
pixel sampling probability should scale perf roughly linearly with probability. currently it doesnt look that way. 
larger scenes like bistro and emerald square seem to fail to load now and instead crash the page (or even the whole system somehow)

estimate raycount as diagnostics. maybe add specific ray budget as separate option
lets move memory into debug as a separate section after all


azdo - make sure we have almost zero driver overhead with indiect instanced dispatches. would be great if we move more work to gpu, ideally so that it can work on its own (AZDO approach with indirect calls and stuff)

Treat layers as a list of cached samples sorted by depth bins, rather than pre rendered sparse texture?

We might also consider actual rasterization for generating the caches. Each cell needs to know the depth for reprojection handling, but it doesnt need it to be exactly where a primary ray would hit geometry. It only needs to cover the space.

[12/4/2026 9:21 AM] Roman Храновський: fxaa+taa+sample cache antialiasing
[12/4/2026 9:24 AM] Roman Храновський: lens flare and diffraction
[12/4/2026 9:27 AM] Roman Храновський: beam tracing?
[12/4/2026 9:32 AM] Roman Храновський: decompose changes - camera movement through reprojection, object animation through surface point tracking, light changes somehow?

tracking radiance space and time derivatives and second derivatives. deriving distributional derivatives from scene changes

Next lets integrate these secondary planes with GI bounces. If i remember correctly, we are not just caching primary hit samples, but also secondary hits in the primary plane. Besides that we also sample them for GI accumulation and stuff. Lets allow secondary planes to participate in this process as well.
Finally lets replicate that with secondary views.
depth layers of primary view. rasterize primary plane geometry.

dont hide Viewport observations and sample retention under inner collasible

how exactly we currently implemented layer separation.
some worklists are still allocated it seems even when old cpu multiview is not enabled?

firefly rejection

bloom seems to work but breaks down in movement and creates fireflies

motion blur approximation works, but not the sampled one. on a static scene there should be no issues, especially if there are already enough samples to cover the screen. simple reprojection into desired time should allow to reuse all samples. Maybe we can even find all relevant samples and average them to get the estimate. 

Ray time. Instead of generating whole scenes at specific time, we store time corresponding to the ray in it, and as we traverse the bvh interpolate the instances
Flight time? 
Postprocessing applies motion blur and bloom, but since they are camera effects, they should be done at camera raygen step

backface presentation is implemented in a strange way.

NEE for lights. And stokes theorem that allows to sample around the edge?

TLAS and BLAS?

We can also importance sample different scene times by picking corresponding time and object and tracing the ray to it at that time. Or rather NEE it 
Rasterize geometry and use that as primary hits and stuff

Visibility probes. Generate small depth cubemaps at predefined points and use them as visibility hints. For individual objects generate inwards depth cubemaps with ortho projection, or radial projection. they should be conservative.
Cache visible objects, triangles, points and sample them

russian roulette for visibility checks

use cheaper simple depth tests. if the sample within span of the primary view first layer depth map, then it is probably visible

lets only use first layer in primary view. for secondary views we still should consider all layers

implement presentation gather as rasterization pass
migrate primary view layers into rasterization passes
how does depth peeling work currently?

Describe in detail the current pipeline in stages

migrate to ray based pipeline, instead of frame based. Currently we trace one ray for each pixel, but as we now have quite comprehensive scene representation, we can instead choose specific points directly and simply create new samples or improve old ones, prioritizing noisy surfaces directly. Potentially as we converge visible surfaces, we can move on to deeper obstructed layers.
This also allows us to directly express ray budget instead of scaling it with resolution always. Additionally it allows us to avoid depth layers walking, we can simply pick it directly.

stochastically collect all samples - randomly stop collecting before full count, as further samples stop helping

train predicting masked samples?