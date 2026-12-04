jitter as well doesnt seem to work?

we can make use of anisotropic filtering for reprojection. when we hit a surface, we generate samples as if we were sampling texture for that surface. that gives us a set of points for the uv map. but we can unmap it back to world space and reproject the whole set. then the values we get are the values we use for filtering. We basically use shared surface coordinates as a common domain between the projections to accurately sample stuff.

[11/29/2026 11:12 PM] Roman Храновський: the reprojection should interpolate world pos, instead of uv that is then projected. That way it reproduces the perspective correct interp, while not breaking the light calculations.

js blocks rendering, ui becomes unresponsive during scene load

node electron webgpu rt

we can cache mutual visibility between surfaces, not just points. Suppose we traced a ray in particular direction and hot a triangle i. We can compute how much the triangle takes on the hemisphere and assing its footprint the visibility based on a single sample
keep set of mutual visible samples inside each sample. checking mutual visibility should be cheap if i remember correctly.

ssrt

Make sample storage soft capped - we generate up to n samples, but allow additional m, so that we can smoothly move camera without discarding overflowing samples. Ideally total is proportional to Jacobian determinant aka area of the surface under the pixel

Random tournament selection for importance sampling

what do these do
walkDepth: 1,
referencesPerPath: 1,

motion blur bloom, gi tonemapping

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

we added grace capacity to cache so that we dont drop as much samples. But maybe extending cell's spatial ownership can also help to lessen this grace capacity requirement. because it might be that due to reprojection errors we assign samples to the wrong cell causing crowding. with spatial grace neighboring cells could take these samples instead of discarding, if they are close enough. allowing half of the pixel size spatial grace will basically double cover the frame, giving each sample two options for reprojection.

firefly rejection

bloom seems to work but breaks down in movement and creates fireflies

motion blur approximation works, but not the sampled one. on a static scene there should be no issues, especially if there are already enough samples to cover the screen. simple reprojection into desired time should allow to reuse all samples. Maybe we can even find all relevant samples and average them to get the estimate. 

Ray time. Instead of generating whole scenes at specific time, we store time corresponding to the ray in it, and as we traverse the bvh interpolate the instances
Flight time? 

TLAS and BLAS?

We can also importance sample different scene times by picking corresponding time and object and tracing the ray to it at that time. Or rather NEE it 
Rasterize geometry and use that as primary hits and stuff

Visibility probes. Generate small depth cubemaps at predefined points and use them as visibility hints
Cache visible objects, triangles, points and sample them

Lets focus on fixing a specific case. Reprojection errors related to extreme angles are most visible with reconstructions disabled, keep first policy and enough layers to represent the scene (4-8). 
With this setup, ideally every point should have a cell to occupy. But since we use static limited capacity and cant scale it to account for extreme angles, as we orbit the model (a cube in the corner), the samples on such surfaces effectively get evicted forcefully. The secondary planes are intended specifically as "rescue cells" for such samples, that will preserve them, allowing to maintain roughly constant sample density across surfaces as we orbit and surfaces appear and disappear at extreme angles.
Thats our core case we currently will fix, this requires us to only add secondary planes to our current reprojection flow. As we will probably need separate raster passes anyway, we can only do them for these new planes, and migrate primary plane to raster pipeline later.
So pipeline adjustments roughly look like this:
1. Add new passes to render secondary planes geometry data
2. integrate to reprojection pipeline as alternative caches for the samples during gather.
3. integrate to presentation pipeline so that it collects samples from secondary planes as well for the pixel color estimation.

With this setup every point should have a cell to occupy, especially in cases like parallel movement or camera rotation, where there is no stretching or compressing of areas that are the causes of crowding within the cells. Currently as camera moves, most samples are gone and at 0.01 render prob rate the issues become very clear.