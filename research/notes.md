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

in general need to review gi handling⁩
Stochastic gi accumulation. Not every pixel is required to do the accumulation pass
Higher order, and sidepaths. Maybe that would be enough for 1 bounce gi accumulation. Maybe even 0 bounce? Also stochastic, but required to pick fixed counts
And edge sampling instead of fully connected graphs.
Extend diffuse gi to general radiance function terms

Sampling prioritization. Sample in "high variance" points and pixels⁩
Apply more sofisticated aggregation into final frame. Reproject old frames and stuff

stronger RR survival rate settings

i dont quite see the difference from coherent gi rays

lets also consider optimizing execution divergence, maybe try some wavefront rendering.
pixel sampling probability should scale perf roughly linearly with probability. currently it doesnt look that way. 
larger scenes like bistro and emerald square seem to fail to load now and instead crash the page (or even the whole system somehow)
rendering seems to get slower as more samples are accumulated. Why is that? i think it shouldnt scale with samples collected...
estimate raycount as diagnostics. maybe add specific ray budget as separate option
lets move memory into debug as a separate section after all

depth check should be enough as well - it should rougly match current sample's depth within expected bounds based on the normal as more extreme angles allow for wider range of depths.
reprojection errors false positives seem to increase now. thats ok for now i guess.

azdo - make sure we have almost zero driver overhead with indiect instanced dispatches.

Treat layers as a list of cached samples sorted by depth bins, rather than pre rendered sparse texture

the performance of multiview cache is unacceptable, it should be comparable with scaled cost of enabling reprojection itself (like 30 reprojections basically or something), but it seems to be much much worse.