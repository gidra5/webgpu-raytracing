[11/29/2026 4:47 PM] Roman Храновський: and jitter as well doesnt seem to work?
[11/29/2026 10:54 PM] Roman Храновський: we can make use of anisotropic filtering for textures. when we hit a surface, we generate samples as if we were sampling texture for that surface. that gives us a set of points for the uv map. but we can unmap it back to world space and reproject the whole set. then the values we get are the values we use for filtering. We basically use shared surface coordinates as a common domain between the projections to accurately sample stuff.
[11/29/2026 11:12 PM] Roman Храновський: the reprojection should interpolate world pos, instead of uv that is then projected. That way it reproduces the perspective correct interp, while not breaking the light calculations.
[11/30/2026 8:54 AM] Roman Храновський: js blocks rendering, ui becomes unresponsive during scene load
[11/30/2026 9:51 AM] Roman Храновський: node electron webgpu rt
[11/30/2026 11:06 AM] Roman Храновський: we can cache mutual visibility between surfaces, not just points. Suppose we traced a ray in particular direction and hot a triangle i. We can compute how much the triangle takes on the hemisphere and assing its footprint the visibility based on a single sample
[11/30/2026 5:54 PM] Roman Храновський: keep set of mutual visible samples inside each sample. checking mutual visibility should be cheap if i remember correctly.
[11/30/2026 10:08 PM] Roman Храновський: ssrt
[12/1/2026 1:14 AM] Roman Храновський: Make sample storage soft capped - we generate up to n samples, but allow additional m, so that we can smoothly move camera without discarding overflowing samples. Ideally total is proportional to Jacobian determinant aka area of the surface under the pixel
[12/1/2026 2:52 AM] Roman Храновський: Random tournament selection for importance sampling
[12/1/2026 8:58 AM] Roman Храновський: what do these do
    walkDepth: 1,
    referencesPerPath: 1,
[12/1/2026 10:47 AM] Roman Храновський: motion blur bloom
[12/1/2026 10:52 AM] Roman Храновський: smarter retention policy - keep the most converged. merge others in some way. Maybe do the thing reservoir sampling does with picking representative
[12/1/2026 10:56 AM] Roman Храновський: good for static scene. for dynamic need to transport the samples. reuse, resample
Flow matching and mean flow
Transport should move samples towards high frequency areas, while for static samples it should effectively move importance weight to its probability density, so that the whole term is approaching the target integral
Dithering kind of does exactly the type of transport we need
[12/1/2026 10:58 AM] Roman Храновський: stochastic layers
[12/1/2026 11:00 AM] Roman Храновський: in general need to review gi handling⁩
Stochastic gi accumulation. Not every pixel is required to do the accumulation pass
Higher order, and sidepaths. Maybe that would be enough for 1 bounce gi accumulation. Maybe even 0 bounce? Also stochastic, but required to pick fixed counts
And edge sampling instead of fully connected graphs.
Extend diffuse gi to general radiance function terms
[12/1/2026 11:05 AM] Roman Храновський in reply to Roman Храновський:
> ‎⁨Higher order, and sidepaths. Maybe that would be enough for 1...
Sampling prioritization. Sample in "high variance" points and pixels⁩
Apply more sofisticated aggregation into final frame. Reproject old frames and stuff
[12/1/2026 2:43 PM] Roman Храновський in reply to Roman Храновський:
[12/1/2026 4:09 PM] Roman Храновський in reply to Roman Храновський:
> ‎⁨Apply more sofisticated aggregation into final frame....
then denoising?
[12/1/2026 4:10 PM] Roman Храновський in reply to Roman Храновський:
> ‎⁨then denoising?⁩
stronger RR survival rate
[12/1/2026 4:20 PM] Roman Храновський: i dont quyite see the difference from coherent gi rays
[12/2/2026 9:20 AM] Roman Храновський in reply to Roman Храновський:
> ‎⁨Transport should move samples towards high frequency areas,...


lets also consider optimizing execution divergence, maybe try some wavefront rendering.
pixel sampling probability should scale perf roughly linearly with probability. currently it doesnt look that way. 
larger scenes like bistro and emerald square seem to fail to load now and instead crash the page (or even the whole system somehow)
rendering seems to get slower as more samples are accumulated. Why is that? i think it shouldnt scale with samples collected...
estimate raycount as diagnostics. maybe add specific ray budget as separate option
lets move memory into debug as a separate section after all

depth check should be enough as well - it should rougly match current sample's depth within expected bounds based on the normal as more extreme angles allow for wider range of depths.
reprojection errors false positives seem to increase now. thats ok for now i guess.

azdo - make sure we have almost zero driver overhead with indiect instanced dispatches.
