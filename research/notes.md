[11/29/2026 4:47 PM] Roman Храновський: and jitter as well doesnt seem to work?
[11/29/2026 10:54 PM] Roman Храновський: we can make use of anisotropic filtering for textures. when we hit a surface, we generate samples as if we were sampling texture for that surface. that gives us a set of points for the uv map. but we can unmap it back to world space and reproject the whole set. then the values we get are the values we use for filtering. We basically use shared surface coordinates as a common domain between the projections to accurately sample stuff.
[11/29/2026 11:12 PM] Roman Храновський: the reprojection should interpolate world pos, instead of uv that is then projected. That way it reproduces the perspective correct interp, while not breaking the light calculations.
[11/30/2026 8:54 AM] Roman Храновський: js blocks rendering, ui becomes unresponsive during scene load
[11/30/2026 9:51 AM] Roman Храновський: node electron webgpu rt
[11/30/2026 11:06 AM] Roman Храновський: we can cache mutual visibility between surfaces, not just points. Suppose we traced a ray in particular direction and hot a triangle i. We can compute how much the triangle takes on the hemisphere and assing its footprint the visibility based on a single sample
[11/30/2026 5:54 PM] Roman Храновський: keep set of mutual visible samples inside each sample. checking mutual visibility should be cheap if i remember correctly.
[11/30/2026 10:08 PM] Roman Храновський: ssrt
[12/1/2026 12:42 AM] Roman Храновський in reply to Roman Храновський:
> ‎⁨ssrt⁩
blue noise
[12/1/2026 12:56 AM] Roman Храновський: multiview rendering
[12/1/2026 1:14 AM] Roman Храновський: Make sample storage soft capped - we generate up to n samples, but allow additional m, so that we can smoothly move camera without discarding overflowing samples. Ideally total is proportional to Jacobian determinant aka area of the surface under the pixel
[12/1/2026 2:10 AM] Roman Храновський: We can offset pixels by half step, add another row col and reuse 4 adjacent samples per pixel for nothing almost.
[12/1/2026 2:52 AM] Roman Храновський: Random tournament selection for importance sampling
[12/1/2026 8:58 AM] Roman Храновський: what do these do
    walkDepth: 1,
    referencesPerPath: 1,
[12/1/2026 10:47 AM] Roman Храновський: motion blur
[12/1/2026 10:52 AM] Roman Храновський: smarter retention policy - keep the most converged. merge others in some way. Maybe do the thing reservoir sampling does with picking representative
[12/1/2026 10:56 AM] Roman Храновський: good for static scene. for dynamic need to transport the samples.
[12/1/2026 10:58 AM] Roman Храновський in reply to Roman Храновський:
> ‎⁨good for static scene. for dynamic need to transport the...
reuse, resample,
[12/1/2026 10:58 AM] Roman Храновський: stochastic layers
[12/1/2026 10:59 AM] Roman Храновський in reply to Roman Храновський:
> ‎⁨motion blur⁩
bloom
[12/1/2026 11:00 AM] Roman Храновський: in general need to review gi handling
[12/1/2026 11:00 AM] Roman Храновський in reply to Roman Храновський:
> ‎⁨motion blur⁩
dynamic exposure?
[12/1/2026 11:02 AM] Roman Храновський in reply to Roman Храновський:
> ‎⁨in general need to review gi handling⁩
Stochastic gi accumulation. Not every pixel is required to do the accumulation pass
[12/1/2026 11:04 AM] Roman Храновський in reply to Roman Храновський:
> ‎⁨Stochastic gi accumulation. Not every pixel is required to do...
Higher order, and sidepaths. Maybe that would be enough for 1 bounce gi accumulation. Maybe even 0 bounce? Also stochastic, but required to pick fixed counts
And edge sampling instead of fully connected graphs.
[12/1/2026 11:05 AM] Roman Храновський in reply to Roman Храновський:
> ‎⁨Higher order, and sidepaths. Maybe that would be enough for 1...
Sampling prioritization. Sample in "high variance" points and pixels
[12/1/2026 11:07 AM] Roman Храновський in reply to Roman Храновський:
> ‎⁨stochastic layers⁩
Sparse layers, separation heuristic
[12/1/2026 11:21 AM] Roman Храновський in reply to Roman Храновський:
> ‎⁨good for static scene. for dynamic need to transport the...
Transport should move samples towards high frequency areas, while for static samples it should effectively move importance weight to its probability density, so that the whole term is approaching the target integral
[12/1/2026 11:22 AM] Roman Храновський in reply to Roman Храновський:
> ‎⁨Sparse layers, separation heuristic⁩
Apply more sofisticated aggregation into final frame. Reproject old frames and stuff
[12/1/2026 11:23 AM] Roman Храновський in reply to Roman Храновський:
> ‎⁨Stochastic gi accumulation. Not every pixel is required to do...
Extend diffuse gi to general radiance function terms
[12/1/2026 11:24 AM] Roman Храновський: Chatgpt - measures can be "factorized" into a set of submanifolds, one for each subdimension. Can we represent each in a general basis?
[12/1/2026 11:56 AM] Roman Храновський in reply to Roman Храновський:
> ‎⁨Transport should move samples towards high frequency areas,...
Dithering kind of does exactly the type of transport we need
[12/1/2026 1:37 PM] Roman Храновський: тренировка, одежда, голова, работа, рейтрейсер, Валя деньги реабилитация, перчатки
[12/1/2026 2:43 PM] Roman Храновський in reply to Roman Храновський:
> ‎⁨We can offset pixels by half step,...
next lets adjust sampling logic. For actual rays extend by one more pixel width and height, so that each samples is effectively at grid intersection of the original one. use this frame as storage size of gbuffer. then during presentation we take samples from all of the neighbors of this pixel in the buffer to construct the actual color. Or even better probably, take the samples that overlap with the pixel's footprint in screen space. Then each pixel effectively takes quarter of the samples at each buffer position.
[12/1/2026 4:02 PM] Roman Храновський in reply to Roman Храновський:
> ‎⁨blue noise⁩
lets integrate blue noise sampling. i think the best approach is based on Importance Sampled FAST Noise, FAST: Filter-Adapted Spatio-Temporal Sampling for Real-Time Rendering, Spatiotemporal Blue Noise Masks, low discrepancy sequences like https://web.archive.org/web/20260627202419/http://extremelearning.com.au/unreasonable-effectiveness-of-quasirandom-sequences/, https://blog.demofox.org/2017/10/25/transmuting-white-noise-to-blue-red-green-purple/. this should be at the core of the source of randomness used in shaders.
[12/1/2026 4:09 PM] Roman Храновський in reply to Roman Храновський:
> ‎⁨Apply more sofisticated aggregation into final frame....
then denoising?
[12/1/2026 4:10 PM] Roman Храновський in reply to Roman Храновський:
> ‎⁨then denoising?⁩
stronger RR survival rate
[12/1/2026 4:20 PM] Roman Храновський: i dont quyite see the difference from coherent gi rays
[12/2/2026 9:20 AM] Roman Храновський in reply to Roman Храновський:
> ‎⁨Transport should move samples towards high frequency areas,...
Flow matching and mean flow
[12/2/2026 5:12 PM] Roman Храновський: more detailed memory usage breakdown. Like within specific buffers how much space each record takes and how its structured within. move it into separate tab or under debug. In ui add max height smaller than viewport, so that it doesnt overflow and make scrollbars appear.

how do we use birth/identity? why cant we use position as its identity?

depth check should be enough as well - it should rougly match current sample's depth within expected bounds based on the normal as more extreme angles allow for wider range of depths.
reprojection errors false positives seem to increase now. thats ok for now i guess.

Power preference High performance
Requested limits Adapter maximums
these lines in ui are redundant i think

multiview rendering plan
Lets implement additional views and projection planes. We need 6 views for every view side. we align the frustrums with no overlap. The back frustrum matches forward one, while sideways frustrums are square and lower res. each frustrum has 5 planes - xy, zx+, zx-, zy+, zy-. secondary planes are built along center of the frame primary axes. each axis has its own resolution in each frustrum. each plane has its own layers. their depth may vary depending on what view and plane it is - fewer for primary plane, fewer for secondary views.

deeper layers should use sparse representation, as more and more of the pixels are going to be empty. 

sample assignment and reprojection is based on surface normal and minimum separation depth of layers. when normal on the sample is >1/sqrt(3) of the angle we accept is, otherwise defer to other planes. based on the normal and location of the sample we calculate span of the fragment. 

Rather than independently defining three camera projections, I would first transform the camera frustum into a rectangular coordinate domain:

\[ \boxed{ \Phi(x,y,z)= \left( \frac{x}{z}, \frac{y}{z}, g(z) \right). } \]

Denote these coordinates by \(u,v,w\). Then the three buffers simply store projections of this transformed space:

\[ \begin{aligned} P_0(x,y,z)&=(u,v),\\ P_1(x,y,z)&=(u,w),\\ P_2(x,y,z)&=(v,w). \end{aligned} \]

\[ H_z=\eta f \log\frac{z_{\max}+b}{z_{\min}+b}. \]

\[ \boxed{ g(z)\propto\frac12\log(z^2+b^2). } \]
\[ \boxed{ g(z)=a\log\left(1+\frac{z}{b}\right). } \]
Its derivative is

\[ g'(z)=\frac{a}{z+b}. \]

Near the camera:

\[ g(z)\approx\frac{a}{b}z, \qquad z\ll b. \]

Farther away:

\[ g(z)\approx a\log\frac{z}{b}, \qquad z\gg b. \]

we need to explicitly render each of the planes - we either generate corresponding rays for each of the pixels or rasterize and save depth maps for each of the layers. This is separate from actual raytracing, although initially they may be combined for simplicity of the pipeline.

for settings we should have list of enabled views, list of enabled planes per each view, their resolutions on each axis per view. then resolution, occupancy and capacity scaling for deep layers. Secondary view resolutions can be defined relative to primary view resolution.

![[Pasted image 20261202194551.png]]
![[Pasted image 20261202202759.png]]