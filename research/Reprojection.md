
We can reuse data from previous frame using reprojection.
We calculate intersection point for a given pixel and project it back into screen coordinates sing previous frame's view matrix.

We can generate a projection matrix from view matrix using frustrum planes' normals following the [blog](https://web.archive.org/web/20251228073435/https://jacco.ompf2.com/2024/01/18/reprojection-in-a-ray-tracer/). We can pack computation of d1 and d2 for each axis into one matrix, that will generate vector `dx1, dy1, dx2, dy2` when point to be projected multiplied with it. We can also compute `d1 + d2` by multiplying with another matrix. By composing and generating these two matrices on cpu, we can reduce actual projection to transform by mat3x4 + division of vec2, instead of multiplying vec4 by mat4x4 (inv view matrix) and division by scalar (to convert from homogeneous coords). That improves both projection speed and its precision.

Once we projected, the problem becomes how to precisely sample old frame data to reduce ghosting, dissoclusion artifacts and smearing.
The origin of the problem comes from rounding to nearest pixel to get the data. Since on high frame rates pixel coordinates change very slowly, a lot of frames will sample the same pixel position as the current frame, which ultimately freezes last frame in place, nullifying any projection results.

To avoid such rounding errors, we can reduce projection rate to a fraction of actual frame rate, such that current pixel coordinate and projected one are significantly different.
Another common technique to deal with accumulating errors is using exponential mean average (EMA), which boils down to simply mixing projected and current pixel colors with some fraction.

But there is also a question of disocclusion checks, which are equally significant to the quality of reprojection. A typical approach is to sample depth buffer, compute hit point from pixels ray direction and depth, and compare it with point that was projected. If they are too far from each other, we discard this projection attempt. We can avoid computing hit point by saving it into another buffer, and comparing with it instead. That improves stability of the result a lot, by avoiding computation errors and using the exact hit point used to compute the color.

Another technique that improves projection stability is sampling neighboring pixels and selection the one with least distance to the target point. At a glazing views computation error may be too significant, and pixels will shift, which creates a texture melting effect. For reference [reddit post](https://www.reddit.com/r/GraphicsProgramming/comments/1f6d4fg/temporal_back_reprojection_issue_at_grazing_angles/)

The things to look for a good reprojection:
1. On stale camera reprojection should be a perfect match.
2. Edges on closer shapes should not be false positives for disocclusion.
3. There should not be any flickering

A naive projection may not project the point to where it was traced from due to tiny float error.
Rounding will snap the value to where it must be, but it facilitates ghosting due to reprojection of small movements to the same pixel.
One could try jittering traced pixel to create significant enough change, that there will be no more need for pixel perfect projection. But naive implementation will accumulate jittering, which will only blur the picture.

test matrix - some invariants and identity. It should reproject points to the same coords if camera doesn't move

the best result so far:
![[chrome_cNkNWjSR9b_1754164912.mp4]]

Needed to calculate reprojection error in current frame, and use it to correct for any other reprojections. This allows to make perfect static image accumulation and improves accuracy in motion. 
Another thing that *almost* works is reprojecting sampled point once more. After first reprojection we sample geometry data, including the world-space point associated with the sample. We can reproject it again and somehow it fixes a lot of reprojection errors, allowing us to enter a decent accuracy territory.
Thus any such improvements are compared with the current sample's distance to desired point, and only accepted if it is better then the current sample.
Trying to sample only cells that are in the same object/face somehow does not work.

Similar accuracy can be achieved by approximating derivative of a projected point relative to its uv coords. We can use it to compute required uv change to eliminate the error in sampled position.
Essentially we want to solve the equation `(du, dv) * deltaUV = deltaP`, where `du` and `dv` are the approximated derivatives. This yields almose the same accuracy but with different numerical error distribution.

Jittering can improve reprojection in motion, since a lot of errors appear because the movements are very small, especially with high framerates.

There is also an reprojection error when moving parallel to projection plane. If we could estimate that error, we may additionally improve accuracy in such cases.

Making precise reprojection is extremely hard, especially when given limited precision and resolution.

diffuse, ao, shadows can be reprojected under any camera transform (rotation, translation). It does not depend on viewing angle, but global illumination depends on scene.
reflection can be reprojected under camera rotation. Since it depends on viewing angle translation will invalidate it. But rotation will just move the ray on screen, without affecting its direction.
Translation reprojection is non trivial, if possible.

doing jitter correctly: https://alextardif.com/TAA.html

Reprojection accuracy seems not to depend on accuracy of actual motion vectors, since computing it directly from camera position change does not improve accuracy?

The two can be combined to achieve even better result.

Further improvements seem to be bound by f32 calculations precision and geometry/frame buffer resolution.

precision can be improved using two f32 numbers to store lower and upper half of the numbers
https://www.youtube.com/watch?v=6OuqnaHHUG8&ab_channel=Creel
https://www.youtube.com/watch?v=5IL1LJ5noww&ab_channel=Creel
https://godotengine.org/article/emulating-double-precision-gpu-render-large-worlds/
It didn't work that well. Adding precision to most accuracy improving computation in reprojection didn't help. Adding accuracy to the reprojection itself helped a bit, but not nearly enough. The worst part is that performance considerably dropped, almost two times worse. It also added flicker, so maybe combining with regular reprojection it may yield better overall accuracy.
Making view inv and reprojection matricies full precision made reprojection better.
Performance normalized to a few additional ms for reprojection with double accuracy mainly after unrolling loops required for vectors and matrices.

Another guess was that interpolation was bad and didn't accommodate for perspective, giving more weight to closer points. That didn't improve anything, it seems.

Another idea was to only use view-space points for reprojection, without potentially worsening accuracy due to large world-space coordinates.

try to achieve exact reprojection for slightly offset world-space positions and then interpolate these instead. Tried multiple approaches, like add small offset to the current point and computing how much it moved in screen space. Then using these measures to approximate error due to movement in space by multiplying each error with corresponding coord on camera movement vector.

During raytracing you may compute the intersection point using barycentric coords and add some offset to avoid self intersection. That is kind of undesired for the geometry buffer and could actually introduce more errors due to intersection now not being exactly on the ray. Thus we need to actually return barycentrics and use it to compute what works best.

One brute-force technique you could use to eliminate disocclusion artifacts, or just noisy image in those parts, is rendering multiple layers of the scene.
We can additionally render the image at the second in-order intersection of the pixel ray. That way we get to accumulate rays also on immediately occluded surfaces.
We may also make backface intersections to try eliminating disocclusion from revealed parts of the object itself. But that may become not that useful due to extreme viewing angles that we get on such parts of the object. But it can have other uses, like generally improving global illumitation by reprojection.
These layers allow us to deeply represent the scene and opens up a lot of opportunities for long-term reuse.

One problem with this approach is performance. Since we basically render multiple images that all do a full raytrace of the scene, it quickly becomes unresponsive. One possible approach to fixing it might be rendering further layers at lower resolution. Since they are not immediately visible, it might be ok to have lower quality for them.

To implement that the initial naive "easy to integrate" approach was to trace a ray, and then trace another ray in the same direction from the hit point we get. Do that until we are at the required level.
That seems to be have a big problem with accuracy, probably because each time we change ray origin we accumulate numerical errors very quickly.
The harder to integrate approach is to pass another parameter to bvh intersection routine, that will be used in place to count necessary intersections.
A bit easier approach is to pass full interval to intersection test, and just update its min value to get the next closest intersection. It yields much better accuracy during reprojection and requires not too much changes.
Also sometimes multiple faces will be frontfacing and occluded by each other, so we need to check both nearest backface intersection and frontface and choose the one that is the closest.

With 8 layers it has reasonable coverage for simple scenes, which eliminates a lot of in-view disocclusion ghosting. Although logically you would expect 3 to be enough (one for backface and one for the next frontface intersection) but in reality there might be a lot more layers that would cover full depth of the scene and eliminate most of the ghosting.

A good news is that adding more layers at some point won't affect perf that much, because most of the rays are already missing the scene completely.
Bad news is that for even mildly complex scenery it is not really the case.

[reddit post with current progress](https://www.reddit.com/r/GraphicsProgramming/comments/1mpcrtr/temporal_reprojection_without_disocclusion/)

commit de059bc779da81a37f49ba2969b8f7f988cf3fb5
result so far:
![[gmAofKkLc6.mp4]]

depth peeling
https://onlinelibrary.wiley.com/doi/full/10.1111/j.1467-8659.2009.01674.x
https://www.microsoft.com/en-us/research/wp-content/uploads/2006/06/tr-2006-81.pdf
https://diglib.eg.org/server/api/core/bitstreams/229ef198-d130-4142-bccf-9ac7cf7499ff/content
https://highperformancegraphics.org/previous/www_2009/presentations/liu-bucket.pdf
https://gitea.yiem.net/QianMo/Real-Time-Rendering-4th-Bibliography-Collection/raw/commit/c4d6730d56a0d16f3baf7e588242c608fc72e379/Chapter%201-24/[1056]%20[HPG%202009]%20Efficient%20Depth%20Peeling%20via%20Bucket%20Sort.pdf
https://developer.download.nvidia.com/assets/gamedev/docs/OrderIndependentTransparency.pdf


depth peeling pipeline, min and max:
1. Initialize 6 texture arrays of length L. Each array item is a bin responsible for some depth range. The first 3 of them are used for the current iteration, the other 3 are the values from the previous iteration.
   2. prev depth min, start from 0 and increment in 1/L steps.
   3. prev depth max, start from 1/L and increment in 1/L steps.
   4. prev fragment count, all values are 0.
   5. current depth min, all values are 1
   6. current depth max, all values are 0
   7. current fragment count, all values are 0
   8. When reusing from prev frame:
      1. prev depth min, equal to prev frame's current depth min.
      2. prev depth max, equal to prev frame's current depth min from next bin, decremented by O. 
      3. prev fragment count, all values are 0.
9. We try to achieve the following shape of the layers:
   10. First half of the layers has 2 fragments, the min and max. 
   11. The rest of the layers will have other fragments, which will be discarded.
   12. All the layers should still cover the whole depth range.
13. Look at prev bin values, decide effective bins for current iteration.
   14. If total fragment count is 0, then bin ranges equal to the prev min/max values. Since we go a fragment at this position, but the count is 0, it means that we just started, otherwise we would have had at least one fragment in total.
   15. If total fragment count is not 0, then its a secondary pass. Min and max values should be filled.
   16. Find a bin with at least 1 fragment.
   17. If the bin has more than L fragments, then split it into L equal bins and use the ranges for the current iteration.
   18. if prev bin had 1 fragment, then we took min value from the current bin. Increment current bin's min by O. Decrement fragment count.
   19. If the bin has 0 fragments, find next bin with at least 1 fragment.
   20. If the bin has 1 fragment, use it as min value of the current bin, take max value from the min of the next bin in prev.
   21. If the bin has 2 fragments, use them as min and max values of the current bin.
   22. let N be the current fragment count. If current bin has M fragments, which is less than L - N, subdivide it into M equal bins.
   23. If current bin has more of equal to L - N fragments, subdivide it into L - N equal bins.
   24. Set last bin's max to 1.
25. Sort fragments into bins.
26. If current fragment's depth is within range of the bin I, add it to the min/max and increment fragment count for that bin. The range is not inclusive on upped bound.


keeping track of min and max of a bit harder than a single min value. But maybe it adds some performance by cutting down the number of passes necessary.

depth peeling pipeline, only min:
1. Initialize 4 texture arrays of length L. Each array item is a bin responsible for some depth range. The first 3 of them are used for the current iteration, the other 3 are the values from the previous iteration.
	1. prev depth, start from 1/L and increment in 1/L steps up to 1.
	2. prev fragment count, all values are 0.
	3. current depth, all values are 0
	4. current fragment count, all values are 0
	5. When reusing from prev frame:
		1. prev depth i, equal to prev frame's current depth i+1, incremented by O. Last layer is 1.
		2. prev fragment count, all values are 0.
2. Look at prev bin values, decide effective bin ranges for current iteration.
	1. If total fragment count is 0, then bin ranges equal to the `(prevDepth[i-1]??0, prevDepth[i]]`, end loop. Since we got a fragment at this position, but the count is 0, it means that we just started, otherwise we would have had at least one fragment in total.
	2. If total fragment count is not 0, then its a secondary pass. Min and max values should be filled.
	3. Find a bin with at least 1 fragment.
	4. If the bin has exactly 1 fragment, pick its range as current iteration range `(depth[N-1]??0, prevDepth[i]]`. Increment current fragment count N by 1. 
	5. If the bin has M fragments, which is between 1 and L-N, split into M bins. First bin is the range  `(depth[N-1]??0, prevDepth[i]]`, the rest is `(prevDepth[i], prevDepth[i+1]+O]` split into equal ranges. Increment current fragment count N by M.
	6. If N is greater or equal to L, end loop.
3. If current fragment's depth is within range of the bin I, add it to the min and increment fragment count for that bin.
4. Iterate step 2-3 until we fill each layer such that there is only one fragment in range `(depth[i-1]??0, depth[i]]`. Use stencil to handle only those pixels where there is a bin with more than 1 fragment. At most L iterations, since each iteration gives at least one more sorted fragment.

bad:
1. Gather stats into depth min/max
2. split into L equal sections the depth span. Or split by prev depth layers/iteration. For each section find closest fragment and fragment count in each bin.
3. Repeat until found enough closest fragments.
4. If fragment count larger than L, place last bucket before min depth
5. After first iteration choose max to be upper bound of the first bucket that had more than 2 fragments. Min should be the lower bound of the bucket where total fragment count of buckets exceeds L.
6. Use stencil test to discard fragments that are already known to be sorted enough (we found and sorted all fragments, or we found enough closest ones). That will save a lot of depth tests and rasterization work on later passes.
7. Compute and save fragment attributes on the final pass.
8. Reuse prev frame layer depths to better estimate initial bin boundaries.

A good estimation of depth layers
1. Take current fragment
2. Reproject into prev frame
3. Take prev frame depth for that pixel, reproject them into current frame
4. Compute offset such that prev frame fragments will reproject into current pixel based on derivatives.
5. Use as new frame's bins.

Can be a separate pass that estimates layers

this didnt help at all, overhead of muiltiple passes over geometry was too much. In the end, collecting all fragments unsorted in one pass and then sort was much more efficient.

https://selgrad.org/publications/2017_hpg_HBSS.pdf
https://research.nvidia.com/sites/default/files/pubs/2016-06_Deep-G-Buffers-for/Mara2016DeepGBuffer-extended-bright.pdf
https://research.nvidia.com/sites/default/files/pubs/2015-08_An-Adaptive-Acceleration/AcceleratedSSRT_HPG15.pdf
https://outerra.blogspot.com/2012/11/maximizing-depth-buffer-range-and.html
https://community.khronos.org/t/linearize-the-depth-buffer/72335/8
https://www.researchgate.net/publication/267453578_Fast_Data_Parallel_Radix_Sort_Implementation_in_DirectX_11_Compute_Shader_to_Accelerate_Ray_Tracing_Algorithms
https://www.youtube.com/watch?v=AzXEao-WKRc&ab_channel=DantheMan

Render 6 frustrums with cubemap for each one. Thats view cube
Cubemaps store projections for each side of the frustrum.
Each view cube has up to n depth layers rendered. If layers on opposite sides start intersecting, we discard them.
Each layered view cube is saved for m frames. Oldest view keeps accumulated data, during render they're combined with reprojection.

total data:
6 frustrums * 6 sides * n depth layers * m frames = 95681.25 * 1024 * 1024 = 100_329_062_400 bytes (m=4, n=8)
frame = 6 attributes (9*4+4+2) * width * height
42 * 1920 * 1080 = 83.056640625 * 1024 * 1024 = 87_091_200 bytes 

Per each sample compute n values - coverage by a face being hit at a subsample i from 0 to n. 1-that is coverage by other faces.
Use that during interpolation. Given face id, take corresponding coverage values in neighborhood of sample, bilinear interpolate that, and use as a weight for the sampled value.


```
Sn = 1/n*sum(k=1, n; f_k) 
   = 1/n*((n-1)*Sn-1 + f_n)
   = (n-1)/n*Sn-1 + f_n/n
   = Sn-1 - 1/n*Sn-1 + f_n/n
   = Sn-1 + 1/n*(f_n - Sn-1)
dSn = Sn - Sn-1 = 1/n*sum(k=1, n; f_k) - 1/(n-1)*sum(k=1, n-1; f_k)
	= 1/(n*(n-1))*((n-1)*sum(k=1, n; f_k) - n*sum(k=1, n-1; f_k))
	= Sn-1 + 1/n*(f_n - Sn-1) - (Sn-2 + 1/(n-1)*(f_n-1 - Sn-2))
	
	= 1/(n*(n-1))*((n-1)*sum(k=1, n; f_k) - n*sum(k=1, n; f_k) + n*f_n)
	= 1/(n*(n-1))*(sum(k=1, n; -f_k) + n*f_n)
	= 1/(n*(n-1))*(n*f_n - sum(k=1, n; f_k))
	= 1/(n-1)*(n*f_n - 1/n*sum(k=1, n; f_k))
	= 1/(n-1)*(f_n - Sn)
		
	= 1/(n*(n-1))*((n-1)*sum(k=1, n-1; f_k) + (n-1)*f_n - n*sum(k=1, n-1; f_k))
	= 1/(n*(n-1))*((n-1)*sum(k=1, n-1; f_k) - n*sum(k=1, n-1; f_k) + (n-1)*f_n)
	= 1/(n*(n-1))*(sum(k=1, n-1; -f_k) + (n-1)*f_n)
	= 1/n*(f_n - Sn-1)
	
	= Sn-1 + 1/n*(f_n - Sn-1) - Sn-2 - 1/(n-1)*(f_n-1 - Sn-2)
	= dSn-1 + 1/n*(f_n - Sn-1) - 1/(n-1)*(f_n-1 - Sn-2)
	= dSn-1 + 1/((n-1)*n)*((n-1)*(f_n - Sn-1) - n*(f_n-1 - Sn-2))
	= dSn-1 + 1/((n-1)*n)*((n-1)*f_n - (n-1)*Sn-1 - n*f_n-1 + n*Sn-2)
	= dSn-1 + 1/((n-1)*n)*(n*f_n - f_n - n*Sn-1 + Sn-1 - n*f_n-1 + n*Sn-2)
	= dSn-1 + 1/((n-1)*n)*(n*df_n - f_n - n*(Sn-1 - Sn-2) + Sn-1)
	= dSn-1 + 1/((n-1)*n)*(n*df_n - f_n + n*dSn-1 + Sn-1)
	= dSn-1 + 1/((n-1)*n)*(n*df_n + n*dSn-1 + Sn-1 - f_n)
	
	
Sn = S + 1/n*sum(k=1, n; df_k)

dSn ~= dSn-1 + 1/(n-1)*dSn-1
	= n/(n-1)*dSn-1
```

Lets say we had an object transform, such that point at (x,y) now appears at (u,v) along a direction w. We can reproject with a factor that account for attenuation due to closer proximity, by computing (u,v) by combining the scene transform, initial (x, y) and the direction w along which we measure change. In the same fasion as camera reprojection, we can compare face ids or distances to cutoff dissocclusion artifacts.


https://www.semanticscholar.org/paper/Reflection-reprojection-using-temporal-coherence-Xie-Wang/0e7b582861fa33602801cec66d0908030f47249a

https://www.semanticscholar.org/paper/The-real-time-reprojection-cache-Nehab-Sander/c0d92df2423e643bb78c939b9136f7807c464f95
https://www.semanticscholar.org/paper/Accelerating-real-time-shading-with-reverse-caching-Nehab-Sander/ba59d37ae22053962d75762590a97e75fcb75977
https://research.nvidia.com/labs/prl/sawhney2024decorrelating/restirmcmc2024.pdf?utm_source=chatgpt.com

https://www.semanticscholar.org/paper/A-multiview-and-multilayer-approach-for-interactive-Vardis-Vasilakis/9c5e9dae096dbbc199e47ef6060d6efad4450aa8
https://www.semanticscholar.org/paper/Dual-Camera-Screen-Space-Reflections-Du-Saito/7d2ca4c9310851903d7f10c043c64c973a487bde
https://www.semanticscholar.org/paper/Multi-Layer-Depth-of-Field-Rendering-with-Tiled-Franke-Hofmann/e1b6b796b440d2d55961daf4a485afd5ef95158d

https://www.semanticscholar.org/paper/Accelerating-real-time-shading-with-reverse-caching-Nehab-Sander/ba59d37ae22053962d75762590a97e75fcb75977?sort=relevance&page=17
https://www.semanticscholar.org/paper/COMBINING-REPROJECTION-AND-ADAPTIVE-SAMPLING-FOR-ON-Schalk/4cf9c5a0695e4649611ffbf9ade20292120e1568?citedSort=relevance&citedPage=3

https://www.semanticscholar.org/paper/Fast-temporal-reprojection-without-motion-vectors-Hanika-Tessari/1539c644bdb9385828df984a08465c33cbea95b5
https://www.semanticscholar.org/paper/Exact-Ray-Traced-Animation-Frames-Generated-by-Adelson-Hodges/2aa71a4d58e2f84d3bbc36d260fa61f0b4a3563f

https://www.semanticscholar.org/paper/Reservoir-Splatting-for-Temporal-Path-Resampling-Liu-Lin/069a441e1a1e0774b313641b8db43523c220bb6e
https://www.semanticscholar.org/paper/A-Survey-of-Multifragment-Rendering-Vasilakis-Vardis/a174586d399e105656ec689a4d5d4cdb1b295385
https://www.semanticscholar.org/paper/Fragment-History-Volumes-In%C3%A1cio-Springer/d6d568758fd1722fb2f94397e0f62172f3ef3af0
https://www.semanticscholar.org/paper/DIRT%3A-deferred-image-based-ray-tracing-Vardis-Vasilakis/c0cc7444f3368692cd3d017388b9e1830e91a45b
https://www.semanticscholar.org/paper/Multi-Fragment-Rendering-for-Glossy-Bounces-on-the-Yoshimura-Tokuyoshi/35b00d03cacde7312ef451d2b23edf9cdadec383

Potential visibility set
https://www.semanticscholar.org/paper/Potentially-Visible-Set-Generation-with-the-Buffer-K%C3%BCnzel-Geringer/a4621e9780c7ed0f820c4ab516fd82e5c0ea5344

## Reprojection accuracy
The scene can be described as a radiance function $f(x, \omega_{in}, \omega_{out}; t)$ that evolves with time. The reprojection cache practically stores $\iint f(x, \omega_{in}, \omega_{out}; t) d\omega_{in} d\omega_{out}$ at each pixel surface. With multiple layers and views, it covers almost every scene surface. Even more complete representation would store a 3d texture with a sample for every spatial point in device coords, or maybe even a transformed space so that space is not wasted on empty parts of volume. A complete field description would additionally store a representation of the whole function at every spatial point.
And to actually reproject the representation into a new frame, we need to consider a derivative of this field $\frac d {dt} f(x, \omega_{in}, \omega_{out}; t)$. This eventually captures changes in geometry (animations) and changes in lighting due to that. Then what we effectively want is to take every previous sample, move it into the new representation, and add in the change in lighting to keep it synchronized with the actual scene.

monte carlo time stepping https://chatgpt.com/c/6b09e978-f524-83eb-974d-96f6144a62c4
## Archived interpolation and arithmetic diagnostics

A stationary view provides a known answer for every visible hit. The current point should project back to the pixel center that generated it. A common translation of the camera and scene leaves that answer unchanged. The precision benchmark uses both invariants, then repeats the comparison during camera motion.

| Adjustment                 | Reason for testing it                                                                                                                                                                                                                      |
| -------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| High/low projection        | Splitting matrix coefficients and evaluating the transform with paired floats reduces rounding in the world-to-pixel calculation. Stored positions and the final pixel coordinate still use FP32.                                          |
| Identity residual          | Subtract the current projected coordinate minus its known pixel center from the previous projected coordinate. An identical view returns to its generating center.                                                                         |
| Jacobian update            | Estimate how the reconstructed world position changes with a screen displacement. Use that derivative to propose a smaller 3D error.                                                                                                       |
| Second projection          | Project the front-layer reconstructed point again and compare its position error with the original proposal. Both refinements can also compete for the smallest preliminary error.                                                         |
| Matched interpolation axes | Use the horizontal fraction for neighboring columns and the vertical fraction for rows. The historical geometry helper exchanges the fractions. Near an integer coordinate this exchange can give a neighboring ray almost all the weight. |

The archived diagnostic baseline uses high-precision projection, current-pixel residual correction and matched axes, without a refinement proposal. The four surrounding history taps contribute in proportion to bilinear weight divided by stored ray length. Discard taps with the wrong triangle ID and renormalize within each layer. A nonempty footprint yields a candidate. A current pixel passes if any candidate lies within one current pixel width of the reference in 3D. The GPU trials use paired-float projection; the CPU orbit and motion references use double intermediates. The one-dimensional constant-depth lighting control reduces to linear interpolation.

The precision trials score distance MAE across all pixels with candidates, retaining over-limit errors. Their light MAE uses the same weights and closest layer on accepted pixels against a fixed binary intensity step. The animated material-ramp and moving-shadow controls separately report full-output MAE after their fresh-shading fallback. The renderer notes above describe the development history; the current comparison is described below.

The [star and translated-origin measurements](reprojection-adjustments/precision-controls.csv) and [cube and U-channel measurements](reprojection-adjustments/scene-controls.csv) include all 14 precision variants. The [orbit, storage, animation and lighting results](reprojection-adjustments/selected-method-results.json) use the selected reference. For example, at 30° on the star, legacy identity-corrected weights yielded 73.60% success and 0.737 pixel widths mean distance. The Jacobian yielded 92.27% and 0.186, the second projection 98.00% and 0.0602, and matched axes 99.76% and 0.01395. The second projection had slightly lower accepted-light MAE than matched axes, over a smaller accepted population.

To reproduce the GPU controls, extract bilinear-identity-harness.zip and run its prepare.py and assemble.py from the repository root. Run precision_controls.py and scene_controls.py in reprojection-adjustments with three path arguments each: the prepared harness directory, a scratch directory, and the output CSV. Both programs use precision_measurement.wgsl with the assembled shader helpers. For the storage comparisons follow the shared-library build and run instructions in the supplementary protocol.

## Matched-axis projection comparison

The bilinear baseline stores each hit relative to its own camera before FP32 rounding. Add the displacement from the previous eye to the current eye when projecting a current hit into history. All five GPU methods share these coordinates and use FP32 with the same four-tap history filter. They compare matrix projection, identity residual correction, the repository Jacobian proposal, one fixed-point proposal and Bikker’s world-space frustum-plane ratios. Jacobian and fixed-point refinements compute a proposed coordinate independently in each depth layer, using same-triangle samples throughout. Each layer keeps the lower-error candidate at its own original or proposed coordinate. The current GPU and CPU comparisons use ordinary bilinear weights, renormalized over surviving same-triangle taps. The inverse-range variant belongs to the archived diagnostics. The CPU reference retains double projection intermediates and FP32 pixel coordinates.

The frustum variant dots the vector from the historical eye to the target with four precomputed inward world-space normals. The renderer packs the frustum ratios after its view transform. The experiment evaluates the explicit world-space formulation. [J. Bikker, Reprojection in a Ray Tracer, January 18, 2024](https://jacco.ompf2.com/2024/01/18/reprojection-in-a-ray-tracer/).

After preparing and assembling the archived harness, run cube_cubemap_precision.py with the harness directory, a scratch directory and the output CSV. For the stationary control, run translation_projection.py with the harness, scratch and output directories and --stationary. [Whole-frame cube results](reprojection-adjustments/cube-relative-projection.csv) and [stationary measurements](reprojection-adjustments/stationary-relative.csv).

# Explicit samples reprojection
Instead of reprojection prev image, we can reproject the samples that generated it. That increases storage requirements, as now we need to store all samples and track every one of them.

That improves final reprojected image quality, as now the samples are not averaged and their discarded positions are not introducing errors. Their positions are immutable and only used for indexing through the layers of different projections. But their specific contributions can be accumulated now, as they are stationary, and eventually converge to roughly the same values. Reconnecting different samples in the layers can help accumulate faster the effective bounce depth.

Saturated result looks like this
![[Pasted image 20261130142517.png]]

There is still a significant noise visible

here a sequence of camera moving around, with iterative GI and full scene sample cache reprojection. Here we render at full resolution (about 2K), with 65k samples per frame. interactive frame rate is about 15-25fps
![[chrome_1aTY0lP0bj_1796816709.mp4]]
# Reflection reprojection
Suppose we compute a reflected point. During camera rotation we can trivially reproject it, as the actual direction of the ray doesnt change, it only moves across the screen.

Then we are more interested in camera center movement itself. As we move by some delta, the corresponding point of reflection, its normal and final endpoint 

### **Perfect reflection**

For a planar mirror with unit normal \(n\) and plane equation \(n^\top x=d\), define the virtual-position transformation

\[ R(y)=y-2n(n^\top y-d). \]

Instead of reprojecting the reflector intersection \(x\), reproject the virtual position \(R(y)\):

\[ u'=\Pi_{c'}(R(y)). \]

This is geometrically exact for a stationary planar mirror, provided the resulting path remains visible and intersects the mirror.

For multiple planar reflections:

\[ y_{\mathrm{virtual}}= R_1\circ R_2\circ\cdots\circ R_k(y). \]

This is essentially the geometric foundation of Primary Surface Replacement.

generally we can make 3 approaches:
1. for two points and a reflective surface, solve for a reflection point connecting the two
2. for every point store its reflected endpoint in a specific direction.
3. store reflection paths on the reflected surface and reconnect neigboring paths through normal jacobian

we can reproject in multiple ways:
1. solve where prev pixel's refl surface point should be in current frame
2. solve where current pixel's refl surface point should be in prev frame
3. solve where prev/curr reflection point is and solve for where its refl surface point is in prev/curr frame
Let the mirror plane be
$$ n^\top x=h,\qquad \|n\|=1. $$

Define the reflection matrix and affine reflection map:
$$ R=I-2nn^\top, \qquad M(x)=Rx+2hn. $$
Let:
- $p$ be the camera position.
- $d$ be the primary world-space ray direction.
- $x$ be the reflection point.
- $r=Rd$ be the reflected direction.
- $y$ be the reflected surface intersection.
The virtual camera position is $v=M(p)$.
https://web.archive.org/web/20250719180814/https://liliwang.net/publications/PDF/Reflection%20reprojection%20using%20temporal%20coherence.pdf
i think we can do better. lets consider planar reflections only for now and a single bounce. we can compute reflected direction exactly. When camera moves, rotations never change directions, so these can be reprojected basically exactly. moving around is that shifts them. we can consider reprojection in multiple ways. suppose we have initial camera pos p and next frame p+delta. We can try to reproject reflection point to see where it moved and then use its pixel direction to reproject the reflected point. that way only angle basically changes. or we could keep the same pixel, meaning direction is parallel, and compute its reflected endpoint. or we could solve for a reflection point that would connect pixel and reflected point. there seem to be so many ways to reproject a reflected point, and im not sure these are all, if they are all equally useful, etc


what we want is to store at each reflection sample (position+direction as a generic state position) where it leads us and how it related to neighborhood via jacobian and hessian over sample state position. That way we can compose multiple such maps to get deep reflection iteratively.
Lets say we hit at point x at angle w, we get reflected into point x' at another surface. We store that along the information on how x' moves as x and w change with jacobian and hessian.
If that point was also reflective, it will have its own set of samples with gradients. using them we can estimate where we will be reflected into without actually tracing anything. So we compose the gradients with chain rule, estimate endpoint and update current sample state with appropriate values. at each frame, if every point got its update, we effectively double reflection depth. moreover, we dont even need to store the whole chain, only endpoint and gradients. That basically estimates transport operator reflections iteratively.
As we have gradients, we can also reproject samples through adjustments of the sample and its endpoint.
Same applies to refraction.
To account for their interaction, we also can store sum of their operators? we can store sum of radiances they contribute, but to compose we probably need to randomly pick what to compose next.

we can even propagate radiance between indirect points lazily. Once GI path intersects reflective surface, we start propagating it until find endpoint. Once we found it, we trace back through its direction and finish the GI radiance propagation.
Moreover, gradients allow us to explore the specular manifold. we can apply the same restir logic for them and keep an effective sample for a larger distribution.

we might also store endpoint normal, so that when we extrapolate, we could decide if that point is actually visible, or its a backface, meaning we crosses discontinuity.

instead of endpoint and gradients we can store effective ray segment and reflection transform.  ![[Pasted image 20261209201255.png]]
![[Pasted image 20261209201521.png]]
then instead of endpoint, we store last ray in the chain, and then trace from it to see where it lands actually. we can even do both.

as we get more samples per point (so multiple directions), we might be able to estimate infinite bounces operator?

A more useful representation of neighborhood seems to be **optical matrices**. We can convert any ray in the neighborhood based on reference plane defined by sample's direction. intersect the ray we approximate with it, then compute its directional deviation and displacement from the reference. In these coordinates we can use standard optical matrices with known properties.
Whats useful is that we have exact nonlinear transformations for certain cases, which allows to get better results than purely jacobian based




whats useful is that we dont really need to keep full paths to identify their contributions. its enough to keep track of outgoing ray, throughput and light contributions and statistical weight. Because even if multiple paths contribute effectively the same light because of same out ray and light path info, the weight of that contribution depends on how many paths share the same parameters. That means we can actually keep the sample representation finite, instead of arbitrarily deep depending on the specific path.