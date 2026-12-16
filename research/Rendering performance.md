We can measure performance of the raytracer in two ways:
* Convergence speed. How fast over time is the algorithm converges to "ground truth" image. For monte-carlo based approaches it usually means amount of samples per pixel.
* Single sample image render time. How much time needed to render a single sample from the scene.
* Scalability. How does it scale wrt scene and material complexity.

For practical real-time applications we need all of these to be exceptional.
## Filtering

We can filter out bad samples with exponential average, or based on some "quality" heuristic, like distance from the sample to target point.

we can render multiple faces of the clip space cube, to fix low sample rate at grazing angles. Expensive memory-wise.
We could also fix edge sampling error, if we use the face coverage for a square we are sampling inside.
By computing the face coverage for a particular pixel square, we could improve our texture sampling accuracy, when pixel covers multiple faces, like on edges.

open source neural denoiser https://www.reddit.com/r/GraphicsProgramming/s/kW8kaaFyTf
stochactic filtering/AA https://www.shadertoy.com/view/mtXcDN
# Caching/accumulation

Non-Euclidean rendering. Since in such geometries the light does not follow straight lines, usual techniques can't be applied. But since all medium are scattering to some degree, we can "keep lines straight" by continuously scattering in the direction of straight lines. That basically just scales light contribution along the path stronger than predicted by Beer's law, but other than that it allows us to reuse all knowledge from a standard Euclidean raytracing.

When rendering scenes, we gather samples at specific surface points and then average them to get final color

_specular manifold methods_, rendering as optimization, neural rendering, RL, differential rendering
https://chatgpt.com/c/6b084168-4800-83ed-96c7-c89ea9972300

we can do so much more https://chatgpt.com/c/6b2019f5-b918-83eb-9a5f-8681cd0a5ec7
https://chatgpt.com/c/6b1fed32-dacc-83eb-b9b2-3a1cd7be06df
https://chatgpt.com/c/6b212235-489c-83eb-955d-cd44d58f63a8

# Virtualization
* Geometry
* World map
* Textures

# Tracing
fundamentally there are 2 types of queries we do for lighitng:
1. find closest hit for a directionally samples ray
2. find any hit to decide visibility between two points
Then we might also integrate or differentiate these queries

And there are two ways to structuring the computation of these queries
1. Image based, where we basically do ssrt
2. Scene based, where we do classic rt with bvh AS

The first is nice to have because its easy to maintain. We can fully rerender g buffers each frame at sub ms speed. And then cost of tracing is bounded by resolution, not scene complexity. The issue is that standard rasterization samples at fixed points and can represent geometry only at those samples points. Which means we need to rasterize conservatively and estimate bounds on the specific pixel spans. Moreover, representing the scene completely is also quite challenging, and often is even more approximate than raster by itself.

On the other hand, bvh over actual scene allows for an exact intersection of the ray and the primitive, but even well optimized hierarchy can be slow for big scenes

https://blog.demofox.org/2019/03/22/linear-fit-search/

https://blog.selfshadow.com/2018/05/13/multi-faceted-part-1/

multi gpu rendering

Next Event Estimation. NEE explanation as a change of variables from directions to visible surfaces.
Visibility probes. Generate small depth cubemaps at predefined points and use them as visibility hints  
Cache visible objects, triangles, points and sample them

[Clarberg и Akenine-Möller (2008)](https://portal.research.lu.se/en/publications/exploiting-visibility-correlation-in-direct-illumination/) уже использовали разреженный 4D-кэш видимости как control variate для несмещённой оценки прямого света. [NEE++ (2020)](https://research.tudelft.nl/en/publications/next-event-estimation-visibility-mapping-for-efficient-light-tran/) использует вероятности видимости между вокселями, чтобы решать, какие теневые лучи трассировать. А в [публичном прототипе VisCache](https://github.com/ManuelKugelmann/VisCache#core-mechanism) есть ровно твоя поправка `g + B(V − g)/q`, но прогноз берётся из хэш-кэша, не из вейвлетов.

https://web.archive.org/web/20240504143742/https://www.rose-hulman.edu/class/cs/csse451/Papers/Dayal-Adaptive%20Frameless%20Rendering.pdf
https://graphics.cs.aueb.gr/graphics/docs/papers/RasterizationPPM-preprint.pdf
https://www.semanticscholar.org/paper/Fast-Analytic-Soft-Shadows-from-Area-Lights-AakashK.-Sakurikar/57425c781d66abd07687587e70658ed140641e75
https://www.semanticscholar.org/paper/Real%E2%80%90Time-Image%E2%80%90based-Lighting-of-Glints-Kneiphof-Klein/b5b4b210374df13436ecb2a8cdec02bd9e2dd37d
https://www.semanticscholar.org/paper/Efficient-GPU-Screen-Space-Ray-Tracing-Mcguire-Mara/6c645afac38528e9a84804aa995649ed5389ce43
https://www.semanticscholar.org/paper/COMBINING-REPROJECTION-AND-ADAPTIVE-SAMPLING-FOR-ON-Schalk/4cf9c5a0695e4649611ffbf9ade20292120e1568
https://www.semanticscholar.org/paper/Combining-analytic-direct-illumination-and-shadows-Heitz-Hill/94d843c99a9ab01cc45d1de42f51518ef5659703
https://www.semanticscholar.org/paper/Real-time-Reflective-and-Refractive-Novel-view-Lochmann-Reinert/e5b30ad8d7ba7cefa714dd3095ed6d5785851062
lighting change reproj https://chatgpt.com/c/6b089925-474c-83eb-8635-d2378918d98c
inverse cdf sampling and antithetic https://chatgpt.com/c/6b0899bb-36cc-83eb-a682-ef178b1a3d82
stochastic gi accumulation https://chatgpt.com/c/6b08a1b0-b904-83ed-b2fe-c0c96c5bd2c5
quadratures for qmc https://chatgpt.com/c/6b089a50-1410-83ed-accf-175ce55e7cb6
biased rendering https://chatgpt.com/c/6b085b61-ca94-83eb-868c-2c6ef32e936e
https://blog.demofox.org/2020/05/16/using-blue-noise-for-raytraced-soft-shadows/
[Manifold light transport](https://chatgpt.com/c/6b0c9969-2430-83eb-815f-d2bcfdfb20d4)

curve rasterization https://chatgpt.com/c/6b1157fb-5344-83ea-a836-026d9babafda

[natural selection of samples](https://chatgpt.com/c/6b11b11b-c3bc-83ed-b70a-41335777381f)

[adaptive sampling](https://chatgpt.com/c/6b0c5b5d-21a0-83eb-9d73-b127ce102923)
[reconstructing and splatting samples](https://chatgpt.com/c/6b0fd26e-9fa0-83eb-b446-a0ddad259e91)
[comprehensive storage](https://chatgpt.com/c/6b0e906d-8edc-83eb-9e68-1f0b11f6688a)
[stochastic sampling dynamics](https://chatgpt.com/c/6b0fce87-132c-83ed-9cfe-d610869b83b6)
[stochastic bloom and stuff](https://chatgpt.com/c/6b0f12ef-f1ac-83eb-810d-bb110e8313eb)
[more stochastic gi](https://chatgpt.com/c/6b0dffbe-8c84-83eb-ae38-6094e66603d2)
[stochastic gi](https://chatgpt.com/c/6b08a1b0-b904-83ed-b2fe-c0c96c5bd2c5)

https://onlinelibrary.wiley.com/doi/full/10.1111/cgf.70328?utm_source=chatgpt.com

https://www.reddit.com/r/GraphicsProgramming/s/29RNhjh9Wz

https://www.reddit.com/r/GraphicsProgramming/s/wCvZNw8QI1
https://alielmorsy.github.io/the-art-of-render-graphs/

https://www.reddit.com/r/GraphicsProgramming/s/TUlQMPuYkp
https://www.reddit.com/r/GraphicsProgramming/s/F5yleVCLVo
https://www.reddit.com/r/GraphicsProgramming/s/k12rxUKaO3

https://www.reddit.com/r/GraphicsProgramming/s/4WmQtWGP5d
https://www.reddit.com/r/GraphicsProgramming/s/QPZlxZiDYZ
https://www.reddit.com/r/GraphicsProgramming/s/NddZMURAne

https://youtu.be/L4xOCvELWlU

https://www.reddit.com/r/GraphicsProgramming/s/Q3YPEbCvEp
https://www.reddit.com/r/GraphicsProgramming/s/Sw69EYZny9
https://www.reddit.com/r/GraphicsProgramming/s/5OJcb7Seu9
https://www.reddit.com/r/GraphicsProgramming/s/OtpC4YVDHi
https://www.reddit.com/r/GraphicsProgramming/s/dCu6EndNwI

https://www.reddit.com/r/GraphicsProgramming/s/PfndA7YgMs

https://www.reddit.com/r/GraphicsProgramming/s/8M9RchBD2d
https://www.cemyuksel.com/research/papers/fuzzy_boolean-SIGGRAPH24.pdf
cone tracing
https://ssteinberg.xyz/2025/08/28/elliptical_cone_tracing_ads/

ReGIR - An advanced implementation for many-lights offline rendering | Tom Clabault
https://tomclabault.github.io/blog/2025/regir/
https://research.nvidia.com/labs/rtr/publication/kettunen2023conditional/kettunen2023conditional.pdf
https://www.semanticscholar.org/paper/Joint-importance-sampling-of-low-order-volumetric-Georgiev-K%C5%99iv%C3%A1nek/1080f963b55003b635862799d4e68c81aec53c41
https://www.semanticscholar.org/paper/Multi-Scale-3D-Gaussian-Splatting-for-Anti-Aliased-Yan-Low/6fc4869263ea4e9dde902d7cd9899436d9826dcc

spectral
https://inria.hal.science/hal-03331619/file/Efficient%20Spectral%20Rendering%20on%20the%20GPU.pdf

depth function:
https://youtu.be/h1ocYFrtsM4?t=868

fft and dft
https://paulbourke.net/miscellaneous/dft/

https://briansharpe.wordpress.com/
https://www.decarpentier.nl/graphics

https://web.archive.org/web/20180822041342/http://ericpolman.com/2016/03/17/reflective-shadow-maps/
https://web.archive.org/web/20240717124558/https://ericpolman.com/2016/06/28/light-propagation-volumes/

https://www.scratchapixel.com/lessons/3d-basic-rendering/volume-rendering-for-developers/volume-rendering-voxel-grids.html

https://www.semanticscholar.org/paper/Diffusion-Restore%3A-Real-Time-Markov-Chain-Monte-Holl-Singh/de9ba73441ef3c1d696a1d0346a4c7c4edd79178
[Forget Superresolution, Sample Adaptively (when Path Tracing)](https://www.semanticscholar.org/paper/Forget-Superresolution%2C-Sample-Adaptively-(when-B%C3%A1lint-Sala%C3%BCn/32984f79f05451e034b6fccbd1271a4a93165ca2)

[real time MC path guiding](https://www.semanticscholar.org/paper/Real-Time-Markov-Chain-Path-Guiding-for-Global-and-Alber-Hanika/1110129809ebd94a22e6d8d6804ca8c11665202b)

ROBUST MONTE CARLO METHODS FOR LIGHT TRANSPORT SIMULATION
https://graphics.stanford.edu/papers/veach_thesis/thesis.pdf

Using matrices to compute further bounces:
https://bartwronski.com/2022/02/15/light-transport-matrices-svd-spectral-analysis-and-matrix-completion/

Approximating ray traced reflections using screenspace data
https://publications.lib.chalmers.se/records/fulltext/193772/193772.pdf

Rasterization-based Progressive Photon Mapping
https://abasilak.github.io/papers/journals/vc2020/paper.pdf

Efficient GPU Screen-Space Ray Tracing
https://jcgt.org/published/0003/04/04/paper.pdf

A Survey of Multifragment Rendering
https://abasilak.github.io/papers/journals/eg2020star/paper.pdf

A Multiview and Multilayer Approach for Interactive Ray Tracing
http://graphics.cs.aueb.gr/graphics/docs/papers/IRT-i3D2016-av.pdf

Hero Wavelength Spectral Sampling
https://cgg.mff.cuni.cz/~wilkie/Website/EGSR_14_files/WNDWH14HWSS.pdf

Temporally Reliable Motion Vectors for Real-time Ray Tracing
https://sites.cs.ucsb.edu/~lingqi/publications/paper_trmv.pdf

Amortized supersampling
https://hhoppe.com/proj/supersample/

pbr book
https://www.pbr-book.org/4ed/contents

https://getcode.substack.com/p/massively-parallel-fun-with-gpus

virtualized geometry
https://discourse.threejs.org/t/virtually-geometric/28420

virtualized textures
https://discourse.threejs.org/t/virtual-textures/53353

https://gamedevnotesblog.wordpress.com/category/algorithms/optimisation/

acceleration structures
https://my.eng.utah.edu/~cs6958/papers/thesis_ize.pdf

accelerating convergence:
https://en.wikipedia.org/wiki/Monte_Carlo_method
https://en.wikipedia.org/wiki/Series_acceleration
https://en.wikipedia.org/wiki/Aitken%27s_delta-squared_process
http://numbers.computation.free.fr/Constants/Miscellaneous/seriesacceleration.html

conservative rendering:
https://developer.nvidia.com/gpugems/gpugems2/part-v-image-oriented-computing/chapter-42-conservative-rasterization
https://github.com/andrewlowndes/perfect-antialiasing/tree/main

denoising/filtering
https://jo.dreggn.org/home/2010_atrous.pdf
https://alain.xyz/blog/ray-tracing-denoising
good one https://diharaw.github.io/post/adventures_in_hybrid_rendering/
https://www.reddit.com/r/GraphicsProgramming/s/Vm4LmWi3Dc
https://www.reddit.com/r/GraphicsProgramming/s/enCyTAwmm0
https://web.ece.ucsb.edu/~psen/Papers/Sen11_RandomParameterFiltering_LoRes.pdf
https://cseweb.ucsd.edu/~viscomp/classes/cse274/wi18/papers/a18-sen.pdf
https://perso.telecom-paristech.fr/boubek/papers/BCD/BCD_lowres.pdf
https://web.ece.ucsb.edu/~psen/Papers/Sen15_DenoisingMCRenders.pdf
https://people.engr.tamu.edu/nimak/Data/EG13_RemovingMCNoiseWithGeneralDenoising.pdf
https://eheitzresearch.wordpress.com/772-2/
https://cescg.org/wp-content/uploads/2018/04/Dundr-Progressive-Spatiotemporal-Variance-Guided-Filtering-2.pdf
https://www.semanticscholar.org/paper/Spatio-Temporal-Control-Variates-with-ReSTIR-for-Shi-Wu/15cb5dce6fbcd76302af4b314e4c3d72a920bab8
https://www.semanticscholar.org/paper/Denoising-Deep-Monte-Carlo-Renderings-Vicini-Adler/9acccc5a68cea165d088041c985d45053dbe0e65
https://developer.nvidia.com/blog/real-time-path-tracing-and-denoising-in-quake-ii-rtx/

area light source
https://eheitzresearch.wordpress.com/415-2/

gradient domain
https://mediatech.aalto.fi/publications/graphics/GPT/
https://mediatech.aalto.fi/publications/graphics/GMLT/
https://diglib.eg.org/server/api/core/bitstreams/a365c243-3d09-4939-a185-3af4b4b531f1/content
https://files.is.tue.mpg.de/black/papers/OpenDR.pdf
https://www.semanticscholar.org/paper/A-Survey-on-Gradient%E2%80%90Domain-Rendering-Hua-Gruson/99f169fba16e94f6bbdd1e12f50cc7d56ce344ac
[Lossless Basis Expansion for Gradient-Domain Rendering](https://cs.uwaterloo.ca/~thachisu/lbegdr.pdf)
https://www.semanticscholar.org/paper/Lossless-Basis-Expansion-for-Gradient%E2%80%90Domain-Fang-Hachisuka/3a6618b2b68f8b7f3a7ae3bfc70126ee761ed297

metropolis
https://graphics.stanford.edu/papers/metro/
https://users.cg.tuwien.ac.at/zsolnai/gfx/adaptive_metropolis/
https://web.archive.org/web/20240920170720/https://www.uni-kl.de/AG-Heinrich/MediaMLT.pdf

triangle intersect:
https://stackoverflow.com/questions/13163129/ray-triangle-intersection#:~:text=I%20have%20done%20a%20lot%20of%20benchmarks%2C,as%20fast%20as%20M%C3%B6ller%20and%20Trumbore's%20algorithm
https://www.researchgate.net/publication/41910471_Yet_Faster_Ray-Triangle_Intersection_Using_SSE4
https://www.researchgate.net/publication/352128555_Robust_Visibility_Surface_Determination_in_Object_Space_via_Plucker_Coordinates

https://blog.demofox.org/2018/04/16/prefix-sums-and-summed-area-tables/
https://blog.demofox.org/2016/07/28/fourier-transform-and-inverse-of-images/

https://blog.demofox.org/2017/06/20/simd-gpu-friendly-branchless-binary-search/
https://www.johndcook.com/blog/standard_deviation/
https://blog.demofox.org/2020/03/10/how-do-i-calculate-variance-in-1-pass/

path guiding, zero variance theory
https://drive.google.com/file/d/1xIU8YB-R6iS2JHanA9v9P-3WbmqALxfe/view (ch. 74.4.2, p. 363)

https://www.semanticscholar.org/paper/Accelerating-Path-Tracing-by-Re-Using-Paths-Bekaert-Sbert/a5a7d3c86f756f443aeae07ac8c64f8346914204
https://www.semanticscholar.org/paper/Towards-accelerating-polarization-path-tracing-of-Ohba-Yatagawa/676a79673126be1fc507f8d431dea0f0b7960311

fiber rendering
https://dl.acm.org/doi/pdf/10.1145/3023368.3023372

differential rendering
https://shuangz.com/projects/dtrt-sa19/diff_rendering.pdf
https://scontent.fiev6-1.fna.fbcdn.net/v/t39.8562-6/10000000_245993640840564_4920334379577755863_n.pdf?_nc_cat=101&ccb=1-7&_nc_sid=e280be&_nc_ohc=cbyx_6jcjcwQ7kNvwGc0E6P&_nc_oc=AdkdiCu8q5V-5kHy68qQ30B93WzBKdn0TTLqQ26CcXyokxz6qN1TBiQq8Bbqyw6QWF8&_nc_zt=14&_nc_ht=scontent.fiev6-1.fna&_nc_gid=6e26HQsWQwO2eUApHHnopg&oh=00_AffpCtHaVUn7eaQo_MIQ-y35IDViZZPJZpepCs9dXkzpAg&oe=68ED4AB1
https://shuangz.com/projects/psdr-aq-sg22/psdr-aq-sg22.pdf
https://inria.hal.science/hal-02497191/file/differentiable-pt-cov.pdf
https://shuangz.com/projects/psdr-pixel-sa22/psdr-pixel-sa22.pdf
https://shuangz.com/projects/psdr-sdf-sg24/psdr-sdf-sg24.pdf
https://imaging.cs.cmu.edu/path_sampling_differentiable_rendering/index_files/paper.pdf
https://graphics.stanford.edu/papers/trd/
https://www.semanticscholar.org/paper/Stochastic-Gradient-Estimation-for-Higher-Order-Wang-Fischer/f8c931552bdce192bd8380db97018350b4a73e94
https://www.semanticscholar.org/paper/Constant-Memory-Differentiable-Light-Tracing-Beresna-Fiume/8347c87aecc055146b4247c9f88c5eb065e0722e
https://www.semanticscholar.org/paper/A-differential-theory-of-radiative-transfer-Zhang-Wu/aed48de6676210c8a0bbb67cc50babd6e5f54940
https://rgl.epfl.ch/publications/NimierDavid2020Radiative

https://www.semanticscholar.org/paper/Real-time-bidirectional-path-tracing-via-Tokuyoshi-Ogaki/85a69602409499fc9fd3ee15cfec8f451e24c866

https://www.semanticscholar.org/paper/Future-Frame-Synthesis-for-Fast-Monte-Carlo-Li-Marshall/16a2554c87413c39af723610f276098014151a68

https://www.semanticscholar.org/paper/Temporally-Reliable-Motion-Vectors-for-Real%E2%80%90time-Zeng-Liu/2f4ab58e673910606bcb1b1e477cfc755cb21bbd
https://www.semanticscholar.org/paper/Adaptive-Recurrent-Frame-Prediction-with-Learnable-Wu-Zuo/312635fcae4f1587e9a71fd41bf4b4518c6208be
https://www.semanticscholar.org/paper/X4Rate%3A-A-Scene-Adaptive-Extrapolation-Framework-4%C3%97-Dixit-Sarangi/972659a7213ed27c3cd6647b3c45a48ba5e91f94

Neural rendering
https://www.semanticscholar.org/paper/Neural-Rendering-and-Its-Hardware-Acceleration%3A-A-Yan-Xu/f9649d9eaec791118f12ba694134f72f6796b023
https://www.semanticscholar.org/paper/Geometric-Integration-for-Neural-Control-Variates-Meister-Harada/ba9d8b92a2a7749aa7bb1837d0dfb971a2630a3b

[11/24/2026 6:31 PM] Roman Храновський: 2. forward and reverse reprojection must agree? or something  
For a small movement most of the samples should reproject successfully, only leaving disocclusion and extreme angle cases, yet due to precision errors this is often violated by the naive approach.  
[11/24/2026 6:42 PM] Roman Храновський in reply to Roman Храновський:  
> ‎⁨2. forward and reverse reprojection must agree?...  
distance errors are usually considered as cost of doing business, and actual implementations are simply build around that fact to be robust to such errors. But this often implies blurring an image much more aggressively that the method would otherwise allow. A few cheap adjustments can help with that.  
[11/25/2026 9:43 AM] Roman Храновський in reply to Roman Храновський:  
> ‎⁨2. forward and reverse reprojection must agree?...  
when we reproject, we get uvs in another view. We can compare the world pos it gives with the original and measure how much they deviate. For a plane this must be exact up to numerical error, which we can actually estimate by reprojecting the point into the current view that generated it. This is reasonable as this characterizes the interpolated sample's relation to the original point