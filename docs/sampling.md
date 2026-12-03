# Shader sampling

Render → Quality and sampling selects FAST (default), STBN, Stratified, Scrambled Sobol, White Noise, or R sequence (Roberts). These feed camera film/lens samples, BSDF directions, emitter coordinates, environment coordinates, and the stochastic pixel gate. Reservoir decisions, emitter/lobe selection, roulette, and the paused transport experiment retain independent control draws. There is no runtime noise optimizer.

## FAST and importance-sampled FAST

The FAST backend combines published uniform scalar/vector masks, native cosine-hemisphere masks, and the **UniformCircle** lens masks from [Importance-Sampled Filter-Adapted Spatio-Temporal Sampling](https://jcgt.org/published/0014/01/08/). The latter are prepared for a uniform disk, matching the current circular thin lens. The [authors' implementation](https://github.com/electronicarts/importance-sampled-FAST-noise) provides these assets directly; generating or optimizing them inside the application is unnecessary.

The newer method constructs a representative blue-noise point set for a general target distribution before FAST optimization. Its useful extension is arbitrary distributions, including nonuniform and shaped apertures. Cosine-weighted masks already existed in original FAST. Calling an arbitrary inverse CDF on uniform FAST coordinates is conventional importance sampling, but does not preserve all the properties of a mask optimized natively for that distribution.

Native cosine vectors are decoded, normalized, and rotated into the surface basis; the existing cosine PDF/MIS remains in use. STBN's cosine XY projection supplies its uniform disk. FAST's disk values are decoded directly, with quantization excursions clamped to the disk. Source PNGs have 8-bit components, so native distributions are quantized approximations, not exact continuous samples. Uniform scalar/vector values use independent within-bin jitter to avoid treating a 256-level texture as continuous; all uniform results stay in [0,1). Square lenses and GGX use uniform pairs with their existing analytic mappings. Environment sampling retains the existing HDR CDF and its PDF. Custom bokeh/PDF preparation and environment-specific native IS-FAST masks are future work.

The selected original FAST profile is Gaussian σ=1 with separate spatial/temporal optimization (0.5), EMA α=β=0.1. The IS-FAST lens bank has its authors' supplied filter profile. This is a useful published baseline, not a promise that the pattern is optimal for every reconstruction filter or an unfiltered view.

## Addresses, epochs, and ownership

`src/shaders/sampling.ts` assigns samples by pixel, depth layer, pass, observation, path vertex, and semantic dimension. Control draws cannot shift continuous dimensions by consuming a variable number of random values. The 256-dimensional, Owen-style scrambled Sobol backend uses PBRT direction numbers; stratified sampling permutes 16 cells per block.

The Roberts backend uses the linked article's generalized golden-ratio construction: solve `g_d^(d+1) = g_d + 1`, then use `fract(shift_j + n / g_d^(j+1))`. R1 and R2 are its one- and two-dimensional cases. Full rendering uses R256, with a permutation spreading neighboring semantic coordinates across the exponent range, and independently seeded per-pixel translations. Repeating the same R2 pair with fixed offsets at every bounce would confine a path to correlated coordinates; the full-dimensional basis avoids that duplication. High-dimensional R-sequences can still have weak finite-budget projections, so Sobol remains a useful comparison rather than claiming that R256 is uniformly better.

The R-sequence uses stateless u32 multiplication/addition modulo 2^32, followed by a high-24-bit conversion. It does not repeatedly add a small f32 increment or convert a large index to f32. Odd rounded increments have period 2^32; rounding introduces a finite-precision approximation to the irrational sequence. GPU tests check the canonical R1/R2 increments, complete R256 coordinates, and indices near the u32 limit against CPU integer calculations. Offline analysis includes R1, R2 and R256 temporal spectra. Old unused mutable R-sequence helpers were removed.

Camera observations use a cumulative observation index. Other passes use a dedicated frame clock and independent observation namespaces. Texture backends use global spatial translations and temporal phases, preserving each mask's spatial arrangement rather than hashing each pixel to an unrelated texel. Beyond a texture's temporal depth, a coprime Hilbert shuffle visits all 128² offsets before repeating (524,288 frames for FAST, 1,048,576 for STBN). Additional dimensions use independently phased masks; they are decorrelated uses of finite prepared patterns, not a guarantee of high-dimensional low discrepancy.

Changing method or seed, replacing the scene, or pressing **Restart sampling sequence** starts a new epoch. Accumulation resets, camera movement, resize, and animation do not restart sampling time. Seed 0 is resolved once per epoch; a positive seed is reproducible. A counter overflow starts a rekeyed epoch. Captures include the resolved seed, active backend, profile, revision, frame, and observation base in their JSON metadata.

Only the selected GPU atlas is resident: FAST 8 MiB, STBN 16 MiB, plus a 33,824-byte parameter/Sobol/R-sequence buffer and tiny fallback texture. Atlas replacement waits for submitted work before releasing the old texture. Decoded CPU packs are cached separately. Memory → Sampling patterns and tables reports tracked GPU allocations. Missing, corrupt, unsupported, or failed mask allocations select Sobol and report the reason. The transport experiment uses its independent compatibility RNG; its probability model is unchanged.

The production shader specializes the selected backend at compilation, avoiding all backend branches throughout the nested GI kernels. Selecting another backend can therefore compile a pipeline; this cost is excluded from warmed frame comparisons. Loaded atlases are staged and committed between serialized frames. Source links and all four redistribution notices are available in the collapsed Sampling sources and licenses disclosure and are included in production builds.

The triangle warp now reflects both coordinates when their sum exceeds one. The old warp could leave the triangle. The compatibility RNG now maps the high 24 bits to [0,1), avoiding an exactly-one result. Cosine mapping uses a local basis, avoiding a zero-vector normalization at a sphere-warp endpoint.

## Coherent GI

The existing coherent-GI setting and scene defaults remain. Coherent GI intentionally shares a uniform base among an 8×8 tile, with small residual offsets. On that route, uniform input is transformed before cosine mapping; a native cosine direction is never compressed or wrapped as if it were uniform UV.

The benchmark-only `sampling.giBlueNoiseBase` option changes the shared tile base to a prepared uniform pair. This tests whether blue-noise bases and coherent traversal complement one another. It does not restore per-pixel spatial blue noise to rays deliberately shared within a tile. Defaults should change only after representative image-quality and timing measurements.

## Preparation and comparison

Prepared packs and licenses are bundled under `assets/sampling`; normal builds require no download or generation. `sampling:prepare` rebuilds from commit-pinned sources in `.cache/sampling`, checks source hashes, and records compressed/uncompressed hashes. `sampling:verify` checks the bundled outputs offline. A server may serve gzip as encoded content or as a literal file; runtime integrity checks accept only the corresponding pinned representation.

```sh
npm run sampling:verify
npm run sampling:prepare
npm run sampling:analyze
npm run benchmark:sampling -- reference sponza
```

Analysis writes marginal histograms, native-domain moments, scalar threshold rates at 1% and 50%, spatial spectra/radial power and per-pixel temporal power under `.cache/sampling-analysis`. Spectra describe prepared masks or scalar sequence diagnostics, not complete rendered-path error. `benchmark:sampling` reuses the GI profiler: six backends in ordinary tracing and with coherent GI off/on, plus the blue-noise tile-base hybrid. Compilation/warm-up precedes measurement. It records fixed-frame and fixed-wall-time runs, GPU stages, memory and backend metadata. Configure `BENCH_WIDTH`, `BENCH_HEIGHT`, `BENCH_WARMUP`, `BENCH_FRAMES`, `BENCH_WALL_MS`, `BENCH_PROFILE`, `BENCH_CAPTURE`, `BENCH_OUTPUT`, and `BENCH_VARIANTS`; `BENCH_MOTION=1` adds scripted movement. Each fixed-budget run restarts the sampling epoch. The GI approximation and ordinary path tracer have different targets/settings; compare backends within a route before attributing differences to noise.

Sources and exact revisions/checksums are in `assets/sampling/manifest.json` and `scripts/sampling-assets.mjs`:

- [FAST design and supplied packs](https://github.com/electronicarts/fastnoise/blob/main/FastNoiseDesign.md).
- [Importance-sampled FAST paper and implementation](https://github.com/electronicarts/importance-sampled-FAST-noise).
- [NVIDIA spatiotemporal blue noise](https://github.com/NVIDIA-RTX/STBN).
- [PBRT Sobol sampler and scrambling](https://pbr-book.org/4ed/Sampling_and_Reconstruction/Sobol_Samplers).
- [Roberts' generalized golden-ratio sequences](https://web.archive.org/web/20260627202419/http://extremelearning.com.au/unreasonable-effectiveness-of-quasirandom-sequences/) and [Demofox's noise-spectrum discussion](https://blog.demofox.org/2017/10/25/transmuting-white-noise-to-blue-red-green-purple/) informed the diagnostic comparisons rather than a runtime optimizer.
