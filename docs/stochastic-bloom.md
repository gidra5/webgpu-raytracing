# Stochastic bloom

Enable **Render → Stochastic bloom → Enable bloom**. Start with Reservoir PSF, strength 0.15, diffraction scale 8 render pixels, HDR threshold 1, 8 candidates per pixel, spatial and temporal reservoir reuse enabled, 8 reservoir history frames, and 32 resolved history frames. Settings and captures use the `BloomEstimator.ReservoirPSF` and `BloomEstimator.AperturePair` enum variants.

Bloom convolves the current linear HDR image after reconstruction, EMA, and hole filling, independently for each depth layer. It adds `strength * bloom` before exposure and tone mapping. Thresholding removes luminance below the threshold while preserving source chromaticity; zero convolves the full image. Bloom controls preserve retained path samples. Raw `captureLinear()` and diagnostic views remain independent of bloom.

## Shared aperture texture

**Camera → Lens and focus → Lens shape** controls both depth of field and diffraction. Circle and Square create built-in transmission textures. Select Texture and upload an image for a custom shape. White is open; black and transparent pixels are closed. Grayscale controls intensity transmission. The image is fit into a 32×32 mask with its aspect ratio preserved and unused space closed. An empty Texture selection uses Circle until an image is supplied. Changing the aperture resets incompatible retained samples and bloom history.

Let the texture represent intensity transmission `T(a)` over normalized aperture coordinates `[-0.5, 0.5]²`. Depth-of-field rays sample `T / integral(T)`, using the same texture's inverse CDF; their lens coordinates are scaled to the camera aperture radius. Bloom uses the optical field amplitude `A(a) = sqrt(T(a))`. Consequently its aperture-pair proposal is `A / C`, where `C = integral(A)`, while the PSF energy normalization is `Z = integral(T)`. Binary masks give identical lens and amplitude distributions. This distinction matters for grayscale masks.

The normalized diffraction PSF, with scale `r` in render pixels, is

```text
K(d) = |integral A(a) exp(-2πi (d/r) · a) da|² / (Z r²).
```

The PSF comes from the aperture texture, rather than a hardcoded square or a Gaussian blur. A square texture reduces to `sinc²(d.x/r) sinc²(d.y/r) / r²`. A narrow slit produces a broad lobe across the slit and a narrow lobe along it. The bloom scale controls screen-space diffraction width independently of the depth-of-field aperture radius.

The PSF path builds a 256×256 periodic texel-center Fourier intensity table with separable direct Fourier evaluation when the aperture changes; no FFT is used. Lookup uses periodic bilinear interpolation plus the exact sinc envelope of the piecewise constant mask texels. That envelope prevents distant offsets from wrapping into copies of the bright central lobe. The table introduces a small interpolation approximation. Mask resolution limits fine aperture detail; chromatic diffraction is not implemented.

## Estimators

Both variants sample a mixture, dividing by its full probability density:

- 45% source luminance, sampled from a fresh hierarchical luminance sum pyramid per layer.
- 45% a separable rounded Cauchy displacement, covering the core and diffraction tails. Its discrete probability is the difference of CDF values at pixel boundaries.
- 10% uniform image pixels. A black image redirects the luminance strategy to uniform sampling.

Out-of-image displacement samples count as zero contributions and remain in the sample count. The image is zero-padded, with no edge clamping or renormalization; offscreen sources cannot contribute.

**AperturePair**, with **Reduce aperture-pair variance** disabled, samples two independent positions `a` and `b` from the aperture amplitude distribution for each source pixel `y`:

```text
B(x) = E[L(y) C² cos(2π ((x-y)/r) · (a-b)) / (Z r² q(y | x))].
```

This is the direct signed Monte Carlo estimator from the aperture-pair formulation. It needs no PSF evaluation. Negative contributions remain signed through accumulation; only the final displayed color is clamped before tone mapping. The oscillatory integrand has severe variance, especially in the tails, so this raw mode is primarily useful for convergence experiments.

Variance reduction is enabled by default. It uses the shared numerical aperture spectrum as a control variate:

```text
envelope = clamp(K(d) Z r² / C², 0, 1)
controlledKernel = K(d) * (1 + 0.5 * (cosine - envelope)).
```

With an exact Fourier spectrum the cosine residual has zero mean. The implementation inherits the spectrum table's interpolation approximation. Each controlled estimate is bounded relative to the PSF and nonnegative, avoiding the broad signed noise that makes low-sample raw aperture pairs appear broken. The source and aperture positions are still stochastic. This control variate works for arbitrary uploaded masks.

**ReservoirPSF** evaluates the nonnegative numerical PSF and resamples source positions using target `lum(L(y)) * (K(x-y) + 0.1 / imageArea) + 1e-6 / imageArea`. The luminance-weighted pedestal stabilizes reuse across diffraction zeros. The additional strictly positive term preserves support for pixels that were black in a historical frame and become bright in the current frame. The final RGB estimator divides by the selected target and uses the original PSF, so the pedestal does not add glow. Each reservoir stores source coordinates and `W = sumWeights / (candidateCount * selectedTarget)` in one RGBA32F texel. It fetches radiance from the current frame.

With spatial reuse enabled, resolve combines the pixel's fresh reservoir and four nearby fresh reservoirs, reevaluating every selected source at the destination. Reservoirs carry their represented candidate count `M`, including null samples. Generalized RIS weights are `targetHere * W * M`; final normalization divides by total represented candidates and counts every attempted reservoir, including empty ones. No visibility or geometry queries are needed.

## History and cost

Resolved bloom uses a running average until the configured history length, then an EMA with weight `1 / historyFrames`. One frame disables temporal averaging. Camera motion restarts this resolved color average while valid reservoir samples continue through reprojection. Explicit lighting/animation invalidation, resizing, aperture or camera-intrinsic changes, bloom sampling parameter changes, and reconstruction changes restart incompatible histories. Strength changes affect only composition and retain bloom histories. A changing noisy input can lag by the averaging interval.

**Temporal reservoir reuse** is separate from resolved-image averaging. Fresh candidates are combined with the previous reservoir at the reprojected destination before spatial reuse. History stores source coordinates, normalized resampling weight `W`, and represented candidate count `M`. Historical radiance is never cached: reuse fetches the current source color and reevaluates the current target. The old reservoir contributes weight `targetNow * Wold * min(Mold, samples * reservoirHistoryFrames) * J`, where `J` is the selected source's current/previous projected pixel-area ratio (one while stationary). Empty proposals remain in the represented count. The new `W` divides the combined weight sum by its supported represented count and selected current target. During motion, a newly visible source with no valid previous-frame connection uses only the fresh proposal count in this normalization, so unavailable historical coverage does not dim it.

The history cap prevents old reservoirs from gaining unbounded influence and keeps fresh proposals competitive. Stored temporal reservoirs exclude the subsequent spatial resampling step, preventing repeated spatial reuse from inflating the next frame's temporal statistics. Camera movement preserves valid temporal reservoirs. The current destination's retained world point is projected into the previous view to find its reservoir, then the selected previous source's world point is projected into the current image. Projection uses the original retained lens coordinates and the renderer's perspective, orthographic, fisheye, or Panini model. Pixel-center displacement preserves subpixel sample offsets. Surface identity, normals, plane distance, image bounds, and reverse-connection checks reject occluded sources, disoccluded destinations, and ambiguous layer changes locally. Environment directions ignore camera translation and reproject under rotation; orthographic background directions have no unique image projection and fall back to fresh proposals.

The source-area correction uses finite differences on the source's tangent plane (or environment sphere). Connections with a projected-area ratio outside 1/16–16 or degenerate derivatives fall back to fresh samples. Source coordinates are snapped to current pixels, so nonlinear warps and subpixel image reconstruction remain an approximation. The translation/visibility tests include a direct-convolution reference after a one-pixel pan with new emitters entering the viewport.

The mapping reads existing retained geometry and, with a closed lens, reconstruction anchors for pixels missing observations. It adds no visibility rays or separate motion atlas. Missing geometry falls back to fresh candidates. Explicit lighting changes, animated geometry invalidation, scene replacement, and sampling restarts still reset incompatible history. Aperture, estimator, threshold, resolution, and reconstruction edits recreate reservoir history. Disabling temporal reuse releases its two textures. Changing source radiance during a stationary frame is handled by current-radiance reevaluation; explicitly known lighting and animation changes additionally reset history.

Enabled bloom uses a luminance pyramid, candidate texture, two history textures, and a small uniform: approximately 53.3 bytes per render pixel per depth layer, plus pyramid padding. Temporal reservoir reuse adds two RGBA32F textures (32 bytes per pixel per layer), bringing the total to approximately 85.3 bytes. The shared aperture transmission/CDF texture uses 16 KiB and its diffraction spectrum uses 1 MiB. The spectrum is allocated only with bloom enabled; the transmission texture also serves depth of field. Allocations appear under Memory → Frame images. Bloom resources are released on disable, resize, scene replacement, or disposal.

`tests/bloom.spec.ts` compares raw and stabilized aperture pairs, RIS, and spatial reuse against an independent square-aperture convolution on sparse colored emitters, odd dimensions, image edges, and multiple layers. It tests interactive variance reduction, temporal/spatial convergence, reservoir count caps, current-radiance refresh, black input, history resets, count normalization, renderer shader compilation, reconstruction combinations, resize, and resource release. `tests/aperture.spec.ts` checks amplitude/transmission distributions, an asymmetric Fourier sum, and GPU lens/PSF evaluation using an uploaded slit texture. `tests/bloomUI.spec.tsx` checks estimator enum controls and shared aperture selection.

`tests/bloomReprojection.spec.ts` checks source/destination motion, pans, rotation, retained lens positions, perspective area changes, occlusion, depth-layer isolation, disocclusion normalization, and convergence with new sources entering the image. `tests/bloomMotionRenderer.spec.ts` exercises the complete renderer when full-frame WebGPU readback is available; it explicitly skips the known browser external-instance readback failure.
