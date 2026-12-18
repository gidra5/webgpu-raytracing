// Compare like-sized footprints in linear light before applying the display
// transform. Keep full-resolution coverage separate from the 320x180 error.
export type OfflineReference = {
  camera: [number[], number[]];
  lens: Record<string, unknown>;
  skybox: number;
  sunIntensity: number;
  sunDirection: number[];
  environmentIntensity: number;
  exposure: number;
  depth: number;
  rgb: number[];
};

/** Layer zero always uses unscaled coordinates. A raster hit can still be
 * a one-sided back face, so report raster coverage separately from visibility. */
export async function readFrontIds(device: GPUDevice, texture: GPUTexture) {
  const { width, height } = texture;
  if (texture.format !== 'rg32uint') throw Error('Unexpected raster ID format');
  const pitch = Math.ceil((width * 8) / 256) * 256;
  const staging = device.createBuffer({
    size: pitch * height,
    usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
  });
  try {
    const encoder = device.createCommandEncoder();
    encoder.copyTextureToBuffer(
      { texture },
      { buffer: staging, bytesPerRow: pitch },
      [width, height, 1]
    );
    device.queue.submit([encoder.finish()]);
    await staging.mapAsync(GPUMapMode.READ);
    const data = new Uint32Array(staging.getMappedRange());
    const ids = new Uint32Array(width * height);
    for (let y = 0; y < height; y++)
      for (let x = 0; x < width; x++)
        ids[y * width + x] = data[(y * pitch) / 4 + 2 * x + 1];
    return ids;
  } finally {
    staging.destroy();
  }
}

export function rasterCoverage(
  image: { width: number; height: number; pixels: Float32Array },
  ids: Uint32Array
) {
  const { width, height, pixels } = image;
  if (ids.length !== width * height) throw Error('Incorrect raster extent');
  let hits = 0,
    emptyHits = 0,
    emptySky = 0,
    edges = 0,
    emptyEdges = 0;
  for (let i = 0; i < ids.length; i++) {
    const id = ids[i];
    const empty =
      pixels[4 * i + 3] === 0 &&
      pixels[4 * i] === 0 &&
      pixels[4 * i + 1] === 0 &&
      pixels[4 * i + 2] === 0;
    if (id === 0xffffffff) {
      if (empty) emptySky++;
      continue;
    }
    hits++;
    if (empty) emptyHits++;
    const x = i % width;
    if (
      (x > 0 && ids[i - 1] !== id) ||
      (x + 1 < width && ids[i + 1] !== id) ||
      (i >= width && ids[i - width] !== id) ||
      (i + width < ids.length && ids[i + width] !== id)
    ) {
      edges++;
      if (empty) emptyEdges++;
    }
  }
  return {
    hits,
    emptyHits,
    misses: ids.length - hits,
    emptySky,
    edges,
    emptyEdges,
  };
}

function display(x: number) {
  x = Math.max(0, x);
  const y = Math.min(
    1,
    (x * (2.51 * x + 0.03)) / (x * (2.43 * x + 0.59) + 0.14)
  );
  return y <= 0.0031308 ? 12.92 * y : 1.055 * y ** (1 / 2.4) - 0.055;
}

export function referenceError(
  image: { width: number; height: number; pixels: Float32Array },
  ref: Pick<OfflineReference, 'rgb' | 'exposure'>,
  raw = image.pixels
) {
  const { width, height, pixels } = image;
  const size = width / 320;
  if (
    size < 1 ||
    !Number.isInteger(size) ||
    height !== 180 * size ||
    pixels.length !== width * height * 4 ||
    raw.length !== pixels.length ||
    ref.rgb.length !== 320 * 180 * 3
  )
    throw Error('Incompatible reference dimensions');
  let covered = 0,
    empty = 0,
    mostlyEmpty = 0,
    emptyError = 0,
    error = 0,
    power = 0,
    displayError = 0,
    total = 0,
    expected = 0;
  const channels = [0, 0, 0];
  const squared = new Float64Array(320 * 180);
  for (let y = 0; y < 180; y++)
    for (let x = 0; x < 320; x++) {
      channels.fill(0);
      let missing = 0;
      for (let j = 0; j < size; j++) {
        let k = ((y * size + j) * width + x * size) * 4;
        for (let i = 0; i < size; i++, k += 4) {
          // Background lookup has zero alpha. Count zero RGB and zero alpha
          // together as a missing estimate, including any truly black sky.
          if (raw[k + 3] > 0) covered++;
          else if (raw[k] === 0 && raw[k + 1] === 0 && raw[k + 2] === 0)
            missing++;
          for (let c = 0; c < 3; c++) channels[c] += pixels[k + c];
        }
      }
      let e = 0;
      for (let c = 0; c < 3; c++) {
        const v = channels[c] / (size * size),
          target = ref.rgb[3 * (y * 320 + x) + c];
        total += v;
        expected += target;
        e += (v - target) ** 2;
        power += target ** 2;
        displayError +=
          (display(v * ref.exposure) - display(target * ref.exposure)) ** 2;
      }
      squared[y * 320 + x] = e;
      error += e;
      empty += missing;
      if (missing * 2 > size * size) {
        mostlyEmpty++;
        emptyError += e;
      }
    }
  if (!(power > 0) || !Number.isFinite(error + displayError))
    throw Error('Invalid reference or output');
  squared.sort();
  const tailShare = (fraction: number) =>
    error === 0
      ? 0
      : squared
          .subarray(-Math.ceil(fraction * squared.length))
          .reduce((a, b) => a + b, 0) / error;
  return {
    relativeLinearRMSE: Math.sqrt(error / power),
    displayRMSE: Math.sqrt(displayError / ref.rgb.length),
    meanRGBRatio: total / expected,
    coverage: covered / (width * height),
    emptyFraction: empty / (width * height),
    mostlyEmptyFraction: mostlyEmpty / squared.length,
    mostlyEmptyErrorShare: error === 0 ? 0 : emptyError / error,
    worstOnePercentShare: tailShare(0.01),
    worstThousandthShare: tailShare(0.001),
  };
}
