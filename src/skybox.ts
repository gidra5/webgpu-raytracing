import type { EXRData } from 'parse-exr';
import { yieldEventLoop } from './utils';

/** Conditional/marginal CDFs and center PDFs for continuous sampling of linear HDR texels. */
export async function preprocess(image: EXRData) {
  const { width, height, data } = image;
  const conditional = new Float64Array(width * height),
    marginal = new Float64Array(height),
    weights = new Float64Array(width * height);
  let total = 0;
  for (let y = 0; y < height; y++) {
    let row = 0;
    const sine = Math.sin((Math.PI * (y + 0.5)) / height);
    for (let x = 0; x < width; x++) {
      const i = x + y * width,
        j = i * 4;
      const luminance = Math.max(
        0,
        0.2126 * data[j] + 0.7152 * data[j + 1] + 0.0722 * data[j + 2]
      );
      weights[i] = luminance * sine;
      row += weights[i];
      conditional[i] = row;
    }
    if (row > 0)
      for (let x = 0; x < width; x++) conditional[y * width + x] /= row;
    else
      for (let x = 0; x < width; x++)
        conditional[y * width + x] = (x + 1) / width;
    total += row;
    marginal[y] = total;
    await yieldEventLoop();
  }
  if (total > 0) for (let y = 0; y < height; y++) marginal[y] /= total;
  else for (let y = 0; y < height; y++) marginal[y] = (y + 1) / height;
  const output = new Float32Array(width * height * 4);
  for (let y = 0; y < height; y++) {
    const sine = Math.sin((Math.PI * (y + 0.5)) / height);
    for (let x = 0; x < width; x++) {
      const i = (x + y * width) * 4;
      output.set(
        [
          conditional[x + y * width],
          marginal[y],
          total > 0
            ? ((weights[x + y * width] / total) * width * height) /
              (2 * Math.PI * Math.PI * sine)
            : 1 / (4 * Math.PI),
          0,
        ],
        i
      );
    }
    await yieldEventLoop();
  }
  return output;
}
