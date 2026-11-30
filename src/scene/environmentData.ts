export type EnvironmentPixels = {
  width: number;
  height: number;
  data: ArrayLike<number>;
};

/** Store the solid-angle density in unused alpha so BSDF rays can evaluate the same light proposal. */
export function environmentWithPDF(source: EnvironmentPixels): Float32Array {
  const data = Float32Array.from(source.data),
    { width, height } = source;
  const luminance = (i: number) =>
    Math.max(0, 0.2126 * data[i] + 0.7152 * data[i + 1] + 0.0722 * data[i + 2]);
  let total = 0;
  for (let y = 0; y < height; y++)
    for (let x = 0; x < width; x++)
      total +=
        luminance((y * width + x) * 4) *
        Math.sin((Math.PI * (y + 0.5)) / height);
  const scale =
    total > 0 ? (width * height) / (2 * Math.PI * Math.PI * total) : 0;
  for (let i = 0; i < data.length; i += 4)
    data[i + 3] = total > 0 ? luminance(i) * scale : 1 / (4 * Math.PI);
  return data;
}

/** Normalize row orientation and bound preview memory without discarding bright texels' energy. */
export function prepareEnvironment(
  source: EnvironmentPixels,
  bottomUp = false,
  maxWidth = 1024
): EnvironmentPixels {
  const scale = Math.min(1, maxWidth / source.width);
  if (scale === 1 && !bottomUp) return source;
  const width = Math.max(1, Math.round(source.width * scale)),
    height = Math.max(1, Math.round(source.height * scale));
  const data = new Float32Array(width * height * 4);
  for (let y = 0; y < height; y++)
    for (let x = 0; x < width; x++) {
      const x0 = Math.floor((x * source.width) / width),
        x1 = Math.floor(((x + 1) * source.width) / width);
      const y0 = Math.floor((y * source.height) / height),
        y1 = Math.floor(((y + 1) * source.height) / height);
      const count = (x1 - x0) * (y1 - y0);
      for (let sy = y0; sy < y1; sy++)
        for (let sx = x0; sx < x1; sx++)
          for (let c = 0; c < 4; c++) {
            const sourceY = bottomUp ? source.height - 1 - sy : sy;
            data[(y * width + x) * 4 + c] +=
              source.data[(sourceY * source.width + sx) * 4 + c] / count;
          }
    }
  return { width, height, data };
}
