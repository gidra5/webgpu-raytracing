/** Independent CPU oracle for primary-space transport; never imported by the app. */
export const DIMENSIONS = 6;
export const CELLS = 1 << DIMENSIONS;
export const EXPLORATION = 0.1;
export type Primary = number[];
const fract = (x: number) => x - Math.floor(x);
export function cellIndex(u: Primary) {
  return u.reduce((cell, x, d) => cell | ((x >= 0.5 ? 1 : 0) << d), 0);
}
export function normalizeGuide(
  means: number[],
  previous = Array(CELLS).fill(1),
  blend = 0.25
) {
  const positive = means.map((x) => Math.max(1e-8, x));
  const average = positive.reduce((a, b) => a + b, 0) / CELLS;
  return positive.map(
    (x, i) =>
      (1 - blend) * previous[i] +
      blend * (EXPLORATION + ((1 - EXPLORATION) * x) / average)
  );
}
export function guideDensity(weights: number[], u: Primary, spatial = true) {
  const mask = spatial ? 0 : 3,
    prefix = cellIndex(u) & mask;
  const sum = weights.reduce(
    (s, w, i) => s + ((i & mask) === prefix ? w : 0),
    0
  );
  return (weights[cellIndex(u)] * (spatial ? CELLS : CELLS / 4)) / sum;
}
export function guideMap(weights: number[], base: Primary, spatial = true) {
  const u = [...base];
  let mask = spatial ? 0 : 3,
    prefix = cellIndex(base) & mask;
  for (let d = spatial ? 0 : 2; d < DIMENSIONS; d++) {
    let lo = 0,
      hi = 0;
    weights.forEach((w, i) => {
      if ((i & mask) === prefix) {
        if (i & (1 << d)) hi += w;
        else lo += w;
      }
    });
    const probability = lo / (lo + hi);
    const high = base[d] >= probability;
    u[d] = high
      ? 0.5 + (0.5 * (base[d] - probability)) / (1 - probability)
      : (0.5 * base[d]) / probability;
    mask |= 1 << d;
    if (high) prefix |= 1 << d;
  }
  return u;
}
export function inverseGuideMap(weights: number[], u: Primary, spatial = true) {
  const base = [...u];
  let mask = spatial ? 0 : 3,
    prefix = cellIndex(u) & mask;
  for (let d = spatial ? 0 : 2; d < DIMENSIONS; d++) {
    let lo = 0,
      hi = 0;
    weights.forEach((w, i) => {
      if ((i & mask) === prefix) {
        if (i & (1 << d)) hi += w;
        else lo += w;
      }
    });
    const p = lo / (lo + hi),
      high = u[d] >= 0.5;
    base[d] = high ? p + (1 - p) * (2 * u[d] - 1) : p * 2 * u[d];
    mask |= 1 << d;
    if (high) prefix |= 1 << d;
  }
  return base;
}
export function smoothGuide(weights: number[], u: Primary) {
  const t = u.map((x) => Math.min(1, Math.max(0, 2 * x - 0.5)));
  return weights.reduce(
    (sum, w, i) =>
      sum + w * t.reduce((a, x, d) => a * (i & (1 << d) ? x : 1 - x), 1),
    0
  );
}
export function guideScore(weights: number[], u: Primary, spatial = true) {
  const h = 1 / 128,
    score = Array(DIMENSIONS).fill(0);
  for (const d of spatial ? [0, 1, 4, 5] : [4, 5]) {
    const lo = [...u],
      hi = [...u];
    lo[d] = Math.max(0, u[d] - h);
    hi[d] = Math.min(1, u[d] + h);
    score[d] =
      (Math.log(smoothGuide(weights, hi)) -
        Math.log(smoothGuide(weights, lo))) /
      (hi[d] - lo[d]);
  }
  return score;
}
export function drift(u: Primary, score: Primary, step: number) {
  const scale = Math.min(step, 0.125 / Math.max(1e-20, Math.hypot(...score)));
  return u.map((x, d) => fract(x + scale * score[d]));
}
export function wrappedNormal(x: number, center: number, variance: number) {
  const delta = fract(x - center + 0.5) - 0.5;
  let sum = 0;
  // variance <= 1/16; omitted images are over 14 sigma from the nearest point.
  for (let k = -3; k <= 3; k++)
    sum += Math.exp(-((delta + k) ** 2) / (2 * variance));
  return sum / Math.sqrt(2 * Math.PI * variance);
}
export function kernelDensity(
  y: Primary,
  center: Primary,
  step: number,
  spatial = true
) {
  return y.reduce(
    (p, x, d) =>
      p * (!spatial && d < 2 ? 1 : wrappedNormal(x, center[d], 2 * step)),
    1
  );
}
export function mixtureDensity(
  y: Primary,
  centers: Primary[],
  step: number,
  spatial = true
) {
  if (!centers.length) return 1;
  return (
    EXPLORATION +
    ((1 - EXPLORATION) *
      centers.reduce((p, c) => p + kernelDensity(y, c, step, spatial), 0)) /
      centers.length
  );
}
export function metropolisAcceptance(
  gx: number,
  gy: number,
  forward: number,
  reverse: number
) {
  return Math.min(1, (gy * reverse) / (gx * forward));
}
export function residualCorrection(
  prediction: number[],
  truth: number[],
  probability: number,
  verified: boolean
) {
  if (!(probability > 0 && probability <= 1))
    throw new Error('Verification probability must be in (0, 1].');
  return prediction.map(
    (p, i) => p + (verified ? (truth[i] - p) / probability : 0)
  );
}
