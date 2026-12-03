import { SOBOL_DIMENSIONS } from './types';

/** Roberts' generalized golden ratio g_d^(d+1)=g_d+1.
 * R1 and R2 are the first low-dimensional cases; a whole path needs R_d.
 * Integer indexing avoids the stagnation of repeated f32 additions/fract(). */
export function createRSequenceSteps(dimensions: number) {
  if (
    !Number.isInteger(dimensions) ||
    dimensions < 1 ||
    dimensions > SOBOL_DIMENSIONS
  )
    throw Error(
      'R-sequence dimensions must be between 1 and ' + SOBOL_DIMENSIONS
    );
  let low = 1,
    high = 2;
  for (let i = 0; i < 64; i++) {
    const g = (low + high) / 2;
    if (Math.pow(g, dimensions + 1) > g + 1) high = g;
    else low = g;
  }
  const g = (low + high) / 2;
  // Odd increments visit every 32-bit state before repeating. The rounding
  // adjustment is at most one unit in 2^32, below the returned f32 precision.
  return Uint32Array.from(
    { length: dimensions },
    (_, j) => (Math.floor(Math.pow(g, -j - 1) * 4294967296) | 1) >>> 0
  );
}
const canonicalSteps = createRSequenceSteps(SOBOL_DIMENSIONS);
// Spread consecutive semantic coordinates across the exponent range. R256's
// first increments are otherwise all close to one: poor short pair projections.
// An odd golden-ratio stride permutes all coordinates without cloning R2 pairs.
const dimensionStride =
  Math.round(SOBOL_DIMENSIONS * ((Math.sqrt(5) - 1) / 2)) | 1;
export const rSequenceSteps = Uint32Array.from(
  { length: SOBOL_DIMENSIONS },
  (_, d) =>
    canonicalSteps[
      (d * dimensionStride + SOBOL_DIMENSIONS / 2) % SOBOL_DIMENSIONS
    ]
);
export const samplingUniformBytes =
  32 + SOBOL_DIMENSIONS * 32 * 4 + SOBOL_DIMENSIONS * 4;
