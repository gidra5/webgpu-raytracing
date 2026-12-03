import table from '../../src/sampling/sobol.json';

// Integer reference for PBRT's direction-matrix XOR and fast Owen-style scramble.
// In particular, indices above 2^24 must not be converted through a float.
function reverse(bits: number) {
  bits = ((bits >>> 1) & 0x55555555) | ((bits & 0x55555555) << 1);
  bits = ((bits >>> 2) & 0x33333333) | ((bits & 0x33333333) << 2);
  bits = ((bits >>> 4) & 0x0f0f0f0f) | ((bits & 0x0f0f0f0f) << 4);
  bits = ((bits >>> 8) & 0x00ff00ff) | ((bits & 0x00ff00ff) << 8);
  return ((bits >>> 16) | (bits << 16)) >>> 0;
}
export function sobolReference(index: number, dimension: number, key: number) {
  let result = 0;
  for (let bit = 0; bit < 32; bit++)
    if ((index >>> bit) & 1) result ^= table[dimension * 32 + bit];
  result = reverse(result);
  result ^= Math.imul(result, 0x3d20adea);
  result = (result + key) >>> 0;
  result = Math.imul(result, (key >>> 16) | 1);
  result ^= Math.imul(result, 0x05526c56);
  result ^= Math.imul(result, 0x53a22864);
  return (reverse(result) >>> 8) / 16777216;
}
