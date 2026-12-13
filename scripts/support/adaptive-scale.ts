import { sparseGridLevels } from '../../src/sparseHistory';
import type { RasterProjection } from '../../src/rasterWork';

// Match cacheRasterPixel's f32 multiply and divide on odd-sized grids.
function center(i: number, base: number, cells: number) {
  return Math.min(
    base - 1,
    Math.floor(Math.fround(Math.fround((i + 0.5) * base) / cells))
  );
}

// Keep all predecessors of each requested cell. This preserves ordering and
// leaves a contiguous prefix for each atlas pixel, even on non-nested grids.
export function scaledBinLayout(
  width: number,
  height: number,
  layers: number,
  planes: Pick<RasterProjection, 'width' | 'height' | 'x' | 'y'>[],
  layerScale = 0.75,
  spareBin = false
) {
  const requests = new Uint16Array(width * height);
  for (const p of planes) {
    const levels = sparseGridLevels({ ...p, layers, layerScale });
    for (let l = 1; l < layers; l++) {
      const grid = levels[l];
      for (let y = 0; y < grid.height; y++) {
        const row = (p.y + center(y, p.height, grid.height)) * width + p.x;
        for (let x = 0; x < grid.width; x++)
          requests[row + center(x, p.width, grid.width)] |= 1 << l;
      }
    }
  }
  const address = new Uint32Array(requests.length);
  let bins = 0;
  for (let i = 0; i < requests.length; i++) {
    const capacity = 32 - Math.clz32(requests[i]);
    // A duplicate or a near-coplanar hit can consume one of the requested
    // ranks before the normal-based separation test in the final resolve.
    const count = Math.min(
      Math.ceil(layers / 2),
      Math.ceil(capacity / 2) + Number(spareBin && capacity > 0)
    );
    if (bins >= 0x10000000) throw Error('Scaled bin offsets exceed 28 bits');
    address[i] = bins * 16 + count;
    bins += count;
  }
  return { address, bins, requests };
}
