import { layerRequests } from '../../src/geometryGrid';
import type { RasterProjection } from '../../src/rasterWork';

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
  const requests = layerRequests(width, height, layers, planes, layerScale);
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
