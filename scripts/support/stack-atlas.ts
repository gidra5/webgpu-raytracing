export { readerTables } from '../../src/geometryGrid';
import type { Lab } from './stack-lab';
import { sparseGridLevels } from '../../src/sparseHistory';

export function atlasOffsets(mask: Uint16Array) {
  const words = new Uint32Array(mask.length * 2);
  let count = 0;
  for (let i = 0; i < mask.length; i++) {
    words[i * 2] = mask[i];
    words[i * 2 + 1] = count;
    for (let m = mask[i]; m; m &= m - 1) count++;
  }
  return {
    words,
    count,
    slices: 1 + Math.max(1, Math.ceil(count / mask.length)),
  };
}
export const compactMaps = new WeakMap<
  GPUTexture,
  { layers: number; mask: Uint16Array }
>();
// Allocate complete front attachments. The tail is a linear sequence of
// requested layer samples in raster pixel order, packed across array slices.
export function compactSlices(
  o: Lab,
  planes: { width: number; height: number }[],
  width: number,
  height: number
) {
  let cells = 0;
  for (const p of planes) {
    for (const l of sparseGridLevels({
      ...p,
      layers: o.k,
      layerScale: o.scale,
    }).slice(1))
      cells += l.width * l.height;
  }
  return 1 + Math.max(1, Math.ceil(cells / (width * height)));
}
export function unpackAtlas(g: GPUTexture, physical: Uint32Array) {
  const layout = compactMaps.get(g);
  if (!layout) return physical;
  const { layers, mask } = layout,
    n = mask.length,
    slices = g.depthOrArrayLayers;
  const logical = new Uint32Array(n * layers * 3);
  let tail = 0;
  for (let p = 0; p < n; p++) {
    for (let l = 0; l < layers; l++) {
      const dest = (p * layers + l) * 3;
      if (l && !(mask[p] & (1 << l))) {
        logical[dest + 1] = logical[dest + 2] = 0xffffffff;
        continue;
      }
      const src = l
        ? ((tail % n) * slices + 1 + Math.floor(tail / n)) * 3
        : p * slices * 3;
      if (l) tail++;
      logical[dest] = physical[src];
      logical[dest + 1] = physical[src + 1];
      logical[dest + 2] = physical[src + 2];
    }
  }
  return logical;
}
export const atlasWGSL = `
fn packedLayer(coord:vec2u,level:u32,dims:vec2u)->vec3u{
 if level==0u{return vec3u(coord,0);}
 let record=requests[coord.x+coord.y*dims.x];
 let rank=countOneBits(record.x&((1u<<level)-1u));
 let index=record.y+rank;
 return vec3u(index%dims.x,(index/dims.x)%dims.y,1u+index/(dims.x*dims.y));
}`;
