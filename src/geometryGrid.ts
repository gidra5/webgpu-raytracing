import type { PipelineBuilder } from './gpu';
import { sparseGridLevels } from './sparseHistory';
import type { RasterProjection } from './rasterWork';

export const denseChunkThreshold = 4096;

// With two layers the packed tail still needs a whole slice. Only the
// high-overdraw path benefits enough from shorter stacks to offset the table.
export function useScaledGrid(layers: number, chunks: number) {
  return layers > 2 || (layers === 2 && chunks >= denseChunkThreshold);
}

// Match cacheRasterPixel's f32 multiply and divide on odd-sized grids.
function center(i: number, base: number, cells: number) {
  return Math.min(
    base - 1,
    Math.floor(Math.fround(Math.fround((i + 0.5) * base) / cells))
  );
}

export function layerRequests(
  width: number,
  height: number,
  layers: number,
  planes: Pick<RasterProjection, 'width' | 'height' | 'x' | 'y'>[],
  layerScale: number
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
  return requests;
}

// A full-size front slice keeps hardware depth selection independent of the
// stack. Tail records are consecutive in raster order across the other slices.
export function geometryGrid(
  width: number,
  height: number,
  layers: number,
  planes: Pick<RasterProjection, 'width' | 'height' | 'x' | 'y'>[],
  scale: number
) {
  if (layers < 2 || scale >= 1) return;
  const mask = layerRequests(width, height, layers, planes, scale);
  let records = 0;
  // rgba32uint: layer mask, tail offset, scissor-local scratch index, padding.
  const words = new Uint32Array(mask.length * 4);
  for (let i = 0; i < mask.length; i++) {
    words[i * 4] = mask[i];
    words[i * 4 + 1] = records;
    for (let m = mask[i]; m; m &= m - 1) records++;
  }
  return {
    words,
    mask,
    slices: 1 + Math.max(1, Math.ceil(records / mask.length)),
  };
}
export type GeometryGrid = NonNullable<ReturnType<typeof geometryGrid>>;

// The scratch index restarts at every scissor boundary. The persistent
// record prefix spans the entire atlas, independently of scratch reuse.
export function indexGrid(grid: GeometryGrid, bandPixels: number) {
  let used = 0,
    capacity = 1;
  for (let i = 0; i < grid.mask.length; i++) {
    if (i % bandPixels === 0) used = 0;
    if (grid.mask[i]) {
      grid.words[i * 4 + 2] = used++;
      capacity = Math.max(capacity, used);
    }
  }
  return capacity;
}

export const readerTables = new WeakMap<GPUTexture, GPUTexture>();

export function geometryReaders(
  b: PipelineBuilder,
  texture: GPUTexture | undefined,
  group: 'Main' | 'Aux' | 'Secondary',
  local: boolean
) {
  if (!texture) return '';
  const table = readerTables.get(texture);
  const key = 'offsets' + group;
  let code = table ? b.bindTexture(key, 'uint', table) : '';
  const names =
    group === 'Main'
      ? ['primaryGeometryMaps', 'primaryIdentityMaps', 'primaryVisibilityMaps']
      : group === 'Aux'
        ? ['layerGeometryMaps', 'layerIdentityMaps', 'layerVisibilityMaps']
        : ['cacheViewAtlas', 'visibilityViewAtlas'];
  if (!local) names.pop();
  for (const name of names) {
    const visibility = /Visibility/i.test(name);
    const integer = /Identity|cacheView/.test(name);
    const miss =
      name === 'cacheViewAtlas'
        ? 'vec4u(0u,0xffffffffu,0xffffffffu,0u)'
        : integer
          ? 'vec4u(0xffffffffu)'
          : 'vec4f(0)';
    code += `
 fn read${name[0].toUpperCase()}${name.slice(1)}(xy:vec2i,word:u32)->${integer ? 'vec4u' : 'vec4f'}{
 ${
   table
     ? `
   let level=word/${visibility ? 4 : 1}u;
   if level>0u{
     let record=textureLoad(${key},xy,0).xy;
     if (record.x&(1u<<level))==0u{return ${miss};}
     let index=record.y+countOneBits(record.x&((1u<<level)-1u));
     let dims=textureDimensions(${key});
     let p=vec2i(i32(index%dims.x),i32((index/dims.x)%dims.y));
     let slice=1u+index/(dims.x*dims.y);
     return textureLoad(${name},p,i32(slice${visibility ? '*4u+word%4u' : ''}),0);
   }`
     : ''
 }
   return textureLoad(${name},xy,i32(word),0);
 }
 `;
  }
  return code;
}
