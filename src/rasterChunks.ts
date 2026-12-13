import type { GPUContext } from './gpu';
import structs from './shaders/structs';

export const RASTER_CHUNK_TRIANGLES = 64;
export type RasterChunks = {
  chunks: GPUBuffer;
  instances: GPUBuffer;
  count: number;
  instanceCount: number;
  update(): void;
};

/** Each chunk spans consecutive entries in the face array or its raster
 * permutation. GPU bounds are shared by all projections and refit on updates. */
export function createRasterChunks(
  gpu: GPUContext,
  faces: GPUBuffer,
  draws: { object: number; first: number; triangles: number }[],
  faceOrder?: GPUBuffer
): RasterChunks {
  const meshes = new Map<number, { first: number; count: number }>();
  let count = 0,
    instanceCount = 0;
  for (const d of draws) {
    if (!d.triangles) continue;
    const n = Math.ceil(d.triangles / RASTER_CHUNK_TRIANGLES);
    if (!meshes.has(d.first)) {
      meshes.set(d.first, { first: count, count: n });
      count += n;
    }
    instanceCount += n;
  }
  const chunks = gpu.tagResource(
    gpu.createStorageBuffer(
      Math.max(32, count * 32),
      'Raster mesh chunks',
      GPUBufferUsage.COPY_DST
    ),
    'acceleration'
  );
  const instances = gpu.tagResource(
    gpu.createStorageBuffer(
      Math.max(16, instanceCount * 8),
      'Raster chunk instances',
      GPUBufferUsage.COPY_DST
    ),
    'acceleration'
  );
  const records = new Uint32Array(Math.max(8, count * 8));
  for (const d of draws) {
    if (!d.triangles) continue;
    const mesh = meshes.get(d.first)!;
    for (let i = 0; i < mesh.count; i++) {
      records[(mesh.first + i) * 8 + 3] = d.first + i * RASTER_CHUNK_TRIANGLES;
      records[(mesh.first + i) * 8 + 7] = Math.min(
        RASTER_CHUNK_TRIANGLES,
        d.triangles - i * RASTER_CHUNK_TRIANGLES
      );
    }
  }
  const refs = new Uint32Array(Math.max(4, instanceCount * 2));
  let at = 0;
  for (const d of draws) {
    if (!d.triangles) continue;
    const mesh = meshes.get(d.first)!;
    for (let i = 0; i < mesh.count; i++) {
      refs[at++] = mesh.first + i;
      refs[at++] = d.object;
    }
  }
  gpu.device.queue.writeBuffer(chunks, 0, records);
  gpu.device.queue.writeBuffer(instances, 0, refs);
  const width = Math.min(
    Math.max(1, count),
    gpu.device.limits.maxComputeWorkgroupsPerDimension
  );
  const pipeline = gpu.computePipeline({
    entryPoint: 'buildRasterChunkBounds',
    shader: (x) => /*wgsl*/ `
    ${structs}
    struct Chunk{lo:vec3f,first:u32,hi:vec3f,count:u32}
    ${x.bindVarBuffer('read-only-storage', 'chunkFaces:array<Face>', faces)}
    ${x.bindVarBuffer('storage', 'chunks:array<Chunk>', chunks)}
    ${faceOrder ? x.bindVarBuffer('read-only-storage', 'chunkOrder:array<u32>', faceOrder) : ''}
    var<workgroup> lows:array<vec3f,64>;var<workgroup> highs:array<vec3f,64>;
    @compute @workgroup_size(64) fn buildRasterChunkBounds(@builtin(workgroup_id)g:vec3u,@builtin(local_invocation_index)i:u32){
      let index=g.x+g.y*${width}u;if index>=${count}u{return;}
      let c=chunks[index];var lo=vec3f(3.402823e38);var hi=-lo;
      if i<c.count{let f=chunkFaces[${faceOrder ? 'chunkOrder[c.first+i]' : 'c.first+i'}];let a=f.p0;let b=a+f.e1;let d=a+f.e2;lo=min(a,min(b,d));hi=max(a,max(b,d));}
      lows[i]=lo;highs[i]=hi;workgroupBarrier();
      for(var stride=32u;stride>0u;stride/=2u){if i<stride{lows[i]=min(lows[i],lows[i+stride]);highs[i]=max(highs[i],highs[i+stride]);}workgroupBarrier();}
      if i==0u{chunks[index].lo=lows[0];chunks[index].hi=highs[0];}
    }`,
  });
  const update = () => {
    if (!count) return;
    const encoder = gpu.device.createCommandEncoder();
    gpu.computePass(encoder, { label: 'Raster chunk bounds' }, (pass) => {
      pass.setPipeline(pipeline.pipeline);
      pipeline.bindGroups.forEach((b, i) => pass.setBindGroup(i, b));
      pass.dispatchWorkgroups(width, Math.ceil(count / width));
    });
    gpu.device.queue.submit([encoder.finish()]);
  };
  update();
  return { chunks, instances, count, instanceCount, update };
}
