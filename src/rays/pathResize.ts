import type { GPUContext } from '../gpu';
import { PATH_BYTES } from './pathCache';
import { PATH_HEIGHT } from './pathShader';

// Resize only on a budget tier change. A strict order by height puts all
// dependencies before their parents. Within a level prefer higher mean
// log throughput. An unfilled graph therefore survives shrinking intact.
export function migratePaths(
  gpu: GPUContext,
  source: GPUBuffer,
  target: GPUBuffer
) {
  const device = gpu.device;
  const encoder = device.createCommandEncoder({
    label: 'Resize connection storage',
  });
  if (source.size <= target.size) {
    encoder.copyBufferToBuffer(source, 0, target, 0, source.size);
    device.queue.submit([encoder.finish()]);
    return;
  }
  const n = source.size / PATH_BYTES;
  const bins = 32 * PATH_HEIGHT;
  const scratch = gpu.createStorageBuffer(
    (n + bins) * 4,
    'Connection relocation'
  );
  const module = device.createShaderModule({
    code: /*wgsl*/ `
 struct Record{w:array<u32,${PATH_BYTES / 4}>}
 @group(0) @binding(0) var<storage,read> src:array<Record>;
 @group(0) @binding(1) var<storage,read_write> dst:array<Record>;
 struct Scratch{count:array<atomic<u32>,${bins}>,index:array<u32>}
 @group(0) @binding(2) var<storage,read_write> map:Scratch;
 fn bucket(i:u32)->u32{
   let mass=bitcast<f32>(src[i].w[11])/f32(max(1u,src[i].w[7]));
   return 32u*(src[i].w[6]-1u)+u32(clamp(8.-mass*4.,0.,31.));
 }
 @compute @workgroup_size(64) fn vote(@builtin(global_invocation_id) id:vec3u){
   let i=id.x;if i>=arrayLength(&src)||src[i].w[7]==0u{return;}
   map.index[i]=atomicAdd(&map.count[bucket(i)],1u);
 }
 @compute @workgroup_size(1) fn scan(){
   var sum=0u;
   for(var i=0u;i<${bins}u;i++){sum+=atomicExchange(&map.count[i],sum);}
 }
 fn dest(i:u32)->u32{
   return atomicLoad(&map.count[bucket(i)])+map.index[i];
 }
 @compute @workgroup_size(64) fn relocate(@builtin(global_invocation_id) id:vec3u){
   let i=id.x;if i>=arrayLength(&src)||src[i].w[7]==0u{return;}
   let j=dest(i);if j>=arrayLength(&dst){return;}
   dst[j]=src[i];
   if src[i].w[6]==1u{return;}
   for(var k=0u;k<2u;k++){
     let c=src[i].w[k];if (c&0x80000000u)!=0u{continue;}
     if c>=arrayLength(&src)||src[c].w[7]==0u||src[c].w[15]!=src[i].w[k+2u]||src[c].w[6]>=src[i].w[6]{
        dst[j].w[7]=0u;return;
     }
     dst[j].w[k]=dest(c);
   }
 }`,
  });
  const layout = device.createBindGroupLayout({
    entries: [source, target, scratch].map((_, binding) => ({
      binding,
      visibility: GPUShaderStage.COMPUTE,
      buffer: { type: binding ? 'storage' : 'read-only-storage' },
    })),
  });
  const pipelines = device.createPipelineLayout({ bindGroupLayouts: [layout] });
  const group = device.createBindGroup({
    layout,
    entries: [source, target, scratch].map((buffer, binding) => ({
      binding,
      resource: { buffer },
    })),
  });
  const pass = encoder.beginComputePass();
  pass.setBindGroup(0, group);
  for (const entryPoint of ['vote', 'scan', 'relocate']) {
    pass.setPipeline(
      device.createComputePipeline({
        layout: pipelines,
        compute: { module, entryPoint },
      })
    );
    pass.dispatchWorkgroups(entryPoint === 'scan' ? 1 : Math.ceil(n / 64));
  }
  pass.end();
  device.queue.submit([encoder.finish()]);
  scratch.destroy();
}
