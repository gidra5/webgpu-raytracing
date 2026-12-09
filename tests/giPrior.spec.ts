import { expect, it } from 'vitest';
import { createGPU } from '../src/gpu';
import { giPriorWGSL } from '../src/shaders/giPrior';

it('accepts only mature, local, same-triangle and same-side GI priors', async () => {
  const gpu = await createGPU(
    document.createElement('canvas').getContext('webgpu')!
  );
  const out = gpu.createStorageBuffer(
      12 * 16,
      'GI prior compatibility results',
      GPUBufferUsage.COPY_SRC
    ),
    read = gpu.device.createBuffer({
      size: out.size,
      usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
    });
  gpu.device.pushErrorScope('validation');
  try {
    const job = gpu.computePipeline({
      shader: (x) => `
 struct GIState{updates:u32,lastUpdate:u32} struct HistorySample{position:vec3f,contribution:vec3f,objectIdx:u32,faceIdx:u32,frontFace:u32,birth:u32,gi:GIState}
 struct Params{warmStart:u32}struct Frame{counter:u32}struct Config{bounds:vec4f,pad:vec4u}
 var<private> giParameters:Params;var<private> frame:Frame;var<private> rescueConfig:Config;var<private> candidate:HistorySample;
 const viewport=vec2u(100);const viewMatrix=mat4x4f(vec4f(1,0,0,0),vec4f(0,1,0,0),vec4f(0,0,1,0),vec4f(0,0,0,1));
 fn cacheCoordinates(point:HistorySample,plane:u32,previous:bool)->vec3f{return vec3f(.5,.5,2);}
 fn cacheGIPlaneSize(plane:u32)->vec2u{return vec2u(1);}fn cacheGIPlaneLayers(plane:u32)->u32{return 1u;}
 fn cacheLayerSize(plane:u32,layer:u32)->vec2u{return vec2u(1);}fn cacheLayerXY(xy:vec2f,plane:u32,layer:u32)->vec2f{return xy;}
 fn cacheCell(plane:u32,xy:vec2u,layer:u32)->u32{return 0u;}fn cacheBase(cell:u32)->u32{return 0u;}fn cacheCount(cell:u32)->u32{return 1u;}
 fn giLoad(slot:u32)->HistorySample{return candidate;}
 ${giPriorWGSL}
 ${x.bindVarBuffer('storage', 'result:array<vec4f>', out)}
 @compute @workgroup_size(1) fn main(@builtin(global_invocation_id) id:vec3u){
 giParameters.warmStart=1u;frame.counter=10u;rescueConfig.bounds=vec4f(1,1,.01,100);rescueConfig.pad.w=1u;
 var point:HistorySample;point.position=vec3f(0,0,-2);point.objectIdx=2u;point.faceIdx=3u;point.frontFace=1u;
 candidate=point;candidate.position.x=.01;candidate.birth=1u;candidate.gi=GIState(20u,9u);candidate.contribution=vec3f(.5,.3,.1);
 switch id.x{
 case 1u:{candidate.objectIdx=3u;}case 2u:{candidate.faceIdx=4u;}case 3u:{candidate.frontFace=0u;}
 case 4u:{candidate.position.x=1.;}case 5u:{candidate.gi.updates=3u;}case 6u:{candidate.birth=11u;}
 case 7u:{candidate.gi.lastUpdate=0u;}case 8u:{candidate.gi.lastUpdate=11u;}
 case 9u:{giParameters.warmStart=0u;}case 10u:{frame.counter=0u;}case 11u:{candidate.gi.lastUpdate=11u;}default:{}
 }
 let prior=giRetainedPrior(point,id.x!=11u);result[id.x]=vec4f(prior.radiance,f32(prior.found));
 }`,
    });
    const encoder = gpu.device.createCommandEncoder();
    gpu.computePass(encoder, {}, (p) => {
      p.setPipeline(job.pipeline);
      job.bindGroups.forEach((g, i) => p.setBindGroup(i, g));
      p.dispatchWorkgroups(12);
    });
    encoder.copyBufferToBuffer(out, read);
    gpu.device.queue.submit([encoder.finish()]);
    await read.mapAsync(GPUMapMode.READ);
    const error = await gpu.device.popErrorScope();
    expect(error?.message ?? '').toBe('');
    const data = new Float32Array(read.getMappedRange());
    for (let i = 0; i < 12; i++) {
      expect(data[i * 4 + 3], 'compatibility case ' + i).toBe(
        i === 0 || i === 11 ? 1 : 0
      );
    }
    expect(data[0]).toBe(0.5);
  } finally {
    read.destroy();
    gpu.dispose();
  }
});
