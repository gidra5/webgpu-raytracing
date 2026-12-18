import { expect, it } from 'vitest';
import { createGPU } from '../src/gpu';
import { rayCacheWGSL } from '../src/rays/cache';
import { testSettings } from './support/appState';

function declaration(source: string, name: string) {
  const start = source.indexOf(`fn ${name}(`);
  if (start < 0) throw Error('Missing production cached radiance function');
  let end = source.indexOf('{', start) + 1;
  let depth = 1;
  while (depth && end < source.length) {
    if (source[end] === '{') depth++;
    if (source[end] === '}') depth--;
    end++;
  }
  return source.slice(start, end);
}

it('mixes conditional indirect estimates and leaves direct light and emission to the actual hit', async () => {
  const settings = {
    ...testSettings,
    rayBudget: { ...testSettings.rayBudget, enabled: true },
    reprojection: { ...testSettings.reprojection, secondaryPlanes: true },
    gi: { ...testSettings.gi, enabled: true },
  };
  const source = declaration(
    rayCacheWGSL(settings, 1, 2, false, 1),
    'rayCachedRadiance'
  );
  const gpu = await createGPU(new OffscreenCanvas(1, 1).getContext('webgpu')!);
  const output = gpu.createStorageBuffer(
    4 * 16,
    'Indirect mixture',
    GPUBufferUsage.COPY_SRC
  );
  const readback = gpu.device.createBuffer({
    size: output.size,
    usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
  });
  try {
    const pipeline = await gpu.computePipelineAsync({
      shader: (x) => `
      const f32max=3.402823466e+38;
      struct Frame{counter:u32}struct Config{pad:vec4u}
      var<private> frame:Frame;var<private> rescueConfig:Config;
      struct GI{lastUpdate:u32}
      struct HistorySample{position:vec3f,objectIdx:u32,birth:u32,gi:GI,patchGain:vec3f,contribution:vec3f,directionDirect:vec3f,directionTransport:vec3f,patchEvidence:f32}
      struct Ray{pos:vec3f,dir:vec3f}
      struct BVHIntersectionResult{hit:bool,barycentric:vec3f,faceIdx:u32,objectIdx:u32}
      struct Geometry{p:vec3f,w:f32,f:u32,o:u32}
      struct RayCachedRadiance{found:bool,radiance:vec3f}
      ${x.bindVarBuffer('storage', 'output:array<vec4f>', output)}
      fn worldNormalForGeometry(g:Geometry)->vec3f{return vec3f(0,0,1);}
      var<private> draw:f32;
      fn independent1D(dimension:u32)->f32{return draw;}
      fn directionalPack(d:vec3f)->vec2f{return d.xy;}
      fn cacheCoordinates(s:HistorySample,p:u32,prev:bool)->vec3f{return vec3f(.5,.5,1);}
      fn cacheGIPlaneLayers(p:u32)->u32{return 1u;}
      fn cacheLayerSize(p:u32,d:u32)->vec2u{return vec2u(1);}
      fn cacheLayerXY(xy:vec2f,p:u32,d:u32)->vec2f{return xy;}
      fn cacheCell(p:u32,xy:vec2u,d:u32)->u32{return 0u;}
      fn cacheCount(cell:u32)->u32{return 2u;}
      fn cacheCurrentCellPoints(cell:u32)->vec2u{return vec2u(0);}
      fn cacheCurrentCellPoint(r:vec2u,k:u32)->u32{return k+1u;}
      fn pointPoolReferenced(id:u32)->bool{return true;}
      fn pointPoolReconstructed(id:u32)->bool{return false;}
      fn pointPoolRecordWord(id:u32,field:u32)->u32{
        if field==7u{return 0x80000000u;}
        if field==3u{return 0u;}
        return 2u;
      }
      fn pointPoolReadRecord(id:u32,n:u32)->u32{return id;}
      fn auxSparseDecode(id:u32)->HistorySample{
        var s:HistorySample;
        s.birth=1u;s.gi.lastUpdate=1u;s.patchEvidence=select(1.,3.,id==1u);
        s.directionDirect=vec3f(100);s.directionTransport=select(vec3f(2,0,1),vec3f(0,4,1),id==1u);
        s.contribution=vec3f(1);s.patchGain=vec3f(.5);
        return s;
      }
      fn patchSupports(s:HistorySample,wo:vec3f)->bool{return true;}
      fn patchFit(s:HistorySample,q:vec4f,o:bool,b:mat2x4f,strict:bool)->vec4f{
        if !strict||q.x>.0015{return vec4f(0);}
        return vec4f(1,1,1+1000.*q.x,select(1.,.5,s.patchEvidence>1.));
      }
      ${source}
      @compute @workgroup_size(1)fn main(@builtin(global_invocation_id) id:vec3u){
        frame.counter=1u;rescueConfig.pad.w=1u;
        draw=select(.7,.8,id.x==3u);
        let hit=BVHIntersectionResult(true,vec3f(1,.001*f32(id.x%3u),0),0u,0u);
        let r=rayCachedRadiance(hit,Ray(vec3f(0),vec3f(0,0,-1)));
        output[id.x]=vec4f(r.radiance,f32(r.found));
      }
    `,
    });
    const encoder = gpu.device.createCommandEncoder();
    gpu.computePass(encoder, {}, (pass) => {
      pass.setPipeline(pipeline.pipeline);
      pipeline.bindGroups.forEach((group, index) =>
        pass.setBindGroup(index, group)
      );
      pass.dispatchWorkgroups(4);
    });
    encoder.copyBufferToBuffer(output, readback);
    gpu.device.queue.submit([encoder.finish()]);
    await readback.mapAsync(GPUMapMode.READ);
    const data = new Float32Array(readback.getMappedRange());
    // Component weights 1 and 1.5, plus an in-support shift scaled by gain.
    [0.8, 2.4, 1, 1, 0.8, 2.4, 1.5, 1, 0, 0, 0, 0, 0, 0, 0, 0].forEach((v, i) =>
      expect(data[i]).toBeCloseTo(v, 5)
    );
    readback.unmap();
  } finally {
    readback.destroy();
    output.destroy();
    gpu.dispose();
  }
}, 60000);
