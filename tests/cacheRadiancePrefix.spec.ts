import { expect, it } from 'vitest';
import { createGPU } from '../src/gpu';
import { patchCodec, patchLayout, patchMembers } from '../src/gaussian';
import { gaussianPatchShader } from '../src/shaders/gaussianPatch';
import { rayCacheWGSL } from '../src/rays/cache';
import { cacheRecordWords } from '../src/store';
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

it('rejects out-of-range prefixes and gives sparse or broad Gaussian hits a fresh continuation', async () => {
  const settings = structuredClone(testSettings);
  settings.rayBudget.enabled = true;
  settings.reprojection.secondaryPlanes = true;
  settings.gi.enabled = true;
  const words = cacheRecordWords(settings);
  const f = patchLayout(words);
  const gaussian = gaussianPatchShader(true);
  const source = declaration(
    rayCacheWGSL(settings, 1, 2, false),
    'rayCachedRadiance'
  );
  const gpu = await createGPU(new OffscreenCanvas(1, 1).getContext('webgpu')!);
  const output = gpu.createStorageBuffer(
    7 * 16,
    'Patch query results',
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
      struct Frame{counter:u32,sceneTime:f32}struct Config{pad:vec4u}
      var<private> frame:Frame;var<private> rescueConfig:Config;
      struct GIState{updates:u32,lastUpdate:u32,unused:u32,flags:u32}
      struct HistorySample{position:vec3f,faceIdx:u32,contribution:vec3f,objectIdx:u32,birth:u32,priority:u32,weight:f32,frontFace:u32,direction:vec3f,directionPDF:f32,directionDirect:vec3f,directionUpdates:u32,gi:GIState,giError:f32,${patchMembers}}
      ${patchCodec('auxSparse', words)}
      ${['patchIndex', 'patchSupports', 'patchFit'].map((n) => declaration(gaussian, n)).join('\n')}
      var<private> raw:array<u32,${words}>;
      var<private> loads:u32;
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
      fn cacheCount(cell:u32)->u32{return 1u;}
      fn cacheCurrentCellPoints(cell:u32)->vec2u{return vec2u(0);}
      fn cacheCurrentCellPoint(r:vec2u,k:u32)->u32{return k+1u;}
      fn pointPoolReferenced(id:u32)->bool{return true;}
      fn pointPoolReconstructed(id:u32)->bool{return false;}
      fn pointPoolRecordWord(id:u32,field:u32)->u32{return raw[field];}
      fn pointPoolReadRecord(id:u32,n:u32)->array<u32,${words}>{loads++;return raw;}
      ${source}
      @compute @workgroup_size(1)fn main(@builtin(global_invocation_id) id:vec3u){
        frame.counter=1u;rescueConfig.pad.w=1u;draw=.5;
        var s:HistorySample;s.directionPDF=1.;s.directionOutgoing=vec3f(0,0,1);
        s.frontFace=1u;s.birth=1u;s.gi.lastUpdate=1u;
        s.directionUpdates=2u;s.patchEvidence=2.;s.patchWeight=2.;
        s.directionTransport=vec3f(1);s.directionDirect=vec3f(7);
        raw=auxSparseEncode(s);
        if id.x==1u{raw[${f.mean}]=bitcast<u32>(.01);}
        if id.x==2u{raw[${f.mean}]=bitcast<u32>(.004);}
        if id.x==3u||id.x==4u{raw[${f.covariance}]=bitcast<u32>(.0001);}
        if id.x==4u{raw[${f.evidence}]=bitcast<u32>(100.);}
        if id.x==5u{raw[3]=1u;}
        if id.x==6u{raw[${f.direction + 7}]=1u;}
        let hit=BVHIntersectionResult(true,vec3f(1,0,0),0u,0u);
        let r=rayCachedRadiance(hit,Ray(vec3f(0),vec3f(0,0,-1)));
        output[id.x]=vec4f(f32(loads),f32(r.found),r.radiance.xy);
      }
    `,
    });
    const encoder = gpu.device.createCommandEncoder();
    gpu.computePass(encoder, {}, (pass) => {
      pass.setPipeline(pipeline.pipeline);
      pipeline.bindGroups.forEach((group, index) =>
        pass.setBindGroup(index, group)
      );
      pass.dispatchWorkgroups(7);
    });
    encoder.copyBufferToBuffer(output, readback);
    gpu.device.queue.submit([encoder.finish()]);
    await readback.mapAsync(GPUMapMode.READ);
    const data = new Float32Array(readback.getMappedRange());
    // Each case has one candidate, so normalized mixture weight alone
    // could never distinguish the first five queries.
    expect(Array.from(data)).toEqual([
      1,
      1,
      1,
      1, // tight, centered
      0,
      0,
      0,
      0, // outside the marginal UV bound
      1,
      0,
      0,
      0, // four standard deviations from the center
      1,
      0,
      0,
      0, // centered but spread over a wide footprint
      1,
      1,
      1,
      1, // same footprint supported by many observations
      0,
      0,
      0,
      0, // another triangle
      0,
      0,
      0,
      0, // singleton
    ]);
    readback.unmap();
  } finally {
    readback.destroy();
    output.destroy();
    gpu.dispose();
  }
}, 60000);
