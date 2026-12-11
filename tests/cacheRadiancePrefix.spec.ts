import { expect, it } from 'vitest';
import { createGPU } from '../src/gpu';
import { rayCacheWGSL } from '../src/rays/cache';
import {
  specularQueryWGSL,
  specularStatisticsWGSL,
} from '../src/rays/connections';
import { sampleHistoryTypes } from '../src/shaders/sampleHistory';
import {
  sparseHistoryLayout,
  sparseRecordFields,
  sparseSampleCodec,
} from '../src/sparseHistory';
import { cacheRecordWords, ShadingModel } from '../src/store';
import { testSettings } from './support/appState';

function declaration(source: string, name: string) {
  const start = source.indexOf(`fn ${name}(`);
  if (start < 0) throw Error('Missing production helper ' + name);
  let end = source.indexOf('{', start) + 1,
    depth = 1;
  while (depth) {
    if (source[end] === '{') depth++;
    else if (source[end] === '}') depth--;
    end++;
  }
  return source.slice(start, end);
}

it('loads optical payloads only for inexact completed-cache queries and preserves reuse corrections', async () => {
  const settings = structuredClone(testSettings);
  settings.rayBudget.enabled = true;
  settings.reprojection.secondaryPlanes = true;
  settings.reprojection.pathReprojection = true;
  settings.directionalSamples = true;
  settings.shadingModel = ShadingModel.MetallicRoughness;
  settings.reconstructionOptions.storeJacobian = false;
  settings.reconstructionOptions.storeHessian = false;
  const words = cacheRecordWords(settings),
    fields = sparseRecordFields(words);
  expect(words).toBe(127);
  const layout = sparseHistoryLayout(
    [{ width: 1, height: 1, layers: 1 }],
    1,
    words,
    true
  );
  const cached = declaration(
    rayCacheWGSL(settings, 1, 2, true),
    'rayCachedRadiance'
  );
  const gpu = await createGPU(new OffscreenCanvas(1, 1).getContext('webgpu')!);
  const output = gpu.createStorageBuffer(
    4 * 20 * 4,
    'Cached radiance prefix results',
    GPUBufferUsage.COPY_SRC
  );
  const read = gpu.device.createBuffer({
    size: output.size,
    usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
  });
  const errors: string[] = [];
  gpu.device.addEventListener('uncapturederror', (event) =>
    errors.push(event.error.message)
  );
  try {
    const pipeline = await gpu.computePipelineAsync({
      shader: (bindings) => `
      ${sampleHistoryTypes(1, 1, false, 0, undefined, false, true, false, layout)}
      ${sparseSampleCodec('auxSparse', words)}
      const CACHE_NONE=0xffffffffu;const f32max=3.402823e38;const CONNECTION_RESOLVED=0x80000000u;const CONNECTION_CLOSED=0x40000000u;
      struct Ray{pos:vec3f,dir:vec3f}struct BVHIntersectionResult{hit:bool,barycentric:vec3f,faceIdx:u32,objectIdx:u32}struct Geometry{point:vec3f,weight:f32,face:u32,object:u32}
      struct RayCachedRadiance{found:bool,radiance:vec3f}struct OpticalEvaluation{valid:bool,radiance:vec3f,connection:SpecularConnection}
      struct Config{pad:vec4u}struct Frame{counter:u32}struct Job{serial:u32}struct Context{vertex:u32}
      var<private> rescueConfig:Config;var<private> frame:Frame;var<private> rayJob:Job;var<private> sampleContext:Context;const seed=3u;
      var<private> pointWords:array<u32,${words}>;var<private> opticalReads:u32;var<private> evaluations:u32;var<private> payloadValid:u32;var<private> draw:f32;
      var<private> rayCachedConnection:SpecularConnection;var<private> rayCacheScale:f32;var<private> rayCacheOffset:vec3f;
      ${bindings.bindVarBuffer('storage', 'output:array<f32>', output)}
      fn pointPoolLoad(at:u32)->u32{if at>=${fields.optical}u{opticalReads++;}return pointWords[at];}
      fn pointPoolRecordWord(point:u32,field:u32)->u32{return pointPoolLoad(point*${words}u+field);}
      fn pointPoolReadRecord(point:u32,count:u32)->array<u32,${words}>{var raw:array<u32,${words}>;for(var k=0u;k<count;k++){raw[k]=pointPoolLoad(point*${words}u+k);}return raw;}
      fn pointPoolReferenced(point:u32)->bool{return point==0u;}fn pointPoolReconstructed(point:u32)->bool{return false;}
      fn connectionReflective(face:u32)->bool{return true;}
      fn worldNormalForGeometry(g:Geometry)->vec3f{return vec3f(0,0,1);}
      fn cacheKind(plane:u32)->u32{return 0u;}fn cacheCoordinates(s:HistorySample,plane:u32,previous:bool)->vec3f{return vec3f(.5,.5,1);}
      fn cacheGIPlaneLayers(plane:u32)->u32{return 1u;}fn cacheLayerSize(plane:u32,layer:u32)->vec2u{return vec2u(1);}
      fn cacheLayerXY(p:vec2f,plane:u32,layer:u32)->vec2f{return p;}fn cacheCell(plane:u32,p:vec2u,layer:u32)->u32{return 0u;}
      fn cacheCurrentCellPoints(cell:u32)->u32{return 0u;}fn cacheCount(cell:u32)->u32{return 1u;}fn cacheCurrentCellPoint(range:u32,k:u32)->u32{return 1u;}
      fn rayTargetUnit(value:u32)->f32{return .25;}fn independent1D(dimension:u32)->f32{return draw;}
      fn opticalCanReproject(s:HistorySample,p:vec3f,outgoing:vec3f)->bool{return true;}
      fn opticalEvaluate(s:HistorySample,p:vec3f,outgoing:vec3f)->OpticalEvaluation{
        evaluations++;let valid=s.optical.signature==0x80000001u&&s.optical.radius==.25&&s.optical.event==2u&&s.optical.data[0]==91u&&s.optical.data[83]==OPTICAL_PLANAR_MAGIC&&s.directionObservations==7u;payloadValid=u32(valid);
        var connection=s.connection;connection.weight=vec3f(7,8,9);connection.direct=vec3f(10,11,12);return OpticalEvaluation(valid,vec3f(41,42,43),connection);
      }
      ${specularQueryWGSL}
      ${declaration(specularStatisticsWGSL, 'specularReusePlan')}
      ${cached}
      @compute @workgroup_size(1)fn main(@builtin(global_invocation_id) id:vec3u){
        var sample:HistorySample;sample.frontFace=1u;sample.direction=vec3f(0,0,1);sample.directionOutgoing=vec3f(0,0,1);sample.directionTransport=vec3f(2,3,4);sample.directionPDF=-1.;sample.directionDirect=vec3f(1,2,3);sample.contribution=vec3f(5,6,7);sample.birth=1u;sample.directionUpdates=1u;sample.directionObservations=7u;
        sample.connection=SpecularConnection(vec3f(4,5,6),vec3f(0,0,1),vec3f(2,4,6),vec3f(.5,1,2),3u,4u,CONNECTION_RESOLVED|2u,7u);
        sample.optical.signature=0x80000001u;sample.optical.radius=.25;sample.optical.event=2u;sample.optical.data[0]=91u;sample.optical.data[83]=OPTICAL_PLANAR_MAGIC;
        if id.x==2u{sample.position.x=.1;}if id.x==3u{sample.directionOutgoing=vec3f(1,0,0);}
        pointWords=auxSparseEncode(sample);rescueConfig.pad.w=1u;draw=select(.25,.75,(id.x&1u)!=0u);rayCacheScale=1.;rayCacheOffset=vec3f(0);
        let result=rayCachedRadiance(BVHIntersectionResult(true,vec3f(1,0,0),0u,0u),Ray(vec3f(0,0,1),vec3f(0,0,-1)));
        let at=id.x*20u;output[at]=f32(u32(result.found));output[at+1u]=f32(opticalReads);output[at+2u]=f32(evaluations);output[at+3u]=rayCacheScale;
        for(var c=0u;c<3u;c++){output[at+4u+c]=result.radiance[c];output[at+7u+c]=rayCacheOffset[c];output[at+10u+c]=rayCachedConnection.weight[c];output[at+13u+c]=rayCachedConnection.direct[c];}output[at+16u]=f32(payloadValid);
      }`,
    });
    const encoder = gpu.device.createCommandEncoder();
    gpu.computePass(encoder, {}, (pass) => {
      pass.setPipeline(pipeline.pipeline);
      pipeline.bindGroups.forEach((group, index) =>
        pass.setBindGroup(index, group)
      );
      pass.dispatchWorkgroups(4);
    });
    encoder.copyBufferToBuffer(output, read);
    gpu.device.queue.submit([encoder.finish()]);
    await read.mapAsync(GPUMapMode.READ);
    const values = new Float32Array(read.getMappedRange());
    for (let test = 0; test < 4; test++) {
      const at = test * 20,
        fresh = (test & 1) !== 0,
        inexact = test >= 2;
      expect(values[at]).toBe(Number(!fresh));
      if (inexact) expect(values[at + 1]).toBeGreaterThanOrEqual(87);
      else expect(values[at + 1]).toBe(0);
      expect(values[at + 2]).toBe(Number(inexact));
      expect(values[at + 3]).toBe(fresh ? 2 : 1);
      const baseline = inexact ? [41, 42, 43] : [11, 20, 31];
      expect(Array.from(values.slice(at + 4, at + 7))).toEqual(
        fresh ? [0, 0, 0] : baseline
      );
      expect(Array.from(values.slice(at + 7, at + 10))).toEqual(
        fresh ? baseline.map((v) => -v) : [0, 0, 0]
      );
      expect(Array.from(values.slice(at + 10, at + 13))).toEqual(
        inexact ? [7, 8, 9] : [4, 12, 24]
      );
      expect(Array.from(values.slice(at + 13, at + 16))).toEqual(
        inexact ? [10, 11, 12] : [2, 5, 11]
      );
      expect(values[at + 16]).toBe(Number(inexact));
    }
    expect(errors).toEqual([]);
    read.unmap();
  } finally {
    read.destroy();
    output.destroy();
    gpu.dispose();
  }
}, 60000);
