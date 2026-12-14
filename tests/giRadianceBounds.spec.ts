import { expect, it } from 'vitest';
import { createGPU } from '../src/gpu';
import { defaultSettings } from '../src/store';
import { pointPoolWGSL } from '../src/pointPool';
import { cacheGIShader } from '../src/shaders/cacheGI';
import { stableCacheGIAddress } from '../src/shaders/cacheGIStable';
import { giPriorShader } from './support/giPrior';
import { cacheGIPublishLookup } from '../src/shaders/cacheGIPublishLookup';
import { cacheReconstructionMathWGSL } from '../src/shaders/cacheReconstruction';
import { cacheCellSignatureWGSL } from '../src/shaders/cacheCellSignature';
import {
  radianceGradientMathWGSL,
  radianceGradientShader,
} from '../src/shaders/radianceGradient';

function declaration(source: string, name: string) {
  const start = source.indexOf(`fn ${name}(`);
  if (start < 0) throw Error('Missing production GI lookup function');
  let end = source.indexOf('{', start) + 1;
  let depth = 1;
  while (depth && end < source.length) {
    if (source[end] === '{') depth++;
    if (source[end] === '}') depth--;
    end++;
  }
  return source.slice(start, end);
}

it('bounds GI and warm-prior Taylor colors using accepted candidates without extra lookups', async () => {
  const cases = 6,
    words = 19,
    points = cases * 4;
  const data = new Uint32Array(4 + points * (words + 2));
  const values = new Float32Array(data.buffer);
  const expected = [
    [1.5, 0.8, 1.2],
    [2, 1.7, 0.9],
    [100, 100, 100],
    [5, 5, 5],
    [3, 2, 1],
    [-2, 4, 6],
  ];
  const distances = [0.3, 0.2, 0.1, 0.04];
  data.set([points, 0, points, 0]);
  for (let scenario = 0; scenario < cases; scenario++) {
    for (let k = 0; k < 4; k++) {
      const point = scenario * 4 + k,
        at = 4 + point * words;
      values.set([distances[k], 0, 4], at);
      data[at + 3] = 1;
      data[at + 7] = 0x80000002;
      data[at + 8] = 1;
      data[at + 9] = 4;
      data[at + 10] = 4;
      const color =
        scenario <= 1
          ? [
              [3, 3, 3],
              [4, 0.2, 0.2],
              [4, 3, 0.2],
              [1.5, 1.5, 1],
            ][k]
          : scenario === 2
            ? [
                [1, 1, 1],
                [2, 2, 2],
                [2, 2, 2],
                [1.5, 1.5, 1.5],
              ][k]
            : scenario === 3
              ? [0, 0, 0]
              : scenario === 4
                ? [0.4, 0.3, 0.2]
                : [-1, 2, 3];
      values.set(color, at + 4);
      if (k === 3)
        values.set(
          color.map(
            (value, c) => (value - expected[scenario][c]) / distances[k]
          ),
          at + 13
        );
      data[4 + points * words + point] = 1;
    }
  }
  const settings = {
    ...defaultSettings,
    reprojection: { ...defaultSettings.reprojection, secondaryViews: false },
    gi: { ...defaultSettings.gi, enabled: true },
  };
  const lookupSource = cacheGIShader(settings, {
    primarySlots: 1,
    recordWords: words,
    primaryFresh: 0,
  });
  const lookupStruct = lookupSource.match(/struct GILookup\{[^}]+\}/)![0];
  const probeSource = stableCacheGIAddress(words);
  const probeStruct = probeSource.match(/struct GIProbe\{[^}]+\}/)![0];
  const derivativeSource = radianceGradientShader(words);
  const chart = derivativeSource.slice(
    derivativeSource.indexOf('struct RadianceGradientChart'),
    derivativeSource.indexOf('fn radianceGradientSampleAt')
  );
  const gpu = await createGPU(new OffscreenCanvas(1, 1).getContext('webgpu')!);
  const pool = gpu.createStorageBuffer(
    data.byteLength,
    'Bounded GI RGB fixtures',
    GPUBufferUsage.COPY_DST
  );
  const output = gpu.createStorageBuffer(
    cases * 64,
    'Bounded GI RGB results',
    GPUBufferUsage.COPY_SRC
  );
  const readback = gpu.device.createBuffer({
    size: output.size,
    usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
  });
  gpu.device.queue.writeBuffer(pool, 0, data);
  gpu.device.pushErrorScope('validation');
  try {
    const pipeline = gpu.computePipeline({
      shader: (x) => `
        struct FacePoint{texture:u32}struct FitFace{e1:vec3f,e2:vec3f,points:array<FacePoint,3>}
        struct FitModel{inverseWorld:mat4x4f}struct Config{bounds:vec4f,pad:vec4u}
        struct Parameters{warmStart:u32}struct Frame{counter:u32}
        struct HistorySample{position:vec3f,faceIdx:u32,objectIdx:u32,frontFace:u32}
        struct Ray{pos:vec3f,dir:vec3f}struct BVHIntersectionResult{hit:bool,barycentric:vec3f,faceIdx:u32,objectIdx:u32}
        struct Geometry{position:vec3f,depth:f32,faceIdx:u32,objectIdx:u32}
        struct Result{lookup:vec4f,prior:vec4f,publish:vec4f,visits:vec4u}
        var<private> faces:array<FitFace,3>;var<private> models:array<FitModel,3>;var<private> uvs:array<vec2f,3>;
        var<private> selected:u32;var<private> visits:u32;var<private> rescueConfig:Config;var<private> giParameters:Parameters;var<private> frame:Frame;
        const CACHE_NONE=0xffffffffu;const MISS_OBJECT=0xffffffffu;const viewport=vec2u(16);
        const viewMatrix=mat4x4f(vec4f(1,0,0,0),vec4f(0,1,0,0),vec4f(0,0,1,0),vec4f(0,0,0,1));
        ${pointPoolWGSL(words)}${radianceGradientMathWGSL}${chart}${cacheReconstructionMathWGSL}${cacheCellSignatureWGSL}
        ${x.bindVarBuffer('storage', 'pointPool:PointPool', pool)}
        ${x.bindVarBuffer('storage', 'output:array<Result>', output)}
        fn cacheInDomain(point:HistorySample)->bool{return true;}
        fn cacheCoordinates(point:HistorySample,plane:u32,previous:bool)->vec3f{return vec3f(.5,.5,1);}
        fn cacheGIPlaneLayers(plane:u32)->u32{return 1u;}
        fn cacheLayerSize(plane:u32,layer:u32)->vec2u{return vec2u(1);}
        fn cacheLayerXY(uv:vec2f,plane:u32,layer:u32)->vec2f{return uv;}
        fn cacheCell(plane:u32,xy:vec2u,layer:u32)->u32{return 0u;}
        fn cacheCount(cell:u32)->u32{return select(4u,1u,selected==4u);}
        fn cachePackedCounts(cell:u32)->u32{return cacheCount(cell);}
        fn cacheCurrentCellPoints(cell:u32)->vec2u{return vec2u(0);}
        fn cacheCurrentCellPoint(range:vec2u,k:u32)->u32{visits++;return selected*4u+select(k,3u,selected==4u)+1u;}
        fn worldNormalForGeometry(geometry:Geometry)->vec3f{return vec3f(0,0,1);}
        // Isolate spatial fitting with a single shared direction.
        fn giMatchesDirection(point:HistorySample,index:u32)->bool{return true;}
        fn giCompatibleDirection(point:HistorySample,index:u32)->bool{return true;}
        fn giFind(point:HistorySample)->u32{return CACHE_NONE;}
        ${declaration(derivativeSource, 'radianceGradientPointAt')}
        ${probeStruct}${declaration(probeSource, 'giProbeHandle')}
        ${lookupStruct}${declaration(lookupSource, 'giLookupResult')}
        ${giPriorShader(true, false, false, true, true)}
        ${cacheGIPublishLookup(words, false, false, true)}
        @compute @workgroup_size(1)fn main(@builtin(global_invocation_id) id:vec3u){
          selected=id.x;rescueConfig.bounds=vec4f(1,1,.01,100);rescueConfig.pad.w=1u;
          giParameters.warmStart=1u;frame.counter=4u;
          faces[1].e1=vec3f(1,0,0);faces[1].e2=vec3f(0,1,0);
          for(var k=0u;k<3u;k++){faces[1].points[k].texture=k;}
          models[2].inverseWorld=viewMatrix;uvs[0]=vec2f(0);uvs[1]=vec2f(1,0);uvs[2]=vec2f(0,1);
          let point=HistorySample(vec3f(0,0,4),1u,2u,1u);
          let hit=BVHIntersectionResult(true,vec3f(0),1u,2u);let ray=Ray(point.position,vec3f(0,0,-1));
          visits=0u;let lookup=giLookupResult(hit,ray);let lookupVisits=visits;
          visits=0u;let prior=giRetainedPrior(point,false);let priorVisits=visits;
          visits=0u;let publish=giFindPublish(point);let publishVisits=visits;
          output[id.x]=Result(vec4f(lookup.radiance,f32(lookup.slot!=CACHE_NONE)),vec4f(prior.radiance,f32(prior.found)),vec4f(publish.prior,f32(publish.priorFound)),vec4u(lookupVisits,priorVisits,publishVisits,0u));
        }
      `,
    });
    const encoder = gpu.device.createCommandEncoder();
    gpu.computePass(encoder, {}, (pass) => {
      pass.setPipeline(pipeline.pipeline);
      pipeline.bindGroups.forEach((group, i) => pass.setBindGroup(i, group));
      pass.dispatchWorkgroups(cases);
    });
    encoder.copyBufferToBuffer(output, readback);
    gpu.device.queue.submit([encoder.finish()]);
    await readback.mapAsync(GPUMapMode.READ);
    const error = await gpu.device.popErrorScope();
    expect(error?.message ?? '').toBe('');
    const raw = new Uint32Array(readback.getMappedRange());
    const result = new Float32Array(raw.buffer);
    for (let scenario = 0; scenario < cases; scenario++) {
      const at = scenario * 16;
      expect(Array.from(raw.slice(at + 12, at + 15))).toEqual(
        Array(3).fill(scenario === 4 ? 1 : 4)
      );
      for (let path = 0; path < 3; path++) {
        const base = at + path * 4;
        expect(result[base + 3]).toBe(1);
        const color = Array.from(result.slice(base, base + 3));
        if (scenario === 0) {
          expect(color[0] + 1e-5).toBeGreaterThanOrEqual(color[1]);
          expect(color[1] + 1e-5).toBeGreaterThanOrEqual(color[2]);
          expect(color[1]).toBeGreaterThan(0.8);
          expect(color[2]).toBeLessThan(1.2);
        } else {
          const target =
            scenario === 1
              ? expected[scenario]
              : scenario === 2
                ? [2, 2, 2]
                : scenario === 3
                  ? [0, 0, 0]
                  : scenario === 4
                    ? [0.4, 0.3, 0.2]
                    : expected[scenario];
          target.forEach((value, c) => expect(color[c]).toBeCloseTo(value, 5));
        }
      }
    }
    readback.unmap();
  } finally {
    readback.destroy();
    gpu.dispose();
  }
}, 60000);
