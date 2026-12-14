import { expect, it } from 'vitest';
import { createGPU } from '../src/gpu';
import { pointPoolWGSL } from '../src/pointPool';
import { stableCacheGIAddress } from '../src/shaders/cacheGIStable';
import { giPriorShader } from './support/giPrior';
import { cacheGIPublishLookup } from '../src/shaders/cacheGIPublishLookup';
import {
  radianceGradientMathWGSL,
  radianceGradientShader,
} from '../src/shaders/radianceGradient';

function declaration(source: string, name: string) {
  const start = source.indexOf(`fn ${name}(`);
  if (start < 0) throw Error('Missing production gradient function');
  let end = source.indexOf('{', start) + 1;
  let depth = 1;
  while (depth && end < source.length) {
    if (source[end] === '{') depth++;
    if (source[end] === '}') depth--;
    end++;
  }
  return source.slice(start, end);
}

it('fits affine RGB fields in mesh UV charts, handles missing UVs and rejects unsupported fits', async () => {
  const source = radianceGradientShader(19, false);
  const chart = source.slice(
    source.indexOf('struct RadianceGradientChart'),
    source.indexOf('fn radianceGradientSampleAt')
  );
  const gpu = await createGPU(new OffscreenCanvas(1, 1).getContext('webgpu')!);
  const output = gpu.createStorageBuffer(
    8 * 80,
    'UV radiance gradient regression',
    GPUBufferUsage.COPY_SRC
  );
  const readback = gpu.device.createBuffer({
    size: output.size,
    usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
  });
  gpu.device.pushErrorScope('validation');
  try {
    const pipeline = gpu.computePipeline({
      shader: (x) => `
        struct FacePoint{texture:u32}struct FitFace{e1:vec3f,e2:vec3f,points:array<FacePoint,3>}
        struct FitModel{inverseWorld:mat4x4f}struct Result{u:vec4f,v:vec4f,value:vec4f,chartU:vec4f,chartV:vec4f}
        var<private> faces:array<FitFace,1>;var<private> models:array<FitModel,1>;var<private> uvs:array<vec2f,3>;
        ${radianceGradientMathWGSL}${chart}
        ${x.bindVarBuffer('storage', 'output:array<Result>', output)}
        @compute @workgroup_size(1)fn main(@builtin(global_invocation_id) id:vec3u){
          faces[0].e1=vec3f(1,0,0);faces[0].e2=vec3f(0,1,0);
          for(var k=0u;k<3u;k++){faces[0].points[k].texture=k;}
          models[0].inverseWorld=mat4x4f(vec4f(1,0,0,0),vec4f(0,1,0,0),vec4f(0,0,1,0),vec4f(0,0,0,1));
          uvs[0]=vec2f(0);uvs[1]=vec2f(1,0);uvs[2]=vec2f(0,1);
          if id.x==1u{uvs[0]=vec2f(2,-3);uvs[1]=vec2f(4,-3.5);uvs[2]=vec2f(2.3,-.5);}
          if id.x==2u{uvs[1]=vec2f(0);uvs[2]=vec2f(0);}
          if id.x==3u{models[0].inverseWorld[0].x=.5;models[0].inverseWorld[1].y=1./3.;}
          if id.x==4u{faces[0].e2=vec3f(2,0,0);}
          let basis=radianceGradientChart(0u,0u);
          let points=array<vec2f,6>(vec2f(-.05,0),vec2f(.05,0),vec2f(0,-.04),vec2f(0,.04),vec2f(.03,.025),vec2f(-.03,-.025));
          let a=vec3f(2,-1,4);let b=vec3f(3,.5,-2);var fit:RadianceGradientFit;let scale=vec2f(.1);
          let count=select(6u,1u,id.x==6u);
          for(var k=0u;k<count;k++){
            var p=vec3f(points[k],0);if id.x==3u{p*=vec3f(2,3,1);}if id.x==5u{p.y=0.;}
            let uv=radianceGradientUV(basis,p);radianceGradientAdd(&fit,uv/scale,a*uv.x+b*uv.y,1.);
          }
          var gradient=radianceGradientSolve(fit,scale);let baseline=vec3f(1,2,3);var delta=vec3f(.02,-.015,0);
          if id.x==3u{delta*=vec3f(2,3,1);}if id.x==7u{gradient.u.x=bitcast<f32>(0x7f7ffff9u+id.x);}
          let value=radianceGradientTaylor(baseline,gradient.u,gradient.v,radianceGradientUV(basis,delta));
          output[id.x]=Result(vec4f(gradient.u,f32(gradient.valid)),vec4f(gradient.v,f32(basis.valid)),vec4f(value,1),vec4f(basis.u,0),vec4f(basis.v,0));
        }
      `,
    });
    const encoder = gpu.device.createCommandEncoder();
    gpu.computePass(encoder, {}, (pass) => {
      pass.setPipeline(pipeline.pipeline);
      pipeline.bindGroups.forEach((group, i) => pass.setBindGroup(i, group));
      pass.dispatchWorkgroups(8);
    });
    encoder.copyBufferToBuffer(output, readback);
    gpu.device.queue.submit([encoder.finish()]);
    await readback.mapAsync(GPUMapMode.READ);
    const error = await gpu.device.popErrorScope();
    expect(error?.message ?? '').toBe('');
    const values = new Float32Array(readback.getMappedRange());
    for (let i = 0; i < 4; i++) {
      expect(values[i * 20 + 3]).toBe(1);
      expect(values[i * 20 + 7]).toBe(1);
      [2, -1, 4].forEach((v, c) =>
        expect(values[i * 20 + c]).toBeCloseTo(v, 3)
      );
      [3, 0.5, -2].forEach((v, c) =>
        expect(values[i * 20 + 4 + c]).toBeCloseTo(v, 3)
      );
      const uv = i === 1 ? [0.0355, -0.0475] : [0.02, -0.015];
      [1, 2, 3].forEach((v, c) =>
        expect(values[i * 20 + 8 + c]).toBeCloseTo(
          v + [2, -1, 4][c] * uv[0] + [3, 0.5, -2][c] * uv[1],
          3
        )
      );
    }
    for (const i of [4, 5, 6]) {
      expect(values[i * 20 + 3]).toBe(0);
      expect(Array.from(values.slice(i * 20, i * 20 + 3))).toEqual([0, 0, 0]);
      expect(Array.from(values.slice(i * 20 + 4, i * 20 + 7))).toEqual([
        0, 0, 0,
      ]);
    }
    expect(values[4 * 20 + 7]).toBe(0);
    expect(Array.from(values.slice(7 * 20 + 8, 7 * 20 + 11))).toEqual([
      1, 2, 3,
    ]);
    readback.unmap();
  } finally {
    readback.destroy();
    gpu.dispose();
  }
}, 60000);

it('reconstructs only mature nearby points with the same triangle, instance and surface side', async () => {
  const source = radianceGradientShader(19, true);
  const probeSource = stableCacheGIAddress(19);
  const probeStruct = probeSource.match(/struct GIProbe\{[^}]+\}/)![0];
  const chart = source.slice(
    source.indexOf('struct RadianceGradientChart'),
    source.indexOf('fn radianceGradientSampleAt')
  );
  const cases = 10;
  const data = new Uint32Array(4 + cases * 21);
  const values = new Float32Array(data.buffer);
  data.set([cases, 0, cases, 0]);
  for (let i = 0; i < cases; i++) {
    const at = 4 + i * 19;
    values.set([i === 6 ? 5 : 0.12, 0.2, 4], at);
    data[at + 3] = i === 1 ? 2 : 1;
    values.set([i === 8 ? NaN : 2, 3, 4], at + 4);
    data[at + 7] = ((i === 2 ? 1 : 2) | (i === 3 ? 0 : 0x80000000)) >>> 0;
    data[at + 8] = 1;
    data[at + 9] = i === 4 ? 3 : 4;
    data[at + 10] = i === 5 ? 0 : 4;
    values.set([1, 2, 3, -0.5, 0.5, 1], at + 13);
    data[4 + cases * 19 + i] = i === 7 ? 0 : i === 9 ? 3 : 1;
  }
  const gpu = await createGPU(new OffscreenCanvas(1, 1).getContext('webgpu')!);
  const pool = gpu.createStorageBuffer(
    data.byteLength,
    'Gradient lookup point fixture',
    GPUBufferUsage.COPY_DST
  );
  gpu.device.queue.writeBuffer(pool, 0, data);
  const output = gpu.createStorageBuffer(
    cases * 48,
    'Gradient lookup results',
    GPUBufferUsage.COPY_SRC
  );
  const readback = gpu.device.createBuffer({
    size: output.size,
    usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
  });
  gpu.device.pushErrorScope('validation');
  try {
    const pipeline = gpu.computePipeline({
      shader: (x) => `
        struct FacePoint{texture:u32}struct FitFace{e1:vec3f,e2:vec3f,points:array<FacePoint,3>}
        struct FitModel{inverseWorld:mat4x4f}struct Config{bounds:vec4f,pad:vec4u}
        struct Parameters{warmStart:u32}struct Frame{counter:u32}
        struct Result{display:vec4f,prior:vec4f,publish:vec4f}
        struct HistorySample{position:vec3f,faceIdx:u32,objectIdx:u32,frontFace:u32}
        struct RadianceGradientLookup{found:bool,radiance:vec3f}
        var<private> faces:array<FitFace,3>;var<private> models:array<FitModel,3>;var<private> uvs:array<vec2f,3>;
        var<private> selected:u32;var<private> rescueConfig:Config;var<private> giParameters:Parameters;var<private> frame:Frame;
        const CACHE_NONE=0xffffffffu;const MISS_OBJECT=0xffffffffu;const viewport=vec2u(16);
        const viewMatrix=mat4x4f(vec4f(1,0,0,0),vec4f(0,1,0,0),vec4f(0,0,1,0),vec4f(0,0,0,1));
        ${pointPoolWGSL(19)}${radianceGradientMathWGSL}${chart}
        ${x.bindVarBuffer('storage', 'pointPool:PointPool', pool)}
        ${x.bindVarBuffer('storage', 'output:array<Result>', output)}
        fn cacheInDomain(point:HistorySample)->bool{return true;}
        fn cacheCoordinates(point:HistorySample,plane:u32,previous:bool)->vec3f{return vec3f(.5,.5,1);}
        fn cacheGIPlaneLayers(plane:u32)->u32{return 1u;}
        fn cacheGIPlaneSize(plane:u32)->vec2u{return vec2u(1);}
        fn cacheLayerSize(plane:u32,layer:u32)->vec2u{return vec2u(1);}
        fn cacheLayerXY(uv:vec2f,plane:u32,layer:u32)->vec2f{return uv;}
        fn cacheCell(plane:u32,xy:vec2u,layer:u32)->u32{return 0u;}
        fn cacheCount(cell:u32)->u32{return 1u;}
        fn cacheCurrentCellPoints(cell:u32)->vec2u{return vec2u(0);}
        fn cacheCurrentCellPoint(range:vec2u,k:u32)->u32{return selected+1u;}
        // Isolate spatial fitting with a single shared direction.
        fn giMatchesDirection(point:HistorySample,index:u32)->bool{return true;}
        fn giCompatibleDirection(point:HistorySample,index:u32)->bool{return true;}
        fn giFind(point:HistorySample)->u32{return CACHE_NONE;}
        ${declaration(source, 'radianceGradientPointAt')}
        ${declaration(source, 'radianceGradientLookup')}
        ${probeStruct}${declaration(probeSource, 'giProbeHandle')}
        ${giPriorShader(true, false, false, true)}
        ${cacheGIPublishLookup(19, false)}
        @compute @workgroup_size(1)fn main(@builtin(global_invocation_id) id:vec3u){
          selected=id.x;rescueConfig.bounds=vec4f(1,1,.01,100);rescueConfig.pad.w=1u;
          giParameters.warmStart=1u;frame.counter=4u;
          faces[1].e1=vec3f(1,0,0);faces[1].e2=vec3f(0,1,0);
          for(var k=0u;k<3u;k++){faces[1].points[k].texture=k;}
          models[2].inverseWorld=viewMatrix;uvs[0]=vec2f(0);uvs[1]=vec2f(1,0);uvs[2]=vec2f(0,1);
          let point=HistorySample(vec3f(.1,.2,4),1u,2u,1u);let result=radianceGradientLookup(point);
          let prior=giRetainedPrior(point,false);let publish=giFindPublish(point);
          output[id.x]=Result(vec4f(result.radiance,f32(result.found)),vec4f(prior.radiance,f32(prior.found)),vec4f(publish.prior,f32(publish.priorFound)));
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
    const result = new Float32Array(readback.getMappedRange());
    for (let path = 0; path < 3; path++) {
      expect(result[path * 4 + 3]).toBe(1);
      [1.98, 2.96, 3.94].forEach((v, c) =>
        expect(result[path * 4 + c]).toBeCloseTo(v, 5)
      );
      for (let i = 1; i < cases; i++)
        expect(result[i * 12 + path * 4 + 3]).toBe(0);
    }
    readback.unmap();
  } finally {
    readback.destroy();
    gpu.dispose();
  }
}, 60000);
