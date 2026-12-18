import { expect, it } from 'vitest';
import { createGPU } from '../src/gpu';
import { patchCodec, patchMembers } from '../src/gaussian';
import { gaussianPatchShader } from '../src/shaders/gaussianPatch';
import { footprintShader } from '../src/shaders/patchFootprint';
import { rayCacheWGSL } from '../src/rays/cache';
import {
  createRayPriorities,
  rayPresentedSampleWGSL,
} from '../src/rays/targets';
import { cacheRecordWords } from '../src/store';
import { testSettings } from './support/appState';

function declaration(source: string, name: string) {
  const start = source.indexOf(`fn ${name}(`);
  if (start < 0) throw Error('Missing production helper ' + name);
  let end = source.indexOf('{', start) + 1,
    depth = 1;
  while (depth && end < source.length) {
    if (source[end] === '{') depth++;
    if (source[end] === '}') depth--;
    end++;
  }
  return source.slice(start, end);
}

it('keeps one intact surface across colliding fresh batches and hides stale output on idle frames', async () => {
  const gpu = await createGPU(new OffscreenCanvas(1, 1).getContext('webgpu')!);
  const { device } = gpu;
  const p = createRayPriorities(
    gpu,
    {
      pixels: 3,
      refinement: 1,
      discovery: 1,
      samples: 1,
      receiverFeedback: true,
    },
    () => ''
  );
  const result = gpu.createStorageBuffer(
    32,
    'Fresh surface',
    GPUBufferUsage.COPY_SRC
  );
  const read = device.createBuffer({
    size: 48,
    usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST,
  });
  try {
    const source = rayCacheWGSL(testSettings, 1, 2, false);
    const types = `
      const MISS_OBJECT=0xffffffffu;
      struct HistorySample{position:vec3f,faceIdx:u32,objectIdx:u32,frontFace:u32,birth:u32,weight:f32}
    `;
    const publish = await gpu.computePipelineAsync({
      shader: (x) => `
      ${types}
      ${p.shader}${p.bindings(x)}
      const f32max=3.402823e38;
      ${declaration(source, 'rayAtomicOutput')}
      ${declaration(source, 'rayStoreFresh')}
      @compute @workgroup_size(64) fn main(@builtin(global_invocation_id) id:vec3u){
        let i=id.x+1u;
        let s=HistorySample(vec3f(f32(i),f32(i+1u),f32(i+2u)),i+3u,i+4u,i%2u,1u,1.);
        rayStoreFresh(2u,vec3f(1.,2.,4.),s);
      }`,
    });
    const inspect = await gpu.computePipelineAsync({
      shader: (x) => `
      ${types}
      ${x.bindVarBuffer('read-only-storage', 'rayPresentedWords:array<u32>', p.buffer)}
      ${x.bindVarBuffer('storage', 'result:array<u32>', result)}
      ${rayPresentedSampleWGSL(p.layout)}
      @compute @workgroup_size(1) fn main(){
        let s=rayPresentedSample(2u);
        result[0]=s.birth;
        for(var k=0u;k<3u;k++){result[k+1u]=u32(s.position[k]);}
        result[4]=s.faceIdx;result[5]=s.objectIdx;result[6]=s.frontFace;
        result[7]=rayPresentedSample(1u).birth;
      }`,
    });
    const run = async (batches: number) => {
      const e = device.createCommandEncoder();
      p.clearFresh(e, batches > 0);
      const dispatch = (pipeline: typeof publish, groups: number) =>
        gpu.computePass(e, {}, (pass) => {
          pass.setPipeline(pipeline.pipeline);
          pipeline.bindGroups.forEach((b, i) => pass.setBindGroup(i, b));
          pass.dispatchWorkgroups(groups);
        });
      for (let i = 0; i < batches; i++) dispatch(publish, i + 1);
      dispatch(inspect, 1);
      e.copyBufferToBuffer(result, 0, read, 0, 32);
      e.copyBufferToBuffer(
        p.buffer,
        (p.layout.outputWord + 2) * 4,
        read,
        32,
        4
      );
      e.copyBufferToBuffer(
        p.buffer,
        (p.layout.colorWord + 6) * 4,
        read,
        36,
        12
      );
      device.queue.submit([e.finish()]);
      await read.mapAsync(GPUMapMode.READ);
      const data = read.getMappedRange();
      const words = [
        ...new Uint32Array(data, 0, 9),
        ...new Float32Array(data, 36, 3),
      ];
      read.unmap();
      return words;
    };
    for (const batches of [2, 0, 1]) {
      const actual = await run(batches);
      if (!batches) {
        expect(actual.slice(0, 9)).toEqual(Array(9).fill(0));
        continue;
      }
      const i = actual[1],
        n = batches === 2 ? 192 : 64;
      expect(i).toBeGreaterThan(0);
      expect(i).toBeLessThanOrEqual(64);
      expect(actual).toEqual([
        1,
        i,
        i + 1,
        i + 2,
        i + 3,
        i + 4,
        i % 2,
        0,
        n,
        n,
        2 * n,
        4 * n,
      ]);
    }
  } finally {
    read.destroy();
    result.destroy();
    p.dispose();
    gpu.dispose();
  }
});

it('matches the general outgoing Gaussian fit across correlated, singular and unsupported queries', async () => {
  const gpu = await createGPU(new OffscreenCanvas(1, 1).getContext('webgpu')!);
  const { device } = gpu;
  const source = gaussianPatchShader(true);
  const cases = 512;
  const output = gpu.createStorageBuffer(
    cases * 64,
    'Outgoing parity',
    GPUBufferUsage.COPY_SRC
  );
  const read = device.createBuffer({
    size: output.size,
    usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
  });
  try {
    const pipeline = await gpu.computePipelineAsync({
      shader: (x) => `
      struct HistorySample{contribution:vec3f,directionUpdates:u32,${patchMembers}}
      struct Frame{sceneTime:f32}
      var<private> frame:Frame;
      ${x.bindVarBuffer('storage', 'result:array<vec4f>', output)}
      ${['patchIndex', 'patchFit', 'patchOutgoing'].map((n) => declaration(source, n)).join('\n')}
      ${declaration(footprintShader, 'patchFootprintFit')}
      fn axis(k:u32,i:u32)->f32{
        let bits=(i*747796405u+k*2891336453u)^(i*i*641u+k*k*233u);
        return (f32((bits^(bits>>17u))&1023u)/512.-1.)*select(.01,1.,k>=7u);
      }
      @compute @workgroup_size(64) fn main(@builtin(global_invocation_id) id:vec3u){
        let i=id.x;
        var s:HistorySample;
        s.contribution=vec3f(.1,.4,.9);
        s.patchWeight=select(1.,0.,i%29u==0u);
        s.directionUpdates=select(20u,1u,i%31u==0u);
        // Sums of outer products span ranks zero to seven.
        for(var a=0u;a<10u;a++){
          for(var b=a;b<10u;b++){
            var value=0.;
            for(var k=0u;k<i%8u;k++){value+=axis(a,i+k)*axis(b,i+k);}
            s.patchCov[patchIndex(a,b)]=value;
          }
        }
        s.patchMean=array<f32,7>(.03,.01,1.,-1.,.2,-.2,.4);
        frame.sceneTime=.4+axis(6u,i);
        let q=vec4f(.03,.01,.2,-.2)+vec4f(axis(0u,i),axis(1u,i),axis(4u,i),axis(5u,i))*select(1.,100.,i%5u==0u);
        var reference=s.contribution;
        if s.directionUpdates>=2u&&s.patchWeight>0.{
          reference=patchFit(s,q,true,mat2x4f(),false).rgb;
        }
        result[4u*i]=vec4f(reference,1.);
        result[4u*i+1u]=vec4f(patchOutgoing(s,q),1.);
        let dx=vec4f(axis(0u,i),axis(1u,i),axis(2u,i),axis(3u,i));
        let basis=mat2x4f(dx,dx.zwxy*select(0.,.5,i%2u==0u));
        result[4u*i+2u]=patchFit(s,q,true,basis,false);
        result[4u*i+3u]=patchFootprintFit(s,q,basis);
      }`,
    });
    const encoder = device.createCommandEncoder();
    gpu.computePass(encoder, {}, (pass) => {
      pass.setPipeline(pipeline.pipeline);
      pipeline.bindGroups.forEach((group, i) => pass.setBindGroup(i, group));
      pass.dispatchWorkgroups(cases / 64);
    });
    encoder.copyBufferToBuffer(output, read);
    device.queue.submit([encoder.finish()]);
    await read.mapAsync(GPUMapMode.READ);
    const values = new Float32Array(read.getMappedRange());
    let changed = 0,
      maxError = 0;
    for (let j = 0; j < values.length; j += 8) {
      if (j % 16 === 0 && Math.abs(values[j] - 0.1) > 0.001) changed++;
      for (let k = 0; k < 4; k++)
        maxError = Math.max(
          maxError,
          Math.abs(values[j + k] - values[j + 4 + k])
        );
    }
    expect(changed).toBeGreaterThan(100);
    expect(changed).toBeLessThan(440);
    expect(maxError).toBeLessThan(1e-5);
  } finally {
    read.destroy();
    output.destroy();
    gpu.dispose();
  }
}, 60000);

it.each([
  [false, 'rayComposeFresh'],
  [true, 'rayComposeFresh'],
  [false, 'rayComposeFreshDeferred'],
  [false, 'rayComposeFreshNarrow'],
] as const)(
  'fills sparse pixels from compatible patches and only decodes mature covariances (tiles %s, %s)',
  async (tiled, compose) => {
    const settings = structuredClone(testSettings);
    settings.rayBudget.enabled = true;
    settings.reprojection.enabled = true;
    settings.gi.enabled = true;
    // Isolate the neighbourhood query from optical reconnection.
    settings.camera.circleOfConfusion = 0.1;
    const words = cacheRecordWords(settings);
    const source = rayCacheWGSL(
      settings,
      1,
      2,
      false,
      0,
      false,
      true,
      false,
      tiled,
      compose
    );
    const gaussian = gaussianPatchShader(true);
    const gpu = await createGPU(
      new OffscreenCanvas(1, 1).getContext('webgpu')!
    );
    const output = gpu.createStorageBuffer(
      32,
      'Hole estimate',
      GPUBufferUsage.COPY_SRC
    );
    const readback = gpu.device.createBuffer({
      size: output.size,
      usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
    });
    try {
      const pipeline = await gpu.computePipelineAsync({
        shader: (x) => `
      const CACHE_NONE=0xffffffffu;
      const MISS_OBJECT=CACHE_NONE;
      const viewport=vec2u(5);
      const viewMatrix=mat4x4f(vec4f(0),vec4f(0),vec4f(0),vec4f(0,0,1,1));
      struct Frame{sceneTime:f32}
      var<private> frame:Frame;
      struct GIState{updates:u32,lastUpdate:u32,unused:u32,flags:u32}
      struct HistorySample{position:vec3f,faceIdx:u32,contribution:vec3f,objectIdx:u32,birth:u32,priority:u32,weight:f32,frontFace:u32,direction:vec3f,directionPDF:f32,directionDirect:vec3f,directionUpdates:u32,gi:GIState,giError:f32,${patchMembers}}
      ${patchCodec('auxSparse', words)}
      ${['patchSupports', 'patchIndex', 'patchOutgoing', 'patchRadiance'].map((n) => declaration(gaussian, n)).join('\n')}
      struct Surface{position:vec3f,normal:vec3f,face:u32,object:u32}
      struct Geometry{p:vec3f,w:f32,f:u32,o:u32}
      struct Face{materialIdx:u32}
      var<private> faces:array<Face,1>;
      fn worldNormalForGeometry(g:Geometry)->vec3f{return vec3f(0,0,1);}
      fn directionalPack(d:vec3f)->vec2f{return d.xy;}
      fn patchUV(p:vec3f,f:u32,o:u32)->vec2f{return p.xy;}
      fn displayPeel(xy:vec2u)->u32{return 0u;}
      fn primaryRasterSurface(xy:vec2u,l:u32)->Surface{return Surface(vec3f(0),vec3f(0,0,1),0u,7u);}
      struct Rescue{inverse:array<atomic<u32>,25>}
      var<workgroup> rescueInput:Rescue;
      struct Points{capacity:u32}
      const pointPool=Points(6u);
      var<private> raw:array<array<u32,${words}>,6>;
      var<private> loads:u32;
      fn pointPoolRecordWord(id:u32,k:u32)->u32{return raw[id][k];}
      fn pointPoolReadRecord(id:u32,n:u32)->array<u32,${words}>{loads++;return raw[id];}
      ${x.bindVarBuffer('storage', 'output:array<vec4f>', output)}
      ${declaration(source, 'rayPointVec3')}
      ${
        tiled
          ? `
      struct Priorities{weights:array<f32,4>}
      var<private> rayPriorities:Priorities;
      fn rayTreeWord(t:u32,w:u32)->u32{return 0u;}
      ${declaration(source, 'rayPatchMask')}
      fn indexTiles(){
        for(var t=0u;t<4u;t++){rayPriorities.weights[t]=f32(rayPatchMask(vec2u(t%2u,t/2u)));}
      }`
          : 'fn indexTiles(){}'
      }
      ${declaration(source, 'rayPatchEstimate')}
      @compute @workgroup_size(1) fn main(){
        for(var i=0u;i<25u;i++){atomicStore(&rescueInput.inverse[i],CACHE_NONE);}
        // Two compatible patches in ring one. Same footprint and evidence
        // ratio 1:3. The bright sample in ring two must be ignored.
        for(var i=0u;i<6u;i++){
          var s:HistorySample;
          s.objectIdx=select(7u,8u,i==2u);s.frontFace=u32(i!=3u);
          s.directionPDF=1.;s.directionOutgoing=vec3f(0,0,select(1.,-1.,i==4u));
          s.directionUpdates=select(2u,1u,i==0u);
          s.patchWeight=1.;s.patchEvidence=select(3.,1.,i==0u);
          s.position=vec3f(1,0,0);s.patchMean[0]=1.;
          // The mature point contributes a nonzero conditional RGB slope.
          s.patchCov[0]=1.;s.patchCov[7]=.5;s.patchCov[8]=.5;s.patchCov[9]=.5;
          s.patchGain=vec3f(1.,2.,3.);s.contribution=vec3f(2.);
          s.directionDirect=vec3f(select(5.,1.,i==0u));
          s.directionTransport=vec3f(1.,2.,3.);
          if i>1u{s.directionDirect=vec3f(100);}
          raw[i]=auxSparseEncode(s);
        }
        atomicStore(&rescueInput.inverse[11],0u);
        atomicStore(&rescueInput.inverse[13],1u);
        atomicStore(&rescueInput.inverse[7],2u);
        atomicStore(&rescueInput.inverse[17],3u);
        atomicStore(&rescueInput.inverse[6],4u);
        atomicStore(&rescueInput.inverse[2],5u);
        indexTiles();
        let v=rayPatchEstimate(vec2u(2));
        output[0]=vec4f(v.rgb,f32(loads));
        // Partial bottom-right tile, off both the axes and diagonals.
        for(var i=0u;i<25u;i++){atomicStore(&rescueInput.inverse[i],CACHE_NONE);}
        atomicStore(&rescueInput.inverse[24],1u);
        indexTiles();
        output[1]=rayPatchEstimate(vec2u(2,3));
      }`,
      });
      const encoder = gpu.device.createCommandEncoder();
      gpu.computePass(encoder, {}, (pass) => {
        pass.setPipeline(pipeline.pipeline);
        pipeline.bindGroups.forEach((group, index) =>
          pass.setBindGroup(index, group)
        );
        pass.dispatchWorkgroups(1);
      });
      encoder.copyBufferToBuffer(output, readback);
      gpu.device.queue.submit([encoder.finish()]);
      await readback.mapAsync(GPUMapMode.READ);
      const data = new Float32Array(readback.getMappedRange());
      [4.625, 5.25, 5.875, compose === 'rayComposeFreshNarrow' ? 0 : 1].forEach(
        (expected, i) => expect(data[i]).toBeCloseTo(expected, 5)
      );
      expect(data[7]).toBe(tiled ? 1 : 0);
      readback.unmap();
    } finally {
      readback.destroy();
      output.destroy();
      gpu.dispose();
    }
  },
  60000
);

it('packs sparse mirror pixels into exact indirect rows and clears the list between frames', async () => {
  const settings = structuredClone(testSettings);
  settings.rayBudget.enabled = true;
  settings.reprojection.enabled = true;
  settings.camera.circleOfConfusion = 0;
  const shader = rayCacheWGSL(
    settings,
    1,
    2,
    false,
    0,
    false,
    true,
    false,
    false,
    'rayComposeFreshQueue',
    'rayComposeMirrorQueue'
  );
  const gpu = await createGPU(new OffscreenCanvas(1, 1).getContext('webgpu')!);
  const { device } = gpu;
  const pixels = 17000;
  const p = createRayPriorities(
    gpu,
    { pixels, refinement: 1, discovery: 1, samples: 1, mirrorQueue: true },
    () => ''
  );
  const read = device.createBuffer({
    size: (pixels + 4) * 4,
    usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST,
  });
  const params = gpu.createUniformBuffer(16, 'Mirror test count');
  try {
    const pipeline = await gpu.computePipelineAsync({
      shader: (x) => `
      ${p.shader}${p.bindings(x)}
      ${x.bindVarBuffer('uniform', 'limit:vec4u', params)}
      const viewport=vec2u(200,85);
      struct RasterSurface{face:u32}
      struct Face{materialIdx:u32}
      struct Material{metallic:f32,transmission:f32,roughness:f32,textureLayers:vec3i}
      const faces=array<Face,2>(Face(0u),Face(1u));
      const materials=array<Material,2>(Material(1.,0.,0.,vec3i(-1)),Material(0.,0.,1.,vec3i(-1)));
      struct Frame{counter:u32}
      const frame=Frame(1u);
      ${declaration(shader, 'rayEnqueueMirror')}
      @compute @workgroup_size(64) fn main(@builtin(global_invocation_id) id:vec3u){
        if id.x>=17000u{return;}
        let xy=vec2u(id.x%viewport.x,id.x/viewport.x);
        rayEnqueueMirror(xy,RasterSurface(u32(id.x>=limit.x)));
      }`,
    });
    for (const n of [17000, 0, 1, 64, 65, 16384, 16385]) {
      const encoder = device.createCommandEncoder();
      const offset = p.layout.mirrorWord * 4;
      device.queue.writeBuffer(params, 0, new Uint32Array([n, 0, 0, 0]));
      encoder.clearBuffer(p.buffer, offset, 16);
      gpu.computePass(encoder, {}, (pass) => {
        pass.setPipeline(pipeline.pipeline);
        pipeline.bindGroups.forEach((group, i) => pass.setBindGroup(i, group));
        pass.dispatchWorkgroups(Math.ceil(pixels / 64));
      });
      encoder.copyBufferToBuffer(p.buffer, offset, read, 0, 16);
      if (n)
        encoder.copyBufferToBuffer(
          p.buffer,
          (p.layout.weightsWord + p.layout.offsets[0]) * 4,
          read,
          16,
          n * 4
        );
      device.queue.submit([encoder.finish()]);
      await read.mapAsync(GPUMapMode.READ);
      const values = new Uint32Array(read.getMappedRange());
      expect([...values.slice(0, 4)]).toEqual([
        Math.min(256, Math.ceil(n / 64)),
        Math.ceil(n / 16384),
        Number(n > 0),
        n,
      ]);
      const sorted = values.slice(4, 4 + n).sort();
      expect(sorted.every((value, i) => value === 0x3f800000 + i)).toBe(true);
      read.unmap();
    }
  } finally {
    read.destroy();
    params.destroy();
    p.dispose();
    gpu.dispose();
  }
}, 60000);

it('only overwrites a hole estimate when optical reconnection succeeds', async () => {
  const settings = structuredClone(testSettings);
  settings.rayBudget.enabled = true;
  settings.rayBudget.integrateFilm = true;
  settings.reprojection.enabled = true;
  settings.camera.circleOfConfusion = 0;
  const shader = rayCacheWGSL(settings, 1, 2, false, 0, false, true);
  const gpu = await createGPU(new OffscreenCanvas(1, 1).getContext('webgpu')!);
  const { device } = gpu;
  const image = device.createTexture({
    size: [5, 1, 1],
    format: 'rgba32float',
    usage:
      GPUTextureUsage.STORAGE_BINDING |
      GPUTextureUsage.COPY_SRC |
      GPUTextureUsage.COPY_DST,
  });
  const input = gpu.createStorageBuffer(
    25 * 4,
    'Display ownership',
    GPUBufferUsage.COPY_DST
  );
  const result = device.createBuffer({
    size: 256,
    usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST,
  });
  try {
    // Retained, freshly traced, accumulated film, failed reconnect, success.
    const values = new Uint32Array(25);
    values.set([0, 0xfffffffe, 0xffffffff, 0xffffffff, 0xffffffff]);
    new Float32Array(values.buffer)[5 + 2 * 4 + 3] = 1;
    device.queue.writeBuffer(input, 0, values);
    device.queue.writeTexture(
      { texture: image },
      new Float32Array(20).fill(3),
      {},
      [5, 1, 1]
    );
    const pipeline = await gpu.computePipelineAsync({
      entryPoint: 'rayComposeMirror',
      shader: (x) => `
        const CACHE_NONE=0xffffffffu;
        const MISS_OBJECT=CACHE_NONE;
        const viewport=vec2u(5,1);
        struct Frame{counter:u32}
        const frame=Frame(1u);
        struct Rescue{inverse:array<atomic<u32>,5>,film:array<f32,20>}
        ${x.bindVarBuffer('storage', 'rescueInput:Rescue', input)}
        ${x.bindStorageTexture('imageTexture', 'write-only', image, true)}
        struct Surface{face:u32,object:u32}
        struct Face{materialIdx:u32}
        struct Material{metallic:f32,transmission:f32,roughness:f32,textureLayers:vec3i}
        const faces=array<Face,1>(Face(0u));
        const materials=array<Material,1>(Material(1.,0.,0.,vec3i(-1)));
        fn rescueInvocation(id:vec3u)->u32{return id.x;}
        fn displayPeel(xy:vec2u)->u32{return 0u;}
        fn primaryRasterSurface(xy:vec2u,l:u32)->Surface{return Surface(0u,0u);}
        fn mirrorEstimate(s:Surface,xy:vec2u)->vec4f{return vec4f(1.,2.,4.,f32(xy.x!=3u));}
        @compute @workgroup_size(1) ${declaration(shader, 'rayComposeMirror')}`,
    });
    const encoder = device.createCommandEncoder();
    gpu.computePass(encoder, {}, (pass) => {
      pass.setPipeline(pipeline.pipeline);
      pipeline.bindGroups.forEach((group, i) => pass.setBindGroup(i, group));
      pass.dispatchWorkgroups(5);
    });
    encoder.copyTextureToBuffer(
      { texture: image },
      { buffer: result, bytesPerRow: 256 },
      [5, 1, 1]
    );
    device.queue.submit([encoder.finish()]);
    await result.mapAsync(GPUMapMode.READ);
    expect([...new Float32Array(result.getMappedRange(), 0, 20)]).toEqual([
      ...new Array(16).fill(3),
      1,
      2,
      4,
      1,
    ]);
    result.unmap();
  } finally {
    image.destroy();
    input.destroy();
    result.destroy();
    gpu.dispose();
  }
}, 60000);
