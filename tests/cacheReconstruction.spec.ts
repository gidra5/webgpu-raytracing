import { expect, it } from 'vitest';
import { createGPU, type PipelineBuilder } from '../src/gpu';
import { pointPoolWGSL } from '../src/pointPool';
import {
  cacheReconstructionMathWGSL,
  cacheReconstructionShader,
} from '../src/shaders/cacheReconstruction';
import { sparseRecordFields, sparseSampleCodec } from '../src/sparseHistory';
import {
  radianceGradientMathWGSL,
  radianceGradientShader,
  radianceHessianMathWGSL,
} from '../src/shaders/radianceGradient';

function declaration(source: string, name: string) {
  const start = source.indexOf(`fn ${name}(`);
  if (start < 0)
    throw Error('Missing production cache reconstruction function');
  let end = source.indexOf('{', start) + 1;
  let depth = 1;
  while (depth && end < source.length) {
    if (source[end] === '{') depth++;
    if (source[end] === '}') depth--;
    end++;
  }
  return source.slice(start, end);
}

it.each([
  { name: 'keeps neighbor/grace groups', capacity: 8, failSparse: false },
  {
    name: 'recovers sparse reservation failure',
    capacity: 8,
    failSparse: true,
  },
  {
    name: 'limits predictions to pool capacity',
    capacity: 4,
    failSparse: false,
  },
])(
  '$name',
  async ({ capacity, failSparse }) => {
    const words = 9;
    const source = cacheReconstructionShader(words);
    const data = new Uint32Array(4 + capacity * (words + 2));
    data.set([3, 0, capacity, 0]);
    for (let point = 0; point < 3; point++) {
      data[4 + point * words + 8] = 1;
      data[4 + capacity * words + point] = 1;
    }
    const cells = new Uint32Array(4 * 4 + 12);
    cells.set([0, 1, 1, 0, 1, 0, 0, 0]);
    cells.set([1, 2, 0, 3, 0, 0], 16);
    const gpu = await createGPU(
      new OffscreenCanvas(1, 1).getContext('webgpu')!
    );
    const pool = gpu.createStorageBuffer(
      data.byteLength,
      'Reconstruction pool fixture',
      GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC
    );
    const fixture = gpu.createStorageBuffer(
      cells.byteLength,
      'Reconstruction cell fixture',
      GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC
    );
    const input = gpu.createStorageBuffer(
      16,
      'Reconstruction stage handles',
      GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC
    );
    const poolReadback = gpu.device.createBuffer({
      size: pool.size,
      usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
    });
    const cellReadback = gpu.device.createBuffer({
      size: fixture.size + input.size,
      usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
    });
    gpu.device.queue.writeBuffer(pool, 0, data);
    gpu.device.queue.writeBuffer(fixture, 0, cells);
    gpu.device.pushErrorScope('validation');
    try {
      const shader = (x: PipelineBuilder) => `
      struct HistorySample{position:vec3f,objectIdx:u32}
      struct Fixture{counts:array<vec4u,4>,refs:array<u32,12>}
      struct Input{offerCounts:array<atomic<u32>,4>}
      const CACHE_NONE=0xffffffffu;const MISS_OBJECT=0xffffffffu;
      const CACHE_PRIMARY_CELLS=2u;const CACHE_AUX_CELLS=2u;
      ${pointPoolWGSL(words)}
      ${x.bindVarBuffer('storage', 'pointPool:PointPool', pool)}
      ${x.bindVarBuffer('storage', 'fixture:Fixture', fixture)}
      ${x.bindVarBuffer('storage', 'rescueInput:Input', input)}
      fn rescueInvocation(id:vec3u)->u32{return id.x;}
      fn cacheReconstructionEstimate(cell:u32)->HistorySample{
        if cell==0u||cell==2u{return HistorySample(vec3f(f32(cell),0,0),0u);}
        return HistorySample(vec3f(0),MISS_OBJECT);
      }
      fn auxSparseEncode(sample:HistorySample)->array<u32,9>{
        return array<u32,9>(bitcast<u32>(sample.position.x),0u,0u,0u,0u,0u,0u,sample.objectIdx,7u);
      }
      fn cacheCounts(cell:u32)->vec3u{return fixture.counts[cell].xyz;}
      fn cacheSetCounts(cell:u32,n:vec3u){fixture.counts[cell]=vec4u(n,0u);}
      fn cacheStorageLimit(cell:u32)->u32{return 3u;}
      fn cacheBase(cell:u32)->u32{return cell*3u;}
      fn cachePointHandle(slot:u32,current:bool)->u32{return fixture.refs[slot];}
      fn cacheReference(cell:u32,k:u32,point:u32){fixture.refs[cell*3u+k]=point;pointPoolMark(point-1u);}
      fn primarySparseTryEnsureCell(cell:u32)->u32{return cell;}
      fn auxSparseTryEnsureCell(cell:u32)->u32{return ${failSparse ? 'CACHE_NONE' : 'cell'};}
      var<workgroup> cacheReconstructionCount:atomic<u32>;
      var<workgroup> cacheReconstructionReservation:vec4u;
      @compute @workgroup_size(64)${declaration(source, 'cacheReconstructStage')}
      @compute @workgroup_size(64)${declaration(source, 'cacheReconstructCommit')}
    `;
      const stage = gpu.computePipeline({
        shader,
        entryPoint: 'cacheReconstructStage',
      });
      const commit = gpu.computePipeline({
        shader,
        entryPoint: 'cacheReconstructCommit',
      });
      const encoder = gpu.device.createCommandEncoder();
      for (const pipeline of [stage, commit]) {
        gpu.computePass(encoder, {}, (pass) => {
          pass.setPipeline(pipeline.pipeline);
          pipeline.bindGroups.forEach((group, i) =>
            pass.setBindGroup(i, group)
          );
          pass.dispatchWorkgroups(1);
        });
      }
      encoder.copyBufferToBuffer(pool, poolReadback);
      encoder.copyBufferToBuffer(fixture, 0, cellReadback, 0, fixture.size);
      encoder.copyBufferToBuffer(
        input,
        0,
        cellReadback,
        fixture.size,
        input.size
      );
      gpu.device.queue.submit([encoder.finish()]);
      await Promise.all([
        poolReadback.mapAsync(GPUMapMode.READ),
        cellReadback.mapAsync(GPUMapMode.READ),
      ]);
      const error = await gpu.device.popErrorScope();
      expect(error?.message ?? '').toBe('');
      const p = new Uint32Array(poolReadback.getMappedRange());
      const c = new Uint32Array(cellReadback.getMappedRange());
      expect(Array.from(c.slice(4, 8))).toEqual([1, 0, 0, 0]);
      expect(c[19]).toBe(3);
      expect(Array.from(c.slice(12, 16))).toEqual([0, 0, 0, 0]);
      expect(Array.from(c.slice(28))).toEqual([0, 0, 0, 0]);
      expect(p[0]).toBe(Math.min(capacity, 5));
      expect(p[0]).toBeLessThanOrEqual(capacity);
      expect((p[3] & 0x7fffffff) >>> 0).toBe(capacity === 4 ? 5 : 0);
      if (capacity === 4) expect((p[3] >>> 31) & 1).toBe(1);
      const accepted = c[0] + c[8];
      expect(accepted).toBe(failSparse || capacity === 4 ? 1 : 2);
      if (c[0]) {
        expect(Array.from(c.slice(0, 4))).toEqual([1, 1, 1, 0]);
        expect(Array.from(c.slice(17, 19))).toEqual([1, 2]);
      } else {
        expect(Array.from(c.slice(0, 4))).toEqual([0, 1, 1, 0]);
        expect(Array.from(c.slice(16, 18))).toEqual([1, 2]);
      }
      for (const cell of [0, 2]) {
        if (!c[cell * 4]) continue;
        const point = c[16 + cell * 3] - 1;
        expect(point).toBeGreaterThanOrEqual(3);
        expect(p[4 + capacity * words + point]).toBe(3);
        expect(p[4 + point * words + 8]).toBe(7);
        expect(new Float32Array(p.buffer)[4 + point * words]).toBe(cell);
      }
      if (failSparse) {
        expect(c[8]).toBe(0);
        const marks = Array.from(
          p.slice(4 + capacity * words, 4 + capacity * words + capacity)
        );
        expect(marks.filter((m) => m === 2).length).toBe(1);
      }
      poolReadback.unmap();
      cellReadback.unmap();
    } finally {
      poolReadback.destroy();
      cellReadback.destroy();
      gpu.dispose();
    }
  },
  60000
);

it.each([false, true])(
  'translates the donor Taylor expansion with zero real observations and clears limited derivatives (%s)',
  async (limited) => {
    const words = 31;
    const f = sparseRecordFields(words);
    const source = cacheReconstructionShader(words);
    const derivativeSource = radianceGradientShader(words);
    const data = new Uint32Array(4 + words + 2);
    const floats = new Float32Array(data.buffer);
    data.set([1, 0, 1, 0]);
    floats.set([0, 0, 4], 4);
    data[7] = 1;
    floats.set([2, 3, 4], 8);
    data[11] = 0x80000002;
    data[12] = 2;
    data[4 + f.state] = 420;
    data[5 + f.state] = 99;
    data[4 + f.flags] = 0xffffffff;
    floats[4 + f.error] = 0.25;
    const u = [1, 2, 3],
      v = [-1, 0.5, 2],
      uu = [4, 2, -2],
      uv = [0.5, 1, -0.5],
      vv = [2, -4, 1];
    floats.set([...u, ...v], 4 + f.gradient);
    floats.set([...uu, ...uv, ...uv, ...vv], 4 + f.hessian);
    data[4 + words] = 1;
    const gpu = await createGPU(
      new OffscreenCanvas(1, 1).getContext('webgpu')!
    );
    const pool = gpu.createStorageBuffer(
      data.byteLength,
      'Taylor donor fixture',
      GPUBufferUsage.COPY_DST
    );
    const output = gpu.createStorageBuffer(
      words * 4,
      'Reconstructed prediction fixture',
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
        struct GIState{updates:u32,lastUpdate:u32,owner:u32,flags:u32}
        struct HistorySample{position:vec3f,contribution:vec3f,faceIdx:u32,objectIdx:u32,frontFace:u32,birth:u32,weight:f32,priority:u32,gi:GIState,giError:f32,radianceGradientU:vec3f,radianceGradientV:vec3f,radianceHessianUU:vec3f,radianceHessianUV:vec3f,radianceHessianVU:vec3f,radianceHessianVV:vec3f}
        struct RadianceGradientChart{valid:bool}struct Frame{counter:u32}
        struct CacheReconstructionDonor{point:u32,cell:u32}
        const CACHE_NONE=0xffffffffu;const MISS_OBJECT=0xffffffffu;
        var<private> frame:Frame;
        ${pointPoolWGSL(words)}${sparseSampleCodec('auxSparse', words)}
        ${radianceGradientMathWGSL}${radianceHessianMathWGSL}
        ${x.bindVarBuffer('storage', 'pointPool:PointPool', pool)}
        ${x.bindVarBuffer('storage', 'output:array<u32>', output)}
        fn cacheCoreCount(cell:u32)->u32{return 0u;}
        fn cacheReconstructionCenter(cell:u32)->HistorySample{var sample:HistorySample;sample.position=vec3f(.3,.5,4);sample.faceIdx=1u;sample.objectIdx=2u;sample.frontFace=1u;return sample;}
        fn cacheReconstructionOwnsCenter(sample:HistorySample,cell:u32)->bool{return true;}
        fn cacheFindExact(sample:HistorySample)->u32{return CACHE_NONE;}
        fn cacheReconstructionDonor(sample:HistorySample)->CacheReconstructionDonor{return CacheReconstructionDonor(1u,0u);}
        fn cacheReconstructionLimit(point:HistorySample,donor:HistorySample,cell:u32,candidate:vec3f)->vec4f{return vec4f(${limited ? 'donor.contribution,.25' : 'candidate,1.'});}
        fn radianceGradientChart(face:u32,object:u32)->RadianceGradientChart{return RadianceGradientChart(true);}
        fn radianceGradientUV(chart:RadianceGradientChart,delta:vec3f)->vec2f{return delta.xy;}
        ${declaration(derivativeSource, 'radianceGradientSampleAt')}
        ${declaration(source, 'cacheReconstructionEstimate')}
        @compute @workgroup_size(1)fn main(){frame.counter=6u;let sample=auxSparseEncode(cacheReconstructionEstimate(0u));for(var k=0u;k<${words}u;k++){output[k]=sample[k];}}
      `,
      });
      const encoder = gpu.device.createCommandEncoder();
      gpu.computePass(encoder, {}, (pass) => {
        pass.setPipeline(pipeline.pipeline);
        pipeline.bindGroups.forEach((group, i) => pass.setBindGroup(i, group));
        pass.dispatchWorkgroups(1);
      });
      encoder.copyBufferToBuffer(output, readback);
      gpu.device.queue.submit([encoder.finish()]);
      await readback.mapAsync(GPUMapMode.READ);
      const error = await gpu.device.popErrorScope();
      expect(error?.message ?? '').toBe('');
      const raw = new Uint32Array(readback.getMappedRange());
      const value = new Float32Array(raw.buffer);
      expect(Array.from(raw.slice(7, 9))).toEqual([0x80000002, 7]);
      expect(Array.from(raw.slice(f.state, f.state + 4))).toEqual([
        0, 7, 0, 0x3f800000,
      ]);
      for (let c = 0; c < 3; c++) {
        expect(value[4 + c]).toBeCloseTo(
          [2, 3, 4][c] +
            (limited
              ? 0
              : u[c] * 0.3 +
                v[c] * 0.5 +
                0.5 * uu[c] * 0.09 +
                uv[c] * 0.15 +
                0.5 * vv[c] * 0.25),
          5
        );
        expect(value[f.gradient + c]).toBeCloseTo(
          limited ? 0 : u[c] + uu[c] * 0.3 + uv[c] * 0.5,
          5
        );
        expect(value[f.gradient + 3 + c]).toBeCloseTo(
          limited ? 0 : v[c] + uv[c] * 0.3 + vv[c] * 0.5,
          5
        );
      }
      expect(Array.from(value.slice(f.hessian, f.hessian + 12))).toEqual(
        limited ? Array(12).fill(0) : [...uu, ...uv, ...uv, ...vv]
      );
      readback.unmap();
    } finally {
      readback.destroy();
      gpu.dispose();
    }
  },
  60000
);

it('bounds finite Taylor overshoot by compatible real RGB and hue support without blackening constant fields', async () => {
  const words = 13,
    cases = 7,
    points = cases * 3;
  const f = sparseRecordFields(words);
  const data = new Uint32Array(4 + points * (words + 2));
  const values = new Float32Array(data.buffer);
  data.set([points, 0, points, 0]);
  for (let scenario = 0; scenario < cases; scenario++) {
    for (let k = 0; k < 3; k++) {
      const point = scenario * 3 + k,
        at = 4 + point * words;
      values.set([k * 0.01, 0, 4], at);
      data[at + 3] = 1;
      data[at + 7] = 0x80000002;
      data[at + 8] = 1;
      data[at + f.state] = 4;
      data[at + f.state + 1] = 1;
      const color =
        scenario === 2 || (scenario === 3 && k === 0)
          ? [0.4, 0.3, 0.2]
          : scenario >= 5 || scenario === 3
            ? k === 2
              ? [0, 0, 5]
              : [1, 1, 1]
            : [
                [1, 1, 1],
                [3, 0.2, 0.2],
                [3, 2, 0.2],
              ][k];
      values.set(color, at + 4);
      data[4 + points * words + point] = scenario === 5 && k === 2 ? 3 : 1;
      if (scenario === 3 && k > 0) data[at + 3] = 2;
      if (scenario === 6 && k === 2) data[at + f.state] = 3;
    }
  }
  const gpu = await createGPU(new OffscreenCanvas(1, 1).getContext('webgpu')!);
  const pool = gpu.createStorageBuffer(
    data.byteLength,
    'Bounded reconstruction donors',
    GPUBufferUsage.COPY_DST
  );
  const output = gpu.createStorageBuffer(
    cases * 16,
    'Bounded reconstruction predictions',
    GPUBufferUsage.COPY_SRC
  );
  const readback = gpu.device.createBuffer({
    size: output.size,
    usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
  });
  gpu.device.queue.writeBuffer(pool, 0, data);
  gpu.device.pushErrorScope('validation');
  try {
    const source = cacheReconstructionShader(words);
    const pipeline = gpu.computePipeline({
      shader: (x) => `
        struct HistorySample{position:vec3f,contribution:vec3f,faceIdx:u32,objectIdx:u32,frontFace:u32}
        struct Config{bounds:vec4f}var<private> rescueConfig:Config;var<private> selected:u32;
        const viewport=vec2u(16);const viewMatrix=mat4x4f(vec4f(1,0,0,0),vec4f(0,1,0,0),vec4f(0,0,1,0),vec4f(0,0,0,1));
        ${pointPoolWGSL(words)}${cacheReconstructionMathWGSL}
        ${x.bindVarBuffer('storage', 'pointPool:PointPool', pool)}
        ${x.bindVarBuffer('storage', 'output:array<vec4f>', output)}
        fn cacheInfo(cell:u32)->vec4u{return vec4u(0);}
        fn cacheLayerSize(plane:u32,layer:u32)->vec2u{return vec2u(1);}
        fn cacheCell(plane:u32,xy:vec2u,layer:u32)->u32{return 0u;}
        fn cacheCount(cell:u32)->u32{return 3u;}
        fn cacheCurrentCellPoints(cell:u32)->vec2u{return vec2u(0);}
        fn cacheCurrentCellPoint(range:vec2u,k:u32)->u32{return selected*3u+k+1u;}
        ${declaration(source, 'cacheReconstructionLimit')}
        @compute @workgroup_size(1)fn main(@builtin(global_invocation_id) id:vec3u){
          selected=id.x;rescueConfig.bounds=vec4f(1,1,.01,100);
          let at=selected*3u*${words}u;
          let base=bitcast<vec3f>(vec3u(pointPool.values[at+4u],pointPool.values[at+5u],pointPool.values[at+6u]));
          let point=HistorySample(vec3f(0,0,4),base,1u,2u,1u);
          var candidate=vec3f(-8,-4,5);
          if selected==1u{candidate=vec3f(1,.2,.9);}
          else if selected==2u||selected==3u{candidate=vec3f(12,-8,4);}
          else if selected==4u{candidate=vec3f(2,1,.4);}
          else if selected>=5u{candidate=vec3f(0,0,5);}
          output[id.x]=cacheReconstructionLimit(point,point,0u,candidate);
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
    for (const scenario of [0, 1]) {
      const [r, g, b, theta] = result.slice(scenario * 4, scenario * 4 + 4);
      expect(r).toBeGreaterThanOrEqual(1);
      expect(r).toBeLessThanOrEqual(3);
      expect(g).toBeGreaterThanOrEqual(0.2 - 1e-6);
      expect(g).toBeLessThanOrEqual(2);
      expect(b).toBeGreaterThanOrEqual(0.2 - 1e-6);
      expect(b).toBeLessThanOrEqual(1);
      expect(r + 1e-5).toBeGreaterThanOrEqual(g);
      expect(g + 1e-5).toBeGreaterThanOrEqual(b);
      expect(theta).toBeLessThan(1);
    }
    for (const scenario of [2, 3]) {
      [0.4, 0.3, 0.2].forEach((v, c) =>
        expect(result[scenario * 4 + c]).toBeCloseTo(v, 6)
      );
      expect(result[scenario * 4 + 3]).toBe(0);
    }
    [2, 1, 0.4, 1].forEach((v, c) => expect(result[16 + c]).toBeCloseTo(v, 6));
    for (const scenario of [5, 6])
      expect(Array.from(result.slice(scenario * 4, scenario * 4 + 4))).toEqual([
        1, 1, 1, 0,
      ]);
    readback.unmap();
  } finally {
    readback.destroy();
    gpu.dispose();
  }
}, 60000);

it('rejects negative Taylor colors as a whole while preserving signed radiance baselines', async () => {
  const gpu = await createGPU(new OffscreenCanvas(1, 1).getContext('webgpu')!);
  const output = gpu.createStorageBuffer(
    64,
    'Nonnegative Taylor guard results',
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
        ${radianceGradientMathWGSL}${radianceHessianMathWGSL}
        ${x.bindVarBuffer('storage', 'output:array<vec4f>', output)}
        @compute @workgroup_size(1)fn main(){
          let base=vec3f(1,2,3);let signedBase=vec3f(-1,2,3);let change=vec3f(-3,-4,5);let zero=vec3f(0);
          output[0]=vec4f(radianceGradientTaylor(base,change,zero,vec2f(1,0)),1);
          output[1]=vec4f(radianceHessianTaylor(base,zero,zero,2.*change,zero,zero,zero,vec2f(1,0)),1);
          output[2]=vec4f(radianceGradientTaylor(signedBase,change,zero,vec2f(1,0)),1);
          output[3]=vec4f(radianceHessianTaylor(signedBase,zero,zero,2.*change,zero,zero,zero,vec2f(1,0)),1);
        }
      `,
    });
    const encoder = gpu.device.createCommandEncoder();
    gpu.computePass(encoder, {}, (pass) => {
      pass.setPipeline(pipeline.pipeline);
      pipeline.bindGroups.forEach((group, i) => pass.setBindGroup(i, group));
      pass.dispatchWorkgroups(1);
    });
    encoder.copyBufferToBuffer(output, readback);
    gpu.device.queue.submit([encoder.finish()]);
    await readback.mapAsync(GPUMapMode.READ);
    const error = await gpu.device.popErrorScope();
    expect(error?.message ?? '').toBe('');
    const result = new Float32Array(readback.getMappedRange());
    for (const scenario of [0, 1])
      expect(Array.from(result.slice(scenario * 4, scenario * 4 + 3))).toEqual([
        1, 2, 3,
      ]);
    for (const scenario of [2, 3])
      expect(Array.from(result.slice(scenario * 4, scenario * 4 + 3))).toEqual([
        -4, -2, 8,
      ]);
    readback.unmap();
  } finally {
    readback.destroy();
    gpu.dispose();
  }
}, 60000);
