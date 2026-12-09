import { expect, it } from 'vitest';
import { createGPU } from '../src/gpu';
import { sparseRecordFields } from '../src/sparseHistory';
import {
  radianceGradientMathWGSL,
  radianceGradientShader,
  radianceHessianMathWGSL,
} from '../src/shaders/radianceGradient';

function declaration(source: string, name: string) {
  const first = source.indexOf(`fn ${name}(`);
  if (first < 0) throw Error('Missing production Taylor helper');
  let end = source.indexOf('{', first) + 1;
  let depth = 1;
  while (depth && end < source.length) {
    if (source[end] === '{') depth++;
    if (source[end] === '}') depth--;
    end++;
  }
  return source.slice(first, end);
}

it('fits centered RGB quadratic fields, rejects deficient fits and preserves the linear fallback', async () => {
  const gpu = await createGPU(new OffscreenCanvas(1, 1).getContext('webgpu')!);
  const output = gpu.createStorageBuffer(
    8 * 112,
    'Quadratic radiance fitting results',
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
        struct Result{u:vec4f,v:vec4f,uu:vec4f,uv:vec4f,vv:vec4f,estimate:vec4f,fallback:vec4f}
        ${x.bindVarBuffer('storage', 'output:array<Result>', output)}
        @compute @workgroup_size(1)fn main(@builtin(global_invocation_id) id:vec3u){
          let u=vec3f(1.2,-.7,2);let v=vec3f(-.8,1.1,.4);
          let uu=vec3f(3,2,-1);let uv=vec3f(-2,.5,1);let vv=vec3f(1,-3,2);
          let baseline=vec3f(1,2,3);let scale=vec2f(.25,.5);
          var fit:RadianceHessianFit;var linear:RadianceGradientFit;
          for(var row=0u;row<5u;row++){for(var col=0u;col<5u;col++){
            var p=vec2f((f32(col)-2.)*.1,(f32(row)-2.)*.15);if all(p==vec2f(0)){continue;}
            if id.x==3u&&(row>1u||col>1u){continue;}
            if id.x==4u{p.y=0.;if p.x==0.{continue;}}
            if id.x==5u&&p.x!=0.&&p.y!=0.{continue;}
            let difference=radianceHessianTaylor(baseline,u,v,uu,uv,uv,vv,p)-baseline;
            let q=p/scale;let weight=1./(1.+dot(q,q));
            radianceHessianAdd(&fit,q,difference,weight);radianceGradientAdd(&linear,q,difference,weight);
          }}
          if id.x==6u{fit.rhs[2].x=bitcast<f32>(0x7f7ffffau+id.x);}
          let h=radianceHessianSolve(fit,scale);var j=radianceGradientSolve(linear,scale);
          if h.valid{j.u=h.u;j.v=h.v;}
          let useJ=id.x!=1u;let useH=id.x!=2u;var fittedUU=select(vec3f(0),h.uu,useH);
          if id.x==7u{fittedUU.x=bitcast<f32>(0x7f7ffff9u+id.x);}
          let estimate=radianceHessianTaylor(baseline,select(vec3f(0),j.u,useJ),select(vec3f(0),j.v,useJ),fittedUU,select(vec3f(0),h.uv,useH),select(vec3f(0),h.uv,useH),select(vec3f(0),h.vv,useH),vec2f(.04,-.03));
          output[id.x]=Result(vec4f(h.u,f32(h.valid)),vec4f(h.v,f32(j.valid)),vec4f(h.uu,0),vec4f(h.uv,0),vec4f(h.vv,0),vec4f(estimate,0),vec4f(j.u,0));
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
    const result = new Float32Array(readback.getMappedRange());
    const coefficients = [
      [1.2, -0.7, 2],
      [-0.8, 1.1, 0.4],
      [3, 2, -1],
      [-2, 0.5, 1],
      [1, -3, 2],
    ];
    for (let i = 0; i < 3; i++) {
      expect(result[i * 28 + 3]).toBe(1);
      coefficients.forEach((values, column) =>
        values.forEach((v, c) =>
          expect(result[i * 28 + column * 4 + c]).toBeCloseTo(v, 3)
        )
      );
      [1, 2, 3].forEach((v, c) => {
        const linear =
          i === 1 ? 0 : coefficients[0][c] * 0.04 - coefficients[1][c] * 0.03;
        const quadratic =
          i === 2
            ? 0
            : 0.5 * coefficients[2][c] * 0.04 ** 2 -
              coefficients[3][c] * 0.04 * 0.03 +
              0.5 * coefficients[4][c] * 0.03 ** 2;
        expect(result[i * 28 + 20 + c]).toBeCloseTo(v + linear + quadratic, 4);
      });
    }
    for (const i of [3, 4, 5, 6]) {
      expect(result[i * 28 + 3]).toBe(0);
      for (const column of [0, 1, 2, 3, 4])
        expect(
          Array.from(result.slice(i * 28 + column * 4, i * 28 + column * 4 + 3))
        ).toEqual([0, 0, 0]);
    }
    expect(result[3 * 28 + 7]).toBe(1);
    expect(result[4 * 28 + 7]).toBe(0);
    expect(result[5 * 28 + 7]).toBe(1);
    expect(result[6 * 28 + 7]).toBe(1);
    expect(Array.from(result.slice(7 * 28 + 20, 7 * 28 + 23))).toEqual([
      1, 2, 3,
    ]);
    readback.unmap();
  } finally {
    readback.destroy();
    gpu.dispose();
  }
}, 60000);

it.each([13, 19, 25, 31])(
  'evaluates only enabled J/H terms from the canonical point record (%i words)',
  async (words) => {
    const f = sparseRecordFields(words);
    const source = radianceGradientShader(words, true);
    const chart = source.slice(
      source.indexOf('struct RadianceGradientChart'),
      source.indexOf('fn radianceGradientSampleAt')
    );
    const data = new Uint32Array(1 + words);
    const floats = new Float32Array(data.buffer);
    data[0] = 1;
    const u = [1, 2, 3],
      v = [-1, 0.5, 2],
      uu = [4, 2, -2],
      uv = [0.5, 1, -0.5],
      vu = [1.5, -1, 1.5],
      vv = [2, -4, 1];
    if (f.gradients) floats.set([...u, ...v], 1 + f.gradient);
    if (f.hessians) floats.set([...uu, ...uv, ...vu, ...vv], 1 + f.hessian);
    const gpu = await createGPU(
      new OffscreenCanvas(1, 1).getContext('webgpu')!
    );
    const pool = gpu.createStorageBuffer(
      data.byteLength,
      'Enabled radiance derivative fixture',
      GPUBufferUsage.COPY_DST
    );
    gpu.device.queue.writeBuffer(pool, 0, data);
    const output = gpu.createStorageBuffer(
      32,
      'Enabled radiance derivative results',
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
          struct FitModel{inverseWorld:mat4x4f}struct Pool{capacity:u32,values:array<u32>}
          struct HistorySample{position:vec3f,contribution:vec3f,faceIdx:u32,objectIdx:u32,radianceGradientU:vec3f,radianceGradientV:vec3f,radianceHessianUU:vec3f,radianceHessianUV:vec3f,radianceHessianVU:vec3f,radianceHessianVV:vec3f}
          var<private> faces:array<FitFace,1>;var<private> models:array<FitModel,1>;var<private> uvs:array<vec2f,3>;
          const MISS_OBJECT=0xffffffffu;
          ${radianceGradientMathWGSL}${radianceHessianMathWGSL}${chart}
          ${x.bindVarBuffer('read-only-storage', 'pointPool:Pool', pool)}
          ${x.bindVarBuffer('storage', 'output:array<vec4f>', output)}
          ${declaration(source, 'radianceGradientPointAt')}
          ${declaration(source, 'radianceGradientSampleAt')}
          @compute @workgroup_size(1)fn main(){
            faces[0].e1=vec3f(1,0,0);faces[0].e2=vec3f(0,1,0);for(var k=0u;k<3u;k++){faces[0].points[k].texture=k;}
            models[0].inverseWorld=mat4x4f(vec4f(1,0,0,0),vec4f(0,1,0,0),vec4f(0,0,1,0),vec4f(0,0,0,1));
            uvs[0]=vec2f(0);uvs[1]=vec2f(1,0);uvs[2]=vec2f(0,1);
            let baseline=vec3f(1,2,3);let origin=vec3f(.1,.2,1);let query=vec3f(.3,.5,1);
            var sample:HistorySample;sample.position=origin;sample.contribution=baseline;sample.faceIdx=0u;sample.objectIdx=0u;
            sample.radianceGradientU=vec3f(1,2,3);sample.radianceGradientV=vec3f(-1,.5,2);
            sample.radianceHessianUU=vec3f(4,2,-2);sample.radianceHessianUV=vec3f(.5,1,-.5);sample.radianceHessianVU=vec3f(1.5,-1,1.5);sample.radianceHessianVV=vec3f(2,-4,1);
            output[0]=vec4f(radianceGradientPointAt(0u,baseline,origin,query,0u,0u),1);
            output[1]=vec4f(radianceGradientSampleAt(sample,query),1);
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
      const values = new Float32Array(readback.getMappedRange());
      const linear = [-0.1, 0.55, 1.2],
        quadratic = [0.23, -0.14, 0.035];
      for (let path = 0; path < 2; path++)
        [1, 2, 3].forEach((base, c) =>
          expect(values[path * 4 + c]).toBeCloseTo(
            base +
              (f.gradients ? linear[c] : 0) +
              (f.hessians ? quadratic[c] : 0),
            5
          )
        );
      readback.unmap();
    } finally {
      readback.destroy();
      gpu.dispose();
    }
  },
  60000
);
