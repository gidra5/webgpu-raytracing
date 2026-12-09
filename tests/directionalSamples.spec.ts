import { it, expect } from 'vitest';
import { createGPU } from '../src/gpu';
import { sampleHistoryTypes } from '../src/shaders/sampleHistory';
import { radianceGradientShader } from '../src/shaders/radianceGradient';
import { cacheExactShader } from '../src/shaders/directionalSamples';
import {
  sparseHistoryLayout,
  sparseRecordFields,
  sparseSampleCodec,
} from '../src/sparseHistory';
import {
  cacheRecordWords,
  defaultSettings,
  normalizeSettings,
  usesLegacyGI,
} from '../src/store';

it('switches the record layout and disables GI propagation while retaining all optional derivative combinations', () => {
  for (const j of [false, true])
    for (const h of [false, true]) {
      const s = normalizeSettings(structuredClone(defaultSettings), {
        directionalSamples: true,
        gi: { enabled: true },
        reprojection: { secondaryPlanes: true },
        rayBudget: { enabled: true },
        reconstructionOptions: { storeJacobian: j, storeHessian: h },
      });
      expect(s.gi.enabled).toBe(false);
      expect(usesLegacyGI(s)).toBe(false);
      expect(cacheRecordWords(s)).toBe(17 + (j ? 12 : 0) + (h ? 48 : 0));
      const f = sparseRecordFields(cacheRecordWords(s));
      expect(f.directional).toBe(true);
      expect(f.dimensions).toBe(4);
      expect(f.gradients).toBe(j);
      expect(f.hessians).toBe(h);
    }
});

it.each([17, 18, 29, 30, 65, 66, 77, 78])(
  'round trips all directed record words without merging directions (%i)',
  async (words) => {
    const gpu = await createGPU(
      new OffscreenCanvas(1, 1).getContext('webgpu')!
    );
    const f = sparseRecordFields(words),
      layout = sparseHistoryLayout(
        [{ width: 1, height: 1, layers: 1 }],
        1,
        words,
        true
      );
    const output = gpu.createStorageBuffer(
      words * 4,
      'Directed codec',
      GPUBufferUsage.COPY_SRC
    );
    const read = gpu.device.createBuffer({
      size: output.size,
      usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST,
    });
    try {
      const p = gpu.computePipeline({
        shader: (
          x
        ) => `${sampleHistoryTypes(1, 1, false, 0, undefined, false, true, f.priority, layout)}${sparseSampleCodec('codec', words)}${x.bindVarBuffer('storage', 'output:array<u32>', output)}
    @compute @workgroup_size(1)fn main(){var raw:array<u32,${words}>;for(var k=0u;k<${words}u;k++){raw[k]=bitcast<u32>(f32(k)+.25);}raw[7]=0x80000001u;raw[8]=12u;let s=codecDecode(raw);let result=codecEncode(s);for(var k=0u;k<${words}u;k++){output[k]=result[k];}}`,
      });
      const encoder = gpu.device.createCommandEncoder();
      gpu.computePass(encoder, {}, (pass) => {
        pass.setPipeline(p.pipeline);
        p.bindGroups.forEach((g, i) => pass.setBindGroup(i, g));
        pass.dispatchWorkgroups(1);
      });
      encoder.copyBufferToBuffer(output, read);
      gpu.device.queue.submit([encoder.finish()]);
      await read.mapAsync(GPUMapMode.READ);
      const actual = new Uint32Array(read.getMappedRange()),
        floats = new Float32Array(actual.buffer);
      for (let k = 0; k < words; k++) {
        if (k === 7) expect(actual[k]).toBe(0x80000001);
        else if (k === 8) expect(actual[k]).toBe(12);
        else expect(floats[k]).toBe(k + 0.25);
      }
    } finally {
      read.unmap();
      read.destroy();
      output.destroy();
      gpu.dispose();
    }
  }
);

it('fits full four-dimensional quadratics, angular terms and all mixed derivatives', async () => {
  const source = radianceGradientShader(77, true, true);
  let math = source.slice(source.indexOf('struct DirectionalFit{'));
  const gpu = await createGPU(new OffscreenCanvas(1, 1).getContext('webgpu')!);
  const output = gpu.createStorageBuffer(
      14 * 16,
      '4D fit',
      GPUBufferUsage.COPY_SRC
    ),
    read = gpu.device.createBuffer({
      size: output.size,
      usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST,
    });
  try {
    const p = gpu.computePipeline({
      shader: (
        x
      ) => `${math}${x.bindVarBuffer('storage', 'output:array<vec4f>', output)}
    @compute @workgroup_size(1)fn main(){var fit:DirectionalFit;
      for(var a=-1;a<=1;a++){for(var b=-1;b<=1;b++){for(var c=-1;c<=1;c++){for(var d=-1;d<=1;d++){
        let v=vec4f(f32(a)*.2,f32(b)*.3,f32(c)*.4,f32(d)*.5);var value=vec3f(0);var k=0u;
        for(var i=0u;i<4u;i++){value+=vec3f(f32(k+1u))*v[i];k++;}
        for(var i=0u;i<4u;i++){for(var j=i;j<4u;j++){value+=vec3f(f32(k+1u))*v[i]*v[j]*select(1.,.5,i==j);k++;}}
        directionalFitAdd(&fit,v,value,1.);
      }}}}
      let result=directionalFitSolve(fit,14u);for(var k=0u;k<14u;k++){output[k]=vec4f(result.coefficients[k],f32(result.valid));}}
    `,
    });
    const encoder = gpu.device.createCommandEncoder();
    gpu.computePass(encoder, {}, (pass) => {
      pass.setPipeline(p.pipeline);
      p.bindGroups.forEach((g, i) => pass.setBindGroup(i, g));
      pass.dispatchWorkgroups(1);
    });
    encoder.copyBufferToBuffer(output, read);
    gpu.device.queue.submit([encoder.finish()]);
    await read.mapAsync(GPUMapMode.READ);
    const actual = new Float32Array(read.getMappedRange());
    for (let k = 0; k < 14; k++) {
      expect(actual[k * 4 + 3]).toBe(1);
      for (let c = 0; c < 3; c++)
        expect(actual[k * 4 + c]).toBeCloseTo(k + 1, 3);
    }
  } finally {
    read.unmap();
    read.destroy();
    output.destroy();
    gpu.dispose();
  }
});

it('distinguishes directions at the same point while merging equal position/direction keys', async () => {
  const gpu = await createGPU(new OffscreenCanvas(1, 1).getContext('webgpu')!);
  const output = gpu.createStorageBuffer(
      16,
      'Directional exact keys',
      GPUBufferUsage.COPY_SRC
    ),
    read = gpu.device.createBuffer({
      size: 16,
      usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST,
    });
  try {
    const p = gpu.computePipeline({
      shader: (
        x
      ) => `struct HistorySample{position:vec3f,faceIdx:u32,direction:vec3f,objectIdx:u32,frontFace:u32}
      ${cacheExactShader(true)}${x.bindVarBuffer('storage', 'output:array<u32>', output)}
      @compute @workgroup_size(1)fn main(){let a=HistorySample(vec3f(1,2,3),4u,vec3f(0,0,1),5u,1u);var b=a;output[0]=u32(cacheExact(a,b));b.direction=normalize(vec3f(.1,0,1));output[1]=u32(cacheExact(a,b));b=a;b.position.x+=.1;output[2]=u32(cacheExact(a,b));b=a;b.frontFace=0u;output[3]=u32(cacheExact(a,b));}`,
    });
    const encoder = gpu.device.createCommandEncoder();
    gpu.computePass(encoder, {}, (pass) => {
      pass.setPipeline(p.pipeline);
      p.bindGroups.forEach((g, i) => pass.setBindGroup(i, g));
      pass.dispatchWorkgroups(1);
    });
    encoder.copyBufferToBuffer(output, read);
    gpu.device.queue.submit([encoder.finish()]);
    await read.mapAsync(GPUMapMode.READ);
    expect(Array.from(new Uint32Array(read.getMappedRange()))).toEqual([
      1, 0, 0, 0,
    ]);
  } finally {
    read.unmap();
    read.destroy();
    output.destroy();
    gpu.dispose();
  }
});
