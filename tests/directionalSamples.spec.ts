import { it, expect } from 'vitest';
import { createGPU } from '../src/gpu';
import { sampleHistoryTypes } from '../src/shaders/sampleHistory';
import { radianceGradientShader } from '../src/shaders/radianceGradient';
import { cacheExactShader } from '../src/shaders/directionalSamples';
import { specularStatisticsWGSL } from '../src/rays/connections';
import {
  sparseHistoryLayout,
  sparseRecordFields,
  sparseSampleCodec,
  directionalHessianPairs,
  directionalHessianField,
} from '../src/sparseHistory';
import { readRadianceDerivatives } from '../src/multiview/inspection';
import {
  cacheRecordWords,
  defaultSettings,
  normalizeSettings,
  usesSharedGI,
  ProjectionType,
  ShadingModel,
} from '../src/store';

it('keeps the GI preference while switching in and out of adaptive camera modes', () => {
  for (const shadingModel of [
    ShadingModel.Diffuse,
    ShadingModel.MetallicRoughness,
  ]) {
    const active = normalizeSettings(defaultSettings, {
      shadingModel,
      gi: { enabled: true },
      camera: {
        projectionType: ProjectionType.Perspective,
        circleOfConfusion: 0,
      },
      motionBlur: { enabled: false },
      rayBudget: { enabled: true },
      reprojection: {
        enabled: true,
        secondaryPlanes: true,
        secondaryViews: false,
      },
    });
    expect(usesSharedGI(active)).toBe(true);
    expect(
      usesSharedGI(
        normalizeSettings(active, {
          reprojection: { secondaryViews: true, secondaryPlanes: false },
        })
      )
    ).toBe(true);
    for (const patch of [
      ...[
        ProjectionType.Fisheye,
        ProjectionType.Panini,
        ProjectionType.Orthographic,
      ].map((projectionType) => ({ camera: { projectionType } })),
      { camera: { circleOfConfusion: 0.1 } },
      { motionBlur: { enabled: true } },
      { rayBudget: { enabled: false } },
      { reprojection: { enabled: false } },
      { reprojection: { secondaryPlanes: false, secondaryViews: false } },
    ]) {
      const fallback = normalizeSettings(active, patch);
      expect(fallback.gi.enabled).toBe(true);
      expect(usesSharedGI(fallback)).toBe(false);
      expect(usesSharedGI(normalizeSettings(fallback, active))).toBe(true);
    }
  }
});

it('supports directional GI propagation while retaining all optional derivative combinations', () => {
  for (const j of [false, true])
    for (const h of [false, true]) {
      const s = normalizeSettings(structuredClone(defaultSettings), {
        gi: { enabled: true },
        reprojection: { secondaryPlanes: true },
        rayBudget: { enabled: true },
        reconstructionOptions: {
          cacheFill: true,
          storeJacobian: j,
          storeHessian: h,
        },
      });
      expect(s.gi.enabled).toBe(true);
      expect(usesSharedGI(s)).toBe(true);
      expect(cacheRecordWords(s)).toBe(20 + (j ? 12 : 0) + (h ? 30 : 0));
      const f = sparseRecordFields(cacheRecordWords(s));
      expect(f.directional).toBe(true);
      expect(f.dimensions).toBe(4);
      expect(f.gradients).toBe(j);
      expect(f.hessians).toBe(h);
    }
});

it.each([
  17, 18, 29, 30, 47, 48, 59, 60, 40, 41, 52, 53, 70, 71, 82, 83, 127, 128, 139,
  140, 157, 158, 169, 170, 20, 21, 32, 33, 50, 51, 62, 63, 44, 45, 56, 57, 74,
  75, 86, 87, 131, 132, 143, 144, 161, 162, 173, 174,
])(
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
        ) => `${sampleHistoryTypes(1, 1, false, true, f.priority, layout)}${sparseSampleCodec('codec', words)}${x.bindVarBuffer('storage', 'output:array<u32>', output)}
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
        else if (f.optical && k === f.optical + 2)
          expect(actual[k]).toBe(0); // Only the low byte identifies the optical event.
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

it('packs the symmetric Hessian without changing the Taylor quadratic and exposes the full tensor to inspection', async () => {
  const words = 82,
    fields = sparseRecordFields(words),
    layout = sparseHistoryLayout(
      [{ width: 1, height: 1, layers: 1 }],
      1,
      words,
      true
    );
  const gpu = await createGPU(new OffscreenCanvas(1, 1).getContext('webgpu')!);
  const output = gpu.createStorageBuffer(
    (words + 3) * 4,
    'Symmetric Hessian',
    GPUBufferUsage.COPY_SRC
  );
  const read = gpu.device.createBuffer({
    size: output.size,
    usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST,
  });
  const value = (i: number, j: number) => [i * 4 + j + 1, 2 * i - j, i + 3 * j];
  try {
    const pipeline = gpu.computePipeline({
      shader: (x) => `
      ${sampleHistoryTypes(1, 1, false, true, false, layout)}
      ${sparseSampleCodec('codec', words)}
      ${x.bindVarBuffer('storage', 'output:array<u32>', output)}
      @compute @workgroup_size(1)fn main(){var s:HistorySample;
        ${directionalHessianPairs.map(([i, j]) => `s.${directionalHessianField(i, j)}=vec3f(${value(i, j).join(',')});`).join('')}
        let raw=codecEncode(s);let packed=codecDecode(raw);let delta=vec4f(.25,-.5,.75,1.);
        var expected=vec3f(0);var actual=vec3f(0);
        ${directionalHessianPairs.map(([i, j]) => `expected+=.5*s.${directionalHessianField(i, j)}*delta[${i}]*delta[${j}];actual+=.5*packed.${directionalHessianField(i, j)}*delta[${i}]*delta[${j}];`).join('')}
        for(var k=0u;k<${words}u;k++){output[k]=raw[k];}
        let difference=bitcast<vec3u>(actual-expected);for(var k=0u;k<3u;k++){output[${words}u+k]=difference[k];}
      }`,
    });
    const encoder = gpu.device.createCommandEncoder();
    gpu.computePass(encoder, {}, (pass) => {
      pass.setPipeline(pipeline.pipeline);
      pipeline.bindGroups.forEach((g, i) => pass.setBindGroup(i, g));
      pass.dispatchWorkgroups(1);
    });
    encoder.copyBufferToBuffer(output, read);
    gpu.device.queue.submit([encoder.finish()]);
    await read.mapAsync(GPUMapMode.READ);
    const data = new Float32Array(read.getMappedRange());
    expect(Array.from(data.slice(words))).toEqual([0, 0, 0]);
    const decoded = readRadianceDerivatives(data, 0, fields);
    for (const [i, j] of directionalHessianPairs)
      expect(decoded.radianceHessian4D![i][j]).toEqual(
        value(i, j).map((v, c) => (v + value(j, i)[c]) * 0.5)
      );
    expect(decoded.radianceHessian!.vu).toEqual(decoded.radianceHessian!.uv);
    expect(decoded.radianceHessian!.vv).toEqual(
      decoded.radianceHessian4D![1][1]
    );
  } finally {
    if (read.mapState === 'mapped') read.unmap();
    read.destroy();
    output.destroy();
    gpu.dispose();
  }
});

it('fits full four-dimensional quadratics, angular terms and all mixed derivatives', async () => {
  const source = radianceGradientShader(59, true, true);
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

it.each([false, true])(
  'distinguishes directed exact keys, including the generating view for PBR (%s)',
  async (physical) => {
    const gpu = await createGPU(
      new OffscreenCanvas(1, 1).getContext('webgpu')!
    );
    const output = gpu.createStorageBuffer(
        32,
        'Directional exact keys',
        GPUBufferUsage.COPY_SRC
      ),
      read = gpu.device.createBuffer({
        size: 32,
        usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST,
      });
    try {
      const p = gpu.computePipeline({
        shader: (x) => `
      ${sampleHistoryTypes(1, 1, false, true, false, sparseHistoryLayout([{ width: 1, height: 1, layers: 1 }], 1, physical ? 40 : 17, true))}
      ${physical ? `fn connectionPending(c:SpecularConnection)->bool{return c.state!=0u&&(c.state&0xc0000000u)==0u;}${specularStatisticsWGSL}` : ''}
      ${cacheExactShader(true, physical)}${x.bindVarBuffer('storage', 'output:array<u32>', output)}
      @compute @workgroup_size(1)fn main(){var a:HistorySample;a.position=vec3f(1,2,3);a.faceIdx=4u;a.direction=vec3f(0,0,1);a.objectIdx=5u;a.frontFace=1u;${physical ? 'a.directionOutgoing=vec3f(0,1,0);' : ''}var b=a;output[0]=u32(cacheExact(a,b));b.direction=normalize(vec3f(.1,0,1));output[1]=u32(cacheExact(a,b));b=a;b.position.x+=.1;output[2]=u32(cacheExact(a,b));b=a;b.frontFace=0u;output[3]=u32(cacheExact(a,b));b=a;${physical ? 'b.directionOutgoing=vec3f(1,0,0);' : ''}output[4]=u32(cacheExact(a,b));b=a;output[5]=u32(cacheExact(a,b));}`,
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
        1,
        0,
        0,
        0,
        physical ? 0 : 1,
        1,
        0,
        0,
      ]);
    } finally {
      read.unmap();
      read.destroy();
      output.destroy();
      gpu.dispose();
    }
  }
);
