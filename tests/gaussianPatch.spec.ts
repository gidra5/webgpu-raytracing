import { it, expect } from 'vitest';
import { temporalWGSL } from '../src/rays/temporal';
import { createGPU } from '../src/gpu';
import {
  patchCodec,
  patchMembers,
  patchStride,
  patchLayout,
} from '../src/gaussian';
import { gaussianPatchShader } from '../src/shaders/gaussianPatch';
import { sparseRecordFields } from '../src/sparseHistory';
import { readRadianceDerivatives } from '../src/multiview/inspection';

it('packs 55 independent covariance entries before optional GI state', () => {
  for (const gi of [false, true])
    for (const priority of [false, true]) {
      const words = patchStride(gi, priority),
        f = patchLayout(words);
      expect(f.covariance + 55).toBe(f.temporal);
      expect(f.temporal + 23 + (gi ? 4 : 0)).toBe(words);
      expect(sparseRecordFields(words)).toMatchObject({
        priority,
        gi,
        gaussian: true,
        optical: 0,
        derivatives: false,
      });
    }
});

it('merges RGB patches on the GPU, preserves all cross moments and conditions in both directions', async () => {
  const gpu = await createGPU(new OffscreenCanvas(1, 1).getContext('webgpu')!);
  const device = gpu.device;
  const output = gpu.createStorageBuffer(
    118 * 4,
    'Patch statistics',
    GPUBufferUsage.COPY_SRC
  );
  const read = device.createBuffer({
    size: output.size,
    usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
  });
  const source = gaussianPatchShader(false, true);
  const extract = (name: string) => {
    const start = source.indexOf('fn ' + name + '(');
    if (start < 0) throw Error(name);
    return source.slice(start, source.indexOf('\n}', start) + 2);
  };
  try {
    const module = device.createShaderModule({
      code: `
    struct HistorySample{position:vec3f,faceIdx:u32,contribution:vec3f,objectIdx:u32,birth:u32,priority:u32,weight:f32,frontFace:u32,direction:vec3f,directionPDF:f32,directionDirect:vec3f,directionUpdates:u32,${patchMembers}}
    struct Frame{sceneTime:f32}
    var<private> frame:Frame;
    @group(0) @binding(0) var<storage,read_write> result:array<u32>;
    ${temporalWGSL}
    ${patchCodec('test', 91)}
    ${source.slice(source.indexOf('fn directionalPack'), source.indexOf('fn directionalUnpack'))}
    ${['patchIndex', 'patchSurface', 'patchCompatible', 'patchMerge', 'patchConditional'].map(extract).join('\n')}
    @compute @workgroup_size(1) fn main(){
      var a:HistorySample;
      a.directionUpdates=1u;a.patchWeight=1.;a.patchWeight2=1.;a.directionPDF=1.;
      a.direction=vec3f(0,0,1);a.directionOutgoing=a.direction;
      var b=a;b.patchWeight=3.;b.patchWeight2=9.;
      b.contribution=vec3f(8,9,10);b.directionTransport=vec3f(2,4,8);
      for(var i=0u;i<7u;i++){b.patchMean[i]=f32(i+1u)*.01;}
      let packed=testEncode(patchMerge(a,b));
      for(var i=0u;i<91u;i++){result[i]=packed[i];}
      let merged=testDecode(packed);
      for(var i=0u;i<2u;i++){
        let value=patchConditional(merged,vec2f(0),a.direction,i==1u);
        for(var c=0u;c<3u;c++){result[91u+3u*i+c]=bitcast<u32>(value[c]);}
      }
      result[97]=u32(patchCompatible(a,b));
      b.directionPDF=2.;result[98]=u32(patchCompatible(a,b));
      b.directionPDF=-1.;result[99]=u32(patchCompatible(a,b));
      // A failed scattering trial contributes to the MC denominator, but
      // contributes no mass to the joint distribution.
      var zero=a;zero.patchWeight=0.;zero.patchWeight2=0.;
      let third=patchMerge(merged,zero);
      result[100]=third.directionUpdates;
      result[101]=bitcast<u32>(third.patchWeight);
      result[102]=bitcast<u32>(third.patchWeight2);
      result[103]=bitcast<u32>(third.contribution.x);
      result[104]=bitcast<u32>(third.patchCov[49]);
      result[105]=bitcast<u32>(third.directionTransport.x);
      // Joint rates (1,2), (2,4). Predict before adding the second observation.
      let first=temporalStep(vec3f(1),vec3f(2),vec3f(1.1),vec3f(2.2),array<f32,16>(),.1);
      let second=temporalStep(vec3f(1.1),vec3f(2.2),vec3f(1.3),vec3f(2.6),first.trend,.1);
      for(var k=0u;k<6u;k++){result[106u+k]=bitcast<u32>(second.trend[3u*k]);}
      result[112]=bitcast<u32>(second.gain.x);
      result[113]=bitcast<u32>(second.light.x);
      let seek=temporalStep(vec3f(1),vec3f(2),vec3f(1.1),vec3f(2.2),second.trend,-.1);
      let cut=temporalStep(vec3f(1),vec3f(2),vec3f(0),vec3f(0),second.trend,.1);
      result[114]=bitcast<u32>(seek.trend[15]);
      result[115]=bitcast<u32>(cut.light.x);
      result[116]=bitcast<u32>(cut.trend[3]);
      result[117]=bitcast<u32>(cut.trend[0]);
    }`,
    });
    const pipeline = await device.createComputePipelineAsync({
      layout: 'auto',
      compute: { module, entryPoint: 'main' },
    });
    const cmd = device.createCommandEncoder(),
      pass = cmd.beginComputePass();
    pass.setPipeline(pipeline);
    pass.setBindGroup(
      0,
      device.createBindGroup({
        layout: pipeline.getBindGroupLayout(0),
        entries: [{ binding: 0, resource: { buffer: output } }],
      })
    );
    pass.dispatchWorkgroups(1);
    pass.end();
    cmd.copyBufferToBuffer(output, 0, read, 0, output.size);
    device.queue.submit([cmd.finish()]);
    await read.mapAsync(GPUMapMode.READ);
    const values = new Float32Array(read.getMappedRange());
    const record = readRadianceDerivatives(values, 0, sparseRecordFields(91)),
      stats = record.gaussian!;
    expect(record.directionTransport).toEqual([1, 2, 4]);
    expect(stats).toMatchObject({
      observations: 2,
      weightSum: 4,
      weightSquaredSum: 10,
      weightVariance: 2,
      effectiveSamples: 1.6,
    });
    const delta = [0.01, 0.02, 0.03, 0.04, 0.05, 0.06, 0.07, 8, 9, 10];
    for (let i = 0; i < 10; i++) {
      expect(stats.mean[i]).toBeCloseTo(0.75 * delta[i], 5);
      for (let j = 0; j < 10; j++)
        expect(stats.covariance[i][j]).toBeCloseTo(
          0.1875 * delta[i] * delta[j],
          5
        );
    }
    for (const rgb of values.slice(91, 97))
      expect(Math.abs(rgb)).toBeLessThan(0.1);
    expect(Array.from(new Uint32Array(values.buffer).slice(97, 101))).toEqual([
      1, 0, 0, 3,
    ]);
    expect(Array.from(values.slice(101, 105))).toEqual([4, 10, 6, 12]);
    expect(values[105]).toBeCloseTo(2 / 3, 6);
    [1.5, 3, 0.25, 1, 0.5, 2, 1.2825, 2.565, 0, 0, 0, 0].forEach((v, i) =>
      expect(values[106 + i]).toBeCloseTo(v, 4)
    );
  } finally {
    read.unmap();
    read.destroy();
    output.destroy();
    gpu.dispose();
  }
});
