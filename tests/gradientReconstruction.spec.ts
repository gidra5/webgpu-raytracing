import { expect, it } from 'vitest';
import { createGPU } from '../src/gpu';
import { gradientReconstructionShader } from '../src/shaders/gradientReconstruction';

it.each([false, true])(
  'fills only compatible, visible gaps without changing observation counts (separate output %s)',
  async (separate) => {
    const gpu = await createGPU(
      document.createElement('canvas').getContext('webgpu')!
    );
    const { device } = gpu;
    const texture = (label: string) =>
      device.createTexture({
        label,
        size: [8, 1, 1],
        format: 'rgba32float',
        usage:
          GPUTextureUsage.STORAGE_BINDING |
          GPUTextureUsage.COPY_SRC |
          GPUTextureUsage.COPY_DST,
      });
    const raw = texture('Original observations'),
      output = separate ? texture('Existing reconstructed colors') : raw,
      readback = device.createBuffer({
        size: 256,
        usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
      });
    const coverage = gpu.createStorageBuffer(
      8 * 4,
      'Existing observation coverage',
      GPUBufferUsage.COPY_DST
    );
    const observations = new Float32Array(32),
      colors = new Float32Array(32);
    for (let i = 0; i < 8; i++) colors.set([9, 8, 7, 3], i * 4);
    observations.set([0, 0, 0, 1], 4); // A real black observation must remain black.
    observations.set([0.1, 0.2, 0.3, 0], 8); // Analytic sky has no observation count.
    observations.set([2, 3, 4, 5], 28);
    device.queue.writeBuffer(
      coverage,
      0,
      new Uint32Array([0, 1, 0, 0, 0, 0, 0, 5])
    );
    device.queue.writeTexture(
      { texture: raw },
      observations,
      { bytesPerRow: 128 },
      [8, 1, 1]
    );
    if (separate)
      device.queue.writeTexture(
        { texture: output },
        colors,
        { bytesPerRow: 128 },
        [8, 1, 1]
      );
    device.pushErrorScope('validation');
    try {
      const pass = gpu.computePipeline({
        entryPoint: 'cacheFillGradientGaps',
        shader: (x) => `
        const viewport=vec2u(8,1);const MISS_OBJECT=0xffffffffu;
        const viewMatrix=mat4x4f(vec4f(1,0,0,0),vec4f(0,1,0,0),vec4f(0,0,1,0),vec4f(0,0,0,1));
        struct Frame{counter:u32}const frame=Frame(7u);
        var<private> counter:u32;var<private> layer:u32;
        struct HistorySample{position:vec3f,faceIdx:u32,objectIdx:u32,frontFace:u32,birth:u32,weight:f32}
        struct Material{doubleSided:u32}const materials=array<Material,2>(Material(0u),Material(1u));
        struct Face{materialIdx:u32}const faces=array<Face,2>(Face(0u),Face(1u));
        struct RasterSurface{position:vec3f,normal:vec3f,face:u32,object:u32}
        fn primaryRasterSurface(pixel:vec2u,depth:u32)->RasterSurface{
          let back=pixel.x==3u||pixel.x==4u;
          return RasterSurface(vec3f(f32(pixel.x),0,-2),vec3f(0,0,select(1.,-1.,back)),select(0u,1u,pixel.x==4u),select(2u,MISS_OBJECT,pixel.x==2u));
        }
        struct RadianceGradientLookup{found:bool,radiance:vec3f}
        fn radianceGradientLookup(point:HistorySample)->RadianceGradientLookup{
          if point.objectIdx!=2u||point.position.z!=-2.||point.position.x==5.{return RadianceGradientLookup(false,vec3f(0));}
          if point.position.x==6.{return RadianceGradientLookup(true,vec3f(bitcast<f32>(0x7f800000u+(u32(point.position.x)-6u))));}
          if point.frontFace==0u{return RadianceGradientLookup(point.faceIdx==1u,vec3f(.5,.25,.125));}
          return RadianceGradientLookup(point.faceIdx==0u,vec3f(.25,.5,.75));
        }
        ${x.bindVarBuffer('read-only-storage', 'coverage:array<u32>', coverage)}
        fn gradientPixelHasObservation(pixel:u32,depth:u32)->bool{return coverage[pixel]>0u;}
        ${separate ? '' : x.bindStorageTexture('imageTexture', 'write-only', raw, true)}
        ${separate ? x.bindStorageTexture('gradientOutput', 'write-only', output, true) : ''}
        ${gradientReconstructionShader(separate)}
      `,
      });
      const encoder = device.createCommandEncoder();
      gpu.computePass(encoder, {}, (p) => {
        p.setPipeline(pass.pipeline);
        pass.bindGroups.forEach((b, i) => p.setBindGroup(i, b));
        p.dispatchWorkgroups(1);
      });
      encoder.copyTextureToBuffer(
        { texture: output },
        { buffer: readback, bytesPerRow: 256 },
        [8, 1, 1]
      );
      device.queue.submit([encoder.finish()]);
      await readback.mapAsync(GPUMapMode.READ);
      const actual = new Float32Array(readback.getMappedRange()).slice(0, 32);
      readback.unmap();
      const validation = await device.popErrorScope();
      expect(validation?.message ?? '').toBe('');
      const expected = (separate ? colors : observations).slice();
      expected.set([0.25, 0.5, 0.75, 0], 0);
      expected.set([0.5, 0.25, 0.125, 0], 16);
      for (let i = 0; i < expected.length; i++)
        expect(
          actual[i],
          `pixel ${Math.floor(i / 4)} channel ${i % 4}`
        ).toBeCloseTo(expected[i], 5);
      if (separate) {
        const check = device.createCommandEncoder();
        check.copyTextureToBuffer(
          { texture: raw },
          { buffer: readback, bytesPerRow: 256 },
          [8, 1, 1]
        );
        device.queue.submit([check.finish()]);
        await readback.mapAsync(GPUMapMode.READ);
        expect(
          Array.from(new Float32Array(readback.getMappedRange()).slice(0, 32))
        ).toEqual(Array.from(observations));
        readback.unmap();
      }
    } finally {
      readback.destroy();
      coverage.destroy();
      raw.destroy();
      if (separate) output.destroy();
      gpu.dispose();
    }
  }
);
