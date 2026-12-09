import { expect, it } from 'vitest';
import { createGPU } from '../src/gpu';
import { gradientReconstructionShader } from '../src/shaders/gradientReconstruction';

it.each([
  { separate: false, visible: false },
  { separate: true, visible: false },
  { separate: false, visible: true },
  { separate: true, visible: true },
])(
  'fills only compatible, visible gaps without changing observation counts (separate output $separate, visible peel only $visible)',
  async ({ separate, visible }) => {
    const gpu = await createGPU(
      document.createElement('canvas').getContext('webgpu')!
    );
    const { device } = gpu;
    const layers = visible ? 3 : 1;
    const texture = (label: string) =>
      device.createTexture({
        label,
        size: [8, 1, layers],
        format: 'rgba32float',
        usage:
          GPUTextureUsage.STORAGE_BINDING |
          GPUTextureUsage.COPY_SRC |
          GPUTextureUsage.COPY_DST,
      });
    const raw = texture('Original observations'),
      output = separate ? texture('Existing reconstructed colors') : raw,
      readback = device.createBuffer({
        size: 256 * layers,
        usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
      });
    const coverage = gpu.createStorageBuffer(
      8 * layers * 4,
      'Existing observation coverage',
      GPUBufferUsage.COPY_DST
    );
    const observations = new Float32Array(32 * layers),
      colors = new Float32Array(32 * layers),
      counts = new Uint32Array(8 * layers);
    for (let i = 0; i < 8 * layers; i++) colors.set([9, 8, 7, 3], i * 4);
    const selected = visible ? 8 : 0;
    observations.set([0, 0, 0, 1], (selected + 1) * 4);
    counts[selected + 1] = 1;
    observations.set([0.1, 0.2, 0.3, 0], (selected + (visible ? 5 : 2)) * 4);
    if (!visible) {
      observations.set([2, 3, 4, 5], 28);
      counts[7] = 5;
    }
    device.queue.writeBuffer(coverage, 0, counts);
    device.queue.writeTexture(
      { texture: raw },
      observations,
      { bytesPerRow: 128, rowsPerImage: 1 },
      [8, 1, layers]
    );
    if (separate)
      device.queue.writeTexture(
        { texture: output },
        colors,
        { bytesPerRow: 128, rowsPerImage: 1 },
        [8, 1, layers]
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
          let back=pixel.x==3u||pixel.x==4u${visible ? '||(pixel.x==0u&&depth==1u)' : ''};
          return RasterSurface(vec3f(f32(pixel.x),f32(depth),-2),vec3f(0,0,select(1.,-1.,back)),select(0u,1u,pixel.x==4u),select(2u,MISS_OBJECT,${visible ? 'pixel.x==5u&&depth==1u' : 'pixel.x==2u'}));
        }
        struct RadianceGradientLookup{found:bool,radiance:vec3f}
        fn radianceGradientLookup(point:HistorySample)->RadianceGradientLookup{
          if point.objectIdx!=2u||point.position.z!=-2.||point.position.x==${visible ? '6.' : '5.'}{return RadianceGradientLookup(false,vec3f(0));}
          ${visible ? '' : 'if point.position.x==6.{return RadianceGradientLookup(true,vec3f(bitcast<f32>(0x7f800000u+(u32(point.position.x)-6u))));}'}
          if point.frontFace==0u{return RadianceGradientLookup(point.faceIdx==1u,vec3f(.5,.25,.125));}
          return RadianceGradientLookup(point.faceIdx==0u,vec3f(.25,.5,.75));
        }
        ${x.bindVarBuffer('read-only-storage', 'coverage:array<u32>', coverage)}
        fn gradientPixelHasObservation(pixel:u32,depth:u32)->bool{return coverage[pixel+depth*viewport.x]>0u;}
        ${separate ? '' : x.bindStorageTexture('imageTexture', 'write-only', raw, true)}
        ${separate ? x.bindStorageTexture('gradientOutput', 'write-only', output, true) : ''}
        ${gradientReconstructionShader(separate, visible ? { firstLayer: 1, layerCount: layers } : undefined)}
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
        { buffer: readback, bytesPerRow: 256, rowsPerImage: 1 },
        [8, 1, layers]
      );
      device.queue.submit([encoder.finish()]);
      await readback.mapAsync(GPUMapMode.READ);
      const mapped = new Float32Array(readback.getMappedRange());
      const actual = Array.from({ length: layers }, (_, depth) =>
        Array.from(mapped.slice(depth * 64, depth * 64 + 32))
      ).flat();
      readback.unmap();
      const validation = await device.popErrorScope();
      expect(validation?.message ?? '').toBe('');
      const expected = (separate ? colors : observations).slice();
      if (visible) {
        // Skip a back-facing selected peel, preserve a real black selected
        // surface, and leave all earlier/hidden peels untouched.
        expected.set([0.25, 0.5, 0.75, 0], (16 + 0) * 4);
        expected.set([0.25, 0.5, 0.75, 0], (8 + 2) * 4);
        expected.set([0.5, 0.25, 0.125, 0], (8 + 4) * 4);
        expected.set([0.25, 0.5, 0.75, 0], (8 + 7) * 4);
      } else {
        expected.set([0.25, 0.5, 0.75, 0], 0);
        expected.set([0.5, 0.25, 0.125, 0], 16);
      }
      for (let i = 0; i < expected.length; i++)
        expect(
          actual[i],
          `peel ${Math.floor(i / 32)} pixel ${Math.floor(i / 4) % 8} channel ${i % 4}`
        ).toBeCloseTo(expected[i], 5);
      if (separate) {
        const check = device.createCommandEncoder();
        check.copyTextureToBuffer(
          { texture: raw },
          { buffer: readback, bytesPerRow: 256, rowsPerImage: 1 },
          [8, 1, layers]
        );
        device.queue.submit([check.finish()]);
        await readback.mapAsync(GPUMapMode.READ);
        const unchanged = new Float32Array(readback.getMappedRange());
        expect(
          Array.from({ length: layers }, (_, depth) =>
            Array.from(unchanged.slice(depth * 64, depth * 64 + 32))
          ).flat()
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
