import {
  afterAll,
  afterEach,
  beforeAll,
  beforeEach,
  describe,
  expect,
  it,
} from 'vitest';
import { createGPU, type GPUContext, type PipelineBuilder } from '../src/gpu';

const gpuSupported = typeof navigator !== 'undefined' && !!navigator.gpu;
const describeIf = gpuSupported ? describe : describe.skip;
const textureCases = [
  { name: 'plain 2D texture', isArray: false, layers: 1 },
  { name: 'single-layer texture array', isArray: true, layers: 1 },
  { name: 'two-layer texture array', isArray: true, layers: 2 },
];

describeIf('GPU texture binding builder', () => {
  let gpu: GPUContext;
  let device: GPUDevice;
  let computePipeline: GPUContext['computePipeline'];
  let createStorageBuffer: GPUContext['createStorageBuffer'];
  let createTexture: GPUContext['createTexture'];
  let context: GPUCanvasContext;
  let resources: (GPUTexture | GPUBuffer)[];
  const uncapturedErrors: string[] = [];

  beforeAll(async () => {
    const canvas = document.createElement('canvas');
    context = canvas.getContext('webgpu')!;
    expect(context).toBeTruthy();
    gpu = await createGPU(context);
    ({ device, computePipeline, createStorageBuffer, createTexture } = gpu);
    device.addEventListener('uncapturederror', (event) => {
      uncapturedErrors.push(event.error.message);
    });
  });

  beforeEach(() => {
    resources = [];
    uncapturedErrors.length = 0;
    device.pushErrorScope('validation');
  });

  afterEach(async () => {
    const error = await device.popErrorScope();
    resources.forEach((resource) => resource.destroy());
    expect(error?.message).toBeUndefined();
    expect(uncapturedErrors).toEqual([]);
  });

  afterAll(() => {
    gpu?.dispose();
  });

  it.each(textureCases)(
    'binds a sampled r32float $name',
    ({ isArray, layers }) => {
      const texture = createTexture(
        { width: 1, height: 1, depthOrArrayLayers: layers },
        { dimension: '2d', format: 'r32float' }
      );
      const resultBuffer = createStorageBuffer(16);
      resources.push(texture, resultBuffer);

      const result = computePipeline({
        shader: (builder) => /* wgsl */ `
        ${builder.bindTexture('image', 'unfilterable-float', texture, isArray)}
        ${builder.bindVarBuffer('storage', 'result: array<vec4f>', resultBuffer)}

        @compute @workgroup_size(1)
        fn main() {
          result[0] = textureLoad(image, vec2u(0), ${isArray ? '0, ' : ''}0);
        }
      `,
      });
      expect(result.bindGroups).toHaveLength(1);
    }
  );

  it.each(textureCases)(
    'binds storage reads and writes for a $name',
    ({ isArray, layers }) => {
      const textures = Array.from({ length: 3 }, () =>
        createTexture(
          { width: 1, height: 1, depthOrArrayLayers: layers },
          {
            dimension: '2d',
            format: 'r32float',
            usage: GPUTextureUsage.STORAGE_BINDING,
          }
        )
      );
      resources.push(...textures);
      const coordinates = `vec2u(0)${isArray ? ', 0' : ''}`;

      const result = computePipeline({
        shader: (builder) => /* wgsl */ `
        ${builder.bindStorageTexture('inputImage', 'read-only', textures[0], isArray)}
        ${builder.bindStorageTexture('outputImage', 'write-only', textures[1], isArray)}
        ${builder.bindStorageTexture('scratchImage', 'read-write', textures[2], isArray)}

        @compute @workgroup_size(1)
        fn main() {
          let value = textureLoad(inputImage, ${coordinates});
          textureStore(scratchImage, ${coordinates}, value);
          textureStore(outputImage, ${coordinates}, textureLoad(scratchImage, ${coordinates}));
        }
      `,
      });
      expect(result.bindGroups).toHaveLength(1);
    }
  );
  it('reuses compute shaders with fresh bindings and distinguishes entry points and constants', async () => {
    const original = createStorageBuffer(
      16,
      'Initial output',
      GPUBufferUsage.COPY_SRC
    );
    const rebound = createStorageBuffer(
      16,
      'Rebound output',
      GPUBufferUsage.COPY_SRC
    );
    const readback = device.createBuffer({
      size: 16,
      usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
    });
    resources.push(original, rebound, readback);
    let target = original;
    const shader = (builder: PipelineBuilder) => /* wgsl */ `
      ${builder.bindVarBuffer('storage', 'outputData:array<u32>', target)}
      override factor:u32=1u;override outputIndex:u32=0u;
      @compute @workgroup_size(1) fn first(){outputData[outputIndex]=factor;}
      @compute @workgroup_size(1) fn second(){outputData[outputIndex]=factor+10u;}
    `;
    const initial = computePipeline({
      shader,
      entryPoint: 'first',
      constants: { factor: 2, outputIndex: 0 },
    });
    target = rebound;
    const reused = computePipeline(
      { shader, entryPoint: 'first', constants: { factor: 2, outputIndex: 0 } },
      initial.pipeline
    );
    expect(reused.pipeline).toBe(initial.pipeline);
    const otherEntry = computePipeline(
      {
        shader,
        entryPoint: 'second',
        constants: { factor: 3, outputIndex: 1 },
      },
      reused.pipeline
    );
    expect(otherEntry.pipeline).not.toBe(reused.pipeline);
    const otherConstants = computePipeline(
      {
        shader,
        entryPoint: 'second',
        constants: { factor: 4, outputIndex: 2 },
      },
      otherEntry.pipeline
    );
    expect(otherConstants.pipeline).not.toBe(otherEntry.pipeline);
    const encoder = device.createCommandEncoder();
    for (const { pipeline, bindGroups } of [
      reused,
      otherEntry,
      otherConstants,
    ]) {
      const pass = encoder.beginComputePass();
      pass.setPipeline(pipeline);
      bindGroups.forEach((group, i) => pass.setBindGroup(i, group));
      pass.dispatchWorkgroups(1);
      pass.end();
    }
    encoder.copyBufferToBuffer(rebound, readback);
    device.queue.submit([encoder.finish()]);
    await readback.mapAsync(GPUMapMode.READ);
    expect([...new Uint32Array(readback.getMappedRange()).slice(0, 3)]).toEqual(
      [2, 13, 14]
    );
    readback.unmap();
  });
});
