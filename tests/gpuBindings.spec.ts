import {
  afterAll,
  afterEach,
  beforeAll,
  beforeEach,
  describe,
  expect,
  it,
  vi,
} from 'vitest';
import {
  createGPU,
  highestSupportedLimits,
  type GPUContext,
  type PipelineBuilder,
} from '../src/gpu';
import structs from '../src/shaders/structs';
import { textureSamplingModule } from '../src/shaders/materials';
import { uploadTextures } from '../src/scene/textures';
import { createRoot, createSignal } from 'solid-js';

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
  let adapterLimits: Record<string, number>;
  let resources: (GPUTexture | GPUBuffer)[];
  const uncapturedErrors: string[] = [];

  beforeAll(async () => {
    const canvas = document.createElement('canvas');
    context = canvas.getContext('webgpu')!;
    expect(context).toBeTruthy();
    const requestAdapter = navigator.gpu.requestAdapter.bind(navigator.gpu);
    const adapterSpy = vi
      .spyOn(navigator.gpu, 'requestAdapter')
      .mockImplementationOnce(async (options) => {
        expect(options?.powerPreference).toBe('high-performance');
        const adapter = await requestAdapter(options);
        adapterLimits = highestSupportedLimits(adapter!.limits);
        return adapter;
      });
    try {
      gpu = await createGPU(context);
    } finally {
      adapterSpy.mockRestore();
    }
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

  it('requests every advertised adapter limit, including inherited alignment getters', () => {
    expect(Object.keys(adapterLimits).length).toBeGreaterThan(20);
    expect(gpu.requestedLimits).toEqual(adapterLimits);
    for (const [name, value] of Object.entries(adapterLimits))
      expect(device.limits[name], name).toBe(value);
    const inherited = Object.create({
      minUniformBufferOffsetAlignment: 64,
      maxBufferSize: 2 ** 32,
      helper: () => {},
    });
    expect(highestSupportedLimits(inherited)).toEqual({
      minUniformBufferOffsetAlignment: 64,
      maxBufferSize: 2 ** 32,
    });
  });

  it('reports tagged live resources and releases their allocation totals', async () => {
    const before = gpu.memoryReport;
    let notifications = 0;
    const stop = gpu.onMemoryChange(() => notifications++);
    const buffer = gpu.tagResource(
      createStorageBuffer(64, 'Tracked geometry'),
      'geometry'
    );
    const texture = gpu.tagResource(
      createTexture(
        { width: 8, height: 8, depthOrArrayLayers: 2 },
        { format: 'rgba8unorm', mipLevelCount: 3 }
      ),
      'materialTextures'
    );
    resources.push(buffer, texture);
    const report = gpu.memoryReport;
    expect(report.totalAvailableBytes).toBeNull();
    expect(report.totalBytes).toBe(
      before.totalBytes + 64 + (64 + 16 + 4) * 4 * 2
    );
    expect(report.categories.find((row) => row.id === 'geometry')?.bytes).toBe(
      64
    );
    expect(report.largestStorageBufferBytes).toBe(64);
    expect(report.largestTextureLayers).toBe(2);
    expect(gpu.memoryReport).toBe(report);
    expect(report.categories.reduce((sum, row) => sum + row.bytes, 0)).toBe(
      report.totalBytes
    );
    await Promise.resolve();
    expect(notifications).toBe(1);
    buffer.destroy();
    texture.destroy();
    expect(gpu.memoryBytes).toBe(before.totalBytes);
    await Promise.resolve();
    expect(notifications).toBe(2);
    stop();
  });

  it('samples the encoded array and layer for differently sized material textures', async () => {
    const textures = [1, 4, 16].map((size, group) => {
      const texture = createTexture(
        { width: size, height: size, depthOrArrayLayers: 2 },
        { format: 'rgba8unorm' }
      );
      resources.push(texture);
      for (let layer = 0; layer < 2; layer++) {
        const pixels = new Uint8Array(size * size * 4);
        for (let i = 0; i < size * size; i++) {
          pixels[i * 4 + group] = 255;
          pixels[i * 4 + 3] = 255;
          if (layer) pixels[i * 4] = 255;
        }
        device.queue.writeTexture(
          { texture, origin: [0, 0, layer] },
          pixels,
          { bytesPerRow: size * 4 },
          [size, size, 1]
        );
      }
      return texture;
    });
    const output = createStorageBuffer(
      64,
      'Texture samples',
      GPUBufferUsage.COPY_SRC
    );
    const readback = device.createBuffer({
      size: 64,
      usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
    });
    resources.push(output, readback);
    const { pipeline, bindGroups } = computePipeline({
      shader: (builder) => /* wgsl */ `
      ${structs}
      ${builder.bindVarBuffer('storage', 'outputData:array<vec4f>', output)}
      ${textures.map((texture, i) => builder.bindTexture(i ? 'materialTextures' + i : 'materialTextures', 'float', texture, true)).join('\n')}
      ${builder.bindSampler('materialSampler', 'filtering', device.createSampler())}
      ${textureSamplingModule(3)}
      @compute @workgroup_size(1) fn main(){
        outputData[0]=readMaterialTexture(0,vec2f(0.5),0.0);
        outputData[1]=readMaterialTexture(65536,vec2f(0.5),0.0);
        outputData[2]=readMaterialTexture(131072,vec2f(0.5),0.0);
        outputData[3]=readMaterialTexture(65537,vec2f(0.5),0.0);
      }
    `,
    });
    const encoder = device.createCommandEncoder(),
      pass = encoder.beginComputePass();
    pass.setPipeline(pipeline);
    bindGroups.forEach((group, i) => pass.setBindGroup(i, group));
    pass.dispatchWorkgroups(1);
    pass.end();
    encoder.copyBufferToBuffer(output, readback);
    device.queue.submit([encoder.finish()]);
    await readback.mapAsync(GPUMapMode.READ);
    expect([...new Float32Array(readback.getMappedRange())]).toEqual([
      1, 0, 0, 1, 0, 1, 0, 1, 0, 0, 1, 1, 1, 1, 0, 1,
    ]);
    readback.unmap();
  });

  it('reuses asynchronously compiled kernels with fresh resource bindings', async () => {
    const first = createStorageBuffer(
      4,
      'First async target',
      GPUBufferUsage.COPY_SRC
    );
    const second = createStorageBuffer(
      4,
      'Second async target',
      GPUBufferUsage.COPY_SRC
    );
    const readback = device.createBuffer({
      size: 8,
      usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST,
    });
    resources.push(first, second, readback);
    const shader = (target: GPUBuffer) => (builder: PipelineBuilder) => `
      ${builder.bindVarBuffer('storage', 'result:array<u32>', target)}
      @compute @workgroup_size(1) fn main(){ result[0]=42u; }
    `;
    const a = await gpu.computePipelineAsync({ shader: shader(first) });
    const b = await gpu.computePipelineAsync(
      { shader: shader(second) },
      a.pipeline
    );
    expect(b.pipeline).toBe(a.pipeline);
    expect(b.bindGroups[0]).not.toBe(a.bindGroups[0]);
    const encoder = device.createCommandEncoder();
    for (const job of [a, b]) {
      const pass = encoder.beginComputePass();
      pass.setPipeline(job.pipeline);
      pass.setBindGroup(0, job.bindGroups[0]);
      pass.dispatchWorkgroups(1);
      pass.end();
    }
    encoder.copyBufferToBuffer(first, 0, readback, 0, 4);
    encoder.copyBufferToBuffer(second, 0, readback, 4, 4);
    device.queue.submit([encoder.finish()]);
    await readback.mapAsync(GPUMapMode.READ);
    expect([...new Uint32Array(readback.getMappedRange())]).toEqual([42, 42]);
    readback.unmap();
  });

  it('prepares changed reactive kernels without synchronous native compilation', async () => {
    const output = createStorageBuffer(
      4,
      'Reactive async target',
      GPUBufferUsage.COPY_SRC
    );
    const readback = device.createBuffer({
      size: 4,
      usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
    });
    resources.push(output, readback);
    const sync = vi.spyOn(device, 'createComputePipeline');
    let dispose = () => {};
    try {
      const [value, setValue] = createSignal(1);
      const pipeline = createRoot((stop) => {
        dispose = stop;
        return gpu.reactiveComputePipeline({
          shader: (x) => `
          ${x.bindVarBuffer('storage', 'resultValues:array<u32>', output)}
          @compute @workgroup_size(1) fn main(){resultValues[0]=${value()}u;}
        `,
        });
      });
      await pipeline.prepare();
      const first = pipeline()[0];
      setValue(2);
      await pipeline.prepare();
      const [next, groups] = pipeline();
      expect(next).not.toBe(first);
      expect(sync).not.toHaveBeenCalled();
      setValue(1);
      await pipeline.prepare();
      expect(pipeline()[0]).toBe(first);
      const encoder = device.createCommandEncoder();
      gpu.computePass(encoder, {}, (pass) => {
        pass.setPipeline(next);
        pass.setBindGroup(0, groups[0]);
        pass.dispatchWorkgroups(1);
      });
      encoder.copyBufferToBuffer(output, readback);
      device.queue.submit([encoder.finish()]);
      await readback.mapAsync(GPUMapMode.READ);
      expect(new Uint32Array(readback.getMappedRange())[0]).toBe(2);
      readback.unmap();
    } finally {
      sync.mockRestore();
      dispose();
    }
  });

  it('isolates entry-point dependencies and deduplicates concurrent compilation', async () => {
    const output = createStorageBuffer(4, 'Linked cache result');
    const unused = createStorageBuffer(4, 'Unused lighting binding');
    resources.push(output, unused);
    let lighting = 3;
    const shader = (x: PipelineBuilder) => `
      ${x.bindVarBuffer('storage', 'cacheResult:array<u32>', output)}
      ${x.bindVarBuffer('storage', 'lightingResult:array<u32>', unused)}
      fn lightingOnly()->u32{return ${lighting}u;}
      @compute @workgroup_size(1) fn cacheOnly(){cacheResult[0]=17u;}
      @compute @workgroup_size(1) fn shadeOnly(){lightingResult[0]=lightingOnly();}
    `;
    const native = vi.spyOn(device, 'createComputePipelineAsync');
    try {
      const [first, concurrent] = await Promise.all([
        gpu.computePipelineAsync({ shader, entryPoint: 'cacheOnly' }),
        gpu.computePipelineAsync({ shader, entryPoint: 'cacheOnly' }),
      ]);
      expect(concurrent.pipeline).toBe(first.pipeline);
      expect(native).toHaveBeenCalledTimes(1);
      const shade = await gpu.computePipelineAsync({
        shader,
        entryPoint: 'shadeOnly',
      });
      lighting = 9;
      const cache = await gpu.computePipelineAsync({
        shader,
        entryPoint: 'cacheOnly',
      });
      expect(cache.pipeline).toBe(first.pipeline);
      const changed = await gpu.computePipelineAsync({
        shader,
        entryPoint: 'shadeOnly',
      });
      expect(changed.pipeline).not.toBe(shade.pipeline);
      lighting = 3;
      expect(
        (await gpu.computePipelineAsync({ shader, entryPoint: 'shadeOnly' }))
          .pipeline
      ).toBe(shade.pipeline);
      expect(native).toHaveBeenCalledTimes(3);
      // Pruning also removes unused bindings from both the layout and group.
      const encoder = device.createCommandEncoder();
      gpu.computePass(encoder, {}, (pass) => {
        pass.setPipeline(cache.pipeline);
        cache.bindGroups.forEach((group, i) => pass.setBindGroup(i, group));
        pass.dispatchWorkgroups(1);
      });
      device.queue.submit([encoder.finish()]);
      await device.queue.onSubmittedWorkDone();
    } finally {
      native.mockRestore();
    }
  });

  it('preserves unused dynamic bindings required by the dispatcher', async () => {
    const frame = gpu.createUniformBuffer(256, 'Unused dynamic frame');
    const output = createStorageBuffer(4, 'Dynamic layout output');
    resources.push(frame, output);
    const job = await gpu.computePipelineAsync({
      shader: (x) => `
        ${x.bindVarBuffer('storage', 'dynamicResult:array<u32>', output)}
        ${x.bindGroup()}
        ${x.bindVarBuffer('uniform', 'unusedFrame:vec4f', frame, { size: 16, dynamic: true })}
        @compute @workgroup_size(1) fn main(){dynamicResult[0]=8u;}
      `,
    });
    const encoder = device.createCommandEncoder();
    gpu.computePass(encoder, {}, (pass) => {
      pass.setPipeline(job.pipeline);
      pass.setBindGroup(0, job.bindGroups[0]);
      pass.setBindGroup(1, job.bindGroups[1], [0]);
      pass.dispatchWorkgroups(1);
    });
    device.queue.submit([encoder.finish()]);
    await device.queue.onSubmittedWorkDone();
  });

  it('reuses render variants while keeping target and multisample state distinct', () => {
    const shader = {
      vertexShader: () =>
        `@vertex fn main()->@builtin(position) vec4f{return vec4f(0,0,0,1);}`,
      fragmentShader: () =>
        `@fragment fn main()->@location(0) vec4f{return vec4f(1);}`,
    };
    const native = vi.spyOn(device, 'createRenderPipeline');
    try {
      const first = gpu.renderPipeline(shader);
      const masked = gpu.renderPipeline({
        ...shader,
        fragmentPresentationFormatTarget: { writeMask: 0 },
      });
      const msaa = gpu.renderPipeline({ ...shader, multisample: { count: 4 } });
      expect(masked.pipeline).not.toBe(first.pipeline);
      expect(msaa.pipeline).not.toBe(first.pipeline);
      const reused = gpu.renderPipeline(shader);
      expect(reused.pipeline).toBe(first.pipeline);
      expect(reused.bindGroups[0]).not.toBe(first.bindGroups[0]);
      expect(native).toHaveBeenCalledTimes(3);
    } finally {
      native.mockRestore();
    }
  });

  it('retries a rejected texture array in smaller allocations without reducing detail', async () => {
    const canvas = new OffscreenCanvas(4, 4),
      ctx = canvas.getContext('2d')!;
    ctx.fillStyle = 'red';
    ctx.fillRect(0, 0, 4, 4);
    const image = {
      name: 'Retry fixture',
      mimeType: 'image/png',
      bytes: new Uint8Array(await (await canvas.convertToBlob()).arrayBuffer()),
      width: 4,
      height: 4,
    };
    const popScope = device.popErrorScope.bind(device);
    let calls = 0;
    device.popErrorScope = async () => {
      const error = await popScope();
      return ++calls === 2 ? new GPUOutOfMemoryError('Retry fixture') : error;
    };
    const baseline = gpu.memoryBytes;
    try {
      const result = await uploadTextures(
        gpu,
        [image, image],
        undefined,
        undefined,
        [0, 1].map((index) => ({
          name: 'mask',
          color: [1, 1, 1],
          emission: [0, 0, 0],
          alphaCutoff: 0.5,
          baseColorTexture: { index },
        }))
      );
      resources.push(...result.textures);
      expect(
        result.textures.map((texture) => [
          texture.width,
          texture.height,
          texture.depthOrArrayLayers,
        ])
      ).toEqual([
        [4, 4, 1],
        [4, 4, 1],
      ]);
      expect(result.addresses).toEqual([0, 65536]);
      expect(result.rasterTextures).toHaveLength(2);
      expect(result.rasterTextures[0]).toBe(result.textures[0]);
      expect(result.rasterTextures[1]).toBe(result.textures[1]);
      expect(gpu.memoryBytes - baseline).toBe((16 + 4 + 1) * 4 * 2);
      expect(calls).toBe(6);
    } finally {
      device.popErrorScope = popScope;
    }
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
