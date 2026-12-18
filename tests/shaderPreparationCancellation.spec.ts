import { expect, it, vi } from 'vitest';
import { createGPU } from '../src/gpu';
import { awaitAbortable } from '../src/utils';
import { createRenderer } from '../src/render';
import { SkyboxType } from '../src/store';
import { createTestState } from './support/appState';
import { wall } from './support/secondaryScene';
import { vec3 } from 'gl-matrix';

it('abandons one waiter without cancelling shared preparation', async () => {
  let finish!: (value: number) => void;
  const work = new Promise<number>((resolve) => (finish = resolve));
  const request = new AbortController();
  const abandoned = awaitAbortable(work, request.signal);
  request.abort();
  await expect(abandoned).rejects.toMatchObject({ name: 'AbortError' });
  finish(7);
  await expect(work).resolves.toBe(7);
});

it('can prepare another pipeline while an abandoned native compilation is pending', async () => {
  const gpu = await createGPU(new OffscreenCanvas(1, 1).getContext('webgpu')!);
  const original = gpu.device.createComputePipelineAsync.bind(gpu.device);
  const request = new AbortController();
  let release!: () => void;
  let entered!: () => void;
  const started = new Promise<void>((resolve) => (entered = resolve));
  const compile = vi.spyOn(gpu.device, 'createComputePipelineAsync');
  compile.mockImplementationOnce((descriptor) => {
    const native = original(descriptor);
    entered();
    return new Promise<GPUComputePipeline>((resolve, reject) => {
      release = () => void native.then(resolve, reject);
    });
  });
  const first = {
    shader: () => '@compute @workgroup_size(1) fn first() {}',
    entryPoint: 'first',
  };
  try {
    const abandoned = gpu.computePipelineAsync(
      first,
      undefined,
      undefined,
      request.signal
    );
    await started;
    request.abort();
    await expect(abandoned).rejects.toMatchObject({ name: 'AbortError' });
    const next = await gpu.computePipelineAsync({
      shader: () => '@compute @workgroup_size(1) fn next() {}',
      entryPoint: 'next',
    });
    expect(next.pipeline).toBeDefined();
    expect(compile).toHaveBeenCalledTimes(2);
    // The unfinished preparation remains reusable; cancellation does not evict
    // it or cause the same native shader to be submitted a second time.
    const reused = gpu.computePipelineAsync(first);
    release();
    expect((await reused).pipeline).toBeDefined();
    await gpu.computePipelineAsync(first);
    expect(compile).toHaveBeenCalledTimes(2);
  } finally {
    release?.();
    compile.mockRestore();
    gpu.dispose();
  }
}, 30000);

it('loads the replacement scene before an abandoned scene compilation finishes', async () => {
  const canvas = document.createElement('canvas');
  canvas.style.cssText = 'width:8px;height:8px';
  document.body.append(canvas);
  const state = createTestState();
  state.setSettings({
    skybox: SkyboxType.None,
    sunIntensity: 0,
    camera: { jitterStrength: 0 },
    rayBudget: { enabled: true, perPixel: 1 },
    gi: { enabled: false, bouncesDepth: 1 },
    reprojection: {
      secondaryPlanes: true,
      secondaryViews: false,
      secondaryDepthResolution: 4,
    },
  });
  const renderer = await createRenderer(canvas, state);
  const device = renderer.debugGPU.device;
  const original = device.createComputePipelineAsync.bind(device);
  const request = new AbortController();
  let entered!: () => void;
  const started = new Promise<void>((resolve) => (entered = resolve));
  let release: (() => void) | undefined;
  const compile = vi.spyOn(device, 'createComputePipelineAsync');
  compile.mockImplementation((descriptor) => {
    if (descriptor.compute.entryPoint !== 'jobRun' || release)
      return original(descriptor);
    const native = original(descriptor);
    entered();
    return new Promise<GPUComputePipeline>((resolve, reject) => {
      release = () => void native.then(resolve, reject);
    });
  });
  const model = wall([
    [-8, -8, -2],
    [8, -8, -2],
    [8, 8, -2],
    [-8, 8, -2],
  ]);
  model.faces.forEach((face) => (face.materialIdx = 0));
  const material = (emission: number[]) => ({
    name: 'Surface',
    color: vec3.create(),
    emission: vec3.fromValues(...(emission as [number, number, number])),
  });
  let abandoned: Promise<unknown> | undefined;
  try {
    abandoned = renderer.loadScene(
      {
        name: 'Abandoned',
        models: [model],
        materials: [material([0, 0, 0])],
      },
      request.signal
    );
    // Attach rejection handling before triggering cancellation.
    const cancelled = abandoned.catch((error) => error);
    await Promise.race([
      started,
      abandoned.then(() => {
        throw Error('The scene must prepare its scheduled job kernel');
      }),
    ]);
    request.abort();
    expect(await cancelled).toMatchObject({ name: 'AbortError' });
    // Use a distinct shader variant: a replacement that needs the exact same
    // unfinished kernel should deliberately share that pending compilation.
    state.setSettings({ gi: { bouncesDepth: 2 } });
    await renderer.loadScene({
      name: 'Replacement',
      models: [model],
      materials: [material([1, 2, 3])],
    });
    await renderer.renderFrame(0);
    const image = await renderer.captureLinear();
    // Normalizing the weighted patch sum can round the emitted RGB by one
    // float32 step. The cancelled scene emits zero in every channel.
    for (const [channel, expected] of [1, 2, 3].entries())
      expect(image.pixels[channel]).toBeCloseTo(expected, 6);
    expect(state.runtime.error).toBe('');
  } finally {
    request.abort();
    release?.();
    await abandoned?.catch(() => {});
    compile.mockRestore();
    await renderer.dispose();
    state.disposeState();
    canvas.remove();
  }
}, 120000);
