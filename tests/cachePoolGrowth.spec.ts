import { expect, it } from 'vitest';
import { vec3 } from 'gl-matrix';
import { createRenderer } from '../src/render';
import { SampleRetention, SkyboxType } from '../src/store';
import { createTestState } from './support/appState';
import { wall } from './support/secondaryScene';

it('retains scratch buffers and valid sample bindings when only the point pool grows', async () => {
  const canvas = document.createElement('canvas');
  canvas.style.cssText = 'width:16px;height:16px';
  document.body.append(canvas);
  const state = createTestState();
  state.setSettings({
    skybox: SkyboxType.None,
    sunIntensity: 0,
    randomSeed: 42,
    camera: { jitterStrength: 0, near: 0.01, far: 20 },
    gi: { enabled: false, bouncesDepth: 1 },
    rayBudget: { enabled: true, scaling: 'per-pixel', perPixel: 1 },
    gBuffer: {
      layers: 1,
      samples: 1,
      neighborSamples: 1,
      graceSamples: 1,
      policy: SampleRetention.KeepFirst,
    },
    reprojection: {
      secondaryPlanes: true,
      secondaryViews: true,
      secondaryDepthResolution: 8,
    },
    reconstructionOptions: {
      storeJacobian: false,
      storeHessian: false,
      cacheFill: false,
      uvGradientFill: false,
      fillHoles: false,
      emaEnabled: false,
    },
  });
  state.setCamera([0, 0, 0], [0, 0, 0, 1]);
  const renderer = await createRenderer(canvas, state),
    gpu = renderer.debugGPU!,
    errors: string[] = [];
  gpu.device.addEventListener('uncapturederror', (e) =>
    errors.push(e.error.message)
  );
  const find = (label: string) =>
    [...gpu.resources].find(
      (r): r is GPUBuffer => 'size' in r && r.label === label
    )!;
  const create = gpu.device.createCommandEncoder.bind(gpu.device);
  let requested = false;
  const request = gpu.device.createBuffer({
    size: 4,
    usage: GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST,
  });
  try {
    const model = wall([
      [-8, -8, -2],
      [8, -8, -2],
      [8, 8, -2],
      [-8, 8, -2],
    ]);
    model.faces.forEach((f) => (f.materialIdx = 0));
    await renderer.loadScene({
      name: 'Pool growth without scratch growth',
      models: [model],
      materials: [
        {
          name: 'Emitter',
          color: vec3.create(),
          emission: vec3.fromValues(1, 2, 3),
        },
      ],
    });
    await renderer.renderFrame(0);
    const before = (await renderer.captureLinear()).pixels;
    expect(Array.from(before.slice(0, 3))).toEqual([1, 2, 3]);
    const old = find('Stable cache point pool'),
      scratch = find('Cell admission and presentation scratch');
    const header = new Uint32Array(await renderer.readBuffer(old.label, 0, 16));
    gpu.device.queue.writeBuffer(
      request,
      0,
      new Uint32Array([(0x80000000 | (header[2] + 1)) >>> 0])
    );
    gpu.device.createCommandEncoder = function (d) {
      const e = create(d),
        copy = e.copyBufferToBuffer.bind(e);
      e.copyBufferToBuffer = function (
        ...args: Parameters<GPUCommandEncoder['copyBufferToBuffer']>
      ) {
        if (!requested && args[0] === old && args[1] === 12 && args[4] === 4) {
          requested = true;
          return copy(request, 0, args[2], args[3], 4);
        }
        return copy(...args);
      };
      return e;
    };
    await renderer.renderFrame(1);
    await gpu.device.queue.onSubmittedWorkDone();
    await new Promise((r) => setTimeout(r, 0));
    for (let frame = 2; frame < 6; frame++) await renderer.renderFrame(frame);
    expect(requested).toBe(true);
    expect(find('Stable cache point pool')).not.toBe(old);
    expect(find('Cell admission and presentation scratch')).toBe(scratch);
    const image = (await renderer.captureLinear()).pixels;
    for (let p = 0; p < image.length; p += 4) {
      expect(Array.from(image.slice(p, p + 3))).toEqual([1, 2, 3]);
      expect(image[p + 3]).toBeGreaterThan(0);
    }
    expect(errors).toEqual([]);
    expect(state.runtime.error).toBe('');
  } finally {
    gpu.device.createCommandEncoder = create;
    request.destroy();
    await renderer.dispose();
    state.disposeState();
    canvas.remove();
  }
}, 180000);
