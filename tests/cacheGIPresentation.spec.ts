import { expect, it, vi } from 'vitest';
import { vec3 } from 'gl-matrix';
import { createRenderer } from '../src/render';
import { NormalsType, SampleRetention, SkyboxType } from '../src/store';
import { createTestState } from './support/appState';
import { wall } from './support/secondaryScene';

it.each([false, true])(
  'presents retained GI without double counting fresh seeds, forced lookup miss=%s',
  async (forceMiss) => {
    const canvas = document.createElement('canvas');
    canvas.style.cssText = 'width:8px;height:8px';
    document.body.append(canvas);
    const state = createTestState();
    state.setSettings({
      skybox: SkyboxType.None,
      normalsType: NormalsType.Flat,
      randomSeed: 42,
      camera: { jitterStrength: 1, far: 20 },
      gBuffer: {
        layers: 1,
        samples: 1,
        neighborSamples: 0,
        graceSamples: 0,
        policy: SampleRetention.UniformReservoir,
      },
      reprojection: {
        secondaryPlanes: true,
        secondaryViews: false,
        secondaryDepthResolution: 8,
      },
      gi: {
        enabled: true,
        bouncesDepth: 1,
        walkDepth: 1,
        cacheSize: 8,
        referencesPerPath: 0,
      },
    });
    const receiver = wall([
      [-4, -4, -2],
      [4, -4, -2],
      [4, 4, -2],
      [-4, 4, -2],
    ]);
    receiver.faces.forEach((f) => (f.materialIdx = 0));
    const renderer = await createRenderer(canvas, state);
    const device = renderer.debugGPU!.device;
    const configure = (
      d: GPUComputePipelineDescriptor
    ): GPUComputePipelineDescriptor =>
      forceMiss && d.compute.entryPoint === 'rescueCompose'
        ? {
            ...d,
            compute: {
              ...d.compute,
              constants: {
                ...d.compute.constants,
                cachePresentationLayers: 0,
                cachePresentationRecovery: 0,
              },
            },
          }
        : d;
    const native = device.createComputePipelineAsync.bind(device),
      sync = device.createComputePipeline.bind(device);
    const asyncSpy = vi
      .spyOn(device, 'createComputePipelineAsync')
      .mockImplementation((d) => native(configure(d)));
    const syncSpy = vi
      .spyOn(device, 'createComputePipeline')
      .mockImplementation((d) => sync(configure(d)));
    try {
      await renderer.loadScene({
        name: 'Constant GI field',
        models: [receiver],
        materials: [
          {
            name: 'Emitter',
            color: vec3.create(),
            emission: vec3.fromValues(1, 2, 3),
          },
        ],
      });
      for (let i = 0; i < 12; i++) {
        if (i === 8)
          state.setSettings({
            pixelRenderProbability: 0,
            gi: { paused: true },
          });
        await renderer.renderFrame(i);
        expect(state.runtime.error).toBe('');
        const image = await renderer.captureLinear();
        for (let p = 0; p < 64; p++) {
          expect(Array.from(image.pixels.slice(p * 4, p * 4 + 3))).toEqual([
            1, 2, 3,
          ]);
          expect(image.pixels[p * 4 + 3]).toBe(1);
        }
      }
    } finally {
      asyncSpy.mockRestore();
      syncSpy.mockRestore();
      await renderer.dispose();
      state.disposeState();
      canvas.remove();
    }
  },
  120000
);
