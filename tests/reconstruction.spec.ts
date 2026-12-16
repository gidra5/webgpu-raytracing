import { expect, it } from 'vitest';
import { vec3 } from 'gl-matrix';
import { facesBVH } from '../src/bv';
import { createFace } from '../src/scene/geometry';
import { createRenderer } from '../src/render';
import { createTestState } from './support/appState';
import { ReconstructionFilter, SkyboxType, EMAMotionMode } from '../src/store';

it('compiles all reconstruction passes and releases resources when disabled', async () => {
  const canvas = document.createElement('canvas');
  canvas.style.cssText = 'width:24px;height:18px';
  document.body.append(canvas);
  const state = createTestState();
  state.setSettings({
    randomSeed: 123,
    reconstruction: ReconstructionFilter.ASVGF,
    skybox: SkyboxType.Plain,
    gBuffer: { layers: 2, samples: 1 },
    gi: { bouncesDepth: 1 },
    camera: { jitterStrength: 0 },
  });
  const renderer = await createRenderer(canvas, state);
  const errors: string[] = [];
  renderer.debugGPU!.device.addEventListener('uncapturederror', (e) =>
    errors.push(e.error.message)
  );
  try {
    const vertices = [
      vec3.fromValues(-10, -10, -2),
      vec3.fromValues(10, -10, -2),
      vec3.fromValues(0, 10, -2),
    ];
    const faces = [
      createFace({
        idx: 0,
        materialIdx: 0,
        p0: vertices[0],
        p1: vertices[1],
        p2: vertices[2],
        points: [0, 1, 2].map((position) => ({
          position,
          normal: 0,
          texture: 0,
        })) as any,
      }),
    ];
    await renderer.loadScene({
      name: 'Emissive plane',
      models: [
        {
          name: 'Plane',
          vertices,
          faces,
          normals: [vec3.fromValues(0, 0, 1)],
          uvs: [vec3.create()],
          bvh: facesBVH(faces, vertices),
        },
      ],
      materials: [
        {
          name: 'Emitter',
          color: vec3.create(),
          emission: vec3.fromValues(0.2, 0.4, 0.8),
        },
      ],
    });
    for (const filter of [
      ReconstructionFilter.None,
      ReconstructionFilter.Box,
      ReconstructionFilter.Tent,
      ReconstructionFilter.Gaussian,
      ReconstructionFilter.Bilateral,
      ReconstructionFilter.Atrous,
      ReconstructionFilter.SVGF,
      ReconstructionFilter.GradientDomain,
      ReconstructionFilter.ASVGF,
    ]) {
      renderer.debugGPU!.device.pushErrorScope('validation');
      state.setSettings({ reconstruction: filter });
      expect(await renderer.debugGPU!.device.popErrorScope()).toBeNull();
      const reconstructionResources = renderer.memoryReport.resources.filter(
        (resource) =>
          resource.label.startsWith('Reconstruction ') ||
          resource.label.startsWith('A-SVGF ')
      );
      expect(reconstructionResources.length).toBe(
        filter === ReconstructionFilter.None
          ? 0
          : filter === ReconstructionFilter.GradientDomain
            ? 3
            : filter === ReconstructionFilter.ASVGF
              ? 6
              : 4
      );
      expect(errors).toEqual([]);
      expect(state.runtime.error).toBe('');
    }
    const rawHistories = [...renderer.debugGPU!.resources].filter((resource) =>
      resource.label.startsWith('Sample history ')
    );
    renderer.debugGPU!.device.pushErrorScope('validation');
    state.setSettings({
      reconstructionOptions: {
        iterations: 3,
        waveletRadius: 3,
        gradientTileSize: 4,
        gradientRadius: 2,
        normalPower: 0,
        separateObjects: false,
        gradientFaceCheck: false,
        gradientBackgroundPower: 0,
      },
    });
    expect(await renderer.debugGPU!.device.popErrorScope()).toBeNull();
    const probe = [...renderer.debugGPU!.resources].find(
      (resource) => resource.label === 'A-SVGF shading probes 0'
    ) as GPUTexture;
    expect(probe.width).toBe(Math.ceil(state.runtime.view[0] / 4));
    expect(
      [...renderer.debugGPU!.resources].filter((resource) =>
        resource.label.startsWith('Sample history ')
      )
    ).toEqual(rawHistories);
    renderer.debugGPU!.device.pushErrorScope('validation');
    state.setSettings({ reconstructionOptions: { fillHoles: true } });
    expect(await renderer.debugGPU!.device.popErrorScope()).toBeNull();
    state.setSettings({ reconstruction: ReconstructionFilter.None });
    expect(
      renderer.memoryReport.resources.filter((resource) =>
        resource.label.startsWith('Reconstruction ')
      )
    ).toHaveLength(4);
    renderer.debugGPU!.device.pushErrorScope('validation');
    state.setSettings({ reconstructionOptions: { fillHoles: false } });
    expect(await renderer.debugGPU!.device.popErrorScope()).toBeNull();
    expect(
      renderer.memoryReport.resources.filter((resource) =>
        resource.label.startsWith('Reconstruction ')
      )
    ).toHaveLength(0);
    expect(
      renderer.memoryReport.resources.some((resource) =>
        resource.label.startsWith('A-SVGF ')
      )
    ).toBe(false);
    renderer.debugGPU!.device.pushErrorScope('validation');
    state.setSettings({
      reconstructionOptions: { emaEnabled: true, emaRate: 0.25 },
    });
    expect(await renderer.debugGPU!.device.popErrorScope()).toBeNull();
    expect(
      renderer.memoryReport.resources.filter((resource) =>
        resource.label.startsWith('Reconstruction EMA history')
      )
    ).toHaveLength(2);
    renderer.debugGPU!.device.pushErrorScope('validation');
    const emaHistory = [...renderer.debugGPU!.resources].filter((resource) =>
      resource.label.startsWith('Reconstruction EMA history')
    );
    state.setSettings({ reconstructionOptions: { emaRate: 0.5 } });
    const afterRateChange = [...renderer.debugGPU!.resources].filter(
      (resource) => resource.label.startsWith('Reconstruction EMA history')
    );
    expect(afterRateChange[0]).toBe(emaHistory[0]);
    expect(afterRateChange[1]).toBe(emaHistory[1]);
    state.setSettings({ reconstructionOptions: { emaReprojection: false } });
    expect(await renderer.debugGPU!.device.popErrorScope()).toBeNull();
    renderer.debugGPU!.device.pushErrorScope('validation');
    state.setSettings({
      reconstructionOptions: { emaMotionMode: EMAMotionMode['Scale rate'] },
    });
    expect(await renderer.debugGPU!.device.popErrorScope()).toBeNull();
    renderer.debugGPU!.device.pushErrorScope('validation');
    state.setSettings({ reconstructionOptions: { emaReprojection: true } });
    expect(await renderer.debugGPU!.device.popErrorScope()).toBeNull();
    renderer.debugGPU!.device.pushErrorScope('validation');
    state.setSettings({ reconstructionOptions: { fillHoles: true } });
    expect(await renderer.debugGPU!.device.popErrorScope()).toBeNull();
    state.setSettings({
      reconstructionOptions: { emaEnabled: false, fillHoles: false },
    });
    expect(
      renderer.memoryReport.resources.some((resource) =>
        resource.label.startsWith('Reconstruction ')
      )
    ).toBe(false);
  } finally {
    await renderer.dispose();
    state.disposeState();
    canvas.remove();
  }
}, 180000);
