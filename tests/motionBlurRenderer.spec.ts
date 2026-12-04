import { expect, it } from 'vitest';
import { mat4, vec3 } from 'gl-matrix';
import { createRenderer } from '../src/render';
import { createTestState } from './support/appState';
import { createFace } from '../src/scene/geometry';
import { facesBVH } from '../src/bv';
import {
  FovOrientation,
  ProjectionType,
  ReconstructionFilter,
  SkyboxType,
} from '../src/store';

it('compiles motion blur across projections, lenses and reconstruction and releases resized resources', async () => {
  const canvas = document.createElement('canvas');
  canvas.style.cssText = 'width:16px;height:12px';
  document.body.append(canvas);
  const state = createTestState();
  state.setSettings({
    camera: {
      projectionType: ProjectionType.Orthographic,
      fovOrientation: FovOrientation.Horizontal,
      orthographicSize: 8,
      jitterStrength: 0,
    },
    skybox: SkyboxType.None,
    gBuffer: { samples: 1, layers: 1 },
    reconstruction: ReconstructionFilter.None,
    reconstructionOptions: {
      emaEnabled: false,
      fillHoles: false,
      diffuseLighting: false,
    },
    gi: { bouncesDepth: 1 },
    bloom: { enabled: false },
    motionBlur: { enabled: true },
  });
  state.setCamera([0, 0, 0]);
  const renderer = await createRenderer(canvas, state);
  const gpu = renderer.debugGPU!;
  const errors: string[] = [];
  gpu.device.addEventListener('uncapturederror', (event) =>
    errors.push(event.error.message)
  );
  try {
    const vertices = [
      vec3.fromValues(-100, -100, -4),
      vec3.fromValues(100, -100, -4),
      vec3.fromValues(0, 100, -4),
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
    const matrix = mat4.create();
    await renderer.loadScene({
      name: 'Motion vectors',
      models: [
        {
          name: 'Plane',
          vertices,
          faces,
          matrix,
          normals: [vec3.fromValues(0, 0, 1)],
          uvs: [vec3.create()],
          bvh: facesBVH(faces, vertices),
        },
      ],
      materials: [
        {
          name: 'Emitter',
          color: vec3.create(),
          emission: vec3.fromValues(2, 4, 8),
        },
      ],
    });
    await renderer.whenReady();
    const revision = state.runtime.historyRevision;
    gpu.device.pushErrorScope('validation');
    for (const projectionType of [
      ProjectionType.Orthographic,
      ProjectionType.Perspective,
      ProjectionType.Panini,
      ProjectionType.Fisheye,
    ]) {
      for (const circleOfConfusion of [0, 0.1]) {
        state.setSettings({ camera: { projectionType, circleOfConfusion } });
        for (const reconstruction of [
          ReconstructionFilter.None,
          ReconstructionFilter.Box,
          ReconstructionFilter.SVGF,
        ]) {
          state.setSettings({
            reconstruction,
            reconstructionOptions: { fillHoles: true, emaEnabled: true },
            bloom: { enabled: true },
          });
          expect(
            [...gpu.resources].filter((r) => r.label.startsWith('Motion blur '))
          ).toHaveLength(9);
        }
      }
    }
    const resources = [...gpu.resources].filter((r) =>
      r.label.startsWith('Motion blur ')
    );
    const afterProjection = state.runtime.historyRevision;
    expect(afterProjection).toBeGreaterThan(revision);
    state.setSettings({ motionBlur: { shutterAngle: 270, samples: 8 } });
    expect(state.runtime.historyRevision).toBe(afterProjection);
    expect(
      [...gpu.resources].filter((r) => r.label.startsWith('Motion blur '))
    ).toEqual(resources);
    state.setSettings({ resolutionScale: 0.5 });
    expect(
      [...gpu.resources].find((r) => r.label === 'Motion blur output')
    ).toMatchObject({ width: 8, height: 6 });
    expect(resources.every((r) => !gpu.resources.has(r))).toBe(true);
    state.setSettings({ motionBlur: { enabled: false } });
    expect(
      [...gpu.resources].some((r) => r.label.startsWith('Motion blur '))
    ).toBe(false);
    state.setSettings({ motionBlur: { enabled: true } });
    expect(
      [...gpu.resources].filter((r) => r.label.startsWith('Motion blur '))
    ).toHaveLength(9);
    expect((await gpu.device.popErrorScope())?.message).toBeUndefined();
    expect(errors).toEqual([]);
  } finally {
    await renderer.dispose();
    expect(renderer.memoryBytes).toBe(0);
    state.disposeState();
    canvas.remove();
  }
}, 120000);
