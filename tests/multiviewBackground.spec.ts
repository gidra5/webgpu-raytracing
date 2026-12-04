import { facesBVH } from '../src/bv';
import { createFace } from '../src/scene/geometry';
import { expect, it } from 'vitest';
import { vec3 } from 'gl-matrix';
import { createRenderer } from '../src/render';
import { createTestState } from './support/appState';
import { defaultMultiviewSettings } from '../src/multiview/types';
import { ProjectionType, SkyboxType, SamplingMethod } from '../src/store';
it('retains orthographic background directions across translation without fresh lighting', async () => {
  const canvas = document.createElement('canvas');
  canvas.style.cssText = 'width:8px;height:8px';
  document.body.append(canvas);
  const state = createTestState();
  state.setSettings({
    multiview: { ...defaultMultiviewSettings(), enabled: true },
    skybox: SkyboxType.Plain,
    camera: { projectionType: ProjectionType.Orthographic, jitterStrength: 0 },
    gi: { enabled: false, bouncesDepth: 1 },
    gBuffer: { layers: 1, samples: 1 },
    sampling: { method: SamplingMethod.WhiteNoise },
  });
  const renderer = await createRenderer(canvas, state);
  try {
    const vertices = [
      vec3.fromValues(-1, -1, 2),
      vec3.fromValues(1, -1, 2),
      vec3.fromValues(0, 1, 2),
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
      name: 'Environment only',
      models: [
        {
          name: 'Behind camera',
          vertices,
          faces,
          normals: [vec3.fromValues(0, 0, 1)],
          uvs: [vec3.create()],
          bvh: facesBVH(faces, vertices),
        },
      ],
      materials: [
        { name: 'Unused', color: vec3.create(), emission: vec3.create() },
      ],
    });
    state.setCamera([0, 0, 0]);
    await renderer.renderFrame(performance.now());
    const before = await renderer.captureLinear();
    expect(before.pixels.every((v, i) => i % 4 !== 3 || v > 0)).toBe(true);
    state.setSettings({ pixelRenderProbability: 0 });
    state.setCamera([0.1, 0, 0]);
    await renderer.renderFrame(performance.now());
    const after = await renderer.captureLinear();
    expect(Array.from(after.pixels)).toEqual(Array.from(before.pixels));
    expect(state.runtime.error).toBe('');
    expect(
      (await renderer.cacheSnapshot())!.records.every(
        (r) => r.object === 0xffffffff
      )
    ).toBe(true);
  } finally {
    await renderer.dispose();
    state.disposeState();
    canvas.remove();
  }
}, 60000);
