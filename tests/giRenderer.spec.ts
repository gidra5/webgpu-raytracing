import { expect, it } from 'vitest';
import { vec3 } from 'gl-matrix';
import { createRenderer } from '../src/render';
import { createTestState as createAppState } from './support/appState';
import type { SceneAsset } from '../src/scene/gltf';
import { SkyboxType, SampleRetention } from '../src/store';
import { createFace } from '../src/scene/geometry';
import { facesBVH } from '../src/bv';
function emitter() {
  const vertices = [
    [-10, -10, -2],
    [10, -10, -2],
    [10, 10, -2],
    [-10, 10, -2],
  ].map((p) => vec3.fromValues(p[0], p[1], p[2]));
  const faces = [
    [0, 1, 2],
    [0, 2, 3],
  ].map((ids, idx) =>
    createFace({
      idx,
      materialIdx: 0,
      p0: vertices[ids[0]],
      p1: vertices[ids[1]],
      p2: vertices[ids[2]],
      points: ids.map((position) => ({
        position,
        normal: 0,
        texture: 0,
      })) as any,
    })
  );
  return {
    name: 'GI constant emitter',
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
        name: 'Emission only',
        color: vec3.create(),
        emission: vec3.fromValues(1, 2, 3),
      },
    ],
  };
}
function corner() {
  const scene = emitter();
  scene.materials[0].color = vec3.fromValues(0.6, 0.6, 0.6);
  scene.materials[0].emission = vec3.fromValues(0.2, 0.1, 0.05);
  const model = emitter().models[0];
  model.vertices = model.vertices.map((p) =>
    vec3.fromValues(1, p[1], p[0] - 2)
  );
  model.normals = [vec3.fromValues(-1, 0, 0)];
  model.faces = [
    [0, 1, 2],
    [0, 2, 3],
  ].map((ids, idx) =>
    createFace({
      idx,
      materialIdx: 1,
      p0: model.vertices[ids[0]],
      p1: model.vertices[ids[1]],
      p2: model.vertices[ids[2]],
      points: ids.map((position) => ({
        position,
        normal: 0,
        texture: 0,
      })) as any,
    })
  );
  model.bvh = facesBVH(model.faces, model.vertices);
  scene.models.push(model);
  scene.materials.push({
    name: 'Red wall',
    color: vec3.fromValues(0.6, 0.2, 0.2),
    emission: vec3.fromValues(0.7, 0.1, 0.05),
  });
  return scene;
}
it('propagates indirect lighting across frames at one bounce and pauses without losing estimates', async () => {
  // Only the side wall faces the directional light. The front wall can receive
  // it only indirectly; further return bounces raise the side above direct light.
  const scene: SceneAsset = corner();
  scene.materials.forEach((material, i) => {
    material.emission = vec3.create();
    material.color = vec3.fromValues(
      0.8,
      i === 0 ? 0.8 : 0.1,
      i === 0 ? 0.8 : 0.1
    );
  });
  scene.lights = [
    {
      type: 'directional',
      color: [1, 1, 1],
      intensity: Math.PI,
      position: [0, 0, 0],
      direction: [1, 0, 0],
    },
  ];
  const canvas = document.createElement('canvas');
  canvas.style.cssText = 'width:16px;height:16px';
  document.body.append(canvas);
  const state = createAppState();
  state.setSettings({
    skybox: SkyboxType.None,
    randomSeed: 391,
    rayBudget: { enabled: true, perPixel: 1, scaling: 'per-pixel' },
    reprojection: {
      secondaryPlanes: true,
      secondaryViews: true,
      secondaryDepthResolution: 8,
    },
    reconstructionOptions: {
      stochasticGather: false,
      emaEnabled: false,
      uvGradientFill: false,
      cacheFill: false,
    },
    gBuffer: { layers: 1, samples: 1, policy: SampleRetention.KeepFirst },
    gi: {
      enabled: true,
      offset: 1,
      exponent: 0.6,
      bouncesDepth: 1,
    },
    camera: {
      jitterStrength: 0,
    },
  });
  const renderer = await createRenderer(canvas, state);
  const errors: string[] = [];
  renderer.debugGPU!.device.addEventListener('uncapturederror', (e) =>
    errors.push(e.error.message)
  );
  try {
    await renderer.loadScene(scene);
    for (let frame = 0; frame < 4; frame++)
      await renderer.renderFrame(performance.now());
    for (let frame = 0; frame < 160; frame++) {
      await renderer.renderFrame(performance.now());
    }
    const image = (await renderer.captureLinear()).pixels;
    let red = 0,
      green = 0;
    for (let y = 0; y < 16; y++)
      for (let x = 0; x < 8; x++) {
        let i = 4 * (x + y * 16);
        red += image[i];
        green += image[i + 1];
      }
    expect(red).toBeGreaterThan(1);
    expect(red).toBeGreaterThan(green * 2);
    const front = await renderer.inspectSamples(4, 8);
    expect(front.samples.length).toBeGreaterThan(0);
    state.setSettings({ gi: { paused: true } });
    await renderer.renderFrame(performance.now());
    expect((await renderer.inspectSamples(4, 8)).samples).toEqual(
      front.samples
    );
    expect(errors).toEqual([]);
  } finally {
    await renderer.dispose();
    state.disposeState();
    canvas.remove();
  }
}, 240000);
