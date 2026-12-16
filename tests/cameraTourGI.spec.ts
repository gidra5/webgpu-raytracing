import { expect, it, vi } from 'vitest';
import { vec3 } from 'gl-matrix';
import { createRenderer } from '../src/render';
import { SampleRetention, SkyboxType } from '../src/store';
import { createTestState } from './support/appState';
import { createFace } from '../src/scene/geometry';
import { refitMesh } from '../src/scene/acceleration';
import { wall } from './support/secondaryScene';

it('reprojects camera-tour GI without resetting its clock, counters or scene buffers', async () => {
  const canvas = document.createElement('canvas');
  canvas.style.cssText = 'width:8px;height:8px';
  document.body.append(canvas);
  const state = createTestState();
  state.setSettings({
    skybox: SkyboxType.None,
    randomSeed: 23,
    rayBudget: {
      enabled: true,
      unit: 'samples',
      scaling: 'fixed',
      fixed: 256,
      perPixel: 1,
    },
    camera: { jitterStrength: 0, far: 10 },
    gBuffer: {
      layers: 1,
      samples: 1,
      neighborSamples: 1,
      graceSamples: 1,
      policy: SampleRetention.KeepFirst,
    },
    reprojection: {
      secondaryPlanes: true,
      secondaryViews: false,
      secondaryDepthResolution: 4,
    },
    gi: {
      enabled: true,

      warmStart: false,
      coherentSampling: false,
      bouncesDepth: 1,
    },
  });
  const model = wall([
    [-4, -4, -2],
    [4, -4, -2],
    [4, 4, -2],
    [-4, 4, -2],
  ]);
  model.faces.forEach((f) => (f.materialIdx = 0));
  const cameras = [
    { name: 'Tour', position: [0, 0, 0], orientation: [0, 0, 0, 1] },
  ];
  let change: 'camera' | 'geometry' | 'transforms' = 'camera';
  const renderer = await createRenderer(canvas, state);
  try {
    await renderer.loadScene({
      name: 'Camera-only GI tour',
      models: [model],
      materials: [
        {
          name: 'Emitter',
          color: vec3.create(),
          emission: vec3.fromValues(1, 2, 3),
        },
      ],
      cameras,
      clips: [{ name: 'Tour', camera: true, duration: 2, tracks: [] }],
      evaluate: (_clip, time) => {
        cameras[0].position = [time * 0.001, 0, 0];
        if (change === 'geometry') {
          for (const p of model.vertices) p[0] *= 1.01;
          model.faces = model.faces.map((face) => {
            const [p0, p1, p2] = face.points.map(
              (p) => model.vertices[p.position]
            );
            return createFace({ ...face, p0, p1, p2 });
          });
          refitMesh(model);
        }
        return change;
      },
    });
    state.setRuntime('animation', 'followCamera', true);
    for (let i = 0; i < 6; i++) await renderer.renderFrame(i);
    const before = await renderer.inspectSamples(4, 4, 0),
      revision = state.runtime.historyRevision,
      counter = state.runtime.counter,
      cameraRevision = state.runtime.cameraRevision;
    expect(before.samples.length).toBeGreaterThan(0);
    const updates = before.samples[0].gi!.updates,
      birth = before.samples[0].birth,
      position = before.samples[0].position;
    const writes = vi.spyOn(renderer.debugGPU!.device.queue, 'writeBuffer');
    try {
      for (let i = 1; i <= 6; i++) {
        state.setRuntime('animation', 'time', i / 60);
        await renderer.renderFrame(i + 6);
        expect(state.runtime.historyRevision).toBe(revision);
        expect(state.runtime.cameraRevision).toBe(cameraRevision);
        expect(state.runtime.counter).toBe(counter + i);
      }
      const after = await renderer.inspectSamples(4, 4, 0);
      const surviving = after.samples.find(
        (s) =>
          s.birth === birth && s.position.every((v, i) => v === position[i])
      );
      expect(surviving).toBeDefined();
      expect(surviving!.gi!.updates).toBeGreaterThan(updates);
      expect(
        writes.mock.calls.filter(([buffer]) =>
          [
            'Instances',
            'Mesh and instance BVHs',
            'Triangle data',
            'PBR materials and lights',
          ].includes(buffer.label)
        )
      ).toEqual([]);
      expect(state.runtime.error).toBe('');
      // Deform the actual mesh, keeping the same primitive identities.
      // With no fresh jobs the previous anchor must follow its barycentrics.
      state.setSettings({ rayBudget: { fixed: 0 } });
      change = 'geometry';
      state.setRuntime('animation', 'time', 7 / 60);
      await renderer.renderFrame(19);
      const deformed = await renderer.inspectSamples(4, 4, 0);
      const patch = deformed.samples.find((s) => s.birth === birth);
      expect(patch).toBeDefined();
      expect(patch!.position[0]).toBeCloseTo(position[0] * 1.01, 5);
      expect(patch!.gaussian?.gradient?.observations).toBe(1);
      expect(state.runtime.counter).toBe(counter + 7);
      change = 'transforms';
      await renderer.renderFrame(20);
      expect(state.runtime.historyRevision).toBeGreaterThan(revision);
      expect(state.runtime.counter).toBe(1);
    } finally {
      writes.mockRestore();
    }
  } finally {
    await renderer.dispose();
    state.disposeState();
    canvas.remove();
  }
}, 180000);
