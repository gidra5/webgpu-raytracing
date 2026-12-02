import { expect, it } from 'vitest';
import { vec3 } from 'gl-matrix';
import { facesBVH } from '../src/bv';
import { createRenderer } from '../src/render';
import { createTestState as createAppState } from './support/appState';
import {
  SampleRetention,
  ShadingModel,
  SkyboxType,
  Tonemapping,
  ProjectionType,
} from '../src/store';
import { createFace, type Model } from '../src/scene/geometry';
function quad(z: number, left = -10, right = 10, materialIdx = 0): Model {
  const vertices = [
    [left, -10, z],
    [right, -10, z],
    [right, 10, z],
    [left, 10, z],
  ].map((p) => vec3.fromValues(...(p as [number, number, number])));
  const faces = [
    [0, 1, 2],
    [0, 2, 3],
  ].map((indices, idx) =>
    createFace({
      idx,
      materialIdx,
      p0: vertices[indices[0]],
      p1: vertices[indices[1]],
      p2: vertices[indices[2]],
      points: indices.map((position) => ({
        position,
        normal: 0,
        texture: 0,
      })) as any,
    })
  );
  return {
    name: 'Plane',
    vertices,
    faces,
    normals: [vec3.fromValues(0, 0, 1)],
    uvs: [vec3.create()],
    bvh: facesBVH(faces, vertices),
  };
}
it('fills from nearby layer records and makes extra occlusion validation optional', async () => {
  const back = quad(-2),
    front = quad(-1, 0.25, 0.75, 1);
  const vertices = [...back.vertices, ...front.vertices];
  const faces = [
    ...back.faces,
    ...front.faces.map((f) => ({
      ...f,
      idx: f.idx + back.faces.length,
      points: f.points.map((p) => ({
        ...p,
        position: p.position + back.vertices.length,
      })) as typeof f.points,
    })),
  ];
  const canvas = document.createElement('canvas');
  canvas.style.cssText = 'width:64px;height:36px';
  document.body.append(canvas);
  const state = createAppState();
  state.setSettings({
    randomSeed: 123,
    skybox: SkyboxType.None,
    gBuffer: { layers: 2, samples: 4, policy: SampleRetention.KeepFirst },
    reprojection: { searchRadius: 0 },
    camera: { jitterStrength: 0 },
    gi: {
      enabled: true,
      paused: true,
      bouncesDepth: 1,
      samplesPerBounce: 1,
      cacheSize: 0,
    },
  });
  const renderer = await createRenderer(canvas, state);
  const errors: string[] = [];
  renderer.debugGPU!.device.addEventListener('uncapturederror', (event) =>
    errors.push(event.error.message)
  );
  const queryCounts: number[] = [];
  try {
    await renderer.loadScene({
      name: 'Overlapping surfaces in one instance',
      models: [{ ...back, vertices, faces, bvh: facesBVH(faces, vertices) }],
      materials: [
        {
          name: 'Back',
          color: vec3.fromValues(1, 0, 0),
          emission: vec3.fromValues(1, 0, 0),
        },
        {
          name: 'Front',
          color: vec3.fromValues(0, 1, 0),
          emission: vec3.fromValues(0, 1, 0),
        },
      ],
    });
    for (const visibilityCheck of [false, true]) {
      state.setSettings({ reprojection: { visibilityCheck, debug: false } });
      state.setCamera([0, 0, 0]);
      await renderer.renderFrame(performance.now());
      const oldFront = (await renderer.inspectSamples(48, 18, 0)).samples;
      const oldBack = (await renderer.inspectSamples(48, 18, 1)).samples;
      expect(oldFront).toHaveLength(1);
      expect(oldBack).toHaveLength(1);
      state.setSettings({ reprojection: { debug: true } });
      state.setRuntime('position', [0.01, 0, 0]);
      state.cameraMoved();
      const revision = state.runtime.historyRevision;
      await renderer.renderFrame(performance.now());
      const samples = (await renderer.inspectSamples(48, 18, 0)).samples;
      expect(samples).toHaveLength(visibilityCheck ? 1 : 2);
      expect(samples).toContainEqual(oldFront[0]);
      if (!visibilityCheck) expect(samples).toContainEqual(oldBack[0]);
      const metrics = (await renderer.inspectGI())!;
      queryCounts.push(metrics.closestQueries);
      expect(metrics.historyVisibilityRejected > 0).toBe(visibilityCheck);
      expect(metrics.referencePaths).toBe(0);
      expect(state.runtime.historyRevision).toBe(revision);
    }
    expect(queryCounts[1]).toBeGreaterThan(queryCounts[0]);
    expect(errors).toEqual([]);
  } finally {
    await renderer.dispose();
    state.disposeState();
    canvas.remove();
  }
}, 60000);
it('caps real records, replaces oldest or freezes first, and preserves positions when samples change pixels/layers', async () => {
  const canvas = document.createElement('canvas');
  canvas.style.cssText = 'width:64px;height:36px';
  document.body.append(canvas);
  const state = createAppState();
  state.setSettings({
    randomSeed: 123,
    skybox: SkyboxType.None,
    gBuffer: { layers: 2, samples: 4 },
    gi: {
      bouncesDepth: 1,
    },
  });
  const renderer = await createRenderer(canvas, state);
  const frame = () => renderer.renderFrame(performance.now());
  const errors: string[] = [];
  renderer.debugGPU!.device.addEventListener('uncapturederror', (event) =>
    errors.push(event.error.message)
  );
  try {
    await renderer.loadScene({
      name: 'Sample fixture',
      models: [quad(-2), quad(-1, 0.25, 0.75, 1)],
      materials: [
        {
          name: 'Back',
          color: vec3.fromValues(1, 0, 0),
          emission: vec3.fromValues(1, 0, 0),
        },
        {
          name: 'Occluder',
          color: vec3.fromValues(0, 1, 0),
          emission: vec3.fromValues(0, 1, 0),
        },
      ],
    });
    for (let i = 0; i < 5; i++) await frame();
    expect(errors).toEqual([]);
    const fifth = await renderer.inspectSamples(32, 18);
    expect(fifth.samples.map((s) => s.birth)).toEqual([5, 4, 3, 2]);
    expect(
      new Set(fifth.samples.map((s) => JSON.stringify(s.position))).size
    ).toBe(4);
    await frame();
    const sixth = await renderer.inspectSamples(32, 18);
    expect(sixth.samples.map((s) => s.birth)).toEqual([6, 5, 4, 3]);
    for (const s of sixth.samples.filter((s) => s.birth < 6))
      expect(s).toEqual(fifth.samples.find((p) => p.birth === s.birth));
    expect(sixth.mean).toEqual([1, 0, 0]);
    expect(sixth.luminanceVariance).toBe(0);
    const debugRevision = state.runtime.historyRevision;
    state.setSettings({ reprojection: { debug: true } });
    await frame();
    await frame();
    expect((await renderer.inspectSamples(32, 18)).samples).toEqual(
      sixth.samples
    );
    expect(state.runtime.historyRevision).toBe(debugRevision);
    state.setSettings({ reprojection: { debug: false } });
    state.setSettings({ gBuffer: { policy: SampleRetention.KeepFirst } });
    for (let i = 0; i < 6; i++) await frame();
    const before = await renderer.inspectSamples(32, 18);
    expect(before.samples.map((s) => s.birth)).toEqual([1, 2, 3, 4]);
    const sample = before.samples[0];
    const revision = state.runtime.historyRevision;
    state.setRuntime('position', [1, 0, 0]);
    state.cameraMoved();
    await frame();
    expect(state.runtime.historyRevision).toBe(revision);
    const x = Math.floor(
      ((sample.position[0] - 1) / -sample.position[2]) * 32 + 32
    );
    const y = Math.floor((sample.position[1] / -sample.position[2]) * 32 + 18);
    const front = await renderer.inspectSamples(x, y, 0),
      back = await renderer.inspectSamples(x, y, 1);
    expect(front.samples.every((s) => s.objectIdx !== sample.objectIdx)).toBe(
      true
    );
    expect(
      back.samples.find(
        (s) => s.identity === sample.identity && s.birth === sample.birth
      )
    ).toEqual(sample);
    expect(back.mean).toEqual([1, 0, 0]);
    // Sampling continues independently on newly exposed pixels and empty lists.
    expect(front.samples.length).toBeGreaterThan(0);
    // Approximate gathering can choose another old record on the return trip.
    // Keep the frame filled from retained observations rather than demanding
    // exhaustive recovery of one particular source identity.
    for (let i = 0; i < 4; i++) {
      state.setRuntime('position', [0, 0, 0]);
      state.cameraMoved();
      await frame();
      const returned = await renderer.inspectSamples(32, 18, 0);
      expect(returned.samples).toHaveLength(4);
      expect(returned.mean, JSON.stringify({ i, returned })).toEqual([1, 0, 0]);
      expect(returned.samples.some((s) => s.birth <= 4)).toBe(true);
      for (const s of returned.samples)
        expect(s.position[2]).toBeCloseTo(-2, 5);
      state.setRuntime('position', [1, 0, 0]);
      state.cameraMoved();
      await frame();
      const moved = await renderer.inspectSamples(x, y, 1);
      expect(moved.samples).toHaveLength(4);
      expect(moved.mean, JSON.stringify({ i, moved })).toEqual([1, 0, 0]);
    }
    state.setSettings({ exposure: 2 });
    await frame();
    expect(state.runtime.historyRevision).toBe(revision);
    state.setSettings({ sunIntensity: 3 });
    await frame();
    expect(
      (await renderer.inspectSamples(x, y, 1)).samples.every(
        (s) => s.birth === 1
      )
    ).toBe(true);
    state.setSettings({ shadingModel: ShadingModel.MetallicRoughness });
    await frame();
    const pbrRevision = state.runtime.historyRevision;
    state.setRuntime('position', [1.1, 0, 0]);
    state.cameraMoved();
    await frame();
    expect(state.runtime.historyRevision).toBeGreaterThan(pbrRevision);
    expect(errors).toEqual([]);
  } finally {
    await renderer.dispose();
    state.disposeState();
    canvas.remove();
  }
}, 60000);
it('reconstructs color and variance from retained observations and supports orthographic reprojection', async () => {
  const canvas = document.createElement('canvas');
  canvas.style.cssText = 'width:64px;height:36px';
  document.body.append(canvas);
  const state = createAppState();
  state.setSettings({
    randomSeed: 321,
    skybox: SkyboxType.None,
    tonemapping: Tonemapping.None,
    gBuffer: { layers: 1, samples: 16, policy: SampleRetention.KeepFirst },
    gi: {
      bouncesDepth: 1,
    },
  });
  const renderer = await createRenderer(canvas, state);
  const frame = () => renderer.renderFrame(performance.now());
  try {
    await renderer.loadScene({
      name: 'Reconstruction fixture',
      models: [quad(-2, -10, 0), quad(-2, 0, 10, 1)],
      materials: [
        {
          name: 'Red',
          color: vec3.fromValues(1, 0, 0),
          emission: vec3.fromValues(1, 0, 0),
        },
        {
          name: 'Green',
          color: vec3.fromValues(0, 1, 0),
          emission: vec3.fromValues(0, 1, 0),
        },
      ],
    });
    state.setCamera([-1 / 32, 0, 0]);
    for (let i = 0; i < 16; i++) await frame();
    const retained = await renderer.inspectSamples(32, 18);
    expect(retained.samples).toHaveLength(16);
    expect(retained.samples.some((s) => s.contribution[0] === 1)).toBe(true);
    expect(retained.samples.some((s) => s.contribution[1] === 1)).toBe(true);
    expect(retained.mean[0] + retained.mean[1]).toBe(1);
    expect(retained.luminanceVariance).toBeGreaterThan(0);
    const image = await renderer.renderFrame(performance.now(), true);
    if (!image) throw Error('Missing capture');
    const linearToSrgb = (v: number) =>
      v <= 0.0031308 ? v * 12.92 : 1.055 * v ** (1 / 2.4) - 0.055;
    // History uses bottom-left film coordinates; capture rows start at the top.
    for (let c = 0; c < 3; c++)
      expect(image.pixels[((36 - 1 - 18) * 64 + 32) * 4 + c]).toBeCloseTo(
        Math.round(linearToSrgb(retained.mean[c]) * 255),
        0
      );
    state.setSettings({
      gBuffer: { samples: 3 },
      camera: {
        projectionType: ProjectionType.Orthographic,
        orthographicSize: 4,
      },
    });
    state.setCamera([0.5, 0, 0]);
    for (let i = 0; i < 3; i++) await frame();
    const before = await renderer.inspectSamples(32, 18),
      sample = before.samples[0];
    state.setRuntime('position', [0.75, 0, 0]);
    state.cameraMoved();
    await frame();
    const after = await renderer.inspectSamples(28, 18);
    expect(
      after.samples.find(
        (s) => s.identity === sample.identity && s.birth === sample.birth
      )
    ).toEqual(sample);
    for (const samples of [1, 64]) {
      state.setSettings({ gBuffer: { samples } });
      await frame();
      const inspected = await renderer.inspectSamples(32, 18);
      expect(inspected.capacity).toBe(samples);
      expect(inspected.samples).toHaveLength(1);
    }
    expect(state.runtime.error).toBe('');
  } finally {
    await renderer.dispose();
    state.disposeState();
    canvas.remove();
  }
}, 60000);
