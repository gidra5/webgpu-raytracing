import { sampleKey } from './support/sampleKey';
import {
  sampleHistoryLayout,
  unpackHistoryReadback,
} from '../src/shaders/sampleHistory';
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
  BlitView,
  FovOrientation,
  SamplingMethod,
} from '../src/store';
import { createFace, type Model } from '../src/scene/geometry';

it('owns only the selected sampling atlas and preserves sampling time across history resets and resize', async () => {
  const canvas = document.createElement('canvas');
  canvas.style.cssText = 'width:16px;height:16px';
  document.body.append(canvas);
  const state = createAppState();
  state.setSettings({
    randomSeed: 42,
    sampling: { method: SamplingMethod.FAST },
    gi: { enabled: false, bouncesDepth: 1 },
    gBuffer: { layers: 1, samples: 4 },
    camera: { jitterStrength: 1 },
  });
  const renderer = await createRenderer(canvas, state);
  const frame = () => renderer.renderFrame(performance.now());
  const atlasLabels = () =>
    renderer.memoryReport.resources
      .filter((r) => r.category === 'sampling')
      .map((r) => r.label);
  try {
    await renderer.loadScene({
      name: 'Sampling lifecycle',
      models: [quad(-2)],
      materials: [
        {
          name: 'Light',
          color: vec3.create(),
          emission: vec3.fromValues(1, 1, 1),
        },
      ],
    });
    state.setCamera([0, 0, 0]);
    await frame();
    expect(state.runtime.sampling.active).toBe(SamplingMethod.FAST);
    const original = (await renderer.inspectSamples(8, 8)).samples;
    await frame();
    expect(state.runtime.sampling.frame).toBe(1);
    state.resetCounter();
    await frame();
    expect(state.runtime.sampling.frame).toBe(2);
    canvas.style.width = '20px';
    renderer.resize();
    await frame();
    expect(state.runtime.sampling.frame).toBe(3);
    canvas.style.width = '16px';
    renderer.resize();
    await renderer.restartSampling();
    await frame();
    expect(state.runtime.sampling.frame).toBe(0);
    expect((await renderer.inspectSamples(8, 8)).samples).toEqual(original);
    state.setSettings({ sampling: { method: SamplingMethod.STBN } });
    await frame();
    expect(state.runtime.sampling.frame).toBe(0);
    expect(state.runtime.sampling.active).toBe(SamplingMethod.STBN);
    expect(atlasLabels().some((s) => s.startsWith('STBN '))).toBe(true);
    expect(atlasLabels().some((s) => s.startsWith('FAST '))).toBe(false);
    state.setSettings({ sampling: { method: SamplingMethod.WhiteNoise } });
    await frame();
    expect(atlasLabels()).toHaveLength(2); // Small placeholder and Sobol/parameter uniform.
    expect(state.runtime.error).toBe('');
  } finally {
    await renderer.dispose();
    state.disposeState();
    canvas.remove();
  }
}, 60000);

function quad(
  z: number,
  left = -10,
  right = 10,
  materialIdx = 0,
  slope = 0
): Model {
  const vertices = [
    [left, -10, z],
    [right, -10, z],
    [right, 10, z],
    [left, 10, z],
  ].map((p) => vec3.fromValues(p[0], p[1], p[2] + slope * p[0]));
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
    normals: [vec3.normalize(vec3.create(), vec3.fromValues(-slope, 0, 1))],
    uvs: [vec3.create()],
    bvh: facesBVH(faces, vertices),
  };
}
it('recovers a visible subpixel surface when the current anchor hits another object', async () => {
  const canvas = document.createElement('canvas');
  canvas.style.cssText = 'width:64px;height:36px';
  document.body.append(canvas);
  const state = createAppState();
  state.setSettings({
    randomSeed: 55,
    skybox: SkyboxType.None,
    pixelRenderProbability: 1,
    camera: { jitterStrength: 0 },
    gBuffer: { layers: 2, samples: 1, policy: SampleRetention.KeepFirst },
    gi: { enabled: false, bouncesDepth: 1 },
    reprojection: { searchRadius: 0, visibilityCheck: false },
  });
  const renderer = await createRenderer(canvas, state),
    errors: string[] = [];
  renderer.debugGPU!.device.addEventListener('uncapturederror', (e) =>
    errors.push(e.error.message)
  );
  try {
    await renderer.loadScene({
      name: 'Two subpixel foreground surfaces and a back layer',
      models: [
        quad(-2, -10, 0.03),
        quad(-2, 0.03, 10, 1),
        quad(-3, -10, 10, 2),
      ],
      materials: [
        {
          name: 'Left green',
          color: vec3.create(),
          emission: vec3.fromValues(0, 1, 0),
        },
        {
          name: 'Right red',
          color: vec3.create(),
          emission: vec3.fromValues(1, 0, 0),
        },
        {
          name: 'Back blue',
          color: vec3.create(),
          emission: vec3.fromValues(0, 0, 1),
        },
      ],
    });
    state.setCamera([-0.01, 0, 0]);
    await renderer.renderFrame(performance.now());
    const before = (await renderer.inspectSamples(32, 18, 0)).samples;
    expect(before).toHaveLength(1);
    expect(before[0].objectIdx).toBe(0);
    state.setSettings({ pixelRenderProbability: 0 });
    state.setRuntime('position', [0, 0, 0]);
    state.cameraMoved();
    await renderer.renderFrame(performance.now());
    // The anchor hits the right-hand object, but this point on the left-hand
    // object still projects into the same pixel and remains physically visible.
    expect((await renderer.inspectSamples(32, 18, 0)).samples).toEqual(before);
    expect(
      (await renderer.inspectSamples(32, 18, 1)).samples.every(
        (s) => s.objectIdx === 2
      )
    ).toBe(true);
    expect(errors).toEqual([]);
    expect(state.runtime.error).toBe('');
  } finally {
    await renderer.dispose();
    state.disposeState();
    canvas.remove();
  }
}, 60000);
it('rejects deeper sloped surfaces when a foreground reprojection bucket is empty', async () => {
  const back = quad(-3, -0.5, 0.5, 0, -1),
    front = quad(-2, -0.5, 0.5, 1, -3);
  const vertices = [...back.vertices, ...front.vertices];
  const faces = [
    ...back.faces,
    ...front.faces.map((f) => ({
      ...f,
      idx: f.idx + 2,
      points: f.points.map((p) => ({
        ...p,
        position: p.position + 4,
      })) as typeof f.points,
    })),
  ];
  const canvas = document.createElement('canvas');
  canvas.style.cssText = 'width:64px;height:36px';
  document.body.append(canvas);
  const state = createAppState();
  state.setSettings({
    skybox: SkyboxType.None,
    pixelRenderProbability: 1,
    gBuffer: { layers: 2, samples: 1, policy: SampleRetention.KeepFirst },
    camera: { jitterStrength: 0 },
    reprojection: { searchRadius: 0, visibilityCheck: false },
    gi: { enabled: false, bouncesDepth: 1 },
  });
  const renderer = await createRenderer(canvas, state),
    errors: string[] = [];
  renderer.debugGPU!.device.addEventListener('uncapturederror', (e) =>
    errors.push(e.error.message)
  );
  try {
    await renderer.loadScene({
      name: 'Grazing overlapping triangles',
      models: [{ ...back, vertices, faces, bvh: facesBVH(faces, vertices) }],
      materials: [
        {
          name: 'Back red',
          color: vec3.create(),
          emission: vec3.fromValues(1, 0, 0),
        },
        {
          name: 'Front green',
          color: vec3.create(),
          emission: vec3.fromValues(0, 1, 0),
        },
      ],
    });
    state.setCamera([0, 0, 0]);
    await renderer.renderFrame(performance.now());
    const foreground = await renderer.inspectSamples(32, 18, 0),
      background = await renderer.inspectSamples(32, 18, 1);
    expect(foreground.mean).toEqual([0, 1, 0]);
    expect(background.mean).toEqual([1, 0, 0]);
    // A hole is normal after stochastic sampling or incomplete backward gathering.
    // The deeper record must not fill it just because its normal is similar.
    for (const resource of renderer.debugGPU!.resources) {
      if ('size' in resource && resource.label.startsWith('Sample history '))
        renderer.debugGPU!.device.queue.writeBuffer(
          resource as GPUBuffer,
          (32 + 18 * 64) * 4,
          new Uint32Array([0])
        );
    }
    state.setSettings({ pixelRenderProbability: 0 });
    state.setRuntime('position', [0.01, 0, 0]);
    state.cameraMoved();
    await renderer.renderFrame(performance.now());
    expect((await renderer.inspectSamples(32, 18, 0)).samples).toHaveLength(0);
    expect((await renderer.inspectSamples(32, 18, 1)).mean).toEqual([1, 0, 0]);
    state.setSettings({ pixelRenderProbability: 1 });
    await renderer.renderFrame(performance.now());
    expect((await renderer.inspectSamples(32, 18, 0)).mean).toEqual([0, 1, 0]);
    expect(state.runtime.error).toBe('');
    expect(errors).toEqual([]);
  } finally {
    await renderer.dispose();
    state.disposeState();
    canvas.remove();
  }
}, 60000);
it('searches fractional source radii without spreading records across destination pixels', async () => {
  const left = quad(-2, -10, 0),
    right = quad(-2, 0, 10, 1);
  const vertices = [...left.vertices, ...right.vertices];
  const faces = [
    ...left.faces,
    ...right.faces.map((f) => ({
      ...f,
      idx: f.idx + left.faces.length,
      points: f.points.map((p) => ({
        ...p,
        position: p.position + left.vertices.length,
      })) as typeof f.points,
    })),
  ];
  const canvas = document.createElement('canvas');
  canvas.style.cssText = 'width:16px;height:12px';
  document.body.append(canvas);
  const state = createAppState();
  state.setSettings({
    randomSeed: 307,
    skybox: SkyboxType.None,
    gBuffer: { layers: 1, samples: 4, policy: SampleRetention.KeepFirst },
    camera: { fov: Math.PI / 2, fovOrientation: FovOrientation.Horizontal },
    gi: { enabled: false, bouncesDepth: 1 },
  });
  const renderer = await createRenderer(canvas, state),
    errors: string[] = [];
  renderer.debugGPU!.device.addEventListener('uncapturederror', (event) =>
    errors.push(event.error.message)
  );
  let renderedFrames = 0;
  const frame = async () => {
    await renderer.renderFrame(performance.now());
    renderedFrames++;
  };
  const snapshot = async () => {
    const samples = [];
    // One snapshot replaces hundreds of serialized single-pixel GPU readbacks.
    const layout = sampleHistoryLayout(16 * 12, 4);
    const data = unpackHistoryReadback(
      await renderer.readBuffer('Sample history ' + ((renderedFrames - 1) % 2)),
      layout,
      layout.slots
    );
    const u = new Uint32Array(data),
      f = new Float32Array(data);
    for (let y = 0; y < 12; y++)
      for (let x = 0; x < 16; x++)
        for (let k = 0; k < 4; k++) {
          const at = ((x + y * 16) * 4 + k) * 12;
          if (!u[at + 8]) continue;
          samples.push({
            x,
            y,
            sample: {
              position: Array.from(f.slice(at, at + 3)),
              faceIdx: u[at + 3],
              contribution: Array.from(f.slice(at + 4, at + 7)),
              objectIdx: u[at + 7],
              birth: u[at + 8],
              weight: f[at + 10],
              frontFace: u[at + 11],
            },
          });
        }
    return samples;
  };
  try {
    await renderer.loadScene({
      name: 'Sharp color boundary in one instance',
      models: [{ ...left, vertices, faces, bvh: facesBVH(faces, vertices) }],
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
    for (const searchRadius of [0.25, 0.5, 1.25]) {
      state.setSettings({
        pixelRenderProbability: 1,
        reprojection: { searchRadius },
      });
      state.setCamera([0, 0, 0]);
      for (let i = 0; i < 4; i++) await frame();
      const original = new Map(
        (await snapshot()).map(({ sample }) => [sampleKey(sample), sample])
      );
      expect(original.size).toBe(16 * 12 * 4);
      state.setSettings({ pixelRenderProbability: 0 });
      const revision = state.runtime.historyRevision;
      for (const position of [
        [0.02, 0, 0],
        [-0.03, 0.01, 0],
        [0.04, 0, 0.01],
        [0, 0, 0],
      ]) {
        state.setRuntime(
          'position',
          vec3.fromValues(position[0], position[1], position[2])
        );
        state.cameraMoved();
        await frame();
        const records = await snapshot(),
          keys = new Set<string>();
        expect(records.length).toBeGreaterThan(100);
        for (const { x, y, sample } of records) {
          const key = sampleKey(sample);
          expect(
            keys.has(key),
            'a source record must have one destination owner'
          ).toBe(false);
          keys.add(key);
          expect(sample).toEqual(original.get(key));
          const depth = -(sample.position[2] - position[2]);
          const px = ((sample.position[0] - position[0]) / depth) * 8 + 8,
            py = ((sample.position[1] - position[1]) / depth) * 8 + 6;
          expect(Math.abs(px - (x + 0.5))).toBeLessThanOrEqual(0.50001);
          expect(Math.abs(py - (y + 0.5))).toBeLessThanOrEqual(0.50001);
        }
        expect(state.runtime.historyRevision).toBe(revision);
      }
    }
    expect(errors).toEqual([]);
  } finally {
    await renderer.dispose();
    state.disposeState();
    canvas.remove();
  }
}, 120000);
it.each([false, true])(
  'derives normal and current/previous depth diagnostics from retained samples (GI=%s)',
  async (enabled) => {
    const canvas = document.createElement('canvas');
    canvas.style.cssText = 'width:16px;height:12px';
    document.body.append(canvas);
    const state = createAppState();
    state.setSettings({
      randomSeed: 21,
      skybox: SkyboxType.None,
      gBuffer: { layers: 1, samples: 1, policy: SampleRetention.KeepFirst },
      camera: { jitterStrength: 0 },
      gi: { bouncesDepth: 1, enabled, cacheSize: 0 },
    });
    const renderer = await createRenderer(canvas, state),
      errors: string[] = [];
    renderer.debugGPU!.device.addEventListener('uncapturederror', (event) =>
      errors.push(event.error.message)
    );
    try {
      await renderer.loadScene({
        name: 'Diagnostic plane',
        models: [quad(-2)],
        materials: [
          {
            name: 'Emitter',
            color: vec3.fromValues(1, 1, 1),
            emission: vec3.fromValues(1, 1, 1),
          },
        ],
      });
      for (const mode of [
        BlitView.Normals,
        BlitView.Depth,
        BlitView.PrevDepth,
        BlitView.DepthDelta,
      ]) {
        state.setCamera([0, 0, 0]);
        state.setSettings({ blitView: mode });
        await renderer.renderFrame(performance.now());
        const previous = (await renderer.inspectSamples(10, 5)).samples[0];
        state.setRuntime('position', [0, 0, 0.5]);
        state.cameraMoved();
        const image = await renderer.renderFrame(performance.now(), true);
        if (!image) throw Error('Missing diagnostic capture');
        const current = (await renderer.inspectSamples(10, 5)).samples[0];
        const currentDepth =
          1 /
          (1 +
            Math.hypot(
              current.position[0],
              current.position[1],
              current.position[2] - 0.5
            ));
        const oldDepth = 1 / (1 + Math.hypot(...previous.position));
        const expected =
          mode === BlitView.Normals
            ? [0.5, 0.5, 1]
            : Array(3).fill(
                mode === BlitView.Depth
                  ? currentDepth
                  : mode === BlitView.PrevDepth
                    ? oldDepth
                    : Math.min(1, 10 * Math.abs(currentDepth - oldDepth))
              );
        for (let c = 0; c < 3; c++)
          expect(
            Math.abs(
              image.pixels[
                ((image.height - 1 - 5) * image.width + 10) * 4 + c
              ] - Math.round(255 * expected[c])
            ),
            `diagnostic ${mode}, channel ${c}`
          ).toBeLessThanOrEqual(1);
      }
      expect(errors).toEqual([]);
    } finally {
      await renderer.dispose();
      state.disposeState();
      canvas.remove();
    }
  },
  60000
);
it.each([false, true])(
  'keeps overlapping depth layers separate during movement and after stopping (GI=%s)',
  async (enabled) => {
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
      tonemapping: Tonemapping.None,
      gBuffer: { layers: 2, samples: 4, policy: SampleRetention.KeepFirst },
      reprojection: { searchRadius: 0 },
      camera: { jitterStrength: 0 },
      gi: {
        enabled,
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
        state.setSettings({ gi: { paused: true } });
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
        expect(samples).toHaveLength(1);
        expect(samples).toContainEqual(oldFront[0]);
        expect((await renderer.inspectSamples(48, 18, 1)).samples).toEqual(
          oldBack
        );
        if (enabled) {
          const metrics = (await renderer.inspectGI())!;
          queryCounts.push(metrics.closestQueries);
          if (visibilityCheck)
            expect(metrics.historyVisibilityRejected).toBeGreaterThan(0);
          expect(metrics.referencePaths).toBe(0);
        }
        expect(state.runtime.historyRevision).toBe(revision);
        // Continue sampling and GI updates with the camera stopped. A wrong-layer
        // record must not become permanent in the stationary fast path.
        state.setSettings({
          reprojection: { debug: false },
          gi: { paused: false },
        });
        for (let i = 0; i < 4; i++)
          await renderer.renderFrame(performance.now());
        const foreground = await renderer.inspectSamples(48, 18, 0),
          background = await renderer.inspectSamples(48, 18, 1);
        expect(foreground.samples).toHaveLength(enabled ? 1 : 4);
        expect(background.samples).toHaveLength(enabled ? 1 : 4);
        for (const s of foreground.samples) {
          expect(s.position[2]).toBeCloseTo(-1, 5);
          expect(s.contribution[0]).toBeLessThan(1e-6);
        }
        for (const s of background.samples) {
          expect(s.position[2]).toBeCloseTo(-2, 5);
          expect(s.contribution[1]).toBeLessThan(1e-6);
        }
        const image = await renderer.renderFrame(performance.now(), true);
        if (!image) throw Error('Missing stopped-camera capture');
        const offset = ((image.height - 1 - 18) * image.width + 48) * 4;
        expect(image.pixels[offset]).toBe(0);
        expect(image.pixels[offset + 1]).toBeGreaterThan(0);
      }
      // Approximate matching may need exact fallback checks for every candidate.
      // Equal costs are valid; surface and visibility correctness is checked above.
      if (enabled)
        expect(queryCounts[1]).toBeGreaterThanOrEqual(queryCounts[0]);
      expect(errors).toEqual([]);
    } finally {
      await renderer.dispose();
      state.disposeState();
      canvas.remove();
    }
  },
  120000
);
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
      back.samples.find((s) => sampleKey(s) === sampleKey(sample))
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
      after.samples.find((s) => sampleKey(s) === sampleKey(sample))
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
