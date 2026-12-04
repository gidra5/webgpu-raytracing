import { expect, it } from 'vitest';
import { vec3 } from 'gl-matrix';
import { facesBVH } from '../src/bv';
import { createRenderer } from '../src/render';
import { createTestState } from './support/appState';
import { createFace } from '../src/scene/geometry';
import { defaultMultiviewSettings } from '../src/multiview/types';
import { SamplingMethod } from '../src/store';
import { type Model } from '../src/scene/geometry';
function plane(z: number, materialIdx: number): Model {
  const vertices = [
    [-10, -10, z],
    [10, -10, z],
    [10, 10, z],
    [-10, 10, z],
  ].map((p) => vec3.fromValues(p[0], p[1], p[2]));
  const faces = [
    [0, 1, 2],
    [0, 2, 3],
  ].map((q, idx) =>
    createFace({
      idx,
      materialIdx,
      p0: vertices[q[0]],
      p1: vertices[q[1]],
      p2: vertices[q[2]],
      points: q.map((position) => ({ position, normal: 0, texture: 0 })) as any,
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
it.each([false, true])(
  'fills a larger per-view capacity and visits its retained GI points (GI %s)',
  async (gi) => {
    const canvas = document.createElement('canvas');
    canvas.style.cssText = 'width:8px;height:8px';
    document.body.append(canvas);
    const state = createTestState(),
      settings = defaultMultiviewSettings();
    settings.enabled = true;
    settings.views[0].capacity = 4;
    state.setSettings({
      multiview: settings,
      randomSeed: 42,
      camera: { jitterStrength: 1 },
      gBuffer: { samples: 1, layers: 1, policy: 2 },
      gi: { enabled: gi, bouncesDepth: 1, walkDepth: 1 },
      sampling: { method: SamplingMethod.WhiteNoise },
    });
    const renderer = await createRenderer(canvas, state);
    try {
      await renderer.loadScene({
        name: 'Capacity override',
        models: [plane(-2, 0)],
        materials: [
          {
            name: 'Emitter',
            color: vec3.create(),
            emission: vec3.fromValues(1, 1, 1),
          },
        ],
      });
      state.setCamera([0, 0, 0]);
      for (let i = 0; i < (gi ? 64 : 8); i++)
        await renderer.renderFrame(performance.now());
      const s = (await renderer.cacheSnapshot())!;
      const cells = s.fragments.filter(
        (f) =>
          s.layout.layers[f.dataset].view === 0 &&
          s.layout.layers[f.dataset].plane === 0 &&
          s.layout.layers[f.dataset].layer === 0 &&
          f.samples.length
      );
      expect(cells.length).toBe(64);
      expect(cells.every((f) => f.samples.length === 4)).toBe(true);
      expect(state.runtime.error).toBe('');
      if (gi) expect(s.records.every((r) => r.updates > 0)).toBe(true);
    } finally {
      await renderer.dispose();
      state.disposeState();
      canvas.remove();
    }
  },
  120000
);
it('keeps close peeled surfaces and alpha cutouts out of the primary image during movement', async () => {
  const canvas = document.createElement('canvas');
  canvas.style.cssText = 'width:16px;height:16px';
  document.body.append(canvas);
  const state = createTestState();
  state.setSettings({
    multiview: (() => {
      const s = defaultMultiviewSettings();
      s.enabled = true;
      s.views.forEach((v, i) => {
        v.enabled = i === 0;
        v.resolutionScale = 1;
        v.occupancyScale = 0;
        v.planes.forEach((p, j) => {
          p.enabled = j === 0;
          p.layers = 4;
        });
      });
      return s;
    })(),
    randomSeed: 42,
    camera: { jitterStrength: 0 },
    gi: { enabled: false, bouncesDepth: 1 },
    gBuffer: { layers: 2, samples: 1 },
  });
  const renderer = await createRenderer(canvas, state);
  try {
    await renderer.loadScene({
      name: 'Separated cutout layers',
      models: [plane(-1, 2), plane(-2, 0), plane(-2.005, 1)],
      materials: [
        {
          name: 'Red',
          color: vec3.create(),
          emission: vec3.fromValues(1, 0, 0),
        },
        {
          name: 'Green',
          color: vec3.create(),
          emission: vec3.fromValues(0, 1, 0),
        },
        {
          name: 'Cutout',
          color: vec3.create(),
          emission: vec3.fromValues(0, 0, 1),
          opacity: 0,
          alphaCutoff: 0.5,
        },
      ],
    });
    state.setCamera([0, 0, 0]);
    await renderer.renderFrame(performance.now());
    const check = async () => {
      const image = await renderer.captureLinear();
      expect(image.pixels.every((v, i) => i % 4 !== 3 || v > 0)).toBe(true);
      for (let i = 0; i < image.pixels.length; i += 4) {
        expect(image.pixels[i + 1], `green at pixel ${i / 4}`).toBe(0);
        expect(image.pixels[i + 2], `blue at pixel ${i / 4}`).toBe(0);
      }
    };
    await check();
    expect(state.runtime.multiview.geometryCapacity).toBeGreaterThan(256);
    state.setSettings({ pixelRenderProbability: 0 });
    state.setCamera([0.02, 0, 0]);
    await renderer.renderFrame(performance.now());
    await check();
    expect(state.runtime.error).toBe('');
    expect(
      (await renderer.cacheSnapshot())?.records.every((r) => r.object !== 0)
    ).toBe(true);
  } finally {
    await renderer.dispose();
    state.disposeState();
    canvas.remove();
  }
}, 120000);
it('admits offscreen observations from existing GI paths without launching secondary-view paths', async () => {
  const canvas = document.createElement('canvas');
  canvas.style.cssText = 'width:16px;height:16px';
  document.body.append(canvas);
  const state = createTestState();
  state.setSettings({
    multiview: { ...defaultMultiviewSettings(), enabled: true },
    randomSeed: 42,
    camera: { jitterStrength: 0 },
    gi: { enabled: true, bouncesDepth: 1, walkDepth: 1 },
    gBuffer: { layers: 1, samples: 1 },
    sampling: { method: SamplingMethod.WhiteNoise },
  });
  const renderer = await createRenderer(canvas, state);
  try {
    await renderer.loadScene({
      name: 'GI behind camera',
      models: [plane(-2, 0), plane(2, 1)],
      materials: [
        {
          name: 'Diffuse',
          color: vec3.fromValues(0.5, 0.5, 0.5),
          emission: vec3.create(),
          doubleSided: true,
        },
        {
          name: 'Emitter',
          color: vec3.create(),
          emission: vec3.fromValues(1, 1, 1),
          doubleSided: true,
        },
      ],
    });
    state.setCamera([0, 0, 0]);
    await renderer.renderFrame(performance.now());
    const s = (await renderer.cacheSnapshot())!;
    expect(state.runtime.error).toBe('');
    expect(
      s.records.some((r) => r.position[2] > 0 && (r.flags & 1) !== 0)
    ).toBe(true);
    const active = await renderer.inspectGI();
    expect(active!.referencePaths).toBeGreaterThan(200);
    expect(active!.referencePaths).toBeLessThanOrEqual(256);
    state.setSettings({ pixelRenderProbability: 0 });
    await renderer.renderFrame(performance.now());
    expect((await renderer.inspectGI())?.referencePaths).toBe(0);
    expect((await renderer.cacheSnapshot())?.records.length).toBe(
      s.records.length
    );
    expect((await renderer.captureLinear()).pixels.every(Number.isFinite)).toBe(
      true
    );
  } finally {
    await renderer.dispose();
    state.disposeState();
    canvas.remove();
  }
}, 120000);
it.each([false, true])(
  'retains exact observations without secondary lighting paths (GI %s)',
  async (gi) => {
    const canvas = document.createElement('canvas');
    canvas.style.cssText = 'width:16px;height:16px';
    document.body.append(canvas);
    const state = createTestState();
    state.setSettings({
      multiview: { ...defaultMultiviewSettings(), enabled: true },
      randomSeed: 42,
      camera: { jitterStrength: 0 },
      gi: { enabled: gi, bouncesDepth: 1, walkDepth: 2, cacheSize: 2 },
      gBuffer: { layers: 1, samples: 1 },
      sampling: { method: SamplingMethod.WhiteNoise },
    });
    const vertices = [
      [-10, -10, -2],
      [10, -10, -2],
      [10, 10, -2],
      [-10, 10, -2],
    ].map((p) => vec3.fromValues(...(p as [number, number, number])));
    const faces = [
      [0, 1, 2],
      [0, 2, 3],
    ].map((q, idx) =>
      createFace({
        idx,
        materialIdx: 0,
        p0: vertices[q[0]],
        p1: vertices[q[1]],
        p2: vertices[q[2]],
        points: q.map((position) => ({
          position,
          normal: 0,
          texture: 0,
        })) as any,
      })
    );
    const renderer = await createRenderer(canvas, state);
    try {
      await renderer.loadScene({
        name: 'Multiview fixture',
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
            name: 'Light',
            color: vec3.create(),
            emission: vec3.fromValues(1, 1, 1),
          },
        ],
      });
      state.setCamera([0, 0, 0]);
      await renderer.renderFrame(performance.now());
      expect(state.runtime.error).toBe('');
      expect(state.runtime.multiview.active).toBe(true);
      expect(state.runtime.multiview.retained).toBeGreaterThan(0);
      const snapshot = await renderer.cacheSnapshot();
      expect(
        snapshot?.records.every((s) => s.radiance.every(Number.isFinite))
      ).toBe(true);
      state.setSettings({ pixelRenderProbability: 0 });
      await renderer.renderFrame(performance.now());
      expect(state.runtime.multiview.retained).toBe(snapshot?.records.length);
      const image = await renderer.captureLinear();
      expect(image.pixels[3]).toBeGreaterThan(0);
      const before = (await renderer.cacheSnapshot())!;
      state.setCamera([0, 0, 0], [0, 1, 0, 0]);
      await renderer.renderFrame(performance.now());
      const back = (await renderer.cacheSnapshot())!;
      expect(back.records.length).toBeGreaterThan(0);
      expect(
        back.records.every((s) =>
          before.records.some((p) =>
            p.position.every((v, k) => v === s.position[k])
          )
        )
      ).toBe(true);
      expect(state.runtime.sampling.frame).toBe(2);
      const hidden = await renderer.captureLinear();
      expect(Array.from(hidden.pixels).every((v) => v === 0)).toBe(true);
      state.setCamera([0, 0, 0]);
      await renderer.renderFrame(performance.now());
      expect(state.runtime.sampling.frame).toBe(3);
      expect(
        (await renderer.captureLinear()).pixels.some(
          (v, i) => i % 4 === 3 && v > 0
        )
      ).toBe(true);
      state.setSettings({
        gi: { enabled: gi },
        camera: { circleOfConfusion: 0.01 },
        multiview: { selection: 1 },
      });
      await renderer.renderFrame(performance.now());
      expect(state.runtime.multiview.active).toBe(true);
      expect(state.runtime.error).toBe('');
      if (!gi) {
        const good = JSON.parse(JSON.stringify(state.store.multiview));
        const bad = JSON.parse(JSON.stringify(good));
        bad.views[0].resolutionMode = 1;
        bad.views[0].resolution = { u: 16384, v: 16384, w: 128 };
        state.setSettings({ multiview: bad });
        await renderer.renderFrame(performance.now());
        expect(state.runtime.error).toContain(
          'previous configuration was retained'
        );
        expect(JSON.parse(JSON.stringify(state.store.multiview))).toEqual(good);
        state.setRuntime('error', '');
        await renderer.renderFrame(performance.now());
        expect(state.runtime.multiview.active).toBe(true);
        state.setSettings({
          gBuffer: { policy: 1, samples: 2 },
          gi: { samplesPerBounce: 2 },
          pixelRenderProbability: 1,
        });
        await renderer.renderFrame(performance.now());
        expect(
          (await renderer.cacheSnapshot())!.records.every((r) => r.priority > 0)
        ).toBe(true);
        state.setSettings({
          gBuffer: { policy: 2 },
          pixelRenderProbability: 0,
        });
        await renderer.renderFrame(performance.now());
        expect(
          (await renderer.cacheSnapshot())!.records.every(
            (r) => r.priority === 0
          )
        ).toBe(true);
        expect(state.runtime.error).toBe('');
        const retained = (await renderer.cacheSnapshot())!.records.length;
        const history = state.runtime.historyRevision;
        const frame = state.runtime.sampling.frame;
        expect(state.runtime.multiview.layers).toHaveLength(0);
        state.setSettings({ debugCacheStatistics: true });
        await renderer.renderFrame(performance.now());
        expect(state.runtime.multiview.layers.length).toBeGreaterThan(0);
        expect((await renderer.cacheSnapshot())!.records.length).toBe(retained);
        state.setSettings({ debugCacheStatistics: false });
        await renderer.renderFrame(performance.now());
        expect(state.runtime.multiview.layers).toHaveLength(0);
        expect((await renderer.cacheSnapshot())!.records.length).toBe(retained);
        expect(state.runtime.historyRevision).toBe(history);
        expect(state.runtime.sampling.frame).toBe(frame + 2);
        const indexBytes = () =>
          [...renderer.debugGPU.resources]
            .filter(
              (r): r is GPUBuffer =>
                r instanceof GPUBuffer &&
                r.label.startsWith('Multiview sparse indices')
            )
            .reduce((sum, r) => sum + r.size, 0);
        const initialIndexBytes = indexBytes();
        for (const selection of [0, 1, 0, 1]) {
          state.setSettings({ multiview: { selection } });
          await renderer.renderFrame(performance.now());
          expect(indexBytes()).toBe(initialIndexBytes);
        }
      }
    } finally {
      await renderer.dispose();
      state.disposeState();
      canvas.remove();
    }
  },
  120000
);
