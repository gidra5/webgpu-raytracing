import { expect, it } from 'vitest';
import { vec3 } from 'gl-matrix';
import { makeShaderDataDefinitions } from 'webgpu-utils';
import { createRenderer } from '../src/render';
import { createTestState as createAppState } from './support/appState';
import {
  TransportMethod,
  TransportCorrectness,
  TransportCoverage,
  SkyboxType,
  SampleRetention,
} from '../src/store';
import { createFace } from '../src/scene/geometry';
import { facesBVH } from '../src/bv';
import structs from '../src/shaders/structs';
import {
  sampleHistoryLayout,
  sampleHistoryTypes,
} from '../src/shaders/sampleHistory';
function plane(z: number, materialIdx = 0, flip = false) {
  const vertices = [
    [-10, -10, z],
    [10, -10, z],
    [10, 10, z],
    [-10, 10, z],
  ].map((p) => vec3.fromValues(p[0], p[1], p[2]));
  const faces = (
    flip
      ? [
          [2, 1, 0],
          [3, 2, 0],
        ]
      : [
          [0, 1, 2],
          [0, 2, 3],
        ]
  ).map((ids, idx) =>
    createFace({
      idx,
      materialIdx,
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
    name: 'Plane',
    vertices,
    faces,
    normals: [vec3.fromValues(0, 0, flip ? -1 : 1)],
    uvs: [vec3.create()],
    bvh: facesBVH(faces, vertices),
  };
}
function fixture() {
  return {
    name: 'Transport fixture',
    models: [plane(-2)],
    materials: [
      {
        name: 'White emitter',
        color: vec3.fromValues(1, 1, 1),
        emission: vec3.fromValues(1, 1, 1),
      },
    ],
  };
}
it('packs extended records, fields and guides at their real WGSL offsets', () => {
  for (const pixels of [1, 9, 144])
    for (const capacity of [1, 4, 7]) {
      const layout = sampleHistoryLayout(pixels, capacity, true, 3);
      const defs = makeShaderDataDefinitions(
        structs + sampleHistoryTypes(pixels, capacity, true, 3)
      );
      expect(defs.structs.HistorySample.size).toBe(layout.sampleBytes);
      expect(defs.structs.TransportState.size).toBe(272);
      expect(defs.structs.SampleHistory.fields.fields.offset).toBe(
        layout.fieldOffset
      );
      expect(defs.structs.SampleHistory.fields.guides.offset).toBe(
        layout.guideOffset
      );
      expect(defs.structs.SampleHistory.size).toBe(layout.bytes);
    }
});
it('runs all three GPU movement methods with real sample records and resource switching', async () => {
  const canvas = document.createElement('canvas');
  canvas.style.cssText = 'width:32px;height:18px';
  document.body.append(canvas);
  const state = createAppState();
  state.setSettings({
    skybox: SkyboxType.None,
    randomSeed: 9,
    gBuffer: { layers: 1, samples: 4 },
    gi: {
      bouncesDepth: 1,
    },
  });
  const renderer = await createRenderer(canvas, state);
  const errors: string[] = [];
  renderer.debugGPU!.device.addEventListener('uncapturederror', (e) =>
    errors.push(e.error.message)
  );
  try {
    await renderer.loadScene(fixture());
    for (const method of [
      TransportMethod.ScoreMixture,
      TransportMethod.Deterministic,
      TransportMethod.Metropolis,
    ]) {
      state.setSettings({
        gi: { enabled: false },
        transport: { method, verification: 1 },
      });
      for (let i = 0; i < 6; i++) await renderer.renderFrame(performance.now());
      const probe = await renderer.inspectSamples(16, 9);
      const linear = await renderer.captureLinear();
      expect(linear.pixels[(9 * 32 + 16) * 4]).toBeCloseTo(probe.mean[0], 4);
      expect(linear.pixels[(9 * 32 + 16) * 4 + 3]).toBe(4);
      const metrics = await renderer.inspectTransport();
      expect(metrics!.closestQueries).toBeGreaterThan(0);
      expect(metrics!.verifications).toBeGreaterThan(0);
      if (errors.length) throw new Error(errors[0]);
      expect(probe.samples.length).toBe(4);
      for (const s of probe.samples) {
        expect(s.transport).toBeDefined();
        expect(s.transport!.coordinates.every((x) => x >= 0 && x < 1)).toBe(
          true
        );
        expect(s.transport!.generation).toBeGreaterThan(0);
        expect(s.transport!.verified).toBe(true);
        expect(s.transport!.geometricNormal[2]).toBeCloseTo(1);
        expect(s.contribution).toEqual([1, 1, 1]);
        expect(Number.isFinite(s.weight) && s.weight > 0).toBe(true);
      }
      if (method !== TransportMethod.ScoreMixture)
        expect(probe.mean[0]).toBeCloseTo(1, 4);
      // Physical slots may reorder during retention; identity and contents must freeze.
      const canonical = (samples: typeof probe.samples) =>
        samples.toSorted(
          (a, b) => a.birth - b.birth || a.identity - b.identity
        );
      const frozen = canonical(structuredClone(probe.samples));
      state.setSettings({ transport: { paused: true } });
      await renderer.renderFrame(performance.now());
      expect(canonical((await renderer.inspectSamples(16, 9)).samples)).toEqual(
        frozen
      );
      state.setSettings({ transport: { paused: false } });
      state.setSettings({ reprojection: { debug: true } });
      await renderer.renderFrame(performance.now());
      expect(canonical((await renderer.inspectSamples(16, 9)).samples)).toEqual(
        frozen
      );
      expect((await renderer.inspectTransport())!.closestQueries).toBe(0);
      expect((await renderer.inspectTransport())!.shadowQueries).toBe(0);
      state.setSettings({ reprojection: { debug: false } });
      state.setCamera([0.1, 0, 0]);
      await renderer.renderFrame(performance.now());
      expect(
        (await renderer.inspectSamples(16, 9)).samples.length
      ).toBeGreaterThan(0);
    }
    for (const coverage of [
      TransportCoverage.FullScene,
      TransportCoverage.RetainedLayers,
    ]) {
      state.setSettings({
        gi: { enabled: true, coverage, bouncesDepth: 3 },
        transport: {
          method: TransportMethod.Metropolis,
          correctness: TransportCorrectness.Consistency,
          verification: 0.5,
        },
      });
      for (let i = 0; i < 4; i++) await renderer.renderFrame(performance.now());
      expect(
        (await renderer.inspectSamples(16, 9)).samples.every((s) =>
          s.contribution.every(Number.isFinite)
        )
      ).toBe(true);
    }
    state.setSettings({
      gi: { enabled: false },
      transport: { method: TransportMethod.Off },
      gBuffer: { policy: SampleRetention.KeepFirst },
    });
    await renderer.renderFrame(performance.now());
    expect(
      (await renderer.inspectSamples(16, 9)).samples[0].transport
    ).toBeUndefined();
    if (errors.length) throw new Error(errors[0]);
  } finally {
    await renderer.dispose();
    state.disposeState();
    canvas.remove();
  }
}, 120000);
it('matches an explicit diffuse transport-matrix entry when connecting accumulated surface samples', async () => {
  const canvas = document.createElement('canvas');
  canvas.style.cssText = 'width:8px;height:8px';
  document.body.append(canvas);
  const state = createAppState();
  state.setSettings({
    skybox: SkyboxType.None,
    randomSeed: 912,
    gBuffer: { layers: 1, samples: 8 },
    gi: {
      enabled: true,
      coverage: TransportCoverage.RetainedLayers,
      bouncesDepth: 2,
      samplesPerBounce: 8,
    },
    transport: {
      method: TransportMethod.Deterministic,
      verification: 1,
      guideBlend: 0,
    },
  });
  const renderer = await createRenderer(canvas, state);
  const errors: string[] = [];
  renderer.debugGPU!.device.addEventListener('uncapturederror', (e) =>
    errors.push(e.error.message)
  );
  const wall = plane(-2, 1);
  wall.vertices = [
    vec3.fromValues(1, -10, -0.1),
    vec3.fromValues(1, 10, -0.1),
    vec3.fromValues(1, 10, -10),
    vec3.fromValues(1, -10, -10),
  ];
  wall.normals = [vec3.fromValues(-1, 0, 0)];
  wall.faces = [
    [0, 1, 2],
    [0, 2, 3],
  ].map((ids, idx) =>
    createFace({
      idx,
      materialIdx: 1,
      p0: wall.vertices[ids[0]],
      p1: wall.vertices[ids[1]],
      p2: wall.vertices[ids[2]],
      points: ids.map((position) => ({
        position,
        normal: 0,
        texture: 0,
      })) as any,
    })
  );
  wall.bvh = facesBVH(wall.faces, wall.vertices);
  try {
    await renderer.loadScene({
      name: 'Facing visible patches',
      models: [plane(-2), wall],
      materials: [
        {
          name: 'White',
          color: vec3.fromValues(0.8, 0.8, 0.8),
          emission: vec3.create(),
        },
        {
          name: 'Red',
          color: vec3.fromValues(1, 0.02, 0.02),
          emission: vec3.create(),
        },
      ],
      lights: [
        {
          type: 'point',
          color: [1, 1, 1],
          intensity: 20,
          position: [0, 1, 0],
          direction: [0, -1, 0],
        },
      ],
    });
    await renderer.renderFrame(performance.now());
    const frozen = [];
    for (let y = 0; y < 8; y++)
      for (let x = 0; x < 8; x++)
        frozen.push(await renderer.inspectSamples(x, y));
    await renderer.renderFrame(performance.now());
    let compared = 0,
      positive = 0;
    for (const [x, y] of [
      [5, 3],
      [5, 4],
      [4, 3],
      [4, 4],
    ]) {
      const current = await renderer.inspectSamples(x, y);
      for (const sample of current.samples) {
        const u = sample.transport!.coordinates;
        if (u[2] < 0.5 || sample.transport!.guideRevision !== 2) continue;
        const low = [Math.max(0, x - 2), Math.max(0, y - 2)],
          high = [Math.min(8, x + 3), Math.min(8, y + 3)],
          span = [high[0] - low[0], high[1] - low[1]],
          localCount = span[0] * span[1] * 8;
        let slot: number;
        if (u[3] < 0.25) slot = Math.min(511, Math.floor(u[3] * 4 * 512));
        else {
          const index = Math.min(
              localCount - 1,
              Math.floor(((u[3] - 0.25) / 0.75) * localCount)
            ),
            node = Math.floor(index / 8);
          slot =
            (low[0] +
              (node % span[0]) +
              (low[1] + Math.floor(node / span[0])) * 8) *
              8 +
            (index % 8);
        }
        const bucket = Math.floor(slot / 8),
          source = frozen[bucket].samples[slot % 8],
          sx = bucket % 8,
          sy = Math.floor(bucket / 8);
        const probability =
          0.25 / 512 +
          (sx >= low[0] && sx < high[0] && sy >= low[1] && sy < high[1]
            ? 0.75 / localCount
            : 0);
        const delta = source.position.map((v, d) => v - sample.position[d]),
          r2 = delta.reduce((s, v) => s + v * v, 0),
          r = Math.sqrt(r2);
        const cosine =
          r2 < 1e-10
            ? 0
            : Math.max(
                0,
                delta.reduce(
                  (s, v, d) => s + (v / r) * sample.transport!.shadingNormal[d],
                  0
                )
              ) *
              Math.max(
                0,
                delta.reduce(
                  (s, v, d) =>
                    s - (v / r) * source.transport!.geometricNormal[d],
                  0
                )
              );
        const coefficient =
          r2 < 1e-10
            ? 0
            : ((0.8 / Math.PI) *
                cosine *
                (source.transport!.area / frozen[bucket].samples.length)) /
              (r2 * probability);
        const direct = [0, 0, 0];
        for (const s of frozen[bucket].samples)
          s.transport!.direct.forEach(
            (v, d) =>
              (direct[d] += (v * s.weight) / frozen[bucket].samples.length)
          );
        const expected = direct.map((v) => 2 * coefficient * v);
        expected.forEach((v, d) =>
          expect(Math.abs(sample.contribution[d] - v)).toBeLessThan(
            0.001 * Math.max(1, Math.abs(v))
          )
        );
        compared++;
        if (expected[0] > 0.01) positive++;
      }
    }
    expect(compared).toBeGreaterThan(4);
    expect(positive).toBeGreaterThan(0);
    if (errors.length) throw new Error(errors[0]);
  } finally {
    await renderer.dispose();
    state.disposeState();
    canvas.remove();
  }
}, 120000);
it('keeps signed shadow residuals and distinguishes offscreen GI from a layers-only solve', async () => {
  const canvas = document.createElement('canvas');
  canvas.style.cssText = 'width:8px;height:8px';
  document.body.append(canvas);
  const state = createAppState();
  state.setSettings({
    skybox: SkyboxType.None,
    randomSeed: 342,
    gBuffer: { layers: 2, samples: 16 },
    transport: {
      method: TransportMethod.Deterministic,
      verification: 0.25,
      adaptiveVerification: false,
      guideBlend: 0,
    },
    gi: {
      bouncesDepth: 1,
      samplesPerBounce: 16,
    },
  });
  const renderer = await createRenderer(canvas, state);
  const errors: string[] = [];
  renderer.debugGPU!.device.addEventListener('uncapturederror', (e) =>
    errors.push(e.error.message)
  );
  const point = {
    type: 'point' as const,
    color: [1, 1, 1],
    intensity: 20,
    position: [0, 1, 0],
    direction: [0, -1, 0],
  };
  try {
    await renderer.loadScene({
      name: 'Occluded receiver',
      models: [plane(-2), plane(-1, 1)],
      materials: [
        {
          name: 'Receiver',
          color: vec3.fromValues(0.8, 0.8, 0.8),
          emission: vec3.create(),
        },
        {
          name: 'Black blocker',
          color: vec3.create(),
          emission: vec3.create(),
          doubleSided: true,
        },
      ],
      lights: [point],
    });
    await renderer.renderFrame(performance.now());
    if (errors.length) throw new Error(errors[0]);
    const shadow = await renderer.inspectSamples(4, 4, 1);
    expect(shadow.samples.some((s) => s.contribution[0] < 0)).toBe(true);
    expect(
      shadow.samples
        .filter((s) => s.transport!.verified)
        .every((s) => s.transport!.observation[0] === 0)
    ).toBe(true);
    expect(shadow.samples.every((s) => s.transport!.shadingNormal[2] > 0)).toBe(
      true
    );
    state.setSettings({ transport: { adaptiveVerification: true } });
    await renderer.renderFrame(performance.now());
    const verifiedShadow = await renderer.inspectSamples(4, 4, 1);
    expect(
      verifiedShadow.samples
        .filter((s) => s.transport!.generation === 1)
        .every((s) => s.transport!.verificationProbability === 1)
    ).toBe(true);
    expect(
      verifiedShadow.samples.every(
        (s) => s.transport!.verificationProbability >= 0.25
      )
    ).toBe(true);
    expect(verifiedShadow.samples.every((s) => s.contribution[0] === 0)).toBe(
      true
    );
    const bytes = renderer.memoryBytes;
    state.setSettings({
      gBuffer: { layers: 1 },
      gi: { enabled: true, bouncesDepth: 2 },
      transport: { verification: 1 },
    });
    await renderer.loadScene({
      name: 'Offscreen red reflector',
      models: [plane(-2), plane(1, 1, true)],
      materials: [
        {
          name: 'White',
          color: vec3.fromValues(0.8, 0.8, 0.8),
          emission: vec3.create(),
        },
        {
          name: 'Red',
          color: vec3.fromValues(1, 0.02, 0.02),
          emission: vec3.create(),
        },
      ],
      lights: [point],
    });
    await renderer.renderFrame(performance.now());
    const full = await renderer.inspectSamples(4, 4);
    expect(full.mean[0] - full.mean[1]).toBeGreaterThan(0.05);
    state.setSettings({
      gi: { coverage: TransportCoverage.RetainedLayers },
    });
    for (let i = 0; i < 2; i++) await renderer.renderFrame(performance.now());
    const layers = await renderer.inspectSamples(4, 4);
    expect(Math.abs(layers.mean[0] - layers.mean[1])).toBeLessThan(0.001);
    expect(renderer.memoryBytes).toBeLessThan(bytes * 1.5);
    state.setSettings({
      transport: { spatial: false },
      gBuffer: { samples: 1 },
    });
    await renderer.renderFrame(performance.now());
    expect((await renderer.inspectSamples(4, 4)).samples.length).toBe(1);
    state.setSettings({
      gBuffer: { samples: 64 },
      gi: {
        samplesPerBounce: 16,
      },
    });
    for (let i = 0; i < 4; i++) {
      await renderer.renderFrame(performance.now());
    }
    expect((await renderer.inspectSamples(4, 4)).samples.length).toBe(64);
    canvas.style.width = '9px';
    renderer.resize();
    await renderer.renderFrame(performance.now());
    expect(
      (await renderer.inspectSamples(4, 4)).samples.length
    ).toBeGreaterThan(0);
    if (errors.length) throw new Error(errors[0]);
  } finally {
    await renderer.dispose();
    state.disposeState();
    canvas.remove();
  }
}, 120000);
