import { sampleKey, stableSample } from './support/sampleKey';
import { expect, it } from 'vitest';
import { vec3, mat4 } from 'gl-matrix';
import { makeShaderDataDefinitions } from 'webgpu-utils';
import { createRenderer } from '../src/render';
import { createTestState as createAppState } from './support/appState';
import type { SceneAsset } from '../src/scene/gltf';
import {
  SkyboxType,
  SampleRetention,
  TransportMethod,
  ProjectionType,
} from '../src/store';
import { createFace } from '../src/scene/geometry';
import { facesBVH } from '../src/bv';
import structs from '../src/shaders/structs';
import {
  sampleHistoryLayout,
  sampleHistoryTypes,
} from '../src/shaders/sampleHistory';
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
it('shares one diffuse node across lens references, averages seeds and advances one counter', async () => {
  const canvas = document.createElement('canvas');
  canvas.style.cssText = 'width:8px;height:8px';
  document.body.append(canvas);
  const state = createAppState();
  state.setSettings({
    randomSeed: 33,
    skybox: SkyboxType.None,
    gBuffer: { layers: 1, samples: 2, policy: SampleRetention.KeepFirst },
    reprojection: { searchRadius: 4 },
    camera: { circleOfConfusion: 1, focusDistance: 4, jitterStrength: 0 },
    gi: {
      enabled: true,
      paused: true,
      bouncesDepth: 1,
      samplesPerBounce: 1,
      cacheSize: 0,
      walkDepth: 1,
    },
  });
  const renderer = await createRenderer(canvas, state),
    errors: string[] = [];
  renderer.debugGPU!.device.addEventListener('uncapturederror', (event) =>
    errors.push(event.error.message)
  );
  try {
    await renderer.loadScene(emitter());
    await renderer.renderFrame(performance.now());
    const layout = sampleHistoryLayout(64, 2, false, 0, { cacheSize: 0 }, true);
    const fields = Object.fromEntries(
      layout.sampleArrays.map((field) => [field.name, field])
    );
    const buffers = [...renderer.debugGPU!.resources].filter(
      (resource): resource is GPUBuffer =>
        'size' in resource && resource.label.startsWith('Sample history ')
    );
    expect(buffers).toHaveLength(2);
    const device = renderer.debugGPU!.device;
    // Two valid lens rays see the exact same point in adjacent pixels. Supply
    // controlled initial observations to test ownership and reduction directly.
    for (const buffer of buffers) {
      device.queue.writeBuffer(
        buffer,
        fields.births.offset,
        new Uint32Array(128)
      );
      const encoder = device.createCommandEncoder();
      encoder.clearBuffer(
        buffer,
        layout.nodeHashOffset,
        layout.nodeHashSlots * 4
      );
      device.queue.submit([encoder.finish()]);
      for (const [x, lane, lens, value] of [
        [3, 0, 0.5, [2, 4, 6]],
        [3, 1, 0.5, [6, 8, 10]],
        [4, 0, -0.5, [10, 12, 14]],
      ] as const) {
        const slot = (x + 4 * 8) * 2 + lane;
        device.queue.writeBuffer(
          buffer,
          fields.births.offset + slot * 4,
          new Uint32Array([1])
        );
        device.queue.writeBuffer(
          buffer,
          fields.surfaces.offset + slot * 8,
          new Uint32Array([0, 0x80000000])
        );
        device.queue.writeBuffer(
          buffer,
          fields.positions.offset + slot * 12,
          new Float32Array([0, 0, -2])
        );
        device.queue.writeBuffer(
          buffer,
          fields.radiance.offset + slot * 12,
          new Float32Array(value)
        );
        device.queue.writeBuffer(
          buffer,
          fields.states.offset + slot * 16,
          new Uint32Array([0, 0, 0, 0])
        );
        device.queue.writeBuffer(
          buffer,
          fields.lenses.offset + slot * 8,
          new Float32Array([lens, 0])
        );
      }
    }
    state.setSettings({ pixelRenderProbability: 0 });
    await renderer.renderFrame(performance.now());
    let a = (await renderer.inspectSamples(3, 4)).samples[0],
      b = (await renderer.inspectSamples(4, 4)).samples[0];
    expect(a.contribution).toEqual([6, 8, 10]);
    expect(b.contribution).toEqual(a.contribution);
    expect(a.gi!.nodeSlot).toBe(b.gi!.nodeSlot);
    expect(a.gi!.updates).toBe(0);
    expect(b.gi!.updates).toBe(0);
    expect(a.lens).toEqual([0.5, 0]);
    expect(b.lens).toEqual([-0.5, 0]);
    expect('identity' in a).toBe(false);
    expect('identity' in b).toBe(false);
    state.setSettings({ pixelRenderProbability: 1, gi: { paused: false } });
    await renderer.renderFrame(performance.now());
    a = (await renderer.inspectSamples(3, 4)).samples.find((s) =>
      s.position.every((v, i) => v === [0, 0, -2][i])
    )!;
    b = (await renderer.inspectSamples(4, 4)).samples.find((s) =>
      s.position.every((v, i) => v === [0, 0, -2][i])
    )!;
    expect(a.contribution).toEqual([1, 2, 3]);
    expect(b.contribution).toEqual(a.contribution);
    expect(a.gi!.updates).toBe(1);
    expect(b.gi!.updates).toBe(1);
    state.setSettings({ pixelRenderProbability: 0 });
    state.setRuntime('position', [0.6, 0, 0]);
    state.cameraMoved();
    await renderer.renderFrame(performance.now());
    const moved = [];
    for (let y = 0; y < 8; y++)
      for (let x = 0; x < 8; x++)
        moved.push(
          ...(await renderer.inspectSamples(x, y)).samples.filter((s) =>
            s.position.every((v, i) => v === [0, 0, -2][i])
          )
        );
    expect(moved).toHaveLength(2);
    expect(new Set(moved.map((s) => s.gi!.nodeSlot)).size).toBe(1);
    expect(
      moved.every(
        (s) =>
          s.gi!.updates === 1 &&
          s.contribution.every((v, i) => v === [1, 2, 3][i])
      )
    ).toBe(true);
    expect(errors).toEqual([]);
  } finally {
    await renderer.dispose();
    state.disposeState();
    canvas.remove();
  }
}, 120000);
it('packs original-path GI records and all staging at the declared GPU offsets', () => {
  for (const pixels of [1, 9, 64])
    for (const capacity of [1, 4, 7])
      for (const cacheSize of [0, 8])
        for (const lens of [false, true])
          for (const reservoir of [false, true]) {
            const options = { cacheSize };
            const layout = sampleHistoryLayout(
              pixels,
              capacity,
              false,
              0,
              options,
              lens,
              reservoir
            );
            const defs = makeShaderDataDefinitions(
              structs +
                sampleHistoryTypes(
                  pixels,
                  capacity,
                  false,
                  0,
                  options,
                  lens,
                  false,
                  reservoir
                )
            );
            expect(defs.structs.HistorySample.size).toBe(lens ? 80 : 64);
            expect(defs.structs.GICandidate.size).toBe(layout.giCandidateBytes);
            const fields = defs.structs.SampleHistory.fields;
            expect(layout.sampleBytes).toBe(
              (lens ? 60 : 52) + (reservoir ? 4 : 0)
            );
            expect(defs.structs.GINeighbor.size).toBe(8);
            for (const field of layout.sampleArrays)
              expect(fields[field.name].offset).toBe(field.offset);
            expect(fields.giAccum.offset).toBe(layout.giAccumOffset);
            expect(fields.nodeHash.offset).toBe(layout.nodeHashOffset);
            expect(fields.giNeighbors.offset).toBe(layout.giNeighborOffset);
            expect(fields.giRemap.offset).toBe(layout.giRemapOffset);
            expect(fields.giCandidates.offset).toBe(layout.giCandidateOffset);
            expect(fields.giMetrics.offset).toBe(layout.giMetricsOffset);
            expect(defs.structs.SampleHistory.size).toBe(layout.bytes);
          }
});
it('reuses exact directional visibility at retained points and invalidates it with lighting', async () => {
  const canvas = document.createElement('canvas');
  canvas.style.cssText = 'width:8px;height:8px';
  document.body.append(canvas);
  const state = createAppState();
  state.setSettings({
    skybox: SkyboxType.Plain,
    environmentIntensity: 0,
    sunIntensity: 1,
    sunDirection: [0, 0, 1],
    gBuffer: { layers: 1, samples: 1, policy: SampleRetention.KeepFirst },
    gi: {
      enabled: true,
      progressive: false,
      bouncesDepth: 1,
      walkDepth: 1,
      cacheSize: 0,
      samplesPerBounce: 1,
    },
  });
  const scene = emitter();
  scene.materials[0].color = vec3.fromValues(0.5, 0.25, 0.125);
  scene.materials[0].emission = vec3.create();
  const renderer = await createRenderer(canvas, state);
  try {
    await renderer.loadScene(scene);
    await renderer.renderFrame(performance.now());
    expect((await renderer.inspectGI())!.shadowQueries).toBeGreaterThan(0);
    await renderer.renderFrame(performance.now());
    const metrics = (await renderer.inspectGI())!;
    expect(metrics.referencePaths).toBe(64);
    expect(metrics.shadowQueries).toBe(0);
    const probe = await renderer.inspectSamples(4, 4);
    expect(probe.samples[0].gi!.primary).toBe(true);
    [0.5, 0.25, 0.125].forEach((expected, c) =>
      expect(probe.mean[c]).toBeCloseTo(expected, 5)
    );
    const revision = state.runtime.historyRevision;
    state.setSettings({ sunDirection: [1, 0, 1] });
    expect(state.runtime.historyRevision).toBeGreaterThan(revision);
    await renderer.renderFrame(performance.now());
    expect((await renderer.inspectGI())!.shadowQueries).toBeGreaterThan(0);
    const changed = await renderer.inspectSamples(4, 4);
    [0.5, 0.25, 0.125].forEach((expected, c) =>
      expect(changed.mean[c]).toBeCloseTo(expected / Math.sqrt(2), 5)
    );
    expect(state.runtime.error).toBe('');
  } finally {
    await renderer.dispose();
    state.disposeState();
    canvas.remove();
  }
}, 120000);
it.each([
  [ProjectionType.Perspective, 0.08],
  [ProjectionType.Orthographic, 0.08],
  [ProjectionType.Fisheye, 0.08],
  [ProjectionType.Panini, 0.08],
  [ProjectionType.Fisheye, 0],
  [ProjectionType.Panini, 0],
])(
  'reprojects retained samples under projection %s, aperture %s without restarting history',
  async (projectionType, aperture) => {
    const canvas = document.createElement('canvas');
    canvas.style.cssText = 'width:8px;height:8px';
    document.body.append(canvas);
    const state = createAppState();
    state.setSettings({
      randomSeed: 891,
      gi: {
        enabled: true,
        bouncesDepth: 1,
        samplesPerBounce: 2,
        walkDepth: 1,
        cacheSize: 0,
      },
      gBuffer: { layers: 1, samples: 2, policy: SampleRetention.KeepFirst },
      camera: {
        projectionType,
        circleOfConfusion: aperture,
        focusDistance: 4,
        fov: Math.PI / 2,
      },
    });
    const renderer = await createRenderer(canvas, state);
    try {
      await renderer.loadScene(emitter());
      for (let i = 0; i < 3; i++) await renderer.renderFrame(performance.now());
      const old = new Map<string, any>();
      for (let y = 0; y < 8; y++)
        for (let x = 0; x < 8; x++)
          for (const s of (await renderer.inspectSamples(x, y)).samples) {
            expect(s.lens?.length).toBe(aperture ? 2 : undefined);
            old.set(sampleKey(s), s);
          }
      expect(old.size).toBe(128);
      state.setSettings({ reprojection: { debug: true } });
      const revision = state.runtime.historyRevision;
      state.setRuntime('position', [0.02, 0, 0]);
      state.cameraMoved();
      await renderer.renderFrame(performance.now());
      let retained = 0;
      for (let y = 0; y < 8; y++)
        for (let x = 0; x < 8; x++)
          for (const s of (await renderer.inspectSamples(x, y)).samples) {
            expect(stableSample(s)).toEqual(
              stableSample(old.get(sampleKey(s)))
            );
            retained++;
            const a = (s.lens ?? [0, 0]).map((v) => v * aperture),
              p = [s.position[0] - 0.02, s.position[1], s.position[2]];
            let uv: number[];
            if (projectionType === ProjectionType.Orthographic)
              uv = [
                (p[0] - a[0] * (1 + p[2] / 4)) / 2,
                (p[1] - a[1] * (1 + p[2] / 4)) / 2,
              ];
            else {
              const f = [
                a[0] + (p[0] - a[0]) * (-4 / p[2]),
                a[1] + (p[1] - a[1]) * (-4 / p[2]),
                -4,
              ];
              if (projectionType === ProjectionType.Perspective)
                uv = [f[0] / 4, f[1] / 4];
              else if (projectionType === ProjectionType.Fisheye) {
                const norm = Math.hypot(...f);
                uv = [
                  Math.asin(f[0] / norm) / (Math.PI / 4),
                  Math.atan2(f[1], -f[2]) / (Math.PI / 4),
                ];
              } else {
                const h = Math.hypot(f[0], f[2]),
                  forward = -f[2] / h,
                  d = state.store.camera.paniniDistance,
                  scale =
                    (Math.PI / 4) *
                    Math.atan2(
                      Math.sin(Math.PI / 4),
                      Math.cos(Math.PI / 4) + d
                    );
                uv = [
                  Math.atan2(f[0] / h, forward + d) / scale,
                  Math.atan(
                    f[1] /
                      h /
                      (forward +
                        d * (1 - state.store.camera.verticalCompression))
                  ) / scale,
                ];
              }
            }
            // Each retained point belongs to its projected destination pixel.
            expect(Math.abs(uv[0] * 4 + 4 - (x + 0.5))).toBeLessThanOrEqual(
              0.50001
            );
            expect(Math.abs(uv[1] * 4 + 4 - (y + 0.5))).toBeLessThanOrEqual(
              0.50001
            );
          }
      expect(retained).toBeGreaterThan(100);
      expect(state.runtime.historyRevision).toBe(revision);
      expect((await renderer.inspectGI())!.historyVisibilityRejected).toBe(0);
    } finally {
      await renderer.dispose();
      state.disposeState();
      canvas.remove();
    }
  },
  120000
);

it('thins pixels without changing skipped GI records, and keeps sampling during camera motion', async () => {
  const canvas = document.createElement('canvas');
  canvas.style.cssText = 'width:16px;height:12px';
  document.body.append(canvas);
  const state = createAppState();
  state.setSettings({
    randomSeed: 891,
    camera: {
      projectionType: ProjectionType.Orthographic,
      orthographicSize: 4,
    },
    gi: {
      enabled: true,
      bouncesDepth: 1,
      samplesPerBounce: 1,
      walkDepth: 1,
      cacheSize: 0,
    },
    gBuffer: { layers: 1, samples: 1, policy: SampleRetention.KeepFirst },
  });
  const renderer = await createRenderer(canvas, state);
  const snapshot = async () => {
    const all = [];
    for (let y = 0; y < 12; y++)
      for (let x = 0; x < 16; x++)
        all.push((await renderer.inspectSamples(x, y)).samples);
    return all;
  };
  try {
    await renderer.loadScene(emitter());
    await renderer.renderFrame(performance.now());
    const before = await snapshot(),
      revision = state.runtime.historyRevision;
    state.setSettings({ pixelRenderProbability: 0 });
    await renderer.renderFrame(performance.now());
    expect(await snapshot()).toEqual(before);
    expect((await renderer.inspectGI())!.referencePaths).toBe(0);
    state.setSettings({ pixelRenderProbability: 0.25 });
    await renderer.renderFrame(performance.now());
    const partial = await snapshot();
    let changed = 0;
    partial.forEach((samples, i) => {
      if (samples[0].gi!.updates !== before[i][0].gi!.updates) {
        changed++;
        expect(samples[0].gi!.updates).toBe(before[i][0].gi!.updates + 1);
      } else expect(samples).toEqual(before[i]);
    });
    expect(changed).toBeGreaterThan(25);
    expect(changed).toBeLessThan(75);
    state.setSettings({ pixelRenderProbability: 0 });
    const point = await renderer.inspectSamples(8, 6);
    state.setRuntime('position', [0.25, 0, 0]);
    state.cameraMoved();
    await renderer.renderFrame(performance.now());
    expect(
      (await renderer.inspectSamples(7, 6)).samples.map(stableSample)
    ).toEqual(point.samples.map(stableSample));
    expect((await renderer.inspectGI())!.referencePaths).toBe(0);
    state.setSettings({ pixelRenderProbability: 1 });
    state.setRuntime('position', [2, 0, 0]);
    state.cameraMoved();
    await renderer.renderFrame(performance.now());
    const metrics = (await renderer.inspectGI())!;
    expect(metrics.referencePaths).toBeGreaterThan(0);
    expect(metrics.historyFreshPrimary).toBeGreaterThan(0);
    expect(state.runtime.historyRevision).toBe(revision);
  } finally {
    await renderer.dispose();
    state.disposeState();
    canvas.remove();
  }
}, 120000);
it('uses original-path GI independently, preserves local emission, pauses and returns to baseline', async () => {
  const canvas = document.createElement('canvas');
  canvas.style.cssText = 'width:8px;height:8px';
  document.body.append(canvas);
  const state = createAppState();
  state.setSettings({
    skybox: SkyboxType.None,
    randomSeed: 42,
    gBuffer: { layers: 1, samples: 2, policy: SampleRetention.KeepFirst },
    gi: { enabled: true, bouncesDepth: 2 },
  });
  const renderer = await createRenderer(canvas, state);
  const errors: string[] = [];
  renderer.debugGPU!.device.addEventListener('uncapturederror', (e) =>
    errors.push(e.error.message)
  );
  try {
    await renderer.loadScene(emitter());
    for (let i = 0; i < 5; i++) await renderer.renderFrame(performance.now());
    if (errors.length) throw new Error(errors.join('\n'));
    expect(state.store.transport.method).toBe(TransportMethod.Off);
    expect(await renderer.inspectTransport()).toBeNull();
    const metrics = await renderer.inspectGI();
    expect(metrics!.referencePaths).toBeGreaterThan(0);
    const probe = await renderer.inspectSamples(4, 4);
    expect(probe.samples.length).toBe(2);
    expect(
      probe.samples.every(
        (s) => s.transport === undefined && s.gi !== undefined
      )
    ).toBe(true);
    expect(probe.samples.some((s) => s.gi!.updates > 0)).toBe(true);
    probe.samples.forEach((s) =>
      s.contribution.forEach((x, i) => expect(x).toBeCloseTo(i + 1, 5))
    );
    const frozen = structuredClone(probe.samples);
    state.setSettings({ gi: { paused: true } });
    await renderer.renderFrame(performance.now());
    expect((await renderer.inspectSamples(4, 4)).samples).toEqual(frozen);
    expect((await renderer.inspectGI())!.referencePaths).toBe(0);
    state.setSettings({ gi: { enabled: false } });
    await renderer.renderFrame(performance.now());
    expect(await renderer.inspectGI()).toBeNull();
    expect(
      (await renderer.inspectSamples(4, 4)).samples.every(
        (s) => s.gi === undefined
      )
    ).toBe(true);
    if (errors.length) throw new Error(errors.join('\n'));
  } finally {
    await renderer.dispose();
    state.disposeState();
    canvas.remove();
  }
}, 120000);
it('connects visible samples, reuses neighbor checks and retains counters across camera movement', async () => {
  const canvas = document.createElement('canvas');
  canvas.style.cssText = 'width:8px;height:8px';
  document.body.append(canvas);
  const state = createAppState();
  state.setSettings({
    skybox: SkyboxType.None,
    randomSeed: 712,
    gBuffer: { layers: 1, samples: 2, policy: SampleRetention.KeepFirst },
    gi: {
      enabled: true,
      progressive: false,
      layerProbability: 1,
      walkDepth: 4,
      cacheSize: 4,
      referencesPerPath: 4,
      bouncesDepth: 2,
      samplesPerBounce: 2,
    },
  });
  const renderer = await createRenderer(canvas, state);
  const errors: string[] = [];
  renderer.debugGPU!.device.addEventListener('uncapturederror', (e) =>
    errors.push(e.error.message)
  );
  try {
    await renderer.loadScene(corner());
    let pairs = 0,
      hits = 0,
      discovered = 0;
    for (let frame = 0; frame < 12; frame++) {
      await renderer.renderFrame(performance.now());
      const m = (await renderer.inspectGI())!;
      pairs += m.pairUpdates;
      hits += m.cacheHits;
      discovered += m.discoveredNeighbors;
      // Two primary samples fill every bucket in frame zero. Candidates queued
      // during that preparation are rejected once on the next frame; later
      // references and pair updates must not queue doomed candidates again.
      if (frame > 0) {
        expect(m.admittedHits).toBe(0);
        if (frame > 1) expect(m.droppedHits).toBe(0);
      }
    }
    if (errors.length) throw new Error(errors.join('\n'));
    expect(pairs).toBeGreaterThan(0);
    expect(discovered).toBeGreaterThan(0);
    expect(hits).toBeGreaterThan(0);
    const revision = state.runtime.historyRevision;
    state.setSettings({ gi: { walkDepth: 1 } });
    for (let frame = 0; frame < 2; frame++)
      await renderer.renderFrame(performance.now());
    expect((await renderer.inspectGI())!.cacheHits).toBe(0);
    expect((await renderer.inspectGI())!.referencePaths).toBeGreaterThan(0);
    state.setSettings({ gi: { walkDepth: 4 } });
    await renderer.renderFrame(performance.now());
    const resumed = (await renderer.inspectGI())!;
    // Edges were not maintained during one-node updates. Discover them again
    // instead of following stale slot mappings, without clearing radiance.
    expect(resumed.cacheHits).toBe(0);
    expect(resumed.discoveredNeighbors).toBeGreaterThan(0);
    expect(state.runtime.historyRevision).toBe(revision);
    const before = await renderer.inspectSamples(4, 4);
    expect(
      before.samples.every((s) => s.contribution.every(Number.isFinite))
    ).toBe(true);
    state.setRuntime('position', [0.01, 0, 0]);
    state.cameraMoved();
    await renderer.renderFrame(performance.now());
    const after = await renderer.inspectSamples(4, 4);
    expect(after.samples.some((s) => s.gi!.updates > 1)).toBe(true);
    expect(
      after.samples.some((s) =>
        before.samples.some(
          (old) =>
            old.birth === s.birth &&
            sampleKey(old) === sampleKey(s) &&
            old.position.every((v, i) => v === s.position[i])
        )
      )
    ).toBe(true);
    state.setSettings({
      gBuffer: { policy: SampleRetention.ReplaceOldest },
      gi: { paused: false },
    });
    await renderer.renderFrame(performance.now());
    const replaced = await renderer.inspectSamples(4, 4);
    expect(replaced.samples.some((s) => s.gi!.updates <= 1)).toBe(true);
    canvas.style.width = '9px';
    renderer.resize();
    await renderer.renderFrame(performance.now());
    expect(
      (await renderer.inspectSamples(4, 4)).samples.length
    ).toBeGreaterThan(0);
    if (errors.length) throw new Error(errors.join('\n'));
  } finally {
    await renderer.dispose();
    state.disposeState();
    canvas.remove();
  }
}, 120000);
it('batches original GI tiles and covers partial tiles without changing reconstruction', async () => {
  const canvas = document.createElement('canvas');
  canvas.style.cssText = 'width:129px;height:67px';
  document.body.append(canvas);
  const state = createAppState();
  state.setSettings({
    skybox: SkyboxType.None,
    randomSeed: 42,
    gBuffer: { layers: 1, samples: 2, policy: SampleRetention.KeepFirst },
    gi: {
      enabled: true,
      cacheSize: 0,
      walkDepth: 1,
      bouncesDepth: 1,
      samplesPerBounce: 2,
    },
  });
  const renderer = await createRenderer(canvas, state);
  const queue = renderer.debugGPU!.device.queue;
  const originalSubmit = queue.submit;
  let submissions = 0;
  queue.submit = function (buffers) {
    submissions++;
    return originalSubmit.call(this, buffers);
  };
  try {
    await renderer.loadScene(emitter());
    for (let frame = 0; frame < 3; frame++) {
      submissions = 0;
      await renderer.renderFrame(performance.now());
      // Partial 128px tiles share one submission; dispatch order supplies GPU
      // dependencies without intermediate CPU/GPU round trips.
      expect(submissions).toBe(1);
      const image = await renderer.captureLinear();
      expect([image.width, image.height]).toEqual([129, 67]);
      for (let pixel = 0; pixel < image.width * image.height; pixel++) {
        for (let c = 0; c < 3; c++)
          expect(image.pixels[pixel * 4 + c]).toBeCloseTo(c + 1, 5);
        expect(image.pixels[pixel * 4 + 3]).toBe(2);
      }
    }
  } finally {
    queue.submit = originalSubmit;
    await renderer.dispose();
    state.disposeState();
    canvas.remove();
  }
}, 120000);
it('bounds city ray batches without a CPU wait for every tile', async () => {
  const canvas = document.createElement('canvas');
  canvas.style.cssText = 'width:65px;height:35px';
  document.body.append(canvas);
  const state = createAppState();
  state.setSettings({
    skybox: SkyboxType.Plain,
    environmentIntensity: 0,
    sunIntensity: 1,
    sunDirection: [0, 0, 1],
    gBuffer: { layers: 1, samples: 2, policy: SampleRetention.KeepFirst },
    gi: {
      enabled: true,
      progressive: false,
      cacheSize: 0,
      walkDepth: 1,
      bouncesDepth: 1,
      samplesPerBounce: 1,
    },
  });
  const base = emitter(),
    mesh = base.models[0],
    originalFaces = mesh.faces;
  mesh.faces = Array.from({ length: 2000 }, (_, idx) => ({
    ...originalFaces[idx % 2],
    idx,
  }));
  mesh.bvh = facesBVH(mesh.faces, mesh.vertices);
  base.materials[0].color = vec3.fromValues(0.5, 0.25, 0.125);
  base.materials[0].emission = vec3.create();
  // A shared mesh keeps the fixture small while exercising the real city bound:
  // over 500k instanced triangles and over 256 instances. Extras are out of view.
  base.models = Array.from({ length: 257 }, (_, index) => ({
    ...mesh,
    source: mesh,
    matrix: mat4.fromTranslation(
      mat4.create(),
      index ? [20 + index * 30, 0, 10] : [0, 0, 0]
    ),
  }));
  const renderer = await createRenderer(canvas, state),
    queue = renderer.debugGPU!.device.queue;
  const originalSubmit = queue.submit.bind(queue);
  let submissions = 0;
  queue.submit = (buffers) => {
    submissions++;
    originalSubmit(buffers);
  };
  try {
    await renderer.loadScene(base);
    for (let frame = 0; frame < 3; frame++) {
      submissions = 0;
      await renderer.renderFrame(performance.now());
      expect(submissions).toBeLessThanOrEqual(5);
      const image = await renderer.captureLinear();
      for (let pixel = 0; pixel < image.width * image.height; pixel++)
        [0.5, 0.25, 0.125].forEach((value, c) =>
          expect(image.pixels[pixel * 4 + c]).toBeCloseTo(value, 5)
        );
    }
    expect(state.runtime.error).toBe('');
  } finally {
    queue.submit = originalSubmit;
    await renderer.dispose();
    state.disposeState();
    canvas.remove();
  }
}, 120000);

it.each([SampleRetention.KeepFirst, SampleRetention.ReplaceOldest])(
  'admits intermediate hits under policy %s without treating them as primary pixel samples',
  async (policy) => {
    const canvas = document.createElement('canvas');
    canvas.style.cssText = 'width:8px;height:8px';
    document.body.append(canvas);
    const state = createAppState();
    state.setSettings({
      skybox: SkyboxType.None,
      randomSeed: 319,
      gBuffer: { layers: 1, samples: 4, policy },
      gi: {
        enabled: true,
        progressive: false,
        cacheSize: 2,
        walkDepth: 3,
        bouncesDepth: 3,
      },
    });
    const renderer = await createRenderer(canvas, state);
    try {
      await renderer.loadScene(corner());
      let admitted = 0;
      for (let frame = 0; frame < 4; frame++) {
        await renderer.renderFrame(performance.now());
        admitted += (await renderer.inspectGI())!.admittedHits;
      }
      expect(admitted).toBeGreaterThan(0);
      const image = await renderer.captureLinear();
      let found = false;
      for (let y = 0; y < 8 && !found; y++)
        for (let x = 0; x < 8 && !found; x++) {
          const probe = await renderer.inspectSamples(x, y);
          const olderSecondary = probe.samples.filter(
            (s) => !s.gi!.primary && s.birth < state.runtime.counter
          );
          if (!olderSecondary.length) continue;
          found = true;
          expect(olderSecondary.every((s) => s.gi!.lastUpdate > 0)).toBe(true);
          const primary = probe.samples.filter((s) => s.gi!.primary);
          expect(primary.length).toBeGreaterThan(0);
          expect(image.pixels[(y * 8 + x) * 4 + 3]).toBe(primary.length);
          for (let c = 0; c < 3; c++)
            expect(image.pixels[(y * 8 + x) * 4 + c]).toBeCloseTo(
              probe.mean[c],
              4
            );
          expect(
            probe.samples.every(
              (s) =>
                s.position.every(Number.isFinite) &&
                s.contribution.every(Number.isFinite)
            )
          ).toBe(true);
        }
      expect(found).toBe(true);
    } finally {
      await renderer.dispose();
      state.disposeState();
      canvas.remove();
    }
  },
  120000
);
it('propagates indirect lighting across frames at one bounce and preserves the independent-path alternative', async () => {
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
    gBuffer: { layers: 1, samples: 1, policy: SampleRetention.KeepFirst },
    gi: {
      enabled: true,
      progressive: false,
      cacheSize: 0,
      walkDepth: 1,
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
    const baseline = await renderer.inspectSamples(4, 8);
    expect(baseline.samples[0].objectIdx).toBe(0);
    expect(baseline.mean).toEqual([0, 0, 0]);
    expect((await renderer.inspectGI())!.radianceCacheHits).toBe(0);
    const oldRevision = state.runtime.historyRevision;
    state.setSettings({ gi: { progressive: true } });
    expect(state.runtime.counter).toBe(0);
    expect(state.runtime.historyRevision).toBeGreaterThan(oldRevision);
    let cacheHits = 0;
    for (let frame = 0; frame < 160; frame++) {
      await renderer.renderFrame(performance.now());
      if (frame % 16 === 0)
        cacheHits += (await renderer.inspectGI())!.radianceCacheHits;
    }
    const front = await renderer.inspectSamples(4, 8);
    const side = await renderer.inspectSamples(14, 8);
    expect(cacheHits).toBeGreaterThan(0);
    expect(front.mean[0]).toBeGreaterThan(0.01);
    expect(front.mean[0]).toBeGreaterThan(front.mean[1] * 2);
    expect(side.samples[0].objectIdx).toBe(1);
    expect(side.mean[0]).toBeGreaterThan(0.805);
    state.setSettings({ gi: { paused: true } });
    await renderer.renderFrame(performance.now());
    expect((await renderer.inspectSamples(4, 8)).samples).toEqual(
      front.samples
    );
    expect((await renderer.inspectGI())!.radianceCacheHits).toBe(0);
    state.setSettings({ gi: { progressive: false, paused: false } });
    await renderer.renderFrame(performance.now());
    expect((await renderer.inspectSamples(4, 8)).mean).toEqual([0, 0, 0]);
    expect(errors).toEqual([]);
  } finally {
    await renderer.dispose();
    state.disposeState();
    canvas.remove();
  }
}, 120000);
it('keeps progressive radiance finite and nonnegative during long sparse walks after convergence', async () => {
  const canvas = document.createElement('canvas');
  canvas.style.cssText = 'width:12px;height:12px';
  document.body.append(canvas);
  const state = createAppState();
  state.setSettings({
    skybox: SkyboxType.None,
    randomSeed: 893,
    gBuffer: { layers: 1, samples: 1, policy: SampleRetention.KeepFirst },
    gi: {
      enabled: true,
      progressive: true,
      walkDepth: 1,
      layerProbability: 1,
      cacheSize: 8,
      referencesPerPath: 1,
      gain: 1,
      offset: 1,
      exponent: 0.51,
      bouncesDepth: 1,
    },
  });
  const renderer = await createRenderer(canvas, state);
  let pairs = 0,
    hits = 0;
  try {
    await renderer.loadScene(corner());
    for (let frame = 0; frame < 8; frame++)
      await renderer.renderFrame(performance.now());
    state.setSettings({ gi: { walkDepth: 16 } });
    for (let frame = 0; frame < 64; frame++) {
      await renderer.renderFrame(performance.now());
      const metrics = (await renderer.inspectGI())!;
      pairs += metrics.contributingPaths;
      hits += metrics.radianceCacheHits;
      expect(metrics.invalidUpdates).toBe(0);
      expect(metrics.negativeRadiance).toBe(0);
      if (frame % 8 === 0) {
        const image = await renderer.captureLinear();
        for (let pixel = 0; pixel < image.width * image.height; pixel++)
          for (let c = 0; c < 3; c++) {
            const value = image.pixels[pixel * 4 + c];
            expect(Number.isFinite(value) && value >= -1e-6).toBe(true);
          }
      }
    }
    expect(pairs).toBeGreaterThan(0);
    expect(hits).toBeGreaterThan(0);
    state.setSettings({ gi: { paused: true } });
    await renderer.renderFrame(performance.now());
    const frozen = (await renderer.inspectGI())!;
    expect(frozen.inViewCacheMisses).toBe(0);
    expect(frozen.offscreenCacheMisses).toBe(0);
    expect(frozen.referencePaths).toBe(0);
  } finally {
    await renderer.dispose();
    state.disposeState();
    canvas.remove();
  }
}, 120000);
it('fills the moving frame while preserving gathered GI records and learning counts', async () => {
  const canvas = document.createElement('canvas');
  canvas.style.cssText = 'width:16px;height:12px';
  document.body.append(canvas);
  const state = createAppState();
  state.setSettings({
    skybox: SkyboxType.None,
    randomSeed: 71,
    gBuffer: { layers: 1, samples: 4, policy: SampleRetention.KeepFirst },
    gi: {
      enabled: true,
      progressive: true,
      walkDepth: 1,
      cacheSize: 0,
      bouncesDepth: 1,
      samplesPerBounce: 4,
    },
    camera: {
      projectionType: ProjectionType.Orthographic,
      orthographicSize: 4,
    },
  });
  const renderer = await createRenderer(canvas, state);
  try {
    await renderer.loadScene(emitter());
    for (let frame = 0; frame < 5; frame++)
      await renderer.renderFrame(performance.now());
    const before = await renderer.inspectSamples(8, 6);
    state.setSettings({ reprojection: { debug: true } });
    const revision = state.runtime.historyRevision;
    state.setRuntime('position', [0.25, 0, 0]);
    state.cameraMoved();
    await renderer.renderFrame(performance.now());
    expect(state.runtime.historyRevision).toBe(revision);
    const after = await renderer.inspectSamples(7, 6);
    expect(after.samples.map(stableSample)).toEqual(
      before.samples.map(stableSample)
    );
    const metrics = (await renderer.inspectGI())!;
    expect(metrics.historyVisibilityRejected).toBe(0);
    expect(metrics.historyRetained).toBe(15 * 12 * 4);
    expect(metrics.historyRetained + metrics.historyRetentionRejected).toBe(
      metrics.historyProjected
    );
    expect(metrics.historyFreshPrimary).toBe(0);
    state.setRuntime('position', [0, 0, 0]);
    state.cameraMoved();
    await renderer.renderFrame(performance.now());
    expect(
      (await renderer.inspectSamples(8, 6)).samples.map(stableSample)
    ).toEqual(before.samples.map(stableSample));
    expect(state.runtime.historyRevision).toBe(revision);
    // Fractional motion can merge populations under the per-pixel cap, but it
    // must never spread one retained point into neighboring destination pixels.
    state.setRuntime('position', [0.125, 0, 0]);
    state.cameraMoved();
    await renderer.renderFrame(performance.now());
    const compressed = (await renderer.inspectGI())!;
    expect(compressed.historyVisibilityRejected).toBe(0);
    expect(
      (await renderer.inspectSamples(8, 6)).samples.length
    ).toBeGreaterThan(0);
    expect(
      compressed.historyRetained + compressed.historyRetentionRejected
    ).toBe(compressed.historyProjected);
    expect(state.runtime.historyRevision).toBe(revision);
  } finally {
    await renderer.dispose();
    state.disposeState();
    canvas.remove();
  }
}, 120000);
it('supports retained capacities 1 and 64 on the original GI route', async () => {
  const canvas = document.createElement('canvas');
  canvas.style.cssText = 'width:8px;height:8px';
  document.body.append(canvas);
  const state = createAppState();
  state.setSettings({
    skybox: SkyboxType.None,
    gBuffer: { layers: 1, samples: 1, policy: SampleRetention.KeepFirst },
    gi: {
      enabled: true,
      cacheSize: 0,
      walkDepth: 1,
      bouncesDepth: 1,
      samplesPerBounce: 16,
    },
  });
  const renderer = await createRenderer(canvas, state);
  try {
    await renderer.loadScene(emitter());
    await renderer.renderFrame(performance.now());
    expect((await renderer.inspectSamples(4, 4)).samples.length).toBe(1);
    state.setSettings({ gBuffer: { samples: 64 } });
    for (let i = 0; i < 4; i++) await renderer.renderFrame(performance.now());
    const probe = await renderer.inspectSamples(4, 4);
    expect(probe.samples.length).toBe(64);
    expect(
      probe.samples.every((s) => s.transport === undefined && s.gi!.primary)
    ).toBe(true);
    probe.mean.forEach((v, i) => expect(v).toBeCloseTo(i + 1, 5));
  } finally {
    await renderer.dispose();
    state.disposeState();
    canvas.remove();
  }
}, 120000);
it('observes retained roots at their own depth layer in perspective and orthographic views', async () => {
  const scene = emitter(),
    back = emitter().models[0];
  back.faces = back.faces.map((face) => ({ ...face, materialIdx: 1 }));
  scene.models.push({
    ...back,
    matrix: mat4.fromTranslation(mat4.create(), [0, 0, -1]),
  } as typeof back);
  scene.materials.push({
    name: 'Back emission',
    color: vec3.create(),
    emission: vec3.fromValues(4, 5, 6),
  });
  const canvas = document.createElement('canvas');
  canvas.style.cssText = 'width:8px;height:8px';
  document.body.append(canvas);
  const state = createAppState();
  state.setSettings({
    skybox: SkyboxType.None,
    gBuffer: { layers: 2, samples: 1, policy: SampleRetention.KeepFirst },
    gi: { enabled: true, walkDepth: 1, cacheSize: 0, bouncesDepth: 2 },
  });
  const renderer = await createRenderer(canvas, state);
  try {
    await renderer.loadScene(scene);
    for (const projectionType of [
      ProjectionType.Perspective,
      ProjectionType.Orthographic,
    ]) {
      state.setSettings({
        camera: {
          projectionType,
        },
      });
      for (let frame = 0; frame < 3; frame++)
        await renderer.renderFrame(performance.now());
      for (const layer of [0, 1]) {
        const probe = await renderer.inspectSamples(4, 4, layer);
        expect(probe.samples[0].objectIdx).toBe(layer);
        expect(probe.samples[0].gi!.updates).toBeGreaterThan(0);
        probe.mean.forEach((value, c) =>
          expect(value).toBeCloseTo(layer * 3 + c + 1, 5)
        );
      }
    }
  } finally {
    await renderer.dispose();
    state.disposeState();
    canvas.remove();
  }
}, 120000);
