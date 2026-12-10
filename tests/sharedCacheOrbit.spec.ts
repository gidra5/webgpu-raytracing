import { expect, it, vi } from 'vitest';
import { mat4, quat, vec3 } from 'gl-matrix';
import { createRenderer } from '../src/render';
import {
  cacheRecordWords,
  NormalsType,
  SampleRetention,
  SkyboxType,
} from '../src/store';
import { sparseRecordFields } from '../src/sparseHistory';
import { createTestState } from './support/appState';
import { cube } from './support/secondaryScene';

type Renderer = Awaited<ReturnType<typeof createRenderer>>;
type Point = { rgb: number[]; updates: number; lastUpdate: number };

/** Read physical points, not cache-cell references, so duplicate ownership or
 * accidentally creating replacement points cannot hide behind inspection. */
async function inventory(renderer: Renderer, recordWords: number) {
  const resource = renderer.memoryReport.resources.find(
    (r) => r.label === 'Stable cache point pool'
  );
  expect(resource, 'the fixture must run the shared ray cache').toBeDefined();
  const words = new Uint32Array(
      await renderer.readBuffer('Stable cache point pool', 0, resource!.bytes)
    ),
    floats = new Float32Array(words.buffer),
    fields = sparseRecordFields(recordWords),
    capacity = words[2],
    points = new Map<string, Point>();
  expect(words[0]).toBeLessThanOrEqual(capacity);
  expect(words[3], 'point-pool allocation overflow').toBe(0);
  for (let point = 0; point < words[0]; point++) {
    if (words[4 + capacity * recordWords + point] === 0) continue;
    const at = 4 + point * recordWords;
    expect(words[at + 8], 'a live point must have a birth').toBeGreaterThan(0);
    expect(words[at + 7]).not.toBe(0xffffffff);
    // Exact cache matching treats signed zero as the same position.
    const position = [0, 1, 2].map((c) =>
      floats[at + c] === 0 ? 0 : words[at + c]
    );
    const key = [...position, words[at + 3], words[at + 7]].join('/');
    expect(points.has(key), 'duplicate physical point ' + key).toBe(false);
    for (let c = 0; c < 3; c++)
      expect(Number.isFinite(floats[at + 4 + c])).toBe(true);
    points.set(key, {
      rgb: Array.from(words.slice(at + 4, at + 7)),
      updates: words[at + fields.state],
      lastUpdate: words[at + fields.state + 1],
    });
  }
  return points;
}

async function coveredPixels(renderer: Renderer) {
  const frame = await renderer.captureLinear();
  expect([frame.width, frame.height]).toEqual([32, 32]);
  const pixels = new Set<number>();
  let observations = 0;
  for (let p = 0; p < frame.width * frame.height; p++) {
    const count = frame.pixels[p * 4 + 3];
    expect(Number.isFinite(count)).toBe(true);
    if (count > 0) {
      pixels.add(p);
      observations += count;
      expect(Array.from(frame.pixels.slice(p * 4, p * 4 + 3))).toEqual([
        1, 2, 3,
      ]);
    }
  }
  return { pixels, observations };
}

async function orbit(
  primaryHome: boolean,
  anchorScores: boolean,
  policy = SampleRetention.KeepFirst
) {
  const canvas = document.createElement('canvas');
  canvas.style.cssText = 'width:32px;height:32px';
  document.body.append(canvas);
  const state = createTestState();
  state.setSettings({
    resolutionScale: 1,
    randomSeed: 42,
    skybox: SkyboxType.None,
    normalsType: NormalsType.Flat,
    camera: { near: 0.01, far: 50, jitterStrength: 0 },
    gBuffer: {
      layers: 4,
      samples: 1,
      neighborSamples: 1,
      graceSamples: 1,
      policy,
    },
    reprojection: {
      layerResolutionScale: 1,
      enabled: true,
      secondaryPlanes: true,
      secondaryViews: true,
      secondaryDepthResolution: 128,
      cellFootprint: 1.5,
    },
    multiview: {
      linearRange: 1,
    },
    rayBudget: { enabled: true, scaling: 'per-pixel', perPixel: 1 },
    gi: { enabled: true, paused: false, bouncesDepth: 1, warmStart: false },
    reconstructionOptions: { fillHoles: false, emaEnabled: false },
    bloom: { enabled: false },
    motionBlur: { enabled: false },
  });
  const renderer = await createRenderer(canvas, state),
    device = renderer.debugGPU!.device,
    sources = new WeakMap<GPUShaderModule, string>(),
    overrides = new Set<string>(),
    compiled = new Set<string>(),
    errors: string[] = [];
  device.addEventListener('uncapturederror', (event) =>
    errors.push(event.error.message)
  );
  const nativeModule = device.createShaderModule.bind(device),
    nativeAsync = device.createComputePipelineAsync.bind(device),
    nativeSync = device.createComputePipeline.bind(device);
  const moduleSpy = vi
    .spyOn(device, 'createShaderModule')
    .mockImplementation((descriptor) => {
      const module = nativeModule(descriptor);
      sources.set(module, descriptor.code);
      return module;
    });
  const configure = (descriptor: GPUComputePipelineDescriptor) => {
    const entry = descriptor.compute.entryPoint ?? 'main';
    compiled.add(entry);
    if (
      (entry === 'rescueSelectOwners' || entry === 'rescueSelectFresh') &&
      /\boverride\s+cachePrimaryHome\b/.test(
        sources.get(descriptor.compute.module) ?? ''
      )
    ) {
      overrides.add(entry);
      return {
        ...descriptor,
        compute: {
          ...descriptor.compute,
          constants: {
            ...descriptor.compute.constants,
            cachePrimaryHome: Number(primaryHome),
            cacheAnchorScores: Number(anchorScores),
          },
        },
      };
    }
    return descriptor;
  };
  const asyncSpy = vi
      .spyOn(device, 'createComputePipelineAsync')
      .mockImplementation((descriptor) => nativeAsync(configure(descriptor))),
    syncSpy = vi
      .spyOn(device, 'createComputePipeline')
      .mockImplementation((descriptor) => nativeSync(configure(descriptor)));
  const pose = (angle: number, initial = false) => {
    const position = vec3.fromValues(
        5 * Math.sin(angle),
        1.4,
        5 * Math.cos(angle)
      ),
      world = mat4.targetTo(mat4.create(), position, [0, 0, 0], [0, 1, 0]),
      orientation = mat4.getRotation(quat.create(), world);
    if (initial) state.setCamera(Array.from(position), Array.from(orientation));
    else {
      state.setRuntime('position', position);
      state.setRuntime('orientation', orientation);
      state.cameraMoved();
    }
  };
  try {
    await renderer.loadScene({
      name: 'Shared-cache frozen cube orbit',
      models: [cube()],
      materials: [
        {
          name: 'Constant emitter',
          color: vec3.create(),
          emission: vec3.fromValues(1, 2, 3),
        },
      ],
    });
    pose(0.5, true);
    await renderer.renderFrame(0);
    expect(overrides).toEqual(
      new Set(['rescueSelectOwners', 'rescueSelectFresh'])
    );
    expect(compiled.has('rescueGatherOffers')).toBe(true);
    expect(compiled.has('rescueGatherCells')).toBe(false);
    const recordWords = cacheRecordWords(state.store),
      initial = await inventory(renderer, recordWords),
      initialCoverage = await coveredPixels(renderer);
    // At this distance the cube covers only a small part of the 32² view.
    // Cold 1 rpp, zero jitter and black diffuse color produce exactly one
    // retained primary point per covered pixel, with no secondary endpoints.
    expect(initial.size).toBeGreaterThan(32);
    expect(initialCoverage.pixels.size).toBe(initial.size);
    expect(initialCoverage.observations).toBe(initial.size);
    for (const point of initial.values()) {
      expect(point.updates).toBeGreaterThan(0);
      expect(point.lastUpdate).toBeGreaterThan(0);
    }
    // Camera-only frames must preserve surviving estimates and their clocks.
    // Finite cell/layer capacities may still discard points during the orbit.
    state.setSettings({ rayBudget: { perPixel: 0 }, gi: { paused: true } });
    const checkpoints: { step: number; retained: number }[] = [];
    let final = initial;
    for (let step = 1; step <= 64; step++) {
      pose(step === 64 ? 0.5 : 0.5 + (step * Math.PI) / 32);
      await renderer.renderFrame(step);
      expect(state.runtime.error).toBe('');
      if (step === 1 || step % 16 === 0) {
        final = await inventory(renderer, recordWords);
        expect(final.size).toBeGreaterThan(0);
        expect(final.size).toBeLessThanOrEqual(initial.size);
        for (const [key, point] of final) {
          expect(initial.has(key), 'new point during zero-budget orbit').toBe(
            true
          );
          expect(
            point,
            'retained radiance/GI counters changed: ' + key
          ).toEqual(initial.get(key));
        }
        checkpoints.push({ step, retained: final.size });
      }
    }
    const finalCoverage = await coveredPixels(renderer),
      returnedCoverage = [...initialCoverage.pixels].filter((p) =>
        finalCoverage.pixels.has(p)
      ).length;
    expect(returnedCoverage).toBeGreaterThan(0);
    expect(finalCoverage.observations).toBeLessThanOrEqual(final.size);
    expect(errors).toEqual([]);
    return {
      keys: [...initial.keys()].sort(),
      initial: initial.size,
      retained: final.size,
      initialCoverage: initialCoverage.pixels.size,
      returnedCoverage,
      observations: finalCoverage.observations,
      checkpoints,
    };
  } finally {
    await renderer.dispose();
    asyncSpy.mockRestore();
    syncSpy.mockRestore();
    moduleSpy.mockRestore();
    state.disposeState();
    canvas.remove();
  }
}

it('preserves shared GI point identity and estimates through a frozen orbit with both owner preferences', async () => {
  const originalURL = location.href,
    url = new URL(originalURL);
  for (const key of [
    'rescueOwners',
    'rescuePresentation',
    'rescueDiagnostics',
    'rescueRetentionDiagnostics',
  ])
    url.searchParams.delete(key);
  history.replaceState(null, '', url);
  try {
    const scored = await orbit(false, true),
      home = await orbit(true, true),
      cheap = await orbit(true, false);
    expect(
      home.keys,
      'A/B starts with identical physical observations'
    ).toEqual(scored.keys);
    expect(cheap.keys, 'score A/B starts with identical observations').toEqual(
      home.keys
    );
    const report = {
      scored: { ...scored, keys: undefined },
      home: { ...home, keys: undefined },
      cheap: { ...cheap, keys: undefined },
      retainedDelta: home.retained - scored.retained,
      returnedCoverageDelta: home.returnedCoverage - scored.returnedCoverage,
      cheapRetainedDelta: cheap.retained - home.retained,
      cheapReturnedCoverageDelta:
        cheap.returnedCoverage - home.returnedCoverage,
    };
    console.log('Shared-cache primary-home orbit A/B', report);
    expect(
      home.retained,
      'home preference retains the reference observations'
    ).toBeGreaterThanOrEqual(scored.retained);
    expect(
      home.returnedCoverage,
      'home preference preserves return coverage'
    ).toBeGreaterThanOrEqual(scored.returnedCoverage);
    expect(
      cheap.retained,
      'cheap scoring retains the reference observations'
    ).toBeGreaterThanOrEqual(home.retained);
    expect(
      cheap.returnedCoverage,
      'cheap scoring preserves return coverage'
    ).toBeGreaterThanOrEqual(home.returnedCoverage);
  } finally {
    history.replaceState(null, '', originalURL);
  }
}, 300000);

it.each([SampleRetention.ReplaceOldest, SampleRetention.UniformReservoir])(
  'uses indexed offers and preserves shared GI points through a frozen orbit (policy %s)',
  async (policy) => {
    const original = location.href,
      url = new URL(original);
    for (const key of [
      'rescueOwners',
      'rescuePresentation',
      'rescueDiagnostics',
      'rescueRetentionDiagnostics',
    ])
      url.searchParams.delete(key);
    history.replaceState(null, '', url);
    try {
      const result = await orbit(true, false, policy);
      console.log('Shared-cache policy orbit', {
        ...result,
        keys: undefined,
        policy,
      });
      expect(result.retained).toBeGreaterThan(0);
      expect(result.returnedCoverage).toBeGreaterThan(0);
    } finally {
      history.replaceState(null, '', original);
    }
  },
  180000
);
