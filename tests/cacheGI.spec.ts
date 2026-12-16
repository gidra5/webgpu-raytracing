import { expect, it } from 'vitest';
import { quat, vec3 } from 'gl-matrix';
import { createRenderer } from '../src/render';
import {
  cacheRecordWords,
  NormalsType,
  SampleRetention,
  SkyboxType,
} from '../src/store';
import { createTestState } from './support/appState';
import { wall } from './support/secondaryScene';
import { sparseRecordFields } from '../src/sparseHistory';

it.each([
  SampleRetention.KeepFirst,
  SampleRetention.ReplaceOldest,
  SampleRetention.UniformReservoir,
])(
  'admits and evolves offscreen GI nodes under retention %i, then migrates paused nodes',
  async (policy) => {
    const canvas = document.createElement('canvas');
    canvas.style.cssText = 'width:8px;height:8px';
    document.body.append(canvas);
    const state = createTestState();
    state.setSettings({
      skybox: SkyboxType.None,
      normalsType: NormalsType.Flat,
      randomSeed: 42,
      rayBudget: {
        enabled: true,
        unit: 'samples',
        scaling: 'per-pixel',
        perPixel: 1,
      },
      camera: { jitterStrength: 0, near: 0.01, far: 20 },
      gBuffer: {
        layers: 2,
        samples: 2,
        neighborSamples: 1,
        graceSamples: 1,
        policy,
      },
      reprojection: {
        layerResolutionScale: 1,
        secondaryViews: true,
        secondaryPlanes: true,
        secondaryDepthResolution: 16,
      },

      gi: {
        enabled: true,

        bouncesDepth: 1,
      },
      reconstructionOptions: { storeJacobian: false, storeHessian: false },
    });
    // This fixture puts one surface on each side of the camera. The app's
    // Overview preset starts outside both planes, so pin the intended pose.
    state.setCamera([0, 0, 0], [0, 0, 0, 1]);
    const front = wall([
      [-4, -4, -2],
      [4, -4, -2],
      [4, 4, -2],
      [-4, 4, -2],
    ]);
    front.faces.forEach((f) => (f.materialIdx = 0));
    const back = wall([
      [-4, -4, 1],
      [-4, 4, 1],
      [4, 4, 1],
      [4, -4, 1],
    ]);
    back.faces.forEach((f) => (f.materialIdx = 1));
    const renderer = await createRenderer(canvas, state);
    const errors: string[] = [];
    let phase = 'scene load';
    renderer.debugGPU!.device.addEventListener('uncapturederror', (e) => {
      if (!errors.length)
        console.error(
          'First GI validation error during ' + phase,
          e.error.message
        );
      errors.push(phase + ': ' + e.error.message);
    });
    try {
      await renderer.loadScene({
        name: 'GI on both sides of the camera',
        models: [front, back],
        materials: [
          {
            name: 'Receiver',
            color: vec3.fromValues(0.5, 0.5, 0.5),
            emission: vec3.create(),
          },
          {
            name: 'Rear surface',
            color: vec3.fromValues(0.5, 0.5, 0.5),
            emission: vec3.fromValues(1, 2, 3),
          },
        ],
      });
      for (let i = 0; i < 8; i++) {
        phase = 'frame ' + i;
        await renderer.renderFrame(i);
        expect(errors).toEqual([]);
        expect(state.runtime.error).toBe('');
      }
      const poolResource = renderer.memoryReport.resources.find(
        (r) => r.label === 'Stable cache point pool'
      )!;
      expect(poolResource).toBeDefined();
      const poolWords = new Uint32Array(
        await renderer.readBuffer('Stable cache point pool')
      );
      const words = cacheRecordWords(state.store);
      const fields = sparseRecordFields(words);
      const keys = new Set<string>();
      const prior = new Map<string, number[]>();
      let unique = 0;
      for (let point = 0; point < poolWords[0]; point++) {
        const at = 4 + point * words;
        if (
          !poolWords[at + 8] ||
          !(poolWords[4 + poolWords[2] * words + point] & 1)
        )
          continue;
        const key = [
          ...poolWords.slice(at, at + 4),
          poolWords[at + 7],
          ...poolWords.slice(at + fields.direction, at + fields.direction + 4),
          ...poolWords.slice(
            at + fields.direction + 8,
            at + fields.direction + 11
          ),
        ].join('/');
        expect(keys.has(key), 'duplicate physical point ' + key).toBe(false);
        keys.add(key);
        prior.set(key, [
          ...poolWords.slice(at + 4, at + 7),
          ...poolWords.slice(at + fields.direction + 14, at + fields.state),
          poolWords[at + fields.state],
          poolWords[at + fields.state + 1],
        ]);
        unique++;
      }
      expect(unique).toBeGreaterThan(0);
      const workset = renderer.memoryReport.resources.find(
        (r) => r.label === 'Shared cache GI workset'
      );
      expect(workset).toBeUndefined();
      const samples = await renderer.inspectSecondary();
      expect(samples.some((s) => s.view > 0 && s.gi && !s.gi.primary)).toBe(
        true
      );
      expect(samples.some((s) => s.gi && s.gi.updates > 0)).toBe(true);
      expect(samples.every((s) => s.radiance.every(Number.isFinite))).toBe(
        true
      );
      state.setSettings({ gi: { paused: true }, pixelRenderProbability: 0 });
      const frozen = await renderer.inspectSamples(4, 4);
      phase = 'paused frame 10';
      await renderer.renderFrame(10);
      expect(
        (await renderer.inspectSamples(4, 4)).samples.map((s) => s.gi?.updates)
      ).toEqual(frozen.samples.map((s) => s.gi?.updates));
      state.setRuntime('orientation', quat.fromValues(0, 1, 0, 0));
      state.cameraMoved();
      phase = 'paused camera movement frame 11';
      await renderer.renderFrame(11);
      expect(errors).toEqual([]);
      expect(state.runtime.error).toBe('');
      // A 180-degree turn exchanges primary and secondary owners. Compare
      // canonical points across all storage, not the intersection of auxiliary
      // records before/after: those samples may now live in primary cells.
      const pool = renderer.memoryReport.resources.find(
        (r) => r.label === 'Stable cache point pool'
      )!;
      const after = new Uint32Array(await renderer.readBuffer(pool.label));
      const surviving = new Set<string>();
      for (let point = 0; point < after[0]; point++) {
        const at = 4 + point * words;
        if (!(after[4 + after[2] * words + point] & 1)) continue;
        const key = [
          ...after.slice(at, at + 4),
          after[at + 7],
          ...after.slice(at + fields.direction, at + fields.direction + 4),
          ...after.slice(at + fields.direction + 8, at + fields.direction + 11),
        ].join('/');
        expect(
          surviving.has(key),
          'duplicate physical point after turning'
        ).toBe(false);
        surviving.add(key);
        expect(prior.has(key), 'paused movement must not create a point').toBe(
          true
        );
        expect(
          [
            ...after.slice(at + 4, at + 7),
            ...after.slice(at + fields.direction + 14, at + fields.state),
            after[at + fields.state],
            after[at + fields.state + 1],
          ],
          'paused point estimates and update clocks must stay unchanged'
        ).toEqual(prior.get(key));
      }
      expect(surviving.size).toBeGreaterThan(0);
    } finally {
      await renderer.dispose();
      state.disposeState();
      canvas.remove();
    }
  },
  480000
);
