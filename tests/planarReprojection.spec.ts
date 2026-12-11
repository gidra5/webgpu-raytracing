import { expect, it } from 'vitest';
import { vec3 } from 'gl-matrix';
import { createRenderer } from '../src/render';
import { createTestState } from './support/appState';
import { wall } from './support/secondaryScene';
import {
  cacheRecordWords,
  SampleRetention,
  ShadingModel,
  SkyboxType,
} from '../src/store';
import { sparseRecordFields } from '../src/sparseHistory';

it.each(['mirror', 'glass', 'occluded mirror'])(
  'moves retained planar %s paths with sampling paused',
  async (kind) => {
    const glass = kind === 'glass';
    const occluded = kind === 'occluded mirror';
    const canvas = document.createElement('canvas');
    canvas.style.cssText = 'width:4px;height:4px';
    document.body.append(canvas);
    const state = createTestState();
    state.setSettings({
      randomSeed: 42,
      shadingModel: ShadingModel.MetallicRoughness,
      directionalSamples: true,
      skybox: SkyboxType.None,
      sunIntensity: 0,
      environmentIntensity: 0,
      camera: { jitterStrength: 0 },
      gi: { enabled: false, bouncesDepth: 3 },
      gBuffer: {
        layers: 1,
        samples: 1,
        neighborSamples: 1,
        graceSamples: 1,
        policy: SampleRetention.KeepFirst,
      },
      rayBudget: { enabled: true, scaling: 'per-pixel', perPixel: 4 },
      reprojection: {
        pathReprojection: true,
        secondaryPlanes: true,
        secondaryViews: true,
        secondaryDepthResolution: 8,
      },
      reconstructionOptions: {
        storeJacobian: false,
        storeHessian: false,
        cacheFill: false,
        uvGradientFill: false,
        fillHoles: false,
        emaEnabled: false,
      },
    });
    const mirror = wall([
      [-20, -20, 0],
      [20, -20, 0],
      [20, 20, 0],
      [-20, 20, 0],
    ]);
    mirror.normals = [vec3.fromValues(0, 0, 1)];
    mirror.faces.forEach((f) => (f.materialIdx = 0));
    const exit = wall([
      [-20, 20, -1],
      [20, 20, -1],
      [20, -20, -1],
      [-20, -20, -1],
    ]);
    exit.normals = [vec3.fromValues(0, 0, -1)];
    exit.faces.forEach((f) => (f.materialIdx = 0));
    const emitter = glass
      ? wall([
          [-20, -20, -3],
          [20, -20, -3],
          [20, 20, -3],
          [-20, 20, -3],
        ])
      : wall([
          [-20, 20, 5],
          [20, 20, 5],
          [20, -20, 5],
          [-20, -20, 5],
        ]);
    emitter.normals = [vec3.fromValues(0, 0, glass ? 1 : -1)];
    emitter.faces.forEach((f) => (f.materialIdx = 1));
    const blocker = wall([
      [0.05, -20, 1],
      [1, -20, 1],
      [1, 20, 1],
      [0.05, 20, 1],
    ]);
    blocker.normals = [vec3.fromValues(0, 0, 1)];
    blocker.faces.forEach((f) => (f.materialIdx = 2));
    const r = await createRenderer(canvas, state),
      errors: string[] = [];
    r.debugGPU!.device.addEventListener('uncapturederror', (e) =>
      errors.push(e.error.message)
    );
    const words = cacheRecordWords(state.store),
      f = sparseRecordFields(words);
    async function points() {
      const raw = new Uint32Array(
        await r.readBuffer('Stable cache point pool')
      );
      const floats = new Float32Array(raw.buffer);
      const records = [];
      for (let p = 0; p < Math.min(raw[0], raw[2]); p++) {
        const at = 4 + p * words;
        if (
          !(raw[4 + raw[2] * words + p] & 1) ||
          !(raw[at + f.optical] & 0x80000000) ||
          (raw[at + 7] & 0x7fffffff) !== 0 ||
          (glass && raw[at + f.optical + 3] !== 2) ||
          (raw[at + f.optical + 3 + 59] & 0x7fffffff) !== (glass ? 2 : 1) ||
          raw[at + f.optical + 3 + 60] !== 1
        )
          continue;
        records.push({
          id: p,
          birth: raw[at + 8],
          face: raw[at + 3],
          position: Array.from(floats.slice(at, at + 3)),
          outgoing: Array.from(
            floats.slice(at + f.direction + 8, at + f.direction + 11)
          ),
          tail: Array.from(
            floats.slice(at + f.optical + 3 + 55, at + f.optical + 3 + 58)
          ),
          mass: raw[at + f.connection + 16],
          radiance: Array.from(floats.slice(at + 4, at + 7)),
          prefix: Array.from(
            floats.slice(at + f.connection + 6, at + f.connection + 9)
          ),
        });
      }
      if (records.length === 0)
        console.info('empty planar cache', kind, {
          high: raw[0],
          capacity: raw[2],
          fields: f,
          first: Array.from(raw.slice(4, 4 + words)),
          error: state.runtime.error,
        });
      return records;
    }
    try {
      await r.loadScene({
        name: 'Planar ' + kind + ' transport',
        models: glass
          ? [mirror, exit, emitter]
          : occluded
            ? [mirror, emitter, blocker]
            : [mirror, emitter],
        materials: [
          {
            name: 'Mirror',
            color: vec3.fromValues(0.9, 0.8, 0.7),
            emission: vec3.create(),
            metallic: glass ? 0 : 1,
            transmission: glass ? 1 : 0,
            ior: 1.5,
            doubleSided: glass,
            roughness: 0,
          },
          {
            name: 'Light',
            color: vec3.create(),
            emission: vec3.fromValues(1, 2, 3),
          },
          {
            name: 'Blocker',
            color: vec3.create(),
            emission: vec3.create(),
            doubleSided: true,
          },
        ],
      });
      state.setCamera([0, 0, 3]);
      for (let frame = 0; frame < 6; frame++) await r.renderFrame(frame);
      const before = await points();
      expect(before.length).toBeGreaterThan(2);
      // Choose a translation that drives a known previously clear ray into
      // the blocker, independently of stochastic cache population.
      const originalAtBlocker =
        before[0].position[0] + (before[0].tail[0] - before[0].position[0]) / 5;
      const cameraX = occluded ? 2 * (0.525 - originalAtBlocker) : 2;
      state.setSettings({ rayBudget: { perPixel: 0 } });
      state.setRuntime('position', [cameraX, 0, 3]);
      state.cameraMoved();
      await r.renderFrame(6);
      const after = await points();
      const afterRaw = occluded
        ? new Uint32Array(await r.readBuffer('Stable cache point pool'))
        : undefined;
      let transported = 0,
        rejected = 0;
      for (const old of before) {
        const next = after.find((p) => p.id === old.id);
        let expected = [old.position[0] + (cameraX * 5) / 8, old.position[1]];
        if (glass) {
          const dx = 2 - old.tail[0],
            dy = -old.tail[1],
            horizontal = Math.hypot(dx, dy);
          let lo = 0,
            hi = Math.max(1, horizontal);
          for (let i = 0; i < 60; i++) {
            const t = (lo + hi) / 2;
            if (5 * t + t / Math.sqrt(2.25 + 1.25 * t * t) < horizontal) lo = t;
            else hi = t;
          }
          const t = (lo + hi) / 2;
          expected = [
            2 - (3 * t * dx) / horizontal,
            (-3 * t * dy) / horizontal,
          ];
        }
        if (occluded) {
          const atBlocker = expected[0] + (old.tail[0] - expected[0]) / 5;
          if (atBlocker > 0.05 + 1e-4 && atBlocker < 1 - 1e-4) {
            rejected++;
            expect(
              next,
              'a newly occluded path must not survive as a valid planar sample'
            ).toBeUndefined();
            expect(
              afterRaw![4 + old.id * words + f.optical],
              'rejected paths must lose their local fallback model too'
            ).toBe(0);
            continue;
          }
        }
        if (!next) continue;
        if (Math.abs(next.position[0] - expected[0]) < 2e-4) {
          transported++;
          expect(next.position[1]).toBeCloseTo(expected[1], 4);
          expect(next.birth).toBe(old.birth);
          expect(next.mass).toBe(old.mass);
          expect(next.tail).toEqual(old.tail);
          if (!glass) expect(next.radiance).toEqual(old.radiance);
          for (let c = 0; c < 3; c++)
            expect(next.radiance[c] / next.prefix[c]).toBeCloseTo(
              old.radiance[c] / old.prefix[c],
              4
            );
          const direction = vec3.normalize(
            vec3.create(),
            vec3.fromValues(cameraX - next.position[0], -next.position[1], 3)
          );
          for (let c = 0; c < 3; c++)
            expect(next.outgoing[c]).toBeCloseTo(direction[c], 5);
        }
      }
      console.info('Retained planar transport', {
        kind,
        eligible: before.length,
        transported,
        rejected,
      });
      if (occluded) expect(rejected).toBeGreaterThan(0);
      else expect(transported).toBeGreaterThan(glass ? 0 : 2);
      const image = (await r.captureLinear()).pixels;
      let lit = 0;
      for (let p = 0; p < image.length; p += 4) {
        if (image[p + 3] === 0) continue;
        lit++;
        if (!glass && !occluded)
          for (let c = 0; c < 3; c++)
            expect(image[p + c]).toBeCloseTo([0.9, 1.6, 2.1][c], 3);
      }
      // With sampling paused, the blocker can reject every on-screen old
      // mirror path while surviving paths leave the viewport. An empty image
      // is valid here; unobstructed cases above require surviving coverage.
      if (!occluded) expect(lit).toBeGreaterThan(0);
      expect(state.runtime.error).toBe('');
      expect(errors).toEqual([]);
    } finally {
      await r.dispose();
      state.disposeState();
      canvas.remove();
    }
  },
  480000
);
