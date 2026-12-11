import { it, expect } from 'vitest';
import { vec3 } from 'gl-matrix';
import { createRenderer } from '../src/render';
import { sparseRecordFields } from '../src/sparseHistory';
import { createTestState } from './support/appState';
import { wall } from './support/secondaryScene';
import {
  cacheRecordWords,
  MeshLightSampling,
  ShadingModel,
  SkyboxType,
  SampleRetention,
} from '../src/store';

it.each([false, true])(
  'transmits through both glass interfaces and preserves emitter hits (directional cache: %s)',
  async (cache) => {
    const canvas = document.createElement('canvas');
    canvas.style.cssText = 'width:8px;height:8px';
    document.body.append(canvas);
    const state = createTestState();
    state.setSettings({
      shadingModel: ShadingModel.MetallicRoughness,
      directionalSamples: cache,
      meshLightSampling: cache
        ? MeshLightSampling.AreaBRDFMixture
        : MeshLightSampling.Area,
      skybox: SkyboxType.None,
      sunIntensity: 0,
      environmentIntensity: 0,
      randomSeed: 42,
      gi: { enabled: false, bouncesDepth: cache ? 4 : 8, samplesPerBounce: 16 },
      rayBudget: { enabled: cache, scaling: 'per-pixel', perPixel: 4 },
      reprojection: {
        // Exact-view baseline: optical reuse has its own moving-camera regression.
        pathReprojection: false,
        secondaryPlanes: true,
        secondaryViews: true,
        secondaryDepthResolution: 8,
      },
      camera: { jitterStrength: 0 },
      gBuffer: {
        samples: cache ? 2 : 64,
        layers: cache ? 3 : 1,
        policy: cache
          ? SampleRetention.ReplaceOldest
          : SampleRetention.KeepFirst,
      },
      reconstructionOptions: {
        emaEnabled: false,
        fillHoles: false,
        storeJacobian: false,
        storeHessian: false,
      },
    });
    const renderer = await createRenderer(canvas, state),
      errors: string[] = [];
    renderer.debugGPU!.device.addEventListener('uncapturederror', (event) =>
      errors.push(event.error.message)
    );
    function plane(z: number, front: boolean, material: number) {
      const points = [
        [-20, -20, z],
        [20, -20, z],
        [20, 20, z],
        [-20, 20, z],
      ];
      if (!front) points.reverse();
      const model = wall(points);
      model.normals = [vec3.fromValues(0, 0, front ? 1 : -1)];
      for (const face of model.faces) face.materialIdx = material;
      return model;
    }
    const white = vec3.fromValues(1, 1, 1),
      black = vec3.create();
    try {
      for (const kind of cache
        ? ['glass', 'mirror', 'glossy']
        : ['glass', 'mirror']) {
        const mirror = kind !== 'glass';
        state.setSettings({
          reconstructionOptions: { cacheFill: false, stochasticGather: false },
        });
        state.setRuntime('position', [0, 0, 0]);
        state.cameraMoved();
        await renderer.loadScene({
          name: mirror ? 'Mirror emitter' : 'Glass slab',
          models: mirror
            ? [plane(-2, true, 0), plane(1, false, 1)]
            : [plane(-2, true, 0), plane(-2.2, false, 0), plane(-3, true, 1)],
          materials: [
            {
              name: mirror ? 'Mirror' : 'Glass',
              color: white,
              emission: black,
              metallic: mirror ? 1 : 0,
              roughness: kind === 'glossy' ? 0.18 : 0,
              transmission: mirror ? 0 : 1,
              ior: 1.5,
              doubleSided: !mirror,
            },
            { name: 'Emitter', color: black, emission: white },
          ],
        });
        let glossyMean = 0,
          glossyFrames = 0;
        for (
          let frame = 0;
          frame < (kind === 'glossy' ? 20 : cache ? 12 : 4);
          frame++
        ) {
          await renderer.renderFrame(frame);
          // Two retained proposals per pixel give a noisy single-frame GGX
          // estimate. Check energy across eight independent refreshes.
          if (kind === 'glossy' && frame >= 12) {
            const f = (await renderer.captureLinear()).pixels;
            for (let p = 0; p < f.length; p += 4)
              glossyMean += f[p] / (f.length / 4);
            glossyFrames++;
          }
        }
        const image = (await renderer.captureLinear()).pixels;
        let mean = 0;
        for (let p = 0; p < image.length; p += 4) {
          expect(image[p + 3]).toBeGreaterThan(0);
          expect(Number.isFinite(image[p])).toBe(true);
          mean += image[p];
          expect(image[p + 1]).toBeCloseTo(image[p], 5);
          expect(image[p + 2]).toBeCloseTo(image[p], 5);
        }
        mean /= image.length / 4;
        if (glossyFrames) mean = glossyMean / glossyFrames;
        console.info('Specular cache energy', {
          cache,
          kind,
          mean,
          histogram: Array.from(image)
            .filter((_, i) => i % 4 === 0)
            .reduce(
              (a, x) => {
                const k =
                  x < 0.01
                    ? 'black'
                    : x < 0.5
                      ? 'low'
                      : x < 0.99
                        ? 'partial'
                        : x < 1.01
                          ? 'unit'
                          : 'bright';
                a[k] = (a[k] ?? 0) + 1;
                return a;
              },
              {} as Record<string, number>
            ),
        });
        if (kind === 'mirror') expect(mean).toBeCloseTo(1, 4);
        else {
          expect(mean, kind).toBeGreaterThan(
            cache && kind === 'glass' ? 0.8 : 0.7
          );
          expect(mean).toBeLessThanOrEqual(kind === 'glossy' ? 1.2 : 1.01);
        }
        if (cache) {
          expect(state.store.gi.enabled).toBe(false);
          const words = cacheRecordWords(state.store),
            fields = sparseRecordFields(words);
          expect(fields.physical).toBe(true);
          const pool = new Uint32Array(
            await renderer.readBuffer('Stable cache point pool')
          );
          const floats = new Float32Array(pool.buffer);
          let events = 0,
            transmitted = 0;
          for (let p = 0; p < Math.min(pool[0], pool[2]); p++) {
            if (!(pool[4 + pool[2] * words + p] & 1)) continue;
            const at = 4 + p * words;
            if (pool[at + 8] === 0) continue;
            if (floats[at + fields.direction + 3] < 0) {
              events++;
              if (floats[at + fields.direction + 2] < 0) transmitted++;
            }
          }
          if (kind === 'glass') {
            expect(events).toBeGreaterThan(0);
            expect(transmitted).toBeGreaterThan(0);
          }
          if (kind === 'mirror') expect(events).toBeGreaterThan(0);
          const before = state.runtime.counter;
          state.setSettings({ rayBudget: { perPixel: 0 } });
          await renderer.renderFrame(18);
          const frozen = (await renderer.captureLinear()).pixels;
          let frozenCount = 0,
            frozenSum = 0;
          for (let p = 0; p < frozen.length; p += 4) {
            if (frozen[p + 3] > 0) {
              frozenCount++;
              frozenSum += frozen[p];
            }
          }
          expect(frozenCount).toBeGreaterThan(32);
          expect(frozenSum / frozenCount).toBeGreaterThan(0.5);
          if (kind === 'mirror')
            expect(frozenSum / frozenCount).toBeCloseTo(1, 4);
          state.setRuntime('position', [0.1, 0, 0]);
          state.cameraMoved();
          await renderer.renderFrame(19);
          if (kind === 'mirror') {
            const stale = (await renderer.captureLinear()).pixels;
            expect(
              Array.from(stale)
                .filter((_, i) => i % 4 === 3)
                .every((v) => v === 0)
            ).toBe(true);
          }
          state.setSettings({
            rayBudget: { perPixel: 4 },
            reconstructionOptions: {
              cacheFill: true,
              stochasticGather: true,
              gatherStopProbability: 0.75,
            },
          });
          for (let frame = 0; frame < 8; frame++)
            await renderer.renderFrame(20 + frame);
          const moved = (await renderer.captureLinear()).pixels;
          let visible = 0,
            energy = 0;
          for (let p = 0; p < moved.length; p += 4) {
            if (moved[p + 3] > 0) {
              visible++;
              energy += moved[p];
            }
          }
          expect(visible).toBeGreaterThan(32);
          expect(energy / visible).toBeGreaterThan(0.5);
          expect(state.runtime.counter).toBeGreaterThan(before);
        }
        expect(errors).toEqual([]);
        expect(state.runtime.error).toBe('');
      }
    } finally {
      await renderer.dispose();
      state.disposeState();
      canvas.remove();
    }
  },
  240000
);
