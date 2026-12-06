import { expect, it } from 'vitest';
import { mat4, quat, vec3 } from 'gl-matrix';
import { createRenderer } from '../src/render';
import { createTestState } from './support/appState';
import { cube, wall } from './support/secondaryScene';
import {
  ProjectionType,
  ReconstructionFilter,
  SampleRetention,
  viewportSampleCapacity,
  SamplingMethod,
} from '../src/store';
import { sampleHistoryLayout } from '../src/shaders/sampleHistory';
import {
  sparseHistoryAddress,
  sparseHistoryLayoutFromHeader,
} from '../src/sparseHistory';

it.each([
  { layers: 4, grace: 1 },
  { layers: 8, grace: 1 },
  { layers: 4, grace: 2 },
  { layers: 4, grace: 2, fullTurn: true },
  { layers: 4, grace: 2, fullTurn: true, steps: 360 },
])(
  'rescues a cube in a corner through a grazing-angle orbit with $layers layers, grace $grace, full turn $fullTurn, steps $steps, and no reconstruction or new sampling',
  async ({ layers, grace, fullTurn = false, steps = 32 }) => {
    const nominal = fullTurn ? 2 : 1;
    const runs: {
      enabled: boolean;
      initial: number;
      retained: number;
      secondary: number;
      frames: number[];
    }[] = [];
    for (const enabled of fullTurn ? [true] : [false, true]) {
      const canvas = document.createElement('canvas');
      canvas.style.cssText = fullTurn
        ? 'width:80px;height:80px'
        : 'width:32px;height:32px';
      document.body.append(canvas);
      const state = createTestState();
      state.setSettings({
        randomSeed: 42,
        ...(fullTurn ? { sampling: { method: SamplingMethod.FAST } } : {}),
        resolutionScale: fullTurn ? 0.4 : 1,
        multiview: {
          reprojectionCapacityScale:
            !fullTurn && enabled && grace === 2 ? 1 : grace,
          linearRange: fullTurn ? 1 : 4,
        },
        reprojection: {
          secondaryPlanes: enabled,
          secondaryDepthResolution: fullTurn ? 1024 : 128,
          cellFootprint: 1.5,
        },
        camera: {
          projectionType: ProjectionType.Perspective,
          fov: Math.PI / 3,
          jitterStrength: fullTurn ? 1 : 0,
          near: 0.01,
          far: fullTurn ? 1000 : 20,
        },
        gBuffer: {
          layers,
          samples: nominal,
          neighborSamples: nominal,
          graceSamples: nominal * (grace - 1),
          policy: SampleRetention.KeepFirst,
        },
        gi: { enabled: false, bouncesDepth: 1, samplesPerBounce: nominal },
        reconstruction: ReconstructionFilter.None,
        reconstructionOptions: { emaEnabled: false, fillHoles: false },
        bloom: { enabled: false },
        motionBlur: { enabled: false },
      });
      const renderer = await createRenderer(canvas, state);
      const validationErrors: string[] = [];
      renderer.debugGPU!.device.addEventListener('uncapturederror', (event) => {
        validationErrors.push(event.error.message);
      });
      const pose = (angle: number, initial = false) => {
        const position = vec3.fromValues(
            5 * Math.sin(angle),
            1.4,
            5 * Math.cos(angle)
          ),
          world = mat4.targetTo(mat4.create(), position, [0, 0, 0], [0, 1, 0]);
        const q = mat4.getRotation(quat.create(), world);
        if (initial) state.setCamera(Array.from(position), Array.from(q));
        else {
          state.setRuntime('position', position);
          state.setRuntime('orientation', q);
          state.cameraMoved();
        }
      };
      let frames = 0;
      let secondaryFrame = -1;
      let cachedSecondary: Awaited<
        ReturnType<typeof renderer.inspectSecondary>
      > = [];
      const secondarySamples = async () => {
        if (secondaryFrame !== frames) {
          cachedSecondary = await renderer.inspectSecondary();
          secondaryFrame = frames;
        }
        return cachedSecondary;
      };
      const radianceByKey = new Map<string, number[]>();
      const frame = async () => {
        await renderer.renderFrame(performance.now());
        frames++;
        expect(validationErrors).toEqual([]);
        expect(state.runtime.error).toBe('');
      };
      const keys = async () => {
        const data = await renderer.readBuffer(
            'Sample history ' + ((frames - 1) % 2)
          ),
          u = new Uint32Array(data),
          f = new Float32Array(data),
          layout = sampleHistoryLayout(
            32 * 32 * layers,
            viewportSampleCapacity(state.store)
          ),
          field = Object.fromEntries(
            layout.sampleArrays.map((a) => [a.name, a.offset / 4])
          );
        const result = new Set<string>();
        let references = 0;
        const sparse = sparseHistoryLayoutFromHeader(u);
        for (let i = 0; i < layout.slots; i++) {
          const at = sparse ? sparseHistoryAddress(sparse, u, i) : -1;
          const birth = sparse ? (at < 0 ? 0 : u[at + 8]) : u[field.births + i];
          if (!birth) continue;
          const face = sparse ? u[at + 3] : u[field.surfaces + i * 2];
          const object = sparse ? u[at + 7] : u[field.surfaces + i * 2 + 1];
          if (!fullTurn && (object & 0x7fffffff) !== 0) continue;
          const pos = sparse ? at : field.positions + i * 3;
          const key = JSON.stringify([
            f[pos],
            f[pos + 1],
            f[pos + 2],
            face,
            object,
            birth,
          ]);
          result.add(key);
          references++;
          if (fullTurn) {
            const colorAt = sparse ? at + 4 : field.radiance + i * 3;
            const color = Array.from(f.subarray(colorAt, colorAt + 3));
            if (radianceByKey.has(key))
              expect(color).toEqual(radianceByKey.get(key));
            else radianceByKey.set(key, color);
          }
        }
        const primaryDuplicates = references - result.size;
        for (const r of await secondarySamples())
          if (fullTurn || r.object === 0) {
            references++;
            const key = JSON.stringify([
              ...r.position,
              r.face,
              (r.object | (r.side << 31)) >>> 0,
              r.birth,
            ]);
            if (fullTurn) {
              if (radianceByKey.has(key))
                expect(r.radiance).toEqual(radianceByKey.get(key));
              else {
                expect(frames).toBe(1);
                radianceByKey.set(key, r.radiance);
              }
            }
            result.add(
              JSON.stringify([
                ...r.position,
                r.face,
                (r.object | (r.side << 31)) >>> 0,
                r.birth,
              ])
            );
          }
        if (fullTurn) {
          if (references !== result.size)
            console.log(
              'Duplicate ownership',
              JSON.stringify({
                primaryDuplicates,
                secondaryDuplicates:
                  references - result.size - primaryDuplicates,
              })
            );
          expect(references).toBe(result.size);
        }
        return result;
      };
      try {
        await renderer.loadScene({
          name: 'Grazing cube',
          models: [
            cube(),
            wall([
              [-4, -1.2, -4],
              [4, -1.2, -4],
              [4, -1.2, 4],
              [-4, -1.2, 4],
            ]),
            wall([
              [-4, -1.2, -2],
              [-4, 4, -2],
              [4, 4, -2],
              [4, -1.2, -2],
            ]),
            wall([
              [-2, -1.2, -4],
              [-2, -1.2, 4],
              [-2, 4, 4],
              [-2, 4, -4],
            ]),
          ],
          materials: [
            {
              name: 'Green cube',
              color: vec3.create(),
              emission: vec3.fromValues(0, 1, 0),
              doubleSided: true,
            },
            {
              name: 'Red',
              color: vec3.create(),
              emission: vec3.fromValues(1, 0, 0),
              doubleSided: true,
            },
          ],
        });
        pose(0.5, true);
        await frame();
        const initial = await keys();
        const initialImages = fullTurn
          ? await Promise.all(
              Array.from({ length: layers }, (_, layer) =>
                renderer.captureLinear(layer)
              )
            )
          : [];
        expect(initial.size).toBeGreaterThan(100);
        state.setSettings({ pixelRenderProbability: 0 });
        const counts: number[] = [];
        let rescued = 0;
        let multipleContributors = false;
        let largestBucket = 0;
        let checkedLegacyControl = false,
          discarded = 0;
        for (const angle of fullTurn
          ? Array.from({ length: steps }, (_, i) =>
              i === steps - 1 ? 0.5 : 0.5 + ((i + 1) * Math.PI * 2) / steps
            )
          : [0.8, 1.2, 1.5, 1.56, 1.6, 1.9, 1.5, 1.2, 0.8, 0.5]) {
          pose(angle);
          await frame();
          const kept = await keys();
          if (fullTurn) {
            expect([...kept].every((k) => initial.has(k))).toBe(true);
            const metrics = await renderer.inspectSecondaryMetrics();
            discarded += metrics!.dropped;
            expect(kept.size + discarded).toBe(initial.size);
            expect(metrics?.retained).toBe((await secondarySamples()).length);
          }
          if (
            !fullTurn &&
            enabled &&
            grace === 2 &&
            !checkedLegacyControl &&
            angle === 1.2
          ) {
            const counter = state.runtime.counter;
            expect((await secondarySamples()).length).toBeGreaterThan(0);
            state.setSettings({ multiview: { reprojectionCapacityScale: 2 } });
            expect(state.runtime.counter).toBe(counter);
            await frame();
            expect(await keys()).toEqual(kept);
            checkedLegacyControl = true;
          }
          rescued = Math.max(rescued, (await secondarySamples()).length);
          counts.push([...initial].filter((k) => kept.has(k)).length);
          const buckets = new Map<string, number>();
          for (const r of await secondarySamples()) {
            const key = [r.plane, r.layer, r.x, r.y].join(':');
            buckets.set(key, (buckets.get(key) ?? 0) + 1);
          }
          for (const count of buckets.values()) {
            expect(count).toBeLessThanOrEqual(
              viewportSampleCapacity(state.store)
            );
            largestBucket = Math.max(largestBucket, count);
          }
          if (angle === 1.56) {
            const image = await renderer.captureLinear();
            expect(Array.from(image.pixels).every(Number.isFinite)).toBe(true);
            multipleContributors = image.pixels.some(
              (v, i) =>
                i % 4 === 3 &&
                v > 1 &&
                image.pixels[i - 2] > 0 &&
                image.pixels[i - 3] === 0
            );
            // The green cube covers these pixels completely. Red deeper walls
            // must never contribute to its visible layer, including from rescue.
            for (let y = 15; y <= 17; y++)
              for (let x = 15; x <= 17; x++) {
                const at = (x + y * 32) * 4,
                  weight = image.pixels[at + 3];
                expect(image.pixels[at]).toBe(0);
                expect(image.pixels[at + 1]).toBeCloseTo(weight, 5);
              }
            // Stopping must not repeatedly evict points from unchanged rescue
            // buckets. New lighting remains disabled throughout this check.
            const stationary = await keys();
            await frame();
            await frame();
            expect(await keys()).toEqual(stationary);
          }
        }
        const final = await keys(),
          secondary = await secondarySamples();
        if (fullTurn) {
          const recovered = await Promise.all(
            Array.from({ length: layers }, (_, layer) =>
              renderer.captureLinear(layer)
            )
          );
          const visible = (images: typeof recovered) =>
            images.reduce(
              (sum, image) =>
                sum +
                image.pixels.reduce((n, v, i) => n + (i % 4 === 3 ? v : 0), 0),
              0
            );
          console.log(
            'Full orbit visible observations',
            JSON.stringify({
              initial: visible(initialImages),
              recovered: visible(recovered),
            })
          );
          expect(visible(recovered)).toBeLessThanOrEqual(
            visible(initialImages)
          );
        }
        runs.push({
          enabled,
          initial: initial.size,
          retained: [...initial].filter((k) => final.has(k)).length,
          secondary: secondary.length,
          frames: counts,
        });
        const image = await renderer.captureLinear();
        expect(Array.from(image.pixels).every(Number.isFinite)).toBe(true);
        if (enabled) {
          expect(rescued).toBeGreaterThan(0);
          if (!fullTurn) expect(multipleContributors).toBe(true);
          expect(secondary.every((r) => r.birth === 1)).toBe(true);
          if (grace === 2) expect(largestBucket).toBeGreaterThan(1);
          expect(
            renderer.memoryReport.resources.some(
              (r) => r.category === 'multiview'
            )
          ).toBe(true);
          if (layers === 4 && !fullTurn) {
            state.setSettings({ reprojection: { secondaryPlanes: false } });
            await frame();
            expect(
              renderer.memoryReport.resources.filter(
                (r) => r.category === 'multiview'
              )
            ).toHaveLength(0);
            canvas.style.width = '24px';
            canvas.style.height = '28px';
            renderer.resize();
            state.setSettings({
              reprojection: {
                secondaryPlanes: true,
                secondaryDepthResolution: 64,
              },
            });
            await frame();
            expect((await renderer.captureLinear()).width).toBe(24);
            expect(state.runtime.error).toBe('');
          }
        }
      } finally {
        await renderer.dispose();
        state.disposeState();
        canvas.remove();
      }
    }
    console.log(
      'Secondary orbit retention',
      JSON.stringify(
        runs.map(({ frames, ...run }) => ({
          ...run,
          moves: frames.length,
          minRetained: Math.min(...frames),
          ...(fullTurn ? {} : { frames }),
        }))
      )
    );
    // Full turns include walls leaving the finite forward cache domain. Every
    // such loss was attributed above; the removed fallback no longer archives it.
    if (!fullTurn) {
      expect(runs[1].retained).toBeGreaterThan(runs[0].retained * 1.5);
      expect(runs[1].retained / runs[1].initial).toBeGreaterThan(0.95);
    }
  },
  300000
);
