import { expect, it } from 'vitest';
import { patchLayout } from '../src/gaussian';
import { mat4, vec3 } from 'gl-matrix';
import { createRenderer } from '../src/render';
import {
  cacheRecordWords,
  NormalsType,
  SampleRetention,
  SkyboxType,
} from '../src/store';
import { createTestState } from './support/appState';
import { wall } from './support/secondaryScene';
import { PATH_BYTES } from '../src/rays/pathCache';

it.each([true, false])(
  'connects live Gaussian patches after admission with shared GI %s',
  async (shared) => {
    const canvas = document.createElement('canvas');
    canvas.style.cssText = 'width:8px;height:8px';
    document.body.append(canvas);
    const state = createTestState();
    state.setSettings({
      pathCache: {
        percent: 50,
        capacity: 251,
        retention: shared ? 'throughput' : 'material-balanced',
      },
      skybox: SkyboxType.None,
      normalsType: NormalsType.Flat,
      randomSeed: 42,
      rayBudget: {
        enabled: true,
        integrateFilm: true,
        unit: 'samples',
        scaling: 'fixed',
        fixed: 512,
        perPixel: 1,
      },
      camera: { jitterStrength: 0, near: 0.01, far: 20 },
      gBuffer: {
        layers: 2,
        samples: 2,
        neighborSamples: 1,
        graceSamples: 1,
        policy: SampleRetention.KeepFirst,
      },
      reprojection: {
        layerResolutionScale: 1,
        secondaryViews: true,
        secondaryPlanes: true,
        secondaryDepthResolution: 16,
      },

      gi: {
        enabled: shared,
        bouncesDepth: 2,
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
    // Initially outside the room. Cross the links behind the camera, so
    // neither newly traced samples nor camera coverage can mask the change.
    const screen = wall([
      [-5, -5, 0.5],
      [5, -5, 0.5],
      [5, 5, 0.5],
      [-5, 5, 0.5],
    ]);
    screen.faces.forEach((f) => (f.materialIdx = 0));
    screen.matrix = mat4.fromTranslation(mat4.create(), [20, 0, 0]);
    const bounds = new Float32Array(12);
    let screenX: number | undefined;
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
    let move = false;
    const sun = {
      type: 'directional' as const,
      direction: [0, 0, -1] as [number, number, number],
      position: [0, 0, 0] as [number, number, number],
      color: [1, 1, 1] as [number, number, number],
      intensity: 2,
    };
    try {
      await renderer.loadScene({
        name: 'GI on both sides of the camera',
        models: [front, back, screen],
        connectionBounds: bounds,
        lights: [sun],
        evaluate: (_, time) => {
          if (screenX !== undefined) {
            const x = screen.matrix![12];
            screen.matrix = mat4.fromTranslation(mat4.create(), [
              screenX,
              0,
              0,
            ]);
            bounds.set([
              x - 5,
              -5,
              0.5,
              x + 5,
              5,
              0.5,
              screenX - 5,
              -5,
              0.5,
              screenX + 5,
              5,
              0.5,
            ]);
            return 'transforms';
          }
          if (!move) return false;
          bounds.set([-4, -4, -2, 4, 4, -1.99, -4, -4, -2, 4, 4, -1.99]);
          front.matrix = mat4.fromTranslation(mat4.create(), [
            0,
            0,
            time * 0.06,
          ]);
          sun.intensity = 2 + time;
          return 'transforms';
        },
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
      for (let i = 0; i < 16; i++) {
        phase = 'frame ' + i;
        await renderer.renderFrame(i);
        expect(errors).toEqual([]);
        expect(state.runtime.error).toBe('');
      }

      const filmLayout = () =>
        renderer.memoryReport.resources
          .find((r) => r.label === 'Cell admission and presentation scratch')
          ?.layout?.find((p) => p.name === 'Camera footprint means');
      const filmCounts = async () => {
        const { offset, bytes } = filmLayout()!;
        return new Float32Array(
          await renderer.readBuffer(
            'Cell admission and presentation scratch',
            offset,
            bytes
          )
        ).filter((_, i) => i % 4 === 3);
      };
      expect(filmLayout()?.bytes).toBe(8 * 8 * 16);
      {
        const counts = await filmCounts();
        expect(counts.length).toBe(64);
        expect(Math.min(...counts)).toBeGreaterThan(0);
        expect(Math.max(...counts) - Math.min(...counts)).toBeLessThanOrEqual(
          1
        );
      }
      const paths = new Uint32Array(
        await renderer.readBuffer('Path connections')
      );
      expect(paths.byteLength).toBe(251 * PATH_BYTES);
      let count = 0;
      for (let i = 0; i < paths.length; i += PATH_BYTES / 4) {
        if (paths[i + 7] === 0) continue;
        expect(paths[i + 7]).toBeGreaterThanOrEqual(2);
        expect(paths[i + 19]).toBeGreaterThan(0);
        count++;
      }
      expect(count).toBeGreaterThan(0);
      expect(
        renderer.memoryReport.resources.some((r) => r.label === 'Path chains')
      ).toBe(true);
      expect(
        renderer.memoryReport.resources.some((r) => r.label === 'Path clusters')
      ).toBe(true);
      state.setSettings({
        rayBudget: { fixed: 0 },
        pathCache: { clusterCapacity: 1 },
      });
      // Start the reversible lighting test from a pure patch gather.
      // A tiny camera move must clear film history without resetting the graph.
      state.setRuntime('position', vec3.fromValues(0, 0, 0.0001));
      state.cameraMoved();
      await renderer.renderFrame(16);
      expect((await filmCounts()).every((x) => x === 0)).toBe(true);
      expect((await renderer.readBuffer('Path clusters')).byteLength).toBe(112);
      expect(
        new Uint32Array(await renderer.readBuffer('Path connections'))
      ).toEqual(paths);
      const revision = state.runtime.historyRevision;
      const before = await renderer.captureLinear();
      const stride = cacheRecordWords(state.store);
      const population = new Uint32Array(
        await renderer.readBuffer('Stable cache point pool', 0, 16)
      )[0];
      const read = async () =>
        new Float32Array(
          await renderer.readBuffer(
            'Stable cache point pool',
            16,
            population * stride * 4
          )
        );
      const initial = await read();
      phase = 'material and light edit';
      await renderer.updateLighting({
        materials: [
          { index: 0, color: [0.25, 0.5, 0.5] },
          { index: 1, emission: [2, 1, 3] },
        ],
        lights: [{ index: 0, color: [0, 1, 1] }],
      });
      await renderer.renderFrame(17);
      const edited = new Uint32Array(
        await renderer.readBuffer('Path connections')
      );
      expect(state.runtime.historyRevision).toBe(revision);
      const after = await renderer.captureLinear();
      expect(after.pixels).not.toEqual(before.pixels);
      expect(after.pixels.every(Number.isFinite)).toBe(true);
      for (let i = 0; i < paths.length; i += PATH_BYTES / 4) {
        if (paths[i + 7] === 0) continue;
        expect(edited.slice(i, i + 8)).toEqual(paths.slice(i, i + 8));
        expect(edited[i + 19]).toEqual(paths[i + 19]);
      }
      expect(edited).not.toEqual(paths);
      await renderer.updateLighting({
        materials: [
          { index: 0, color: [0.5, 0.5, 0.5] },
          { index: 1, emission: [1, 2, 3] },
        ],
        lights: [{ index: 0, color: [1, 1, 1] }],
      });
      await renderer.renderFrame(18);
      const restored = await renderer.captureLinear();
      const final = await read();
      const diffs = Array.from({ length: population }, (_, i) => {
        const p = i * stride;
        return [
          i,
          ...[4, 5, 6, 13, 14, 15, 20, 21, 22, 25, 26, 27].map(
            (k) => final[p + k] - initial[p + k]
          ),
        ];
      }).filter((row) => row.slice(1).some((v) => Math.abs(v) > 0.0001));
      expect(diffs.slice(0, 5)).toEqual([]);
      expect(
        Math.max(
          ...restored.pixels.map((v, i) => Math.abs(v - before.pixels[i]))
        )
      ).toBeLessThan(0.001);
      await renderer.updateLighting({
        materials: [{ index: 1, emission: [0, 0, 0] }],
      });
      await renderer.renderFrame(19);
      expect(state.runtime.historyRevision).toBe(revision);
      await renderer.updateLighting({
        materials: [{ index: 1, emission: [1, 2, 3] }],
      });
      await renderer.renderFrame(20);
      const on = await renderer.captureLinear();
      expect(
        Math.max(...on.pixels.map((v, i) => Math.abs(v - before.pixels[i])))
      ).toBeLessThan(0.001);
      phase = 'motion without admission';
      const counter = state.runtime.counter;
      move = true;
      for (let k = 1; k <= 3; k++) {
        state.setRuntime('animation', 'time', k / 60);
        await renderer.renderFrame(20 + k);
        expect(errors).toEqual([]);
        expect(state.runtime.error).toBe('');
        expect(state.runtime.counter).toBe(counter + k);
      }
      move = false;
      expect((await filmCounts()).every((x) => x === 0)).toBe(true);
      const moved = await read(),
        t = patchLayout(stride).temporal!;
      expect(
        Array.from({ length: population }, (_, i) => i * stride).some(
          (p) =>
            Math.abs(moved[p + 2] + 1.997) < 0.0001 &&
            moved[p + 8] === initial[p + 8] &&
            moved[p + t + 15] === 3 &&
            moved[p + t + 3] > 0
        )
      ).toBe(true);
      const graph = new Float32Array(
        await renderer.readBuffer('Path connections')
      );
      expect(graph.some((v, i) => i % (PATH_BYTES / 4) === 39 && v === 3)).toBe(
        true
      );
      phase = 'obstruction and recovery';
      const moveScreen = async (x: number, k: number) => {
        screenX = x;
        state.setRuntime('animation', 'time', k / 60);
        await renderer.renderFrame(20 + k);
        expect(errors).toEqual([]);
        expect(state.runtime.error).toBe('');
        return new Uint32Array(await renderer.readBuffer('Path connections'));
      };
      const blocked = await moveScreen(0, 4);
      const opened = await moveScreen(20, 5);
      let recovered = 0;
      for (let i = 0; i < blocked.length; i += PATH_BYTES / 4) {
        if (!blocked[i + 7] || !(blocked[i + 51] & 1)) continue;
        if (
          opened[i + 7] &&
          opened[i + 15] === blocked[i + 15] &&
          !(opened[i + 51] & 1)
        )
          recovered++;
      }
      expect(recovered).toBeGreaterThan(0);
      screenX = undefined;
      state.setSettings({ pathCache: { percent: 0 } });
      await renderer.renderFrame(26);
      expect(
        renderer.memoryReport.resources.some(
          (r) =>
            r.label.startsWith('Path connection') ||
            r.label.startsWith('Path cluster') ||
            r.label === 'Inverse connection BVH' ||
            r.label === 'Path chains'
        )
      ).toBe(false);
      expect(errors).toEqual([]);
    } finally {
      await renderer.dispose();
      state.disposeState();
      canvas.remove();
    }
  },
  480000
);
