import { expect, it } from 'vitest';
import { vec3 } from 'gl-matrix';
import { createRenderer } from '../src/render';
import { SampleRetention, viewportSampleCapacity } from '../src/store';
import {
  sparseHistoryAddress,
  sparseHistoryLayoutFromHeader,
} from '../src/sparseHistory';
import { createTestState } from './support/appState';
import { cube, wall } from './support/secondaryScene';

it.each([
  { policy: SampleRetention.KeepFirst, neighborLimit: 1, graceLimit: 2 },
  { policy: SampleRetention.ReplaceOldest, neighborLimit: 2, graceLimit: 2 },
  { policy: SampleRetention.UniformReservoir, neighborLimit: 1, graceLimit: 2 },
  { policy: SampleRetention.KeepFirst, neighborLimit: 0, graceLimit: 0 },
])(
  'keeps separate own/neighbor quotas and uses grace only for inherited observations (policy $policy, neighbors $neighborLimit, grace $graceLimit)',
  async ({ policy, neighborLimit, graceLimit }) => {
    const canvas = document.createElement('canvas');
    canvas.style.cssText = 'width:32px;height:32px';
    document.body.append(canvas);
    const state = createTestState();
    state.setSettings({
      randomSeed: 42,
      camera: { jitterStrength: 2, near: 0.01, far: 50 },
      reprojection: {
        secondaryPlanes: true,
        secondaryDepthResolution: 32,
        cellFootprint: 2,
      },
      gBuffer: {
        layers: 3,
        samples: 1,
        neighborSamples: neighborLimit,
        graceSamples: graceLimit,
        policy,
      },
      gi: { enabled: false, bouncesDepth: 1, samplesPerBounce: 4 },
      bloom: { enabled: false },
      motionBlur: { enabled: false },
    });
    const renderer = await createRenderer(canvas, state);
    let frame = 0,
      neighbors = 0,
      grace = 0;
    const errors: string[] = [];
    renderer.debugGPU!.device.addEventListener('uncapturederror', (e) =>
      errors.push(e.error.message)
    );
    const check = async () => {
      const c = viewportSampleCapacity(state.store),
        primaryCells = 32 * 32 * 3,
        auxCells = 4 * 32 * 32 * 3;
      const p = primaryCells * c,
        s = auxCells * c,
        f = primaryCells * 4,
        source = p + s + f;
      const inverse = Math.ceil((4 + 2 * source) / 4) * 4,
        countWord = inverse + p;
      const scratch = new Uint32Array(
        await renderer.readBuffer('Cell admission and presentation scratch')
      );
      const raw = await Promise.all([
        renderer.readBuffer('Sample history ' + ((frame - 1) % 2)),
        renderer.readBuffer('Secondary samples ' + (frame % 2)),
      ]);
      let foundNeighbors = 0,
        foundGrace = 0;
      let auxiliaryNeighbors = 0,
        auxiliaryGrace = 0;
      for (let bank = 0; bank < 2; bank++) {
        const words = new Uint32Array(raw[bank]),
          layout = sparseHistoryLayoutFromHeader(words)!;
        const cells = bank ? auxCells : primaryCells;
        for (let cell = 0; cell < cells; cell++) {
          const packed =
            scratch[
              countWord +
                (frame % 2) * (primaryCells + auxCells) +
                (bank ? primaryCells : 0) +
                cell
            ];
          const own = packed & 255,
            neighbor = (packed >>> 8) & 255,
            extra = (packed >>> 16) & 255,
            total = own + neighbor + extra;
          expect(own).toBeLessThanOrEqual(1);
          expect(neighbor).toBeLessThanOrEqual(neighborLimit);
          expect(extra).toBeLessThanOrEqual(graceLimit);
          foundNeighbors += neighbor;
          foundGrace += extra;
          if (bank) {
            auxiliaryNeighbors += neighbor;
            auxiliaryGrace += extra;
          }
          for (let k = 0; k < c; k++) {
            const at = sparseHistoryAddress(layout, words, cell * c + k),
              birth = at < 0 ? 0 : words[at + 8];
            expect(
              birth !== 0,
              `frame ${frame}, plane ${bank}, cell ${cell}, slot ${k}`
            ).toBe(k < total);
            if (k >= own + neighbor && birth)
              expect(birth, 'fresh observation entered grace').toBeLessThan(
                frame
              );
          }
        }
      }
      neighbors = Math.max(neighbors, foundNeighbors);
      grace = Math.max(grace, foundGrace);
      if (frame === 1) expect(foundGrace).toBe(0);
      const inspected = await renderer.inspectSecondary();
      expect(inspected.filter((s) => s.group === 'neighbor').length).toBe(
        auxiliaryNeighbors
      );
      expect(inspected.filter((s) => s.group === 'grace').length).toBe(
        auxiliaryGrace
      );
      expect(
        inspected.every((s) => ['own', 'neighbor', 'grace'].includes(s.group))
      ).toBe(true);
      expect(
        renderer.memoryReport.resources.some(
          (r) =>
            r.label.includes('Cache bucket worklist') ||
            (r.category === 'multiview' &&
              r.label.toLowerCase().includes('fallback'))
        )
      ).toBe(false);
    };
    try {
      await renderer.loadScene({
        name: 'Cell groups',
        models: [
          cube(),
          wall([
            [-8, -8, -2],
            [8, -8, -2],
            [8, 8, -2],
            [-8, 8, -2],
          ]),
        ],
        materials: [
          {
            name: 'Cube',
            color: vec3.create(),
            emission: vec3.fromValues(0, 1, 0),
            doubleSided: true,
          },
          {
            name: 'Wall',
            color: vec3.create(),
            emission: vec3.fromValues(1, 0, 0),
            doubleSided: true,
          },
        ],
      });
      state.setCamera([0.8, 0.6, 5], [0, 0, 0, 1]);
      for (let i = 0; i < 4; i++) {
        await renderer.renderFrame(frame++);
        expect(state.runtime.error).toBe('');
        await check();
      }
      state.setSettings({ pixelRenderProbability: 0 });
      for (const x of [0.88, 1.02, 0.8]) {
        state.setRuntime('position', vec3.fromValues(x, 0.6, 5));
        state.cameraMoved();
        await renderer.renderFrame(frame++);
        expect(state.runtime.error).toBe('');
        await check();
      }
      // Fresh refreshes can replace regular-group observations, but never grace.
      state.setSettings({ pixelRenderProbability: 1 });
      await renderer.renderFrame(frame++);
      await check();
      expect(errors).toEqual([]);
      if (neighborLimit) expect(neighbors).toBeGreaterThan(0);
      else expect(neighbors).toBe(0);
      if (graceLimit) expect(grace).toBeGreaterThan(0);
      else expect(grace).toBe(0);
    } finally {
      await renderer.dispose();
      state.disposeState();
      canvas.remove();
    }
  },
  180000
);
