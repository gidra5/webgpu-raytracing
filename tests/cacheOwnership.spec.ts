import { expect, it } from 'vitest';
import { vec3 } from 'gl-matrix';
import { createRenderer } from '../src/render';
import { SampleRetention } from '../src/store';
import { createTestState } from './support/appState';
import { wall } from './support/secondaryScene';

it.each([
  { grace: 1, owners: 'precomputed' },
  { grace: 2, owners: 'precomputed' },
  { grace: 2, owners: 'backward' },
  { grace: 2, owners: 'independent' },
])(
  'keeps depth discontinuities and neighbor quotas during edge reprojection ($grace, $owners)',
  async ({ grace, owners }) => {
    const original = location.href,
      url = new URL(original);
    url.searchParams.set('rescueDiagnostics', '1');
    url.searchParams.set('rescueOwners', owners);
    history.replaceState(null, '', url);
    const canvas = document.createElement('canvas');
    canvas.style.cssText = 'width:24px;height:24px';
    document.body.append(canvas);
    const state = createTestState();
    state.setSettings({
      randomSeed: 17,
      camera: { near: 0.01, far: 30, jitterStrength: 1 },
      gBuffer: {
        layers: 2,
        samples: 1,
        neighborSamples: grace - 1,
        graceSamples: 1,
        policy: SampleRetention.KeepFirst,
      },
      multiview: {
        enabled: false,
        reprojectionCapacityScale: grace,
        linearRange: 1,
      },
      reprojection: {
        secondaryPlanes: true,
        secondaryDepthResolution: 64,
        cellFootprint: 2,
      },
      gi: { enabled: false, bouncesDepth: 1, samplesPerBounce: 1 },
      reconstructionOptions: { fillHoles: false, emaEnabled: false },
      bloom: { enabled: false },
      motionBlur: { enabled: false },
    });
    const renderer = await createRenderer(canvas, state);
    let frame = 0,
      neighbors = 0,
      mixedCells = 0;
    try {
      // Two front-facing layers. The foreground edge crosses pixel footprints;
      // a background sample must use a neighboring or deeper compatible cell.
      const foreground = wall([
        [-2, -8, 1],
        [0.07, -8, 1],
        [0.07, 8, 1],
        [-2, 8, 1],
      ]);
      for (const face of foreground.faces) face.materialIdx = 0;
      await renderer.loadScene({
        name: 'Discontinuous depth',
        models: [
          foreground,
          wall([
            [-8, -8, -2],
            [8, -8, -2],
            [8, 8, -2],
            [-8, 8, -2],
          ]),
        ],
        materials: [
          {
            name: 'Foreground',
            color: vec3.create(),
            emission: vec3.fromValues(0, 1, 0),
          },
          {
            name: 'Background',
            color: vec3.create(),
            emission: vec3.fromValues(1, 0, 0),
          },
        ],
      });
      state.setCamera([0, 0, 5], [0, 0, 0, 1]);
      for (const x of [0, 0.04, 0.1, 0.2, 0.1, 0]) {
        state.setRuntime('position', vec3.fromValues(x, 0, 5));
        state.cameraMoved();
        await renderer.renderFrame(frame++);
        const probe = (await renderer.inspectSecondaryFailures())!;
        expect(state.runtime.error).toBe('');
        expect(
          probe.counters[20],
          'samples outside their owner depth range'
        ).toBe(0);
        expect(
          probe.counters[21],
          'neighbor observations consuming nominal capacity'
        ).toBe(0);
        expect(
          probe.counters[19],
          'classified observations missed by presentation'
        ).toBe(0);
        neighbors = Math.max(neighbors, probe.counters[23]);
        mixedCells = Math.max(mixedCells, probe.counters[22]);
        const raw = await renderer.captureLinear();
        for (let p = 3; p < raw.pixels.length; p += 4) {
          const column = (((p - 3) / 4) % 24) + 0.5;
          const nearEdge =
            Math.min(
              Math.abs(column - (12 + 3 * (-2 - x))),
              Math.abs(column - (12 + 3 * (0.07 - x)))
            ) <= 1;
          // Exact point reprojection can leave a subpixel silhouette gap. Do not
          // hide that with reconstruction; interior coverage must remain intact.
          if (raw.pixels[p] === 0)
            expect(
              frame > 1 && nearEdge,
              `interior coverage x=${x}, pixel=${(p - 3) / 4}`
            ).toBe(true);
          else expect(raw.pixels[p - 3] + raw.pixels[p - 2]).toBeCloseTo(1, 4);
        }
      }
      state.setSettings({ pixelRenderProbability: 0 });
      for (const x of [0.02, 0.08, 0.14, 0]) {
        state.setRuntime('position', vec3.fromValues(x, 0, 5));
        state.cameraMoved();
        await renderer.renderFrame(frame++);
        const probe = (await renderer.inspectSecondaryFailures())!;
        expect(probe.counters[20]).toBe(0);
        expect(probe.counters[21]).toBe(0);
        expect(probe.counters[19]).toBe(0);
      }
      if (grace === 1) expect(neighbors).toBe(0);
      else expect(mixedCells).toBeGreaterThan(0);
      console.log('Depth-bounded edge cache', {
        grace,
        owners,
        neighbors,
        mixedCells,
      });
    } finally {
      await renderer.dispose();
      state.disposeState();
      canvas.remove();
      history.replaceState(null, '', original);
    }
  },
  180000
);
