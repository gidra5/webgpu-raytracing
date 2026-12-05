import { expect, it } from 'vitest';
import { vec3 } from 'gl-matrix';
import { createRenderer } from '../src/render';
import {
  FovOrientation,
  NormalsType,
  SampleRetention,
  viewportSampleCapacity,
} from '../src/store';
import { sampleHistoryLayout } from '../src/shaders/sampleHistory';
import { createTestState } from './support/appState';
import { cube, wall } from './support/secondaryScene';
import { createRescueValidator } from './support/rescueValidation';

it('reuses the wall behind a closed cube after parallel translation with three peels and no new observations', async () => {
  const originalURL = location.href;
  const diagnosticURL = new URL(originalURL);
  diagnosticURL.searchParams.set('rescueDiagnostics', '1');
  history.replaceState(null, '', diagnosticURL);
  const canvas = document.createElement('canvas');
  canvas.style.cssText = 'width:64px;height:64px';
  document.body.append(canvas);
  const state = createTestState();
  state.setSettings({
    normalsType: NormalsType.Flat,
    randomSeed: 42,
    camera: {
      jitterStrength: 0,
      near: 0.01,
      far: 50,
      fov: Math.PI / 2,
      fovOrientation: FovOrientation.Horizontal,
    },
    gBuffer: { layers: 3, samples: 1, policy: SampleRetention.KeepFirst },
    gi: { enabled: false, bouncesDepth: 1, samplesPerBounce: 1 },
    reprojection: {
      secondaryPlanes: true,
      secondaryDepthResolution: 128,
      cellFootprint: 2,
      preserveUnassigned: false,
    },
    multiview: { enabled: false, reprojectionCapacityScale: 2, linearRange: 1 },
    reconstructionOptions: { fillHoles: false, emaEnabled: false },
    bloom: { enabled: false },
    motionBlur: { enabled: false },
  });
  const renderer = await createRenderer(canvas, state);
  let validator: Awaited<ReturnType<typeof createRescueValidator>> | undefined,
    frames = 0,
    domainExits = 0;
  try {
    await renderer.loadScene({
      name: 'Sideways wall reuse',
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
        },
        {
          name: 'Wall',
          color: vec3.create(),
          emission: vec3.fromValues(1, 0, 0),
        },
      ],
    });
    state.setCamera([0, 0, 5], [0, 0, 0, 1]);
    await renderer.renderFrame(frames++);
    validator = await createRescueValidator(
      renderer,
      sampleHistoryLayout(64 * 64 * 3, viewportSampleCapacity(state.store)),
      frames
    );
    state.setSettings({ pixelRenderProbability: 0 });
    for (const x of [0.04, 0.08, 0.12, 0.24, 0.48, 0.24, 0]) {
      state.setRuntime('position', vec3.fromValues(x, 0, 5));
      state.cameraMoved();
      await renderer.renderFrame(frames++);
      const raw = await renderer.captureLinear(0),
        check = await validator.check(frames),
        metrics = await renderer.inspectSecondaryMetrics();
      // Interior screen pixels remain inside the original wall's coverage.
      // A subpixel silhouette can contain no visible retained point even when
      // both surfaces are represented. Exclude just its one-pixel boundary,
      // not the disoccluded wall behind the cube's previous position.
      const box = {
        left: Infinity,
        right: -Infinity,
        top: Infinity,
        bottom: -Infinity,
      };
      for (const px of [-1, 1])
        for (const py of [-1, 1])
          for (const pz of [-1, 1]) {
            const sx = 32 + (32 * (px - x)) / (5 - pz),
              sy = 32 + (32 * py) / (5 - pz);
            box.left = Math.min(box.left, sx);
            box.right = Math.max(box.right, sx);
            box.top = Math.min(box.top, sy);
            box.bottom = Math.max(box.bottom, sy);
          }
      let boundaryHoles = 0;
      let holes = 0,
        wrong = 0;
      for (let y = 4; y < 60; y++)
        for (let x = 4; x < 60; x++) {
          const i = (x + y * 64) * 4;
          if (raw.pixels[i + 3] === 0) {
            const px = x + 0.5,
              py = y + 0.5;
            const within =
              px >= box.left - 1 &&
              px <= box.right + 1 &&
              py >= box.top - 1 &&
              py <= box.bottom + 1;
            const edge =
              Math.min(
                Math.abs(px - box.left),
                Math.abs(px - box.right),
                Math.abs(py - box.top),
                Math.abs(py - box.bottom)
              ) <= 1;
            if (within && edge) boundaryHoles++;
            else holes++;
          } else if (Math.abs(raw.pixels[i] + raw.pixels[i + 1] - 1) > 0.001)
            wrong++;
        }
      const diagnostic = await renderer.inspectSecondaryFailures();
      console.log('Sideways cache', {
        x,
        holes,
        boundaryHoles,
        wrong,
        check,
        metrics,
        counters: diagnostic?.counters.slice(16, 20),
      });
      expect(diagnostic!.counters[18]).toBe(diagnostic!.counters[17]);
      expect(
        diagnostic!.counters[19],
        'classified observations missed by presentation'
      ).toBe(0);
      expect(
        holes,
        'wall and object interiors must not inherit the old silhouette'
      ).toBe(0);
      expect(state.runtime.error).toBe('');
      expect(check.duplicates).toBe(0);
      expect(check.changedRadiance).toBe(0);
      domainExits += metrics!.unmatched.outOfDomain;
      expect(metrics!.unmatched.inDomain).toBe(0);
      expect(check.missing).toBe(domainExits);
      expect(wrong).toBe(0);
    }
  } finally {
    validator?.dispose();
    await renderer.dispose();
    state.disposeState();
    canvas.remove();
    history.replaceState(null, '', originalURL);
  }
}, 120000);
