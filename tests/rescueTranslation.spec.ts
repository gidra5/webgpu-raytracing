import { expect, it } from 'vitest';
import { vec3, quat } from 'gl-matrix';
import { createRenderer } from '../src/render';
import { SampleRetention, viewportSampleCapacity } from '../src/store';
import { sampleHistoryLayout } from '../src/shaders/sampleHistory';
import { createTestState } from './support/appState';
import { createRescueValidator } from './support/rescueValidation';
import { cube, wall } from './support/secondaryScene';

it.each([false, true])(
  'keeps samples through repeated forward/backward movement without fallback (layered cube: %s)',
  async (layered) => {
    const originalURL = location.href;
    const diagnosticURL = new URL(originalURL);
    diagnosticURL.searchParams.set('rescueRetentionDiagnostics', '1');
    history.replaceState(null, '', diagnosticURL);
    const canvas = document.createElement('canvas');
    canvas.style.cssText = 'width:32px;height:32px';
    document.body.append(canvas);
    const state = createTestState();
    state.setSettings({
      randomSeed: 42,
      camera: { jitterStrength: layered ? 1 : 0, near: 0.01, far: 50 },
      multiview: {
        enabled: false,
        reprojectionCapacityScale: layered ? 2 : 4,
        linearRange: 1,
      },
      reprojection: {
        secondaryPlanes: true,
        secondaryDepthResolution: 64,
        cellFootprint: 1.5,
        preserveUnassigned: false,
      },
      gBuffer: {
        layers: layered ? 4 : 1,
        samples: 1,
        policy: SampleRetention.KeepFirst,
      },
      gi: { enabled: false, bouncesDepth: 1, samplesPerBounce: 1 },
      bloom: { enabled: false },
      motionBlur: { enabled: false },
    });
    const renderer = await createRenderer(canvas, state);
    let frames = 0;
    let validator:
      | Awaited<ReturnType<typeof createRescueValidator>>
      | undefined;
    try {
      await renderer.loadScene({
        name: 'Flat wall translation',
        models: [
          ...(layered ? [cube()] : []),
          wall([
            [-8, -8, layered ? -2 : 0],
            [8, -8, layered ? -2 : 0],
            [8, 8, layered ? -2 : 0],
            [-8, 8, layered ? -2 : 0],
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
            emission: vec3.fromValues(0, 1, 0),
            doubleSided: true,
          },
        ],
      });
      state.setCamera([layered ? 0.8 : 0, layered ? 0.6 : 0, 5], [0, 0, 0, 1]);
      await renderer.renderFrame(0);
      frames++;
      validator = await createRescueValidator(
        renderer,
        sampleHistoryLayout(
          1024 * state.store.gBuffer.layers,
          viewportSampleCapacity(state.store)
        ),
        frames
      );
      const initial = await validator.check(frames);
      expect(initial.total).toBe(1024 * state.store.gBuffer.layers);
      expect(initial.unknown).toBe(0);
      let capacityLosses = 0;
      state.setSettings({ pixelRenderProbability: 0 });
      for (let step = 0; step < 64; step++) {
        const z = 5 + 0.2 * Math.sin(((step + 1) * Math.PI) / 16) ** 2;
        state.setRuntime(
          'position',
          vec3.fromValues(layered ? 0.8 : 0, layered ? 0.6 : 0, z)
        );
        state.cameraMoved();
        await renderer.renderFrame(step + 1);
        frames++;
        expect(state.runtime.error).toBe('');
        const check = await validator.check(frames);
        const metrics = (await renderer.inspectSecondaryMetrics())!;
        capacityLosses += metrics.placement!.noCapacity;
        expect(metrics.dropped).toBe(metrics.placement!.noCapacity);
        expect(metrics.placement!.noDepthRange).toBe(0);
        expect(check, `translation step ${step}, z=${z}`).toMatchObject({
          total: initial.total - capacityLosses,
          ...(!layered ? { finite: 1024 } : {}),
          missing: capacityLosses,
          unknown: 0,
          duplicates: 0,
          changedRadiance: 0,
        });
        // Depth-bounded cells with neighbor-only grace have a real capacity
        // constraint at subpixel silhouettes. Attribute every loss and keep
        // the bound tight; the flat wall must still reproject losslessly.
        expect(capacityLosses).toBeLessThanOrEqual(layered ? 12 : 0);
      }
    } finally {
      validator?.dispose();
      await renderer.dispose();
      state.disposeState();
      canvas.remove();
      history.replaceState(null, '', originalURL);
    }
  },
  120000
);

it('uses the presented surface for reconstruction, including holes over nonempty storage cells', async () => {
  const canvas = document.createElement('canvas');
  canvas.style.cssText = 'width:32px;height:32px';
  document.body.append(canvas);
  const state = createTestState();
  state.setSettings({
    randomSeed: 42,
    multiview: { enabled: false, reprojectionCapacityScale: 2 },
    reprojection: {
      secondaryPlanes: true,
      secondaryDepthResolution: 64,
      preserveUnassigned: true,
    },
    gBuffer: { layers: 4, samples: 1, policy: SampleRetention.KeepFirst },
    gi: { enabled: false, bouncesDepth: 1, samplesPerBounce: 1 },
    reconstructionOptions: { fillHoles: true, emaEnabled: false },
    bloom: { enabled: false },
    motionBlur: { enabled: false },
  });
  const renderer = await createRenderer(canvas, state);
  let frames = 0;
  try {
    await renderer.loadScene({
      name: 'Presented reconstruction geometry',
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
    state.setCamera([0, 0, 5], [0, 0, 0, 1]);
    await renderer.renderFrame(0);
    frames++;
    state.setSettings({ pixelRenderProbability: 0 });
    let checked = 0;
    for (const angle of [0.02, 0.06, 0.14, 0.03]) {
      state.setRuntime(
        'orientation',
        quat.fromValues(0, Math.sin(angle / 2), 0, Math.cos(angle / 2))
      );
      state.cameraMoved();
      await renderer.renderFrame(frames);
      frames++;
      expect(state.runtime.error).toBe('');
      const geometry = await renderer.readBuffer(
        'Reconstruction history ' + ((frames - 1) % 2)
      );
      const f = new Float32Array(geometry),
        u = new Uint32Array(geometry);
      expect(state.runtime.error).toBe('');
      for (let layer = 0; layer < 4; layer++) {
        const raw = await renderer.captureLinear(layer);
        for (let i = 0; i < 1024; i++) {
          const at = (i + layer * 1024) * 16;
          if (raw.pixels[i * 4 + 3] === 0)
            expect(f[at + 7], `missing anchor ${layer}/${i}`).toBe(1);
          if (raw.pixels[i * 4 + 1] > 0 && raw.pixels[i * 4] === 0) {
            expect(u[at + 11], `wrong cube surface ${layer}/${i}`).toBe(0);
            checked++;
          }
        }
      }
    }
    expect(checked).toBeGreaterThan(100);
  } finally {
    await renderer.dispose();
    state.disposeState();
    canvas.remove();
  }
}, 120000);
