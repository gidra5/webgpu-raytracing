import { expect, it } from 'vitest';
import { vec3, quat } from 'gl-matrix';
import { createRenderer } from '../src/render';
import { SampleRetention, viewportSampleCapacity } from '../src/store';
import { sampleHistoryLayout } from '../src/shaders/sampleHistory';
import { createTestState } from './support/appState';
import { cube, wall } from './support/secondaryScene';
import { createRescueValidator } from './support/rescueValidation';

it('classifies visibility once per sample and matches inline presentation without fallback allocations', async () => {
  const original = location.href;
  const results: { images: number[][]; visibility: number[] }[] = [];
  try {
    for (const mode of ['cached', 'inline']) {
      const url = new URL(original);
      url.searchParams.set('rescueDiagnostics', '1');
      url.searchParams.set('rescuePresentation', mode);
      history.replaceState(null, '', url);
      const canvas = document.createElement('canvas');
      canvas.style.cssText = 'width:16px;height:16px';
      document.body.append(canvas);
      const state = createTestState();
      state.setSettings({
        randomSeed: 42,
        camera: { jitterStrength: 1, near: 0.01, far: 1000 },
        reprojection: {
          secondaryPlanes: true,
          secondaryDepthResolution: 32,
        },
        gBuffer: { layers: 2, samples: 1, policy: SampleRetention.KeepFirst },
        gi: { enabled: false, bouncesDepth: 1, samplesPerBounce: 1 },
        bloom: { enabled: false },
        motionBlur: { enabled: false },
      });
      const renderer = await createRenderer(canvas, state);
      let validator:
        | Awaited<ReturnType<typeof createRescueValidator>>
        | undefined;
      const errors: string[] = [];
      renderer.debugGPU!.device.addEventListener('uncapturederror', (e) =>
        errors.push(e.error.message)
      );
      let frames = 0;
      const frame = async () => {
        await renderer.renderFrame(performance.now());
        frames++;
        expect(errors).toEqual([]);
        expect(state.runtime.error).toBe('');
      };
      try {
        await renderer.loadScene({
          name: 'Presentation visibility',
          models: [
            cube(),
            wall([
              [-4, -2, -2],
              [-4, 4, -2],
              [4, 4, -2],
              [4, -2, -2],
            ]),
          ],
          materials: [
            {
              name: 'Green',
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
        state.setCamera([0, 0, 5], [0, 0, 0, 1]);
        await frame();
        validator = await createRescueValidator(
          renderer,
          sampleHistoryLayout(512, viewportSampleCapacity(state.store)),
          frames
        );
        const initial = await validator.check(frames);
        expect(initial.background).toBe(0);
        expect(initial.finite).toBeGreaterThan(0);
        state.setSettings({ pixelRenderProbability: 0 });
        const images: number[][] = [],
          visibility: number[] = [];
        for (const angle of [0, 0.03, 0.4, 0.1]) {
          state.setRuntime(
            'orientation',
            quat.fromValues(0, Math.sin(angle / 2), 0, Math.cos(angle / 2))
          );
          state.cameraMoved();
          await frame();
          const check = await validator.check(frames);
          expect(check).toMatchObject({
            background: 0,
            unknown: 0,
            duplicates: 0,
            changedRadiance: 0,
          });
          const probe = (await renderer.inspectSecondaryFailures())!;
          visibility.push(probe.counters[16]);
          if (mode === 'cached')
            expect(probe.counters[16]).toBeLessThanOrEqual(512);
          for (let layer = 0; layer < 2; layer++) {
            const image = await renderer.captureLinear(layer);
            expect(Array.from(image.pixels).every(Number.isFinite)).toBe(true);
            images.push(Array.from(image.pixels));
          }
        }
        results.push({ images, visibility });
        expect(
          renderer.memoryReport.resources.some((r) =>
            r.label.includes('Cache bucket worklist')
          )
        ).toBe(false);
        expect(
          renderer.memoryReport.resources.some(
            (r) => r.category === 'multiview' && r.label.includes('fallback')
          )
        ).toBe(false);
      } finally {
        validator?.dispose();
        await renderer.dispose();
        state.disposeState();
        canvas.remove();
      }
    }
    expect(results[0].images).toEqual(results[1].images);
    expect(results[1].visibility[0]).toBeGreaterThan(results[0].visibility[0]);
  } finally {
    history.replaceState(null, '', original);
  }
}, 180000);
