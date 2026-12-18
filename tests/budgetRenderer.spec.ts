import { expect, it } from 'vitest';
import { vec3 } from 'gl-matrix';
import { createRenderer } from '../src/render';
import { createTestState } from './support/appState';
import { cube } from './support/secondaryScene';
import { ReconstructionFilter } from '../src/store';
import { stages } from '../src/rays/budget';

it('meters complete adaptive frames, receives residual feedback and restores manual budgets', async () => {
  const canvas = document.createElement('canvas');
  canvas.style.cssText = 'width:64px;height:48px';
  document.body.append(canvas);
  const state = createTestState();
  state.setSettings({
    performanceBudget: { enabled: true, targetFPS: 60, memoryMiB: 256 },
    pathCache: { percent: 10, capacity: 256 },
    residuals: { graphPercent: 10, imagePercent: 20, bounces: 2 },
    rayBudget: { enabled: true, scaling: 'fixed', fixed: 2048 },
    reconstruction: ReconstructionFilter.None,
    gBuffer: { layers: 2, samples: 2 },
    reprojection: {
      secondaryViews: true,
      secondaryPlanes: true,
      secondaryDepthResolution: 16,
    },
    randomSeed: 42,
  });
  state.setCamera([0, 0, 3], [0, 0, 0, 1]);
  const renderer = await createRenderer(canvas, state);
  const device = renderer.debugGPU!.device;
  const errors: string[] = [];
  device.addEventListener('uncapturederror', (e) => {
    if (!errors.length) console.error(e.error.message);
    errors.push(e.error.message);
  });
  try {
    await renderer.loadScene({
      name: 'Budget test',
      models: [cube()],
      materials: [
        {
          name: 'Emitter',
          color: vec3.fromValues(0.5, 0.5, 0.5),
          emission: vec3.fromValues(0.5, 0.25, 0.1),
        },
      ],
    });
    for (let i = 0; i < 10; i++) {
      if (i === 5) {
        state.setRuntime('position', [0.2, 0, 3]);
        state.cameraMoved();
      }
      await renderer.renderFrame(performance.now());
      expect(errors).toEqual([]);
    }
    await device.queue.onSubmittedWorkDone();
    await expect
      .poll(() => state.runtime.rays.budget?.frame ?? 0)
      .toBeGreaterThan(7);
    const r = state.runtime.rays.budget!;
    expect(r.work.image).toBeGreaterThan(0);
    expect(r.work.image).toBeLessThanOrEqual(0.2);
    expect(r.work.patches).toBeLessThanOrEqual(0.1);
    expect(r.work.jobs).toBeLessThanOrEqual(2048);
    expect(r.bytes).toBeGreaterThan(0);
    expect(r.points).toBeGreaterThan(0);
    expect(r.history?.count).toBeGreaterThan(0);
    expect(r.history!.reuse).toBeGreaterThanOrEqual(0);
    expect(r.history!.reuse).toBeLessThanOrEqual(1);
    expect(r.image.observations).toBe(256);
    expect(r.graph.observations).toBeGreaterThan(0);
    expect(r.error?.count).toBe(256);
    expect(Number.isFinite(r.error?.mse)).toBe(true);
    expect(r.error!.energy).toBeGreaterThan(0);
    expect(r.error!.standardError).toBeGreaterThanOrEqual(0);
    expect(r.ms).toBeGreaterThan(0);
    if (device.features.has('timestamp-query')) {
      expect(r.gpu).toBe(true);
      expect(stages.reduce((sum, k) => sum + r.times[k], 0)).toBeCloseTo(r.ms);
      expect(r.times.jobs).toBeGreaterThan(0);
    }
    state.setSettings({ performanceBudget: { enabled: false } });
    await renderer.renderFrame(performance.now());
    await device.queue.onSubmittedWorkDone();
    expect(state.runtime.rays.budget).toBeNull();
    expect(state.runtime.rays.allowance).toBe(2048);
    expect(errors).toEqual([]);
  } finally {
    await renderer.dispose();
    state.disposeState();
    canvas.remove();
  }
}, 240000);
