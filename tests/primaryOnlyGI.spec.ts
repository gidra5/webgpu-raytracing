import { expect, it } from 'vitest';
import { vec3 } from 'gl-matrix';
import { readResidual, RESIDUAL_BYTES } from '../src/rays/residuals';
import { createRenderer } from '../src/render';
import {
  defaultSettings,
  usesSharedGI,
  SkyboxType,
} from '../src/store';
import { createTestState } from './support/appState';
import { wall } from './support/secondaryScene';

it('propagates and corrects one primary plane with one layer and one bounce', async () => {
  const canvas = document.createElement('canvas');
  canvas.style.cssText = 'width:16px;height:16px';
  document.body.append(canvas);
  const state = createTestState();
  state.setSettings({
    randomSeed: 42,
    skybox: SkyboxType.None,
    sunIntensity: 0,
    gi: { enabled: true, bouncesDepth: 1 },
    gBuffer: { layers: 1, samples: 1 },
    reprojection: {
      enabled: true,
      secondaryViews: false,
      secondaryPlanes: false,
    },
    rayBudget: { enabled: true, scaling: 'fixed', fixed: 512 },
    residuals: { ...defaultSettings.residuals },
  });
  state.setCamera([0, 0, 0], [0, 0, 0, 1]);
  const renderer = await createRenderer(canvas, state);
  const gpu = renderer.debugGPU!;
  const errors: string[] = [];
  gpu.device.addEventListener('uncapturederror', (e) =>
    errors.push(e.error.message)
  );
  try {
    expect(usesSharedGI(state.store)).toBe(true);
    const surface = wall([
      [-5, -5, -2],
      [5, -5, -2],
      [5, 5, -2],
      [-5, 5, -2],
    ]);
    for (const face of surface.faces) face.materialIdx = 0;
    await renderer.loadScene({
      name: 'Primary only',
      models: [surface],
      materials: [
        {
          name: 'Emitter',
          color: vec3.fromValues(0.2, 0.2, 0.2),
          emission: vec3.fromValues(0.25, 0.5, 1),
        },
      ],
    });
    for (let i = 0; i < 12; i++) await renderer.renderFrame(i);
    const pool = new Uint32Array(
      await renderer.readBuffer('Stable cache point pool', 0, 16)
    );
    expect(pool[0]).toBeGreaterThan(0);
    expect(state.runtime.multiview.active).toBe(false);
    const stats = await renderer.readBuffer('Image residual statistics');
    const rows = Array.from(
      { length: stats.byteLength / RESIDUAL_BYTES },
      (_, i) => readResidual(stats, i)
    );
    expect(rows.every((r) => r.count === 12)).toBe(true);
    expect(rows.some((r) => r.probes > 0)).toBe(true);
    const corrected = await renderer.captureLinear(0, true);
    expect(corrected.pixels.every(Number.isFinite)).toBe(true);
    expect(corrected.pixels[2]).toBeCloseTo(1, 3);
    state.setRuntime('position', [0.1, 0, 0]);
    state.cameraMoved();
    await renderer.renderFrame(12);
    expect(
      readResidual(await renderer.readBuffer('Image residual statistics'), 0)
        .count
    ).toBe(1);
    expect(errors).toEqual([]);
    expect(state.runtime.error).toBe('');
  } finally {
    await renderer.dispose();
    state.disposeState();
    canvas.remove();
  }
}, 240000);
