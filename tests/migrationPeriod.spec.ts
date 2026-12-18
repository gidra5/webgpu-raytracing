import { expect, it } from 'vitest';
import { quat, vec3 } from 'gl-matrix';
import { MigrationPeriod } from '../src/migrationPeriod';
import { createRenderer } from '../src/render';
import { cacheRecordWords } from '../src/store';
import { createTestState } from './support/appState';
import { wall } from './support/secondaryScene';
import { setRayCacheAdmissionFrozen } from '../src/rays/settings';

it('rotates and drains the last cycle, including changes in period', () => {
  const plan = new MigrationPeriod();
  const step = (moved = false, period = 4) =>
    plan.advance(period, moved, false);
  expect([step(true), step(true), step(), step(), step(), step()]).toEqual([
    1024, 66560, 132096, 197632, 1024, 0,
  ]);
  step(true);
  expect(step(false, 1)).toBe(256);
  expect(step()).toBe(0);
  step(true);
  expect(plan.advance(4, false, true)).toBe(0);
  expect(step()).toBe(0);
});

it('keeps pending points alive, recovers on a return and releases every remaining offscreen cohort', async () => {
  const canvas = document.createElement('canvas');
  canvas.style.cssText = 'width:16px;height:16px';
  document.body.append(canvas);
  const state = createTestState();
  state.setSettings({
    randomSeed: 42,
    camera: { jitterStrength: 0, far: 20 },
    reprojection: {
      enabled: true,
      secondaryViews: false,
      secondaryPlanes: true,
      secondaryDepthResolution: 8,
      migrationFrames: 4,
    },
    rayBudget: { enabled: true, scaling: 'fixed', fixed: 256 },
    gBuffer: { samples: 1, layers: 2 },
    gi: { enabled: true, bouncesDepth: 1 },
  });
  state.setCamera([0, 0, 0], [0, 0, 0, 1]);
  const renderer = await createRenderer(canvas, state);
  const errors: string[] = [];
  renderer.debugGPU!.device.addEventListener('uncapturederror', (e) =>
    errors.push(e.error.message)
  );
  try {
    const model = wall([
      [-4, -4, -2],
      [4, -4, -2],
      [4, 4, -2],
      [-4, 4, -2],
    ]);
    model.faces.forEach((f) => (f.materialIdx = 0));
    await renderer.loadScene({
      name: 'Migration',
      models: [model],
      materials: [
        {
          name: 'Light',
          color: vec3.fromValues(0.5, 0.5, 0.5),
          emission: vec3.fromValues(1, 1, 1),
        },
      ],
    });
    async function live() {
      const raw = new Uint32Array(
        await renderer.readBuffer('Stable cache point pool')
      );
      const start = 4 + raw[2] * cacheRecordWords(state.store);
      return [...raw.slice(start, start + raw[0])].filter((x) => x & 1).length;
    }
    const turn = (away: boolean) => {
      state.setRuntime(
        'orientation',
        away ? quat.fromValues(0, 1, 0, 0) : quat.create()
      );
      state.cameraMoved();
    };
    await renderer.renderFrame(0);
    await renderer.renderFrame(1);
    const n = await live();
    expect(n).toBeGreaterThan(32);
    setRayCacheAdmissionFrozen(true);
    state.setSettings({ gi: { paused: true }, pixelRenderProbability: 0 });
    turn(true);
    await renderer.renderFrame(2);
    const left = await live();
    expect(left).toBeGreaterThan(0.6 * n);
    expect(left).toBeLessThan(0.9 * n);
    turn(false);
    for (let i = 3; i < 8; i++) await renderer.renderFrame(i);
    const recovered = await live();
    expect(recovered).toBeGreaterThan(0.7 * left);
    expect(recovered).toBeLessThanOrEqual(left);
    turn(true);
    for (let i = 8; i < 12; i++) await renderer.renderFrame(i);
    expect(await live()).toBe(0);
    expect(errors).toEqual([]);
  } finally {
    setRayCacheAdmissionFrozen(false);
    await renderer.dispose();
    state.disposeState();
    canvas.remove();
  }
}, 180000);
