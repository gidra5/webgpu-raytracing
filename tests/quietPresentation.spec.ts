import { expect, it, vi } from 'vitest';
import { vec3 } from 'gl-matrix';
import { createRenderer } from '../src/render';
import { FrameBudget } from '../src/rays/budget';
import { cacheRecordWords, SkyboxType } from '../src/store';
import { sparseRecordFields } from '../src/sparseHistory';
import { createTestState } from './support/appState';
import { wall } from './support/secondaryScene';

it('reuses only consecutive unchanged retained frames and expires the image on motion', async () => {
  const canvas = document.createElement('canvas');
  canvas.style.cssText = 'width:16px;height:16px';
  document.body.append(canvas);
  const state = createTestState();
  state.setSettings({
    performanceBudget: { enabled: true },
    pathCache: { percent: 0 },
    rayBudget: { enabled: true, fixed: 256, integrateFilm: false },
    gi: { enabled: true, bouncesDepth: 2 },
    randomSeed: 42,
    skybox: SkyboxType.None,
    camera: { jitterStrength: 0, near: 0.01, far: 20 },
    gBuffer: { layers: 1, samples: 1 },
  });
  state.setCamera([0, 0, 0], [0, 0, 0, 1]);
  const renderer = await createRenderer(canvas, state);
  const surface = wall([
    [-4, -4, -2],
    [4, -4, -2],
    [4, 4, -2],
    [-4, 4, -2],
  ]);
  surface.faces.forEach((f) => (f.materialIdx = 0));
  let jobs = 256;
  const plan = vi
    .spyOn(FrameBudget.prototype, 'plan')
    .mockImplementation(() => ({
      jobs,
      connections: 0,
      propagation: 0,
      patches: 0,
      image: 0,
      measure: false,
    }));
  const copies = vi.spyOn(GPUCommandEncoder.prototype, 'copyTextureToTexture');
  const errors: string[] = [];
  renderer.debugGPU!.device.addEventListener('uncapturederror', (e) =>
    errors.push(e.error.message)
  );
  try {
    await renderer.loadScene({
      name: 'Quiet emissive plane',
      models: [surface],
      materials: [
        {
          name: 'Emitter',
          color: vec3.create(),
          emission: vec3.fromValues(1, 2, 3),
        },
      ],
    });
    const frame = async (expectedCopy: boolean) => {
      copies.mockClear();
      await renderer.renderFrame(performance.now());
      const raw = await renderer.captureLinear();
      expect(errors).toEqual([]);
      expect(
        copies.mock.calls.filter(
          ([from, to]) =>
            from.texture.label.startsWith('Frame radiance') &&
            to.texture.label.startsWith('Frame radiance')
        )
      ).toHaveLength(Number(expectedCopy));
      return raw.pixels;
    };
    const stamps = async () => {
      const stride = cacheRecordWords(state.store);
      const at = sparseRecordFields(stride).flags;
      const name = 'Stable cache point pool';
      const count = new Uint32Array(await renderer.readBuffer(name, 0, 16))[0];
      const records = new Uint32Array(
        await renderer.readBuffer(name, 16, count * stride * 4)
      );
      return records.filter((_, i) => i % stride === at);
    };
    await frame(false);
    await frame(false);
    jobs = 0;
    const retained = await frame(false);
    expect(Math.max(...retained)).toBeGreaterThan(0);
    const before = await stamps();
    const previous = state.runtime.counter - 1;
    expect(await frame(true)).toEqual(retained);
    expect(await frame(true)).toEqual(retained);
    const after = await stamps();
    const visible = before.filter((x) => x & 8 && x >>> 9 === previous);
    expect(visible.length).toBeGreaterThan(0);
    expect(after).toEqual(
      before.map((x) => (x & 8 && x >>> 9 === previous ? x + (2 << 9) : x))
    );
    jobs = 256;
    await frame(false);
    jobs = 0;
    const refreshed = await frame(false);
    expect(await frame(true)).toEqual(refreshed);
    await renderer.updateLighting({
      materials: [{ index: 0, emission: [3, 2, 1] }],
    });
    await frame(false);
    const relit = await frame(false);
    expect(relit).not.toEqual(refreshed);
    expect(await frame(true)).toEqual(relit);
    state.setRuntime('position', [12, 0, 0]);
    state.cameraMoved();
    const moved = await frame(false);
    expect(moved).not.toEqual(relit);
    await frame(false);
    await frame(true);
  } finally {
    copies.mockRestore();
    plan.mockRestore();
    await renderer.dispose();
    state.disposeState();
    canvas.remove();
  }
}, 300000);
