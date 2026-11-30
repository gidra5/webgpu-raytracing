import { expect, it } from 'vitest';
import { createRenderer } from '../src/render';
import { createAppState, BlitView } from '../src/store';
import { loadReferenceScene } from '../src/scene/presets';

it('keeps diagnostics out of history, recovers from failed loads, and releases replaced resources', async () => {
  const canvas = document.createElement('canvas');
  canvas.style.cssText = 'width:64px;height:36px';
  document.body.append(canvas);
  const state = createAppState();
  const renderer = await createRenderer(canvas, state);
  const errors: string[] = [];
  renderer.debugGPU!.device.addEventListener('uncapturederror', (e) =>
    errors.push(e.error.message)
  );
  const frame = async () => {
    const result = await renderer.renderFrame(performance.now(), true);
    if (!result) throw new Error('Expected a captured frame');
    return result;
  };
  try {
    const scene = await loadReferenceScene();
    await renderer.loadScene(scene);
    state.setSettings({ randomSeed: 42 });
    const image = await frame();
    expect(image?.pixels.some((v) => v > 0)).toBe(true);
    const memory = renderer.memoryBytes;
    const revision = state.runtime.historyRevision;
    for (const view of [
      BlitView.DepthBins,
      BlitView.Depth,
      BlitView.PrevDepth,
      BlitView.DepthDelta,
      BlitView.Normals,
      BlitView.HistorySamples,
      BlitView.PrevImage,
      BlitView.Image,
    ]) {
      state.setSettings({ blitView: view });
      expect((await frame())?.pixels.length).toBe(64 * 36 * 4);
      expect(state.runtime.historyRevision).toBe(revision);
    }
    await expect(renderer.loadScene({ ...scene, models: [] })).rejects.toThrow(
      'no triangle meshes'
    );
    expect((await frame())?.pixels.some((v) => v > 0)).toBe(true);
    for (let i = 0; i < 3; i++) {
      await renderer.loadScene(scene);
      state.setSettings({ resolutionScale: 0.5 });
      expect((await frame())?.width).toBe(32);
      state.setSettings({ resolutionScale: 1 });
      await frame();
      expect(renderer.memoryBytes).toBe(memory);
    }
    for (let i = 0; i < 4; i++) await frame();
    state.setSettings({ blitView: BlitView.HistorySamples });
    const stationary = await frame();
    expect(stationary.pixels.some((v, i) => i % 4 === 0 && v > 80)).toBe(true);

    const revisionBeforeMotion = state.runtime.historyRevision;
    state.setRuntime('position', [
      state.runtime.position[0] + 0.02,
      state.runtime.position[1],
      state.runtime.position[2],
    ]);
    state.cameraMoved();
    await frame();
    expect(state.runtime.historyRevision).toBe(revisionBeforeMotion);
    state.setSettings({ blitView: BlitView.HistorySamples });
    const samples = await frame();
    // Display is log2(1+samples)/8: at least some visible surfaces must retain history.
    let retained = 0;
    for (let i = 0; i < samples.pixels.length; i += 4)
      if (samples.pixels[i] > 60) retained++;

    expect(retained).toBeGreaterThan(100);
    expect(errors).toEqual([]);
    const rendering = renderer.renderFrame(performance.now(), true);
    const disposing = renderer.dispose();
    await rendering;
    await disposing;
    expect(renderer.memoryBytes).toBe(0);
  } finally {
    await renderer.dispose();
    state.disposeState();
    canvas.remove();
  }
}, 60000);

it('does not unconfigure a replacement renderer on the same canvas', async () => {
  const canvas = document.createElement('canvas');
  canvas.style.cssText = 'width:32px;height:32px';
  document.body.append(canvas);
  const a = createAppState(),
    b = createAppState();
  const oldRenderer = await createRenderer(canvas, a);
  const nextRenderer = await createRenderer(canvas, b);
  try {
    await oldRenderer.dispose();
    await nextRenderer.loadScene(await loadReferenceScene());
    const frame = await nextRenderer.renderFrame(performance.now(), true);
    expect(frame && frame.pixels.some((v) => v > 0)).toBe(true);
  } finally {
    await oldRenderer.dispose();
    await nextRenderer.dispose();
    a.disposeState();
    b.disposeState();
    canvas.remove();
  }
}, 30000);
