import { describe, it, expect } from 'vitest';
import {
  createAppState,
  normalizeSettings,
  defaultSettings,
  classifySettings,
} from '../src/store';
describe('settings changes', () => {
  it('validates numbers and structural constraints', () => {
    expect(() => normalizeSettings(defaultSettings, { exposure: NaN })).toThrow(
      'finite'
    );
    expect(() =>
      normalizeSettings(defaultSettings, { camera: { near: 10, far: 1 } })
    ).toThrow('Near');
    expect(
      normalizeSettings(defaultSettings, {
        bvh: { maxDepth: 100 },
        gBuffer: { layers: 1 },
        depthLayer: 3,
      })
    ).toMatchObject({ bvh: { maxDepth: 32 }, depthLayer: 0 });
  });
  it('preserves accumulation for display and movement controls', () => {
    const state = createAppState();
    const buffers = state.store.gBuffer;
    state.setRuntime('counter', 12);
    state.setSettings({ exposure: 2 });
    expect(state.store.gBuffer).toBe(buffers);
    expect(state.runtime.counter).toBe(12);
    state.setSettings({ camera: { speed: 4 } });
    expect(state.runtime.counter).toBe(12);
    const revision = state.runtime.historyRevision;
    state.setSettings({ historyBudgetMiB: 8192 });
    expect(state.runtime.counter).toBe(12);
    expect(state.runtime.historyRevision).toBe(revision);
    state.setSettings({ bouncesDepth: 5 });
    expect(state.runtime.counter).toBe(0);
    state.disposeState();
    expect(classifySettings({ gBuffer: { layers: 3 } })).toBe('resources');
    expect(classifySettings({ bvh: { maxDepth: 16 } })).toBe('acceleration');
  });
  it('defers settings and camera edits while a GPU frame is being submitted', () => {
    const state = createAppState(),
      release = state.holdSettings();
    state.setSettings({ gBuffer: { layers: 1 } });
    state.setSettings({ gBuffer: { samples: 3 }, exposure: 2 });
    state.setCamera([1, 2, 3]);
    expect(state.store.gBuffer.layers).toBe(defaultSettings.gBuffer.layers);
    expect(state.store.exposure).toBe(defaultSettings.exposure);
    expect([...state.runtime.position]).toEqual([0, 0, 0]);
    release();
    expect(state.store.gBuffer).toEqual({
      layers: 1,
      samples: 3,
      policy: defaultSettings.gBuffer.policy,
    });
    expect(state.store.exposure).toBe(2);
    expect([...state.runtime.position]).toEqual([1, 2, 3]);
    state.disposeState();
  });
  it('projects camera-space points back to their original pixels', () => {
    const state = createAppState();
    state.setView([640, 360]);
    const m = state.reprojectionFrustrum(),
      p = [-0.5, -0.3, -2];
    const projected = Array.from(
      { length: 4 },
      (_, row) => m[row] * p[0] + m[4 + row] * p[1] + m[8 + row] * p[2]
    );
    expect(projected[0] / projected[2]).toBeCloseTo(240);
    expect(projected[1] / projected[3]).toBeCloseTo(132);
    state.disposeState();
  });
});
