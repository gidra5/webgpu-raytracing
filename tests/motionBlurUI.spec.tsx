import { expect, it } from 'vitest';
import { render } from 'solid-js/web';
import UI from '../src/UI';
import { appState, defaultSettings, usesAdaptiveCache } from '../src/store';

it('invalidates Gaussian history on renderer switches but preserves it for shutter edits', () => {
  appState.setSettings(structuredClone(defaultSettings));
  const host = document.createElement('div');
  document.body.append(host);
  const dispose = render(
    () => (
      <UI
        actions={{
          selectScene: async () => {},
          scenes: () => [],
          resetCamera: () => {},
          resetSettings: () => {},
          defaults: () => structuredClone(defaultSettings),
          cameras: () => [],
        }}
      />
    ),
    host
  );
  const input = (label: string) =>
    [...host.querySelectorAll('label')]
      .find((e) => e.querySelector('span')?.textContent === label)
      ?.querySelector<HTMLInputElement>('input');
  try {
    host.querySelector<HTMLButtonElement>('#tab-Camera')!.click();
    const initial = appState.runtime.historyRevision;
    expect(usesAdaptiveCache(appState.store)).toBe(true);
    expect(input('Enable motion blur')!.checked).toBe(false);
    expect(input('Shutter angle (°)')).toBeUndefined();
    input('Enable motion blur')!.click();
    expect(appState.store.motionBlur.enabled).toBe(true);
    expect(usesAdaptiveCache(appState.store)).toBe(false);
    const revision = appState.runtime.historyRevision;
    expect(revision).toBe(initial + 1);
    for (const [label, key, value] of [
      ['Shutter angle (°)', 'shutterAngle', 270],
      ['Maximum blur radius (pixels)', 'maxRadius', 64],
      ['Control variate taps', 'samples', 32],
      ['Depth rejection threshold', 'depthThreshold', 0.1],
      ['True shutter samples', 'trueSamples', 4],
      ['Control variate strength', 'controlVariate', 0.5],
      ['Shutter frame rate (fps)', 'frameRate', 30],
    ] as const) {
      input(label)!.value = String(value);
      input(label)!.dispatchEvent(new Event('change', { bubbles: true }));
      expect(appState.store.motionBlur[key]).toBe(value);
    }
    expect(input('Sample true motion blur')!.checked).toBe(true);
    input('Sample true motion blur')!.click();
    expect(appState.store.motionBlur.sampleTrue).toBe(false);
    expect(input('True shutter samples')).toBeUndefined();
    expect(appState.runtime.historyRevision).toBe(revision);
    [...host.querySelectorAll('button')]
      .find((b) => b.textContent === 'Reset motion blur')!
      .click();
    expect(appState.store.motionBlur).toEqual(defaultSettings.motionBlur);
    expect(usesAdaptiveCache(appState.store)).toBe(true);
    expect(appState.runtime.historyRevision).toBe(revision + 1);
  } finally {
    dispose();
    appState.setSettings(structuredClone(defaultSettings));
    host.remove();
  }
});
