import { expect, it } from 'vitest';
import { render } from 'solid-js/web';
import UI from '../src/UI';
import {
  appState,
  defaultSettings,
  BloomEstimator,
  LensShape,
} from '../src/store';

it('edits enum estimators and shares the camera texture control with bloom without clearing traced samples', () => {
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
    host.querySelector<HTMLButtonElement>('#tab-Render')!.click();
    const revision = appState.runtime.historyRevision;
    input('Enable bloom')!.checked = true;
    input('Enable bloom')!.dispatchEvent(
      new Event('change', { bubbles: true })
    );
    expect(appState.store.bloom.enabled, appState.runtime.error).toBe(true);
    expect(input('Temporal reservoir reuse')).toBeTruthy();
    expect(input('Reservoir history frames')!.value).toBe(
      String(defaultSettings.bloom.reservoirHistoryFrames)
    );
    const estimator = host.querySelector<HTMLSelectElement>(
      'select[aria-label="Bloom estimator"]'
    )!;
    expect([...estimator.options].map((o) => Number(o.value))).toEqual([
      BloomEstimator.ReservoirPSF,
      BloomEstimator.AperturePair,
    ]);
    estimator.value = String(BloomEstimator.AperturePair);
    estimator.dispatchEvent(new Event('change', { bubbles: true }));
    expect(appState.store.bloom.estimator).toBe(BloomEstimator.AperturePair);
    expect(input('Reduce aperture-pair variance')!.checked).toBe(true);
    expect(input('Spatial reservoir reuse')).toBeUndefined();
    expect(input('Temporal reservoir reuse')).toBeUndefined();
    input('Reduce aperture-pair variance')!.click();
    expect(appState.store.bloom.apertureVarianceReduction).toBe(false);
    expect(appState.runtime.historyRevision).toBe(revision);
    [...host.querySelectorAll('button')]
      .find((b) => b.textContent === 'Reset stochastic bloom')!
      .click();
    expect(appState.store.bloom).toEqual(defaultSettings.bloom);
    host.querySelector<HTMLButtonElement>('#tab-Camera')!.click();
    const shape = host.querySelector<HTMLSelectElement>(
      'select[aria-label="Lens shape"]'
    )!;
    shape.value = String(LensShape.Texture);
    shape.dispatchEvent(new Event('change', { bubbles: true }));
    expect(input('Aperture texture')!.type).toBe('file');
    expect(host.textContent).toContain(
      'same texture shapes depth of field and bloom'
    );
  } finally {
    dispose();
    appState.setSettings(structuredClone(defaultSettings));
    host.remove();
  }
});
