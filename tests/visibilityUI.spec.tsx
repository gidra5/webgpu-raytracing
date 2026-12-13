import { expect, it } from 'vitest';
import { render } from 'solid-js/web';
import UI from '../src/UI';
import { appState, defaultSettings } from '../src/store';

it('exposes opt-in visibility diagnostics under Debug without resetting lighting history', () => {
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
          defaults: () => defaultSettings,
          cameras: () => [],
        }}
      />
    ),
    host
  );
  try {
    const debug = Array.from(host.querySelectorAll('button')).find(
      (b) => b.textContent === 'Debug'
    );
    expect(debug).toBeDefined();
    debug!.click();
    const label = Array.from(host.querySelectorAll('label')).find((l) =>
      l.textContent?.includes('Visibility boundaries (diagnostic)')
    );
    expect(label).toBeDefined();
    const revision = appState.runtime.historyRevision;
    label!.querySelector<HTMLInputElement>('input')!.click();
    expect(appState.store.debugVisibility).toBe(true);
    expect(appState.runtime.historyRevision).toBe(revision);
    appState.setRuntime('visibility', {
      available: true,
      reason: '',
      cells: 128,
      boundaryCells: 12,
      complexCells: 2,
      bytes: 2097152,
      buildMs: 4,
      queryMs: 0,
    });
    expect(host.textContent).toContain('12 boundary cells');
    expect(host.textContent).toContain('2 uncertain');
  } finally {
    dispose();
    host.remove();
    appState.setSettings({ debugVisibility: false });
  }
});
