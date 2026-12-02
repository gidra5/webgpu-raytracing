import { expect, it } from 'vitest';
import { render } from 'solid-js/web';
import UI from '../src/UI';
import MemoryReport from '../src/MemoryReport';
import { validateSampleHistoryAllocation } from '../src/shaders/sampleHistory';
import {
  appState,
  defaultSettings,
  ProjectionType,
  SampleRetention,
} from '../src/store';

it('shows allocation shares separately from real device limits without inventing total VRAM', () => {
  const host = document.createElement('div');
  const report = {
    totalBytes: 3 * 1048576,
    totalAvailableBytes: null,
    categories: [
      {
        id: 'geometry' as const,
        label: 'Mesh geometry and instances',
        bytes: 1048576,
        count: 1,
      },
      {
        id: 'history' as const,
        label: 'Sample history and GI',
        bytes: 2 * 1048576,
        count: 2,
      },
    ],
    largestBufferBytes: 1048576,
    largestStorageBufferBytes: 1048576,
    largestTextureDimension: 512,
    largestTextureLayers: 2,
    limits: {
      maxBufferSize: 8 * 1024 ** 3,
      maxStorageBufferBindingSize: 2 ** 31,
      maxTextureDimension2D: 16384,
      maxTextureArrayLayers: 2048,
    },
  };
  const dispose = render(() => <MemoryReport report={report} />, host);
  try {
    expect(host.textContent).toContain('Not reported by WebGPU');
    expect(host.textContent).toContain('3.0 MiB');
    const meter = host.querySelector<HTMLMeterElement>(
      '[aria-label="Sample history and GI share of tracked memory"]'
    )!;
    expect(meter.value / meter.max).toBeCloseTo(2 / 3);
    const buffer = host.querySelector<HTMLMeterElement>(
      '[aria-label="Largest buffer usage"]'
    )!;
    expect(buffer.max).toBe(report.limits.maxBufferSize);
    expect(buffer.value).toBe(report.largestBufferBytes);
    expect(host.querySelectorAll('input,select,button')).toHaveLength(0);
  } finally {
    dispose();
    host.remove();
  }
});
it('groups settings accessibly, validates edits, resets scene defaults, and retains disclosure state', async () => {
  appState.setSettings(structuredClone(defaultSettings));
  const host = document.createElement('div');
  document.body.append(host);
  const dispose = render(
    () => (
      <UI
        actions={{
          selectScene: async () => {},
          scenes: () => [
            { id: 'reference', name: 'Reference', available: true },
          ],
          resetCamera: () => {},
          resetSettings: () => {},
          defaults: () => ({
            ...structuredClone(defaultSettings),
            exposure: 2,
          }),
          cameras: () => [],
        }}
      />
    ),
    host
  );
  const tab = (name: string) =>
    host.querySelector<HTMLButtonElement>(`#tab-${name}`)!;
  const disclosure = (text: string) =>
    [...host.querySelectorAll('summary')].find((e) => e.textContent === text)!
      .parentElement as HTMLDetailsElement;
  const input = (text: string) =>
    [...host.querySelectorAll('label')]
      .find((e) => e.querySelector('span')?.textContent === text)!
      .querySelector<HTMLInputElement>('input')!;
  const edit = (text: string, value: string) => {
    const e = input(text);
    e.value = value;
    e.dispatchEvent(new Event('change', { bubbles: true }));
  };
  try {
    expect(tab('Scene').getAttribute('aria-selected')).toBe('true');
    expect(disclosure('Help').open).toBe(false);
    tab('Scene').dispatchEvent(
      new KeyboardEvent('keydown', { key: 'ArrowRight', bubbles: true })
    );
    expect(tab('Camera').getAttribute('aria-selected')).toBe('true');
    expect(document.activeElement).toBe(tab('Camera'));
    expect(host.textContent).not.toContain('Panini distance');
    appState.setSettings({ camera: { projectionType: ProjectionType.Panini } });
    expect(input('Panini distance')).toBeTruthy();
    edit('Aperture radius', '0.1');
    expect(input('Focus distance')).toBeTruthy();
    tab('Render').click();
    disclosure('Reprojection').open = true;
    expect(disclosure('Reprojection').querySelector('fieldset')!.disabled).toBe(
      true
    );
    edit('Retained samples per pixel / layer (N)', '12');
    expect(appState.store.gBuffer.samples).toBe(12);
    const policy = [...host.querySelectorAll('label')]
      .find((e) => e.querySelector('span')?.textContent === 'Retention policy')!
      .querySelector('select')!;
    policy.value = String(SampleRetention.KeepFirst);
    policy.dispatchEvent(new Event('change', { bubbles: true }));
    expect(appState.store.gBuffer.policy).toBe(SampleRetention.KeepFirst);
    appState.setSettings({ gBuffer: { samples: 1 } });
    const removeValidator = appState.validateSettings((settings) => {
      validateSampleHistoryAllocation(1920, 1080, 2, settings.gBuffer.samples, {
        maxTextureDimension2D: 16384,
        maxBufferSize: 2147483644,
        maxStorageBufferBindingSize: 2147483644,
      });
    });
    try {
      [...host.querySelectorAll<HTMLButtonElement>('button')]
        .find((e) => e.textContent === 'Reset sample history')!
        .click();
      expect(appState.store.gBuffer.samples).toBe(
        defaultSettings.gBuffer.samples
      );
      expect(appState.store.gBuffer.policy).toBe(
        defaultSettings.gBuffer.policy
      );
      edit('Retained samples per pixel / layer (N)', '16');
      expect(appState.store.gBuffer.samples).toBe(
        defaultSettings.gBuffer.samples
      );
      expect(appState.runtime.error).toContain('per buffer');
      expect(input('Retained samples per pixel / layer (N)').value).toBe(
        String(defaultSettings.gBuffer.samples)
      );
    } finally {
      removeValidator();
    }
    expect(host.textContent).not.toContain('Texture budget (MiB)');
    expect(host.textContent).not.toContain('History budget (MiB)');
    expect(host.textContent).not.toContain('Texture limit (px)');
    appState.setRuntime('counter', 10);
    edit('Exposure multiplier', '3');
    expect(appState.store.exposure).toBe(3);
    expect(appState.runtime.counter).toBe(10);
    [...host.querySelectorAll<HTMLButtonElement>('button')]
      .find((e) => e.textContent === 'Reset display')!
      .click();
    expect(appState.store.exposure).toBe(2);
    edit('Bounces', '17');
    expect(appState.store.bouncesDepth).toBe(defaultSettings.bouncesDepth);
    edit('Bounces', '6');
    expect(appState.store.bouncesDepth).toBe(6);
    expect(appState.runtime.counter).toBe(0);
    tab('Scene').click();
    tab('Render').click();
    appState.setRuntime('sceneId', 'another-scene');
    expect(disclosure('Reprojection').open).toBe(true);
    expect(tab('Render').getAttribute('aria-selected')).toBe('true');
    expect(document.pointerLockElement).toBe(null);
  } finally {
    dispose();
    host.remove();
    appState.setSettings(structuredClone(defaultSettings));
    appState.setRuntime('sceneId', 'reference');
  }
});
