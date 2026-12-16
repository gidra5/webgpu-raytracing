import { expect, it } from 'vitest';
import { render } from 'solid-js/web';
import { createSignal } from 'solid-js';
import { page } from '@vitest/browser/context';
import { recordLayout } from '../src/memoryLayout';
import { defs } from '../src/shaders/structs';
import UI from '../src/UI';
import { testSettings as defaultSettings } from './support/appState';
import { validateSampleHistoryAllocation } from '../src/shaders/sampleHistory';
import MemoryReport from '../src/MemoryReport';
import {
  appState,
  ProjectionType,
  ReconstructionFilter,
  EMAMotionMode,
  SampleRetention,
  SamplingMethod,
  MeshLightSampling,
  VisibilityMode,
} from '../src/store';
it('keeps rendering pause and resume available when settings are collapsed', () => {
  appState.setRuntime({ counter: 12, loadingTitle: null });
  const [paused, setPaused] = createSignal(false);
  const host = document.createElement('div');
  document.body.append(host);
  const dispose = render(
    () => (
      <UI
        actions={{
          renderPaused: paused,
          toggleRendering: () => setPaused(!paused()),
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
    host
      .querySelector<HTMLButtonElement>('[aria-label="Pause rendering"]')!
      .click();
    expect(paused()).toBe(true);
    expect(host.querySelector('header small')!.textContent).toBe(
      'Paused · 12 frames'
    );
    host
      .querySelector<HTMLButtonElement>('[aria-label="Collapse settings"]')!
      .click();
    const resume = host.querySelector<HTMLButtonElement>(
      '[aria-label="Resume rendering"]'
    )!;
    expect(resume.closest('[hidden]')).toBeNull();
    resume.click();
    expect(paused()).toBe(false);
    expect(appState.runtime.counter).toBe(12);
    expect(host.querySelector('[aria-label="Pause rendering"]')).not.toBeNull();
  } finally {
    dispose();
    host.remove();
    appState.setRuntime('counter', 0);
  }
});
it('allows scene and asset-detail changes during loading and shows the requested scene', () => {
  appState.setRuntime({
    sceneId: 'reference',
    loadingTitle: 'Preparing shaders…',
  });
  const [selected, setSelected] = createSignal('reference');
  const [quality, setQuality] = createSignal<'full' | 'preview'>('full');
  const choices: string[] = [];
  const host = document.createElement('div');
  document.body.append(host);
  const dispose = render(
    () => (
      <UI
        actions={{
          selectedScene: selected,
          selectScene: async (id) => {
            setSelected(id);
            choices.push(id);
          },
          quality,
          setQuality: async (profile) => {
            setQuality(profile);
            choices.push(`${selected()}:${profile}`);
          },
          scenes: () => [
            { id: 'reference', name: 'Reference', available: true },
            { id: 'bistro', name: 'Bistro', available: true },
          ],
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
    const inputs = [
      ...host.querySelectorAll<HTMLSelectElement>('#panel-Scene label select'),
    ];
    const scene = inputs.find((s) =>
      s.parentElement?.textContent?.startsWith('Scene')
    )!;
    const detail = inputs.find((s) =>
      s.parentElement?.textContent?.startsWith('Asset detail')
    )!;
    expect(scene.disabled).toBe(false);
    expect(detail.disabled).toBe(false);
    scene.value = 'bistro';
    scene.dispatchEvent(new Event('change', { bubbles: true }));
    detail.value = 'preview';
    detail.dispatchEvent(new Event('change', { bubbles: true }));
    appState.setRuntime('sceneId', 'reference');
    expect(choices).toEqual(['bistro', 'bistro:preview']);
    expect(scene.value).toBe('bistro');
    expect(detail.value).toBe('preview');
  } finally {
    dispose();
    host.remove();
    appState.setRuntime({ sceneId: 'reference', loadingTitle: null });
  }
});
it('edits adaptive dispatch sizes without resetting history and fits the narrow performance budget panel', async () => {
  const adaptiveDefaults = {
    ...structuredClone(defaultSettings),
    rayBudget: { ...defaultSettings.rayBudget, enabled: true },
    reprojection: { ...defaultSettings.reprojection, secondaryPlanes: true },
  };
  appState.setSettings(adaptiveDefaults);
  const host = document.createElement('div');
  document.body.append(host);
  const original = { width: window.innerWidth, height: window.innerHeight };
  const dispose = render(
    () => (
      <UI
        actions={{
          selectScene: async () => {},
          scenes: () => [],
          resetCamera: () => {},
          resetSettings: () => {},
          defaults: () => adaptiveDefaults,
          cameras: () => [],
        }}
      />
    ),
    host
  );
  try {
    host.querySelector<HTMLButtonElement>('#tab-Render')!.click();
    const section = [...host.querySelectorAll('summary')].find(
      (s) => s.textContent === 'Performance budget'
    )!.parentElement as HTMLDetailsElement;
    section.open = true;
    for (const label of [
      'Adaptive ray scheduling',
      'Target FPS',
      'Tracked memory target (MiB)',
      'Stable point pool limit (MiB)',
      'Patch probes (%)',
      'Image probes (%)',
    ]) {
      const matches = [...host.querySelectorAll('label')].filter(
        (l) => l.querySelector('span')?.textContent === label
      );
      expect(matches, label).toHaveLength(1);
      expect(section.contains(matches[0]), label).toBe(true);
    }
    const revision = appState.runtime.historyRevision;
    expect(host.querySelector('[aria-label="Budget unit"]')).toBeNull();
    const scaling = host.querySelector<HTMLSelectElement>(
      '[aria-label="Budget scaling"]'
    )!;
    scaling.value = 'fixed';
    scaling.dispatchEvent(new Event('change', { bubbles: true }));
    const fixed = [...section.querySelectorAll('label')]
      .find((l) => l.textContent?.includes('Sampling/GI jobs per frame'))!
      .querySelector('input')!;
    fixed.value = '7';
    fixed.dispatchEvent(new Event('change', { bubbles: true }));
    expect(appState.store.rayBudget.fixed).toBe(7);
    const paths = [...host.querySelectorAll('#panel-Render summary')].find(
      (s) => s.textContent === 'Path connections'
    )!.parentElement as HTMLDetailsElement;
    expect(paths.parentElement).toBe(section.parentElement);
    paths.open = true;
    const connectionSize = [...paths.querySelectorAll('label')]
      .find((l) => l.textContent?.includes('Max connection size'))!
      .querySelector('input')!;
    expect(connectionSize.value).toBe('4');
    connectionSize.value = '2';
    connectionSize.dispatchEvent(new Event('change', { bubbles: true }));
    expect(appState.store.pathCache.maxConnectionSize).toBe(2);
    const clustering = [...paths.querySelectorAll('label')]
      .find((l) => l.textContent?.includes('Cluster fully connected paths'))!
      .querySelector('input')!;
    expect(clustering.checked).toBe(true);
    const maxSize = [...paths.querySelectorAll('label')]
      .find((l) => l.textContent?.includes('Max cluster size'))!
      .querySelector('input')!;
    expect(maxSize.value).toBe('4');
    maxSize.value = '8';
    maxSize.dispatchEvent(new Event('change', { bubbles: true }));
    expect(appState.store.pathCache.maxClusterSize).toBe(8);
    const clusterLimit = [...section.querySelectorAll('label')]
      .find((l) => l.textContent?.includes('Cluster storage limit'))!
      .querySelector('input')!;
    expect(clusterLimit.value).toBe('1024');
    clusterLimit.value = '23';
    clusterLimit.dispatchEvent(new Event('change', { bubbles: true }));
    expect(appState.store.pathCache.clusterCapacity).toBe(23);
    expect(
      paths.querySelector<HTMLSelectElement>(
        '[aria-label="Cluster retention"]'
      )!.value
    ).toBe('mutual-throughput');
    clustering.click();
    expect(appState.store.pathCache.clustering).toBe(false);
    const jobShare = [...section.querySelectorAll('label')]
      .find((l) => l.textContent?.includes('Path job share'))!
      .querySelector('input')!;
    jobShare.value = '10';
    jobShare.dispatchEvent(new Event('change', { bubbles: true }));
    expect(appState.store.pathCache.percent).toBe(10);
    const limit = [...section.querySelectorAll('label')]
      .find((l) => l.textContent?.includes('Path connection limit'))!
      .querySelector('input')!;
    limit.value = '123';
    limit.dispatchEvent(new Event('change', { bubbles: true }));
    expect(appState.store.pathCache.capacity).toBe(123);
    expect(
      paths.querySelector<HTMLSelectElement>('[aria-label="Path retention"]')!
        .value
    ).toBe('throughput');
    paths.querySelector<HTMLButtonElement>('button.reset')!.click();
    expect(appState.store.pathCache).toEqual({
      ...defaultSettings.pathCache,
      percent: 10,
      capacity: 123,
      clusterCapacity: 23,
    });
    expect(appState.store.rayBudget.fixed).toBe(7);
    section.querySelector<HTMLButtonElement>('button.reset')!.click();
    expect(appState.store.pathCache).toEqual(defaultSettings.pathCache);
    expect(appState.store.rayBudget).toEqual(adaptiveDefaults.rayBudget);
    expect(appState.runtime.historyRevision).toBe(revision);
    expect(section.textContent).not.toContain('lighting queries');
    expect(section.textContent).not.toContain('credits');
    await page.viewport(320, 480);
    await new Promise((r) => requestAnimationFrame(r));
    const scroll = host.querySelector<HTMLElement>('.settings-scroll')!;
    expect(scroll.scrollWidth).toBeLessThanOrEqual(scroll.clientWidth);
  } finally {
    dispose();
    host.remove();
    await page.viewport(original.width, original.height);
    appState.setSettings(structuredClone(defaultSettings));
    appState.setRuntime('rays', { allowance: 0 });
  }
});
it('shows allocation shares separately from real device limits without inventing total VRAM', () => {
  const host = document.createElement('div');
  const report = {
    totalBytes: 3 * 1048576,
    totalAvailableBytes: null,
    resources: [
      {
        id: 1,
        label: 'Triangle data',
        kind: 'Buffer' as const,
        category: 'geometry' as const,
        bytes: 1048576,
        description: 'STORAGE',
        layout: recordLayout('Triangles', defs.structs.Face, 3),
      },
    ],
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
    expect(host.textContent).toContain('Triangle data · 1.0 MiB · 33.3%');
    expect(host.textContent).toContain('3 records × 96 B');
    expect(host.textContent).toContain('materialIdx');
    expect(host.textContent).toContain('Alignment padding');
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
    tab('Render').click();
    disclosure('Sampling').open = true;
    const meshLight = host.querySelector<HTMLSelectElement>(
      'select[aria-label="Mesh light sampling"]'
    )!;
    meshLight.value = String(MeshLightSampling.AreaBRDFMixture);
    appState.setRuntime('counter', 10);
    meshLight.dispatchEvent(new Event('change', { bubbles: true }));
    expect(appState.store.meshLightSampling).toBe(
      MeshLightSampling.AreaBRDFMixture
    );
    expect(appState.runtime.counter).toBe(0);
    [...host.querySelectorAll('button')]
      .find((e) => e.textContent === 'Reset sampling')!
      .click();
    expect(appState.store.meshLightSampling).toBe(
      defaultSettings.meshLightSampling
    );
    for (const [label, panel] of [
      ['Mesh light sampling', 'Render'],
      ['Sampling pattern', 'Render'],
      ['Shading model', 'Scene'],
      ['Surface normals', 'Scene'],
    ])
      expect(
        host
          .querySelector(`select[aria-label="${label}"]`)!
          .closest('[role="tabpanel"]')!.id
      ).toBe('panel-' + panel);
    expect(disclosure('Quality').closest('[role="tabpanel"]')!.id).toBe(
      'panel-Render'
    );
    expect(
      disclosure('Stochastic bloom').closest('[role="tabpanel"]')!.id
    ).toBe('panel-Camera');
    expect(disclosure('Motion blur').closest('[role="tabpanel"]')!.id).toBe(
      'panel-Camera'
    );
    const retention = host.querySelector(
      'section[aria-label="Viewport observations and sample retention"]'
    )!;
    expect(retention).toBeTruthy();
    expect(retention.querySelector('summary')).toBeNull();
    expect(retention.closest('details')).toBe(disclosure('Reprojection'));
    input('Visibility RR (experimental)').click();
    expect(appState.store.sampling.visibilityMode).toBe(
      VisibilityMode.AssumeVisible
    );
    edit('Visibility check probability', '0.5');
    expect(appState.store.sampling.visibilityCheckProbability).toBe(0.5);
    input('Ratio visibility RR (experimental)').click();
    expect(appState.store.sampling.visibilityMode).toBe(VisibilityMode.RatioRR);
    expect(input('Visibility RR (experimental)').checked).toBe(false);
    edit('Ratio cell size (world units)', '0.2');
    input('Direct visibility ratio (approximate)').click();
    expect(appState.store.sampling.visibilityMode).toBe(
      VisibilityMode.RatioScale
    );
    expect(input('Ratio visibility RR (experimental)').checked).toBe(false);
    input('Direct visibility ratio (approximate)').click();
    expect(appState.store.sampling.visibilityMode).toBe(VisibilityMode.Off);
    expect(
      host.querySelector('input[aria-label="Visibility check probability"]')
    ).toBeNull();
    tab('Scene').click();
    expect(disclosure('Help').open).toBe(false);
    tab('Scene').dispatchEvent(
      new KeyboardEvent('keydown', { key: 'ArrowRight', bubbles: true })
    );
    expect(tab('Camera').getAttribute('aria-selected')).toBe('true');
    expect(document.activeElement).toBe(tab('Camera'));
    expect(host.textContent).not.toContain('Panini distance');
    appState.setSettings({
      camera: {
        projectionType: ProjectionType.Panini,
      },
    });
    expect(input('Panini distance')).toBeTruthy();
    edit('Aperture radius', '0.1');
    expect(input('Focus distance')).toBeTruthy();
    tab('Render').click();
    const planes = input('Secondary rescue planes'),
      views = input('Secondary views');
    const planesBefore = appState.store.reprojection.secondaryPlanes;
    views.checked = true;
    views.dispatchEvent(new Event('change', { bubbles: true }));
    expect(appState.store.reprojection.secondaryViews).toBe(true);
    expect(appState.store.reprojection.secondaryPlanes).toBe(planesBefore);
    planes.checked = !planesBefore;
    planes.dispatchEvent(new Event('change', { bubbles: true }));
    expect(appState.store.reprojection.secondaryViews).toBe(true);
    views.checked = false;
    views.dispatchEvent(new Event('change', { bubbles: true }));
    expect(appState.store.reprojection.secondaryViews).toBe(false);
    appState.setSettings({ reprojection: { secondaryPlanes: planesBefore } });
    const pattern = host.querySelector<HTMLSelectElement>(
      'select[aria-label="Sampling pattern"]'
    )!;
    expect(pattern.options).toHaveLength(6);
    expect([...pattern.options].map((x) => x.textContent)).toContain(
      'R sequence (Roberts)'
    );
    expect([...pattern.options].map((x) => x.textContent)).toContain(
      'Scrambled Sobol'
    );
    const samplingRevision = appState.runtime.historyRevision;
    pattern.value = String(SamplingMethod.STBN);
    pattern.dispatchEvent(new Event('change', { bubbles: true }));
    expect(appState.store.sampling.method).toBe(SamplingMethod.STBN);
    expect(appState.runtime.historyRevision).toBeGreaterThan(samplingRevision);
    pattern
      .closest('details')!
      .querySelector<HTMLButtonElement>('button.reset')!
      .click();
    expect(appState.store.sampling.method).toBe(
      defaultSettings.sampling.method
    );
    const reconstruction = host.querySelector<HTMLSelectElement>(
      'select[aria-label="Reconstruction"]'
    )!;
    expect(
      [...reconstruction.options].map((option) => option.textContent)
    ).toEqual([
      'None',
      'Box',
      'Tent',
      'Gaussian',
      'Bilateral',
      'À-trous',
      'SVGF',
      'A-SVGF',
      'Gradient Domain',
    ]);
    reconstruction.value = String(ReconstructionFilter.ASVGF);
    reconstruction.dispatchEvent(new Event('change', { bubbles: true }));
    expect(appState.store.reconstruction).toBe(ReconstructionFilter.ASVGF);
    const reconstructionSection = reconstruction.closest('details')!;
    expect(reconstructionSection.querySelector('summary')!.textContent).toBe(
      'Reconstruction'
    );
    expect(input('Wavelet iterations').closest('details')).toBe(
      reconstructionSection
    );
    expect(input('Gradient probe spacing (px)')).toBeTruthy();
    edit('Wavelet iterations', '3');
    edit('Gradient probe spacing (px)', '4');
    expect(appState.store.reconstructionOptions.iterations).toBe(3);
    expect(appState.store.reconstructionOptions.gradientTileSize).toBe(4);
    reconstruction.value = String(ReconstructionFilter.GradientDomain);
    reconstruction.dispatchEvent(new Event('change', { bubbles: true }));
    edit('Poisson iterations', '5');
    edit('Original color weight', '0.75');
    edit('Relative contrast threshold', '0.2');
    expect(appState.store.reconstructionOptions).toMatchObject({
      poissonIterations: 5,
      poissonScreen: 0.75,
      poissonContrast: 0.2,
    });
    reconstruction.value = String(ReconstructionFilter.Gaussian);
    reconstruction.dispatchEvent(new Event('change', { bubbles: true }));
    expect(reconstructionSection.textContent).not.toContain(
      'Gradient probe spacing'
    );
    expect(reconstructionSection.textContent).not.toContain(
      'Wavelet iterations'
    );
    expect(reconstructionSection.textContent).not.toContain(
      'Poisson iterations'
    );
    edit('Spatial sigma (px)', '0.85');
    expect(appState.store.reconstructionOptions.gaussianSigma).toBe(0.85);
    reconstructionSection
      .querySelector<HTMLButtonElement>('button.reset')!
      .click();
    expect(appState.store.reconstruction).toBe(defaultSettings.reconstruction);
    expect(appState.store.reconstructionOptions).toEqual(
      defaultSettings.reconstructionOptions
    );
    expect(reconstructionSection.querySelectorAll('input')).toHaveLength(4);
    appState.setSettings({
      reconstructionOptions: { stochasticGather: false },
    });
    expect(input('Stochastic presentation gather').checked).toBe(false);
    expect(input('Stochastic presentation gather').closest('details')).toBe(
      disclosure('Quality')
    );
    expect(
      host.querySelector('input[aria-label="Gather stop probability"]')
    ).toBeNull();
    const gatherRevision = appState.runtime.historyRevision;
    input('Stochastic presentation gather').click();
    expect(appState.store.reconstructionOptions.stochasticGather).toBe(true);
    expect(input('Gather stop probability').closest('details')).toBe(
      disclosure('Quality')
    );
    edit('Gather stop probability', '0.75');
    expect(appState.store.reconstructionOptions.gatherStopProbability).toBe(
      0.75
    );
    expect(appState.runtime.historyRevision).toBe(gatherRevision);
    reconstructionSection
      .querySelector<HTMLButtonElement>('button.reset')!
      .click();
    expect(appState.store.reconstructionOptions.stochasticGather).toBe(true);
    expect(appState.store.reconstructionOptions.gatherStopProbability).toBe(
      0.75
    );
    input('Stochastic presentation gather').click();
    expect(
      host.querySelector('input[aria-label="Gather stop probability"]')
    ).toBeNull();
    disclosure('Quality')
      .querySelector<HTMLButtonElement>('button.reset')!
      .click();
    expect(appState.store.reconstructionOptions.gatherStopProbability).toBe(
      defaultSettings.reconstructionOptions.gatherStopProbability
    );
    expect(host.textContent).not.toContain('Store UV Jacobian');
    expect(host.textContent).not.toContain('Store UV Hessian');
    expect(input('Fill empty cache cells after reprojection').checked).toBe(
      defaultSettings.reconstructionOptions.cacheFill
    );
    if (input('Fill empty cache cells after reprojection').checked)
      input('Fill empty cache cells after reprojection').click();
    expect(input('Gaussian patch gap reconstruction')).toBeTruthy();
    input('Pixel color EMA').click();
    expect(input('EMA samples').valueAsNumber).toBe(
      2 / defaultSettings.reconstructionOptions.emaRate - 1
    );
    edit('EMA samples', '7');
    expect(appState.store.reconstructionOptions.emaEnabled).toBe(true);
    expect(appState.store.reconstructionOptions.emaRate).toBe(0.25);
    edit('EMA samples', '1');
    expect(appState.store.reconstructionOptions.emaRate).toBe(1);
    edit('EMA samples', '0');
    expect(input('EMA samples').valueAsNumber).toBe(1);
    expect(appState.store.reconstructionOptions.emaRate).toBe(1);
    edit('EMA samples', '99');
    expect(appState.store.reconstructionOptions.emaRate).toBe(0.02);
    expect(input('Reproject EMA history').checked).toBe(true);
    const motionMode = () =>
      host.querySelector<HTMLSelectElement>(
        'select[aria-label="EMA during movement"]'
      )!;
    motionMode().value = String(EMAMotionMode['Discard history']);
    motionMode().dispatchEvent(new Event('change', { bubbles: true }));
    expect(motionMode().selectedOptions[0].textContent).toBe('Use base rate');
    input('Reproject EMA history').click();
    expect(appState.store.reconstructionOptions.emaReprojection).toBe(false);
    expect(motionMode().selectedOptions[0].textContent).toBe('Discard history');
    expect(Number(motionMode().value)).toBe(EMAMotionMode['Discard history']);
    motionMode().value = String(EMAMotionMode['Scale rate']);
    motionMode().dispatchEvent(new Event('change', { bubbles: true }));
    edit('Movement for full replacement (px)', '4');
    expect(appState.store.reconstructionOptions.emaMotionMode).toBe(
      EMAMotionMode['Scale rate']
    );
    expect(appState.store.reconstructionOptions.emaMotionPixels).toBe(4);
    input('Reproject EMA history').click();
    expect(motionMode().selectedOptions[0].textContent).toBe('Scale rate');
    expect(input('Movement for full replacement (px)').valueAsNumber).toBe(4);
    edit('Movement for full replacement (px)', '6');
    expect(appState.store.reconstructionOptions.emaMotionPixels).toBe(6);
    expect(appState.store.reconstruction).toBe(ReconstructionFilter.None);
    input('Pixel color EMA').click();
    input('Fill unsampled pixels').click();
    expect(appState.store.reconstructionOptions.fillHoles).toBe(true);
    if (input('Gaussian patch gap reconstruction').checked)
      input('Gaussian patch gap reconstruction').click();
    const gradientRevision = appState.runtime.historyRevision;
    input('Gaussian patch gap reconstruction').click();
    expect(appState.store.reconstructionOptions.uvGradientFill).toBe(true);
    expect(appState.runtime.historyRevision).toBe(gradientRevision);
    expect(input('Gaussian patch gap reconstruction').closest('details')).toBe(
      disclosure('Reconstruction')
    );
    const cacheFillRevision = appState.runtime.historyRevision;
    expect(input('Fill empty cache cells after reprojection').checked).toBe(
      false
    );
    input('Fill empty cache cells after reprojection').click();
    expect(appState.store.reconstructionOptions.cacheFill).toBe(true);
    expect(appState.store.reconstructionOptions.uvGradientFill).toBe(true);
    expect(input('Gaussian patch gap reconstruction').checked).toBe(true);
    expect(input('Gaussian patch gap reconstruction').disabled).toBe(true);
    expect(appState.runtime.historyRevision).toBe(cacheFillRevision);
    expect(
      input('Fill empty cache cells after reprojection').closest('details')
    ).toBe(disclosure('Reconstruction'));
    expect(() =>
      appState.setSettings({ reconstructionOptions: { cacheFill: 1 as any } })
    ).toThrow('Invalid reconstruction option');
    expect(appState.store.reconstructionOptions.cacheFill).toBe(true);
    input('Fill empty cache cells after reprojection').click();
    expect(appState.store.reconstructionOptions.cacheFill).toBe(false);
    expect(input('Gaussian patch gap reconstruction').disabled).toBe(false);
    expect(appState.store.reconstructionOptions.uvGradientFill).toBe(true);
    input('Gaussian patch gap reconstruction').click();
    expect(appState.store.reconstructionOptions.uvGradientFill).toBe(false);
    edit('Hole-filling passes', '3');
    edit('First hole-filling step (px)', '2');
    edit('Hole-filling step multiplier', '3');
    input('Infer geometry from immediate neighbors').click();
    edit('Minimum agreeing neighbors', '6');
    expect(appState.store.reconstructionOptions.holeIterations).toBe(3);
    expect(appState.store.reconstructionOptions.holeFirstStep).toBe(2);
    expect(appState.store.reconstructionOptions.holeStepScale).toBe(3);
    expect(appState.store.reconstructionOptions.neighborAnchors).toBe(true);
    expect(appState.store.reconstructionOptions.neighborMinimum).toBe(6);

    expect(appState.store.reconstruction).toBe(ReconstructionFilter.None);
    input('Fill unsampled pixels').click();

    expect(input('Check cached sample visibility').checked).toBe(false);
    expect(input('Gather radius (pixels)').value).toBe(
      String(defaultSettings.reprojection.searchRadius)
    );
    edit('Gather radius (pixels)', '0.25');
    expect(appState.store.reprojection.searchRadius).toBe(0.25);
    expect(input('Surface matching tolerance')).toBeTruthy();
    const visibilityRevision = appState.runtime.historyRevision;
    input('Check cached sample visibility').click();
    expect(appState.store.reprojection.visibilityCheck).toBe(true);
    expect(input('Surface matching tolerance')).toBeTruthy();
    expect(appState.runtime.historyRevision).toBe(visibilityRevision);
    input('Check cached sample visibility').click();
    expect(host.textContent).not.toContain('Split-float projection');
    const rescueEnabled = input('Secondary rescue planes').checked;
    if (!rescueEnabled) input('Secondary rescue planes').click();
    expect(host.textContent).not.toContain('Preserve unassigned samples');
    edit('Neighbor samples per cell (N_neighbors)', '2');
    edit('Reprojection-only grace samples (N_grace)', '3');
    expect(appState.store.gBuffer.neighborSamples).toBe(2);
    expect(appState.store.gBuffer.graceSamples).toBe(3);
    if (input('Secondary rescue planes').checked)
      input('Secondary rescue planes').click();
    expect(host.querySelector('#panel-Debug')?.textContent).not.toContain(
      'Depth bins'
    );
    for (const name of [
      'Camera-ray depth peels',
      'Base retained samples per cell (N)',
      'Reprojection capacity multiplier',
      'Linear depth range b (world units)',
    ]) {
      expect(input(name).closest('[role="tabpanel"]')?.id).toBe('panel-Render');
      expect(disclosure('Reprojection').contains(input(name))).toBe(true);
      expect(host.textContent).not.toContain('Multiview cache.');
    }
    edit('Reprojection capacity multiplier', '3');
    edit('Linear depth range b (world units)', '6.5');
    expect(appState.store.multiview.reprojectionCapacityScale).toBe(3);
    expect(appState.store.multiview.linearRange).toBe(6.5);
    input('Secondary views').click();
    expect(host.textContent).not.toContain('Secondary view layout');
    expect(host.textContent).not.toContain('Depth axis D');
    expect(input('Cache layer resolution scale').value).toBe(
      String(defaultSettings.reprojection.layerResolutionScale)
    );
    edit('Cache layer resolution scale', '0.6');
    expect(appState.store.reprojection.layerResolutionScale).toBe(0.6);
    expect(
      disclosure('Reprojection').contains(input('Cache layer resolution scale'))
    ).toBe(true);
    expect(
      [...host.querySelectorAll('summary')].some(
        (e) => e.textContent === 'Multiview cache'
      )
    ).toBe(false);
    input('Secondary views').click();
    const probabilityRevision = appState.runtime.historyRevision;
    expect(input('Pixel rendering probability').closest('details')).toBe(
      disclosure('Performance budget')
    );
    edit('Pixel rendering probability', '0.25');
    expect(appState.store.pixelRenderProbability).toBe(0.25);
    expect(appState.runtime.historyRevision).toBe(probabilityRevision);
    edit('Pixel rendering probability', '-0.1');
    expect(appState.store.pixelRenderProbability).toBe(0.25);
    edit('Pixel rendering probability', '0.01');
    expect(input('Pixel rendering probability').validity.valid).toBe(true);
    expect(appState.store.pixelRenderProbability).toBe(0.01);
    disclosure('Reprojection').open = true;
    expect(disclosure('Reprojection').querySelector('fieldset')!.disabled).toBe(
      false
    );
    edit('Base retained samples per cell (N)', '12');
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
        .find(
          (e) =>
            e.textContent === 'Reset viewport observations and sample retention'
        )!
        .click();
      expect(appState.store.gBuffer.samples).toBe(
        defaultSettings.gBuffer.samples
      );
      expect(appState.store.gBuffer.policy).toBe(
        defaultSettings.gBuffer.policy
      );
      expect(appState.store.multiview.reprojectionCapacityScale).toBe(
        defaultSettings.multiview.reprojectionCapacityScale
      );
      expect(appState.store.multiview.linearRange).toBe(
        defaultSettings.multiview.linearRange
      );
      edit('Base retained samples per cell (N)', '16');
      expect(appState.store.gBuffer.samples).toBe(
        defaultSettings.gBuffer.samples
      );
      expect(appState.runtime.error).toContain('per buffer');
      expect(input('Base retained samples per cell (N)').value).toBe(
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
    expect(appState.store.gi.bouncesDepth).toBe(
      defaultSettings.gi.bouncesDepth
    );
    edit('Bounces', '6');
    expect(appState.store.gi.bouncesDepth).toBe(6);
    expect(appState.runtime.counter).toBe(0);
    tab('Scene').click();
    tab('Render').click();
    appState.setRuntime('sceneId', 'another-scene');
    expect(disclosure('Reprojection').open).toBe(true);
    expect(tab('Render').getAttribute('aria-selected')).toBe('true');
    expect(document.pointerLockElement).toBe(null);
    tab('Memory').click();
    expect(tab('Memory').getAttribute('aria-selected')).toBe('true');
    expect(host.querySelector('#panel-Memory')!.hasAttribute('hidden')).toBe(
      false
    );
    expect(host.querySelector('#panel-Render')!.textContent).not.toContain(
      'Tracked allocations'
    );
    tab('Debug').click();
    const stats = input('Detailed cache statistics');
    expect(stats.checked).toBe(false);
    expect(host.textContent).not.toContain('Occupancy and memory by layer');
    const statsRevision = appState.runtime.historyRevision;
    stats.click();
    expect(appState.store.debugCacheStatistics).toBe(true);
    expect(host.textContent).toContain('Occupancy and memory by layer');
    expect(appState.runtime.historyRevision).toBe(statsRevision);
    stats.click();
    expect(appState.store.debugCacheStatistics).toBe(false);
    expect(host.textContent).not.toContain('Occupancy and memory by layer');
    const viewport = { width: window.innerWidth, height: window.innerHeight };
    const samplingStatus = { ...appState.runtime.sampling };
    appState.setRuntime('sampling', {
      ...samplingStatus,
      active: SamplingMethod.FAST,
      profile:
        'Gaussian sigma 1 / EMA alpha=0.1 beta=0.1 / separate 0.5; IS-FAST UniformCircle lens',
    });
    host.style.cssText = 'position: fixed; inset: 0;';
    try {
      await page.viewport(320, 240);
      tab('Render').click();
      for (const detail of host.querySelectorAll<HTMLDetailsElement>(
        '#panel-Render details'
      ))
        detail.open = true;
      const panel = host.querySelector<HTMLElement>('.settings-panel')!;
      const scroll = host.querySelector<HTMLElement>('.settings-scroll')!;
      expect(panel.getBoundingClientRect().bottom).toBeLessThanOrEqual(
        window.innerHeight - 8
      );
      expect(panel.getBoundingClientRect().right).toBeLessThanOrEqual(
        window.innerWidth
      );
      expect(scroll.scrollHeight).toBeGreaterThan(scroll.clientHeight);
      expect(scroll.scrollWidth).toBeLessThanOrEqual(scroll.clientWidth);
      scroll.scrollTop = scroll.scrollHeight;
      expect(scroll.scrollTop).toBeGreaterThan(0);
    } finally {
      await page.viewport(viewport.width, viewport.height);
      appState.setRuntime('sampling', samplingStatus);
    }
  } finally {
    dispose();
    host.remove();
    appState.setSettings(structuredClone(defaultSettings));
    appState.setRuntime('sceneId', 'reference');
  }
});
it('exposes directional GI scheduling controls without legacy transport', () => {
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
  const label = (name: string) =>
    [...host.querySelectorAll('label')].find(
      (e) => e.querySelector('span')?.textContent === name
    );
  try {
    host.querySelector<HTMLButtonElement>('#tab-Render')!.click();
    const giSection = [...host.querySelectorAll('details')].find(
      (e) => e.querySelector('summary')?.textContent === 'GI accumulation'
    )!;
    expect(giSection.open).toBe(false);
    expect(label('Shared indirect lighting')!.closest('details')).toBe(
      giSection
    );
    const independentGI = label('Shared indirect lighting')!.querySelector(
      'input'
    )!;
    appState.setSettings({
      rayBudget: { enabled: true },
      reprojection: { enabled: true, secondaryPlanes: true },
      gi: { enabled: false },
    });
    expect(label('Directional samples')).toBeUndefined();
    expect(independentGI.disabled).toBe(false);
    independentGI.click();
    expect(appState.store.gi.enabled).toBe(true);
    expect(label('Indirect coverage')).toBeUndefined();
    expect(label('Layer connection probability')).toBeUndefined();
    expect(label('Visibility neighbors/sample')).toBeUndefined();
    expect(label('Progressive cached bounces (experimental)')).toBeUndefined();
    appState.setSettings({ reprojection: { secondaryPlanes: true } });
    expect(label('Warm start new GI points')).toBeUndefined();
    expect(label('Step gain')).toBeUndefined();
    const coherent = label('Coherent GI rays')!.querySelector('input')!;
    expect(coherent.checked).toBe(true);
    const coherenceRevision = appState.runtime.historyRevision;
    coherent.click();
    expect(appState.store.gi.coherentSampling).toBe(false);
    expect(appState.runtime.historyRevision).toBe(coherenceRevision);
    expect(label('Pair preconditioner strength')).toBeUndefined();
    expect(label('Verification probability')).toBeUndefined();
    const resolution = label('Resolution scale')!.querySelector('input')!;
    resolution.value = '0.25';
    expect(resolution.validity.valid).toBe(true);
    resolution.dispatchEvent(new Event('change', { bubbles: true }));
    expect(appState.store.resolutionScale).toBe(0.25);
    expect(
      label('Residual error EMA rate')!.querySelector('input')!.validity.valid
    ).toBe(true);
    expect(document.pointerLockElement).toBeNull();
  } finally {
    dispose();
    host.remove();
    appState.setSettings(structuredClone(defaultSettings));
  }
});
