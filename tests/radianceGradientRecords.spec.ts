import { expect, it } from 'vitest';
import { makeShaderDataDefinitions } from 'webgpu-utils';

import { sparseHistoryLayout, sparseRecordFields } from '../src/sparseHistory';
import { sampleHistoryTypes } from '../src/shaders/sampleHistory';
import {
  cacheRecordWords,
  createAppState,
  defaultSettings,
  normalizeSettings,
  ProjectionType,
  SampleRetention,
  usesRadianceGradients,
  usesAdaptiveCache,
  usesRadianceJacobian,
  usesRadianceHessian,
} from '../src/store';
import { raySchedulerActive } from '../src/rays/settings';

const layouts = [false, true].flatMap((gi) =>
  [false, true].flatMap((priority) =>
    [false, true].flatMap((gradients) =>
      [false, true].map((hessians) => ({
        gi,
        priority,
        gradients,
        hessians,
        words:
          17 +
          Number(priority) +
          (gi ? 3 : 0) +
          (gradients ? 12 : 0) +
          (hessians ? 30 : 0),
      }))
    )
  )
);
const variants = layouts.map((layout) => layout.words);

it('keeps geometry and GI offsets stable in directional and gradient records', () => {
  expect(new Set(variants).size).toBe(16);
  for (const { words, gi, priority, gradients, hessians } of layouts) {
    const fields = sparseRecordFields(words),
      base = 17 + Number(priority) + (gi ? 3 : 0);
    expect(fields).toEqual({
      gi,
      priority,
      state: 16 + Number(priority),
      flags: 18 + Number(priority),
      error: 19 + Number(priority),
      gradients,
      gradient: base,
      hessians,
      hessian: base + (gradients ? 12 : 0),
      derivatives: gradients || hessians,
      directional: true,
      physical: false,
      direction: 9 + Number(priority),
      optical: 0,
      connection: 0,
      dimensions: 4,
    });
  }
});

it('declares gradient members only in extended logical records', () => {
  for (const words of variants) {
    const { priority, gradients, hessians } = sparseRecordFields(words);
    const layout = sparseHistoryLayout(
        [{ width: 1, height: 1, layers: 1 }],
        1,
        words
      ),
      definitions = makeShaderDataDefinitions(
        sampleHistoryTypes(1, 1, false, true, priority, layout)
      );
    expect(
      'radianceGradientU' in definitions.structs.HistorySample.fields
    ).toBe(gradients);
    expect(
      'radianceGradientV' in definitions.structs.HistorySample.fields
    ).toBe(gradients);
    for (const suffix of ['UU', 'UV', 'VU', 'VV'])
      expect(
        'radianceHessian' + suffix in definitions.structs.HistorySample.fields
      ).toBe(hessians);
  }
});

it('rebuilds only actual record-stride transitions while keeping budget and reconstruction edits continuous', () => {
  const state = createAppState();
  try {
    state.setSettings({
      rayBudget: { enabled: true },
      reprojection: { enabled: true, secondaryPlanes: true },
      motionBlur: { enabled: false },
      gi: { enabled: true },
      reconstructionOptions: { storeJacobian: true, storeHessian: false },
      camera: {
        circleOfConfusion: 0,
        projectionType: ProjectionType.Perspective,
      },
    });
    const initial = state.runtime.historyRevision;
    state.setSettings({
      rayBudget: {
        ...state.store.rayBudget,
        fixed: state.store.rayBudget.fixed + 7,
      },
    });
    expect(state.runtime.historyRevision).toBe(initial);
    state.setSettings({
      reconstructionOptions: {
        uvGradientFill: !state.store.reconstructionOptions.uvGradientFill,
      },
    });
    expect(state.runtime.historyRevision).toBe(initial);
    expect(state.setSettings({ rayBudget: { enabled: false } })).toBe(
      'resources'
    );
    expect(state.runtime.historyRevision).toBe(initial + 1);
    state.setSettings({
      rayBudget: {
        ...state.store.rayBudget,
        fixed: state.store.rayBudget.fixed + 11,
      },
    });
    expect(state.runtime.historyRevision).toBe(initial + 1);
    expect(state.setSettings({ rayBudget: { enabled: true } })).toBe(
      'resources'
    );
    expect(state.runtime.historyRevision).toBe(initial + 2);
    expect(
      state.setSettings({
        reconstructionOptions: { storeJacobian: false, storeHessian: false },
      })
    ).toBe('resources');
    expect(state.runtime.historyRevision).toBe(initial + 3);
    expect(raySchedulerActive(state.store)).toBe(true);
    expect(usesRadianceGradients(state.store)).toBe(false);
    expect(
      state.setSettings({ reconstructionOptions: { storeHessian: true } })
    ).toBe('resources');
    expect(state.runtime.historyRevision).toBe(initial + 4);
    expect(
      state.setSettings({ reconstructionOptions: { storeJacobian: true } })
    ).toBe('resources');
    expect(state.runtime.historyRevision).toBe(initial + 5);
    expect(
      state.setSettings({ reconstructionOptions: { storeHessian: false } })
    ).toBe('resources');
    expect(state.runtime.historyRevision).toBe(initial + 6);
  } finally {
    state.disposeState();
  }
});

it('scopes gradient payloads to adaptive cache consumers and requested derivative fields', () => {
  const adaptive = normalizeSettings(defaultSettings, {
    rayBudget: { enabled: true },
    reprojection: {
      enabled: true,
      secondaryPlanes: true,
      secondaryViews: true,
    },
    camera: {
      projectionType: ProjectionType.Perspective,
      circleOfConfusion: 0,
    },
    motionBlur: { enabled: false },
    gBuffer: { policy: SampleRetention.KeepFirst },
    gi: { enabled: true },
    reconstructionOptions: { storeJacobian: true, storeHessian: false },
  });
  expect(usesRadianceGradients(adaptive)).toBe(true);
  expect(raySchedulerActive(adaptive)).toBe(true);
  expect(cacheRecordWords(adaptive)).toBe(32);
  expect(defaultSettings.reconstructionOptions.storeJacobian).toBe(true);
  expect(typeof defaultSettings.reconstructionOptions.storeHessian).toBe(
    'boolean'
  );
  expect(() =>
    normalizeSettings(adaptive, {
      reconstructionOptions: { storeJacobian: 0 as never },
    })
  ).toThrow('storeJacobian');
  expect(() =>
    normalizeSettings(adaptive, {
      reconstructionOptions: { storeHessian: 1 as never },
    })
  ).toThrow('storeHessian');
  for (const { gi, priority, gradients, hessians, words } of layouts) {
    const settings = normalizeSettings(adaptive, {
      gi: { enabled: gi },
      gBuffer: {
        policy: priority
          ? SampleRetention.UniformReservoir
          : SampleRetention.KeepFirst,
      },
      reconstructionOptions: {
        cacheFill: !gi,
        storeJacobian: gradients,
        storeHessian: hessians,
      },
    });
    expect(cacheRecordWords(settings)).toBe(words);
    expect(usesAdaptiveCache(settings)).toBe(true);
    expect(raySchedulerActive(settings)).toBe(true);
    expect(usesRadianceGradients(settings)).toBe(gradients || hessians);
    expect(usesRadianceJacobian(settings)).toBe(gradients);
    expect(usesRadianceHessian(settings)).toBe(hessians);
  }
  expect(
    cacheRecordWords(
      normalizeSettings(adaptive, {
        reconstructionOptions: { uvGradientFill: true },
        gBuffer: { policy: SampleRetention.UniformReservoir },
      })
    )
  ).toBe(33);
  expect(
    cacheRecordWords(normalizeSettings(adaptive, { gi: { enabled: false } }))
  ).toBe(17);
  for (const patch of [
    { rayBudget: { enabled: false } },
    { reprojection: { secondaryPlanes: false, secondaryViews: false } },
    { camera: { circleOfConfusion: 0.1 } },
    { camera: { projectionType: ProjectionType.Orthographic } },
    { motionBlur: { enabled: true } },
  ]) {
    const compatibility = normalizeSettings(adaptive, patch);
    expect(usesRadianceGradients(compatibility)).toBe(false);
    expect(raySchedulerActive(compatibility)).toBe(false);
    expect(cacheRecordWords(compatibility)).toBe(9);
  }
});
