import { describe, it, expect } from 'vitest';
import { raySchedulerActive } from '../src/rays/settings';
import {
  effectiveMeshSampling,
  visibilityOptions,
} from '../src/shaders/lighting';

it('keeps GI history when layer-pair propagation is toggled and validates its type', () => {
  const state = createAppState();
  const revision = state.runtime.historyRevision;
  try {
    state.setSettings({ gi: { layerPairPropagation: true } });
    expect(state.store.gi.layerPairPropagation).toBe(true);
    expect(state.runtime.historyRevision).toBe(revision);
    expect(() =>
      normalizeSettings(defaultSettings, {
        gi: { layerPairPropagation: 1 as never },
      })
    ).toThrow('Invalid GI layer-pair');
  } finally {
    state.disposeState();
  }
});

it('validates ray budgets and preserves lighting history when only the budget changes', () => {
  const state = createAppState();
  const revision = state.runtime.historyRevision;
  state.setSettings({
    rayBudget: { unit: 'samples', scaling: 'fixed', fixed: 7, perPixel: 0.5 },
  });
  expect(state.runtime.historyRevision).toBe(revision);
  expect(state.store.rayBudget.fixed).toBe(7);
  expect(state.store.rayBudget.unit).toBe('samples');
  expect(raySchedulerActive(state.store)).toBe(true);
  expect(() =>
    normalizeSettings(defaultSettings, {
      rayBudget: { unit: 'wrong' as never },
    })
  ).toThrow('Invalid ray budget');
  expect(() =>
    normalizeSettings(defaultSettings, { rayBudget: { perPixel: NaN } })
  ).toThrow('finite');
  state.disposeState();
});
import {
  reconstructionSteps,
  holeFillingSteps,
  reconstructionOutputIndex,
} from '../src/shaders/reconstruction';
import {
  createAppState,
  normalizeSettings,
  defaultSettings,
  classifySettings,
  ReconstructionFilter,
  EMAMotionMode,
  TransportMethod,
  TransportCorrectness,
  ShadingModel,
  MeshLightSampling,
  VisibilityMode,
  BlitView,
  ProjectionType,
  FovOrientation,
  validateCameraProjection,
  viewportSampleCapacity,
  cacheRecordWords,
  supportsSixViewRescue,
  usesRadianceGradients,
  usesRadianceJacobian,
  usesRadianceHessian,
  usesRadianceDerivativeFit,
  SampleRetention,
} from '../src/store';
describe('settings changes', () => {
  it('validates the fresh-session pause default without resetting rendering history', () => {
    const state = createAppState();
    try {
      expect(defaultSettings.startPaused).toBe(false);
      const revision = state.runtime.historyRevision;
      state.setRuntime('counter', 12);
      expect(state.setSettings({ startPaused: true })).toBe('display');
      expect(state.store.startPaused).toBe(true);
      expect(state.runtime.counter).toBe(12);
      expect(state.runtime.historyRevision).toBe(revision);
      expect(classifySettings({ startPaused: false })).toBe('display');
      expect(() => state.setSettings({ startPaused: 1 as never })).toThrow(
        'startPaused'
      );
      expect(state.store.startPaused).toBe(true);
    } finally {
      state.disposeState();
    }
  });
  it('keeps dormant derivative preferences without reserving their payload or resetting history', () => {
    const state = createAppState();
    try {
      state.setSettings({
        shadingModel: ShadingModel.MetallicRoughness,
        directionalSamples: true,
        gi: { enabled: false },
        gBuffer: { policy: SampleRetention.ReplaceOldest },
        reprojection: { pathReprojection: true },
        reconstructionOptions: { cacheFill: false, uvGradientFill: false },
      });
      expect(state.store.reconstructionOptions.storeJacobian).toBe(true);
      expect(state.store.reconstructionOptions.storeHessian).toBe(true);
      expect(cacheRecordWords(state.store)).toBe(127);
      expect(usesRadianceDerivativeFit(state.store)).toBe(false);
      const revision = state.runtime.historyRevision;
      state.setRuntime('counter', 12);
      state.setSettings({ reconstructionOptions: { storeJacobian: false } });
      state.setSettings({ reconstructionOptions: { storeJacobian: true } });
      expect(cacheRecordWords(state.store)).toBe(127);
      expect(state.runtime.counter).toBe(12);
      expect(state.runtime.historyRevision).toBe(revision);
      expect(defaultSettings.reconstructionOptions.storeJacobian).toBe(true);
      expect(defaultSettings.reconstructionOptions.storeHessian).toBe(true);
    } finally {
      state.disposeState();
    }
  });
  it.each(['legacyGI', 'cacheFill', 'uvGradientFill'] as const)(
    'allocates only requested RGB derivative fields for active %s',
    (consumer) => {
      const directional = consumer !== 'legacyGI';
      for (const jacobian of [false, true])
        for (const hessian of [false, true]) {
          const settings = normalizeSettings(defaultSettings, {
            shadingModel: directional
              ? ShadingModel.MetallicRoughness
              : ShadingModel.Diffuse,
            directionalSamples: directional,
            gi: { enabled: !directional },
            gBuffer: { policy: SampleRetention.ReplaceOldest },
            reprojection: { pathReprojection: true },
            reconstructionOptions: {
              cacheFill: consumer === 'cacheFill',
              uvGradientFill: consumer === 'uvGradientFill',
              storeJacobian: jacobian,
              storeHessian: hessian,
            },
          });
          expect(cacheRecordWords(settings)).toBe(
            (directional ? 127 : 13) +
              (jacobian ? (directional ? 12 : 6) : 0) +
              (hessian ? (directional ? 30 : 12) : 0)
          );
          expect(usesRadianceJacobian(settings)).toBe(jacobian);
          expect(usesRadianceHessian(settings)).toBe(hessian);
          expect(usesRadianceDerivativeFit(settings)).toBe(jacobian || hessian);
        }
    }
  );
  it.each(['legacyGI', 'cacheFill', 'uvGradientFill'] as const)(
    'rebuilds records and invalidates history when %s activates dormant derivatives',
    (consumer) => {
      const state = createAppState(),
        directional = consumer !== 'legacyGI';
      try {
        state.setSettings({
          shadingModel: directional
            ? ShadingModel.MetallicRoughness
            : ShadingModel.Diffuse,
          directionalSamples: directional,
          gi: { enabled: false },
          gBuffer: { policy: SampleRetention.ReplaceOldest },
          reprojection: { pathReprojection: true },
          reconstructionOptions: {
            cacheFill: false,
            uvGradientFill: false,
            storeJacobian: true,
            storeHessian: true,
          },
        });
        const compact = cacheRecordWords(state.store),
          revision = state.runtime.historyRevision;
        expect(compact).toBe(directional ? 127 : 9);
        state.setRuntime('counter', 12);
        const effect = state.setSettings(
          consumer === 'legacyGI'
            ? { gi: { enabled: true } }
            : { reconstructionOptions: { [consumer]: true } }
        );
        expect(effect).toBe('resources');
        expect(cacheRecordWords(state.store)).toBe(directional ? 169 : 31);
        expect(state.runtime.counter).toBe(0);
        expect(state.runtime.historyRevision).toBeGreaterThan(revision);
        expect(state.store.reconstructionOptions.storeJacobian).toBe(true);
        expect(state.store.reconstructionOptions.storeHessian).toBe(true);
        expect(
          state.setSettings(
            consumer === 'legacyGI'
              ? { gi: { enabled: false } }
              : { reconstructionOptions: { [consumer]: false } }
          )
        ).toBe('resources');
        expect(cacheRecordWords(state.store)).toBe(compact);
      } finally {
        state.disposeState();
      }
    }
  );
  it('validates presentation stop probability and preserves cache history', () => {
    expect(defaultSettings.reconstructionOptions.stochasticGather).toBe(false);
    expect(defaultSettings.reconstructionOptions.gatherStopProbability).toBe(
      0.5
    );
    const state = createAppState();
    const revision = state.runtime.historyRevision;
    try {
      state.setSettings({
        reconstructionOptions: {
          stochasticGather: true,
          gatherStopProbability: 0.25,
        },
      });
      expect(state.store.reconstructionOptions.stochasticGather).toBe(true);
      expect(state.store.reconstructionOptions.gatherStopProbability).toBe(
        0.25
      );
      expect(state.runtime.historyRevision).toBe(revision);
      expect(
        normalizeSettings(defaultSettings, {
          reconstructionOptions: { gatherStopProbability: -1 },
        }).reconstructionOptions.gatherStopProbability
      ).toBe(0);
      expect(
        normalizeSettings(defaultSettings, {
          reconstructionOptions: { gatherStopProbability: 2 },
        }).reconstructionOptions.gatherStopProbability
      ).toBe(1);
      expect(() =>
        normalizeSettings(defaultSettings, {
          reconstructionOptions: { gatherStopProbability: NaN },
        })
      ).toThrow('finite');
      expect(() =>
        normalizeSettings(defaultSettings, {
          reconstructionOptions: { stochasticGather: 1 as never },
        })
      ).toThrow('Invalid reconstruction option: stochasticGather');
      expect(() =>
        normalizeSettings(defaultSettings, {
          reconstructionOptions: { gatherStopProbability: '0.5' as never },
        })
      ).toThrow('Invalid reconstruction option: gatherStopProbability');
    } finally {
      state.disposeState();
    }
  });
  it('discards retired GI options from old settings without mutating the input', () => {
    const old = {
      gi: {
        progressive: false,
        coverage: 1,
        cacheSize: 32,
        walkDepth: 16,
        referencesPerPath: 8,
        coupling: 1,
        layerProbability: 0.5,
        gain: 0.6,
      },
    };
    const settings = normalizeSettings(defaultSettings, old as any);
    expect(settings.gi.gain).toBe(0.6);
    for (const key of Object.keys(old.gi).filter((k) => k !== 'gain'))
      expect(key in settings.gi).toBe(false);
    expect(old.gi.cacheSize).toBe(32);
  });
  it('uses shared cache quotas for GI while preserving the legacy GI capacity in unsupported camera modes', () => {
    const state = createAppState();
    try {
      state.setSettings({
        gi: { enabled: true },
        gBuffer: { samples: 2, neighborSamples: 3, graceSamples: 4 },
        reconstructionOptions: { storeJacobian: true, storeHessian: false },
        reprojection: {
          enabled: true,
          secondaryPlanes: true,
          secondaryViews: true,
        },
      });
      expect(supportsSixViewRescue(state.store)).toBe(true);
      expect(viewportSampleCapacity(state.store)).toBe(9);
      expect(usesRadianceGradients(state.store)).toBe(true);
      expect(cacheRecordWords(state.store)).toBe(19);
      state.setSettings({
        reprojection: { secondaryPlanes: false, secondaryViews: false },
        multiview: { reprojectionCapacityScale: 5 },
      });
      expect(viewportSampleCapacity(state.store)).toBe(2);
      expect(cacheRecordWords(state.store)).toBe(13);
      state.setSettings({
        reprojection: { secondaryPlanes: true, secondaryViews: true },
        camera: { circleOfConfusion: 0.1 },
      });
      expect(supportsSixViewRescue(state.store)).toBe(false);
      expect(viewportSampleCapacity(state.store)).toBe(2);
      state.setSettings({
        camera: { circleOfConfusion: 0 },
        gi: { enabled: false },
      });
      expect(cacheRecordWords(state.store)).toBe(9);
    } finally {
      state.disposeState();
    }
  });
  it('resolves analytic diffuse sampling independently of RR and keeps PBR/transport traced', () => {
    const state = createAppState();
    try {
      state.setSettings({
        meshLightSampling: MeshLightSampling.AnalyticDiffuse,
        sampling: { visibilityMode: VisibilityMode.Off },
      });
      expect(visibilityOptions(state.store)).toEqual([
        1,
        VisibilityMode.RatioScale,
      ]);
      state.setSettings({
        sampling: {
          visibilityMode: VisibilityMode.AssumeVisible,
          visibilityCheckProbability: 0.25,
        },
      });
      expect(visibilityOptions(state.store)).toEqual([
        0.25,
        VisibilityMode.AssumeVisible,
      ]);
      state.setSettings({
        shadingModel: ShadingModel.MetallicRoughness,
        gi: { enabled: false },
        sampling: { visibilityMode: VisibilityMode.RatioRR },
      });
      expect(visibilityOptions(state.store)).toEqual([1, VisibilityMode.Off]);
      expect(effectiveMeshSampling(state.store)).toBe(MeshLightSampling.Area);
    } finally {
      state.disposeState();
    }
  });
  it('validates visibility modes, keeps nonzero correction probability and resets incompatible history', () => {
    const state = createAppState();
    try {
      expect(state.store.sampling.visibilityMode).toBe(VisibilityMode.Off);
      state.setRuntime('counter', 12);
      state.setSettings({
        sampling: {
          visibilityMode: VisibilityMode.RatioRR,
          visibilityCheckProbability: 0,
          visibilityCellSize: 0,
          visibilityWarmup: 2.5,
        },
      });
      expect(state.runtime.counter).toBe(0);
      expect(state.store.sampling.visibilityCheckProbability).toBe(0.01);
      expect(state.store.sampling.visibilityCellSize).toBe(0.001);
      expect(state.store.sampling.visibilityWarmup).toBe(3);
      expect(() =>
        state.setSettings({
          sampling: { visibilityMode: 99 as VisibilityMode },
        })
      ).toThrow('visibility');
      expect(() =>
        state.setSettings({ sampling: { visibilityCheckProbability: NaN } })
      ).toThrow('finite');
      expect(state.store.sampling.visibilityMode).toBe(VisibilityMode.RatioRR);
    } finally {
      state.disposeState();
    }
  });
  it('changes GI warm starts without discarding converged history', () => {
    const state = createAppState();
    try {
      expect(state.store.gi.warmStart).toBe(true);
      state.setRuntime('counter', 19);
      const revision = state.runtime.historyRevision;
      state.setSettings({ gi: { warmStart: false } });
      expect(state.store.gi.warmStart).toBe(false);
      expect(state.runtime.counter).toBe(19);
      expect(state.runtime.historyRevision).toBe(revision);
      expect(classifySettings({ gi: { warmStart: false } })).toBe('display');
    } finally {
      state.disposeState();
    }
  });
  it('validates mesh-light sampling and invalidates incompatible lighting history', () => {
    const state = createAppState();
    try {
      expect(state.store.meshLightSampling).toBe(
        defaultSettings.meshLightSampling
      );
      const alternative =
        state.store.meshLightSampling === MeshLightSampling.Area
          ? MeshLightSampling.AreaBRDFMixture
          : MeshLightSampling.Area;
      state.setRuntime('counter', 12);
      state.setSettings({ meshLightSampling: alternative });
      expect(state.runtime.counter).toBe(0);
      expect(classifySettings({ meshLightSampling: alternative })).toBe(
        'history'
      );
      expect(() =>
        state.setSettings({ meshLightSampling: 99 as MeshLightSampling })
      ).toThrow('meshLightSampling');
      expect(state.store.meshLightSampling).toBe(alternative);
    } finally {
      state.disposeState();
    }
  });
  it('migrates retired multiview controls without retaining backend switches', () => {
    const state = createAppState();
    try {
      const oldViews = Array.from({ length: 6 }, () => ({
        enabled: true,
        capacity: 12,
        resolutionMode: 1,
        resolution: { u: 16, v: 16, w: 32 },
        planes: Array.from({ length: 5 }, () => ({ enabled: true, layers: 4 })),
      }));
      const input = {
        multiview: {
          enabled: true,
          selection: 1,
          worldThreshold: 0.7,
          cellThreshold: 0.8,
          views: oldViews,
          depthResolution: 512,
          limitDepthResolution: false,
        },
      };
      state.setSettings(input as any);
      expect(state.store.reprojection.secondaryViews).toBe(true);
      expect(state.store.multiview).not.toHaveProperty('enabled');
      expect(state.store.multiview).not.toHaveProperty('selection');
      expect(state.store.multiview).not.toHaveProperty('views');
      expect(state.store.multiview).not.toHaveProperty('depthResolution');
      expect(state.store.multiview).not.toHaveProperty('limitDepthResolution');
      expect(input.multiview.views[1].planes).toHaveLength(5);
      state.setSettings({
        ...input,
        reprojection: { secondaryViews: false },
      } as any);
      expect(state.store.reprojection.secondaryViews).toBe(false);
    } finally {
      state.disposeState();
    }
  });
  it('validates rescue-plane controls and resets their layout history', () => {
    const state = createAppState();
    try {
      state.setSettings({ reprojection: { secondaryDepthResolution: 64 } });
      state.setRuntime('counter', 12);
      state.setSettings({
        reprojection: {
          secondaryPlanes: true,
          secondaryDepthResolution: 127.5,
        },
      });
      expect(state.store.reprojection.secondaryDepthResolution).toBe(128);
      expect(state.runtime.counter).toBe(0);
      expect(() =>
        state.setSettings({ reprojection: { secondaryPlanes: 1 as any } })
      ).toThrow('secondary');
      expect(state.store.reprojection.secondaryPlanes).toBe(true);
      state.setRuntime('counter', 12);
      state.setSettings({ reprojection: { cellFootprint: 1.5 } });
      expect(state.store.reprojection.cellFootprint).toBe(1.5);
      expect(state.runtime.counter).toBe(12);
      state.setSettings({ gBuffer: { neighborSamples: 2.5, graceSamples: 0 } });
      expect(state.store.gBuffer.neighborSamples).toBe(3);
      expect(state.store.gBuffer.graceSamples).toBe(0);
      expect(state.runtime.counter).toBe(0);
      expect(() =>
        state.setSettings({ gBuffer: { graceSamples: NaN } })
      ).toThrow('gBuffer.graceSamples');
      const oldCapture = { reprojection: { preserveUnassigned: true } };
      state.setSettings(oldCapture as any);
      expect(state.store.reprojection).not.toHaveProperty('preserveUnassigned');
      expect(oldCapture.reprojection.preserveUnassigned).toBe(true);
      state.setSettings({ reprojection: { cellFootprint: 2.1 } });
      expect(state.store.reprojection.cellFootprint).toBe(2);
      expect(() =>
        state.setSettings({ reprojection: { cellFootprint: NaN } })
      ).toThrow('reprojection.cellFootprint');
    } finally {
      state.disposeState();
    }
  });
  it('validates layer scaling and rebuilds cache resources when it changes', () => {
    const state = createAppState();
    try {
      expect(state.store.reprojection.layerResolutionScale).toBe(0.75);
      state.setRuntime('counter', 12);
      state.setSettings({ reprojection: { layerResolutionScale: 0.6 } });
      expect(state.store.reprojection.layerResolutionScale).toBe(0.6);
      expect(state.runtime.counter).toBe(0);
      for (const layerResolutionScale of [0, -1, NaN, Infinity])
        expect(() =>
          state.setSettings({ reprojection: { layerResolutionScale } })
        ).toThrow('layerResolutionScale');
      expect(state.store.reprojection.layerResolutionScale).toBe(0.6);
    } finally {
      state.disposeState();
    }
  });
  it('validates reconstruction choices and keeps retained samples when switching filters', () => {
    const state = createAppState();
    try {
      state.setRuntime('counter', 12);
      const revision = state.runtime.historyRevision;
      for (const reconstruction of [
        ReconstructionFilter.None,
        ReconstructionFilter.SVGF,
        ReconstructionFilter.ASVGF,
      ]) {
        state.setSettings({ reconstruction });
        expect(state.store.reconstruction).toBe(reconstruction);
        expect(state.runtime.counter).toBe(12);
        expect(state.runtime.historyRevision).toBe(revision);
        expect(classifySettings({ reconstruction })).toBe('display');
      }
      expect(() =>
        normalizeSettings(defaultSettings, {
          reconstruction: 999 as ReconstructionFilter,
        })
      ).toThrow('Invalid setting: reconstruction');
    } finally {
      state.disposeState();
    }
  });
  it('normalizes reconstruction parameters without resetting traced samples', () => {
    const state = createAppState();
    try {
      state.setRuntime('counter', 12);
      const revision = state.runtime.historyRevision;
      state.setSettings({
        reconstructionOptions: {
          iterations: 3,
          firstStep: 2,
          stepScale: 3,
          gradientTileSize: 4,
          gaussianSigma: 0.85,
        },
      });
      expect(
        reconstructionSteps(
          ReconstructionFilter.Atrous,
          state.store.reconstructionOptions
        )
      ).toEqual([2, 6, 18]);
      expect(
        reconstructionSteps(
          ReconstructionFilter.Gaussian,
          state.store.reconstructionOptions
        )
      ).toEqual([1]);
      expect(state.store.reconstructionOptions.gaussianSigma).toBe(0.85);
      expect(state.runtime.counter).toBe(12);
      expect(state.runtime.historyRevision).toBe(revision);
      expect(
        classifySettings({ reconstructionOptions: { fillHoles: false } })
      ).toBe('display');
      const options = normalizeSettings(defaultSettings, {
        reconstructionOptions: {
          iterations: 99,
          gradientTileSize: 0,
          temporalAlpha: -1,
        },
      }).reconstructionOptions;
      expect(options.iterations).toBe(6);
      expect(options.gradientTileSize).toBe(1);
      expect(options.temporalAlpha).toBe(0.001);
      expect(() =>
        normalizeSettings(defaultSettings, {
          reconstructionOptions: { gaussianSigma: NaN },
        })
      ).toThrow('finite');
      expect(() =>
        normalizeSettings(defaultSettings, {
          reconstructionOptions: { fillHoles: 1 as any },
        })
      ).toThrow('Invalid reconstruction option');
    } finally {
      state.disposeState();
    }
  });
  it('supports EMA independently and selects the correct output before and after hole filling', () => {
    const options = {
      ...defaultSettings.reconstructionOptions,
      emaEnabled: true,
    };
    expect(reconstructionOutputIndex(ReconstructionFilter.None, options)).toBe(
      1
    );
    expect(
      reconstructionOutputIndex(ReconstructionFilter.None, {
        ...options,
        fillHoles: true,
      })
    ).toBe(1);
    expect(
      reconstructionOutputIndex(ReconstructionFilter.Gaussian, options)
    ).toBe(0);
    const normalized = normalizeSettings(defaultSettings, {
      reconstructionOptions: {
        emaRate: 2,
        emaReprojection: false,
        emaMotionMode: EMAMotionMode['Scale rate'],
        emaMotionPixels: 0,
      },
    });
    expect(normalized.reconstructionOptions.emaRate).toBe(1);
    expect(normalized.reconstructionOptions.emaReprojection).toBe(false);
    expect(normalized.reconstructionOptions.emaMotionMode).toBe(
      EMAMotionMode['Scale rate']
    );
    expect(normalized.reconstructionOptions.emaMotionPixels).toBe(0.1);
    expect(defaultSettings.reconstructionOptions.emaMotionMode).toBe(
      EMAMotionMode['Scale rate']
    );
    expect(defaultSettings.reconstructionOptions.emaReprojection).toBe(true);
    expect(() =>
      normalizeSettings(defaultSettings, {
        reconstructionOptions: { emaReprojection: 1 as any },
      })
    ).toThrow('Invalid reconstruction option');
    expect(
      classifySettings({
        reconstructionOptions: {
          emaEnabled: true,
          emaRate: 0.25,
          emaReprojection: false,
          emaMotionMode: EMAMotionMode['Scale rate'],
          emaMotionPixels: 4,
        },
      })
    ).toBe('display');
  });
  it('configures hole spacing independently of denoising', () => {
    const options = {
      ...defaultSettings.reconstructionOptions,
      fillHoles: true,
      holeIterations: 3,
      holeFirstStep: 2,
      holeStepScale: 3,
      emaEnabled: false,
    };
    expect(holeFillingSteps(options)).toEqual([2, 6, 18]);
    expect(reconstructionOutputIndex(ReconstructionFilter.None, options)).toBe(
      1
    );
    const normalized = normalizeSettings(defaultSettings, {
      reconstructionOptions: { neighborMinimum: 20, holeIterations: 99 },
    });
    expect(normalized.reconstructionOptions.neighborMinimum).toBe(8);
    expect(normalized.reconstructionOptions.holeIterations).toBe(8);
  });
  it('defaults to approximate gathering and preserves history when its controls change', () => {
    const state = createAppState();
    try {
      expect(state.store.reprojection.visibilityCheck).toBe(false);
      state.setRuntime('counter', 12);
      const revision = state.runtime.historyRevision;
      state.setSettings({
        reprojection: { visibilityCheck: true, searchRadius: 2 },
      });
      expect(state.runtime.historyRevision).toBe(revision);
      expect(state.runtime.counter).toBe(12);
      for (const searchRadius of [0.25, 0.5, 1.25]) {
        state.setSettings({ reprojection: { searchRadius } });
        expect(state.store.reprojection.searchRadius).toBe(searchRadius);
        expect(state.runtime.historyRevision).toBe(revision);
      }
      expect(
        normalizeSettings(defaultSettings, {
          reprojection: { searchRadius: 99 },
        }).reprojection.searchRadius
      ).toBe(4);
      expect(
        normalizeSettings(defaultSettings, {
          reprojection: { searchRadius: -1 },
        }).reprojection.searchRadius
      ).toBe(0);
    } finally {
      state.disposeState();
    }
  });
  it('rejects folded or nonfinite nonlinear projection domains before GPU allocation', () => {
    const camera = {
      ...defaultSettings.camera,
      projectionType: ProjectionType.Fisheye,
      fovOrientation: FovOrientation.Vertical,
    };
    expect(() => validateCameraProjection(camera, 1920, 1080)).not.toThrow();
    expect(() =>
      validateCameraProjection({ ...camera, fov: Math.PI * 0.9 }, 1920, 1080)
    ).toThrow('folds');
    expect(() =>
      validateCameraProjection(
        {
          ...camera,
          projectionType: ProjectionType.Panini,
          fov: Math.PI * 0.9,
          paniniDistance: 0,
        },
        1920,
        1080
      )
    ).toThrow('finite forward branch');
    expect(() =>
      validateCameraProjection(
        {
          ...camera,
          fov: Math.PI * 0.9,
          fovOrientation: FovOrientation.Diagonal,
        },
        1920,
        1080
      )
    ).not.toThrow();
  });
  it('toggles detailed cache statistics without resetting history', () => {
    const state = createAppState();
    try {
      expect(state.store.debugCacheStatistics).toBe(false);
      state.setRuntime('counter', 12);
      const revision = state.runtime.historyRevision;
      state.setSettings({ debugCacheStatistics: true });
      expect(classifySettings({ debugCacheStatistics: true })).toBe('display');
      expect(state.store.debugCacheStatistics).toBe(true);
      expect(state.runtime.historyRevision).toBe(revision);
      expect(state.runtime.counter).toBe(12);
      expect(() =>
        state.setSettings({ debugCacheStatistics: 1 } as any)
      ).toThrow('statistics');
    } finally {
      state.disposeState();
    }
  });
  it('groups camera and GI settings and accepts legacy capture keys only at the boundary', () => {
    const state = createAppState();
    try {
      state.setRuntime('counter', 12);
      const revision = state.runtime.historyRevision;
      state.setSettings({
        gi: { samplesPerBounce: 3 },
        pixelRenderProbability: 0.25,
      });
      expect(state.store.gi.samplesPerBounce).toBe(3);
      expect(state.runtime.historyRevision).toBe(revision);
      expect(state.runtime.counter).toBe(12);
      expect(classifySettings({ camera: { circleOfConfusion: 0.1 } })).toBe(
        'resources'
      );
      expect(classifySettings({ gi: { samplesPerBounce: 4 } })).toBe('display');
      expect(
        normalizeSettings(defaultSettings, { pixelRenderProbability: -1 })
          .pixelRenderProbability
      ).toBe(0);
      expect(
        normalizeSettings(defaultSettings, { pixelRenderProbability: 2 })
          .pixelRenderProbability
      ).toBe(1);
      expect(() => state.setSettings({ pixelRenderProbability: NaN })).toThrow(
        'finite'
      );
      state.setSettings(
        JSON.parse(
          '{"fov":1,"speed":3,"bouncesDepth":2,"samplesPerBounce":4,"camera":{"fov":1.2}}'
        )
      );
      expect(state.store.camera.fov).toBe(1.2);
      expect(state.store.camera.speed).toBe(3);
      expect(state.store.gi.bouncesDepth).toBe(2);
      expect(state.store.gi.samplesPerBounce).toBe(4);
      for (const key of ['fov', 'speed', 'bouncesDepth', 'samplesPerBounce'])
        expect(key in state.store).toBe(false);
    } finally {
      state.disposeState();
    }
  });
  it('keeps renderer settings and defaults independent across instances', () => {
    const defaults = structuredClone(defaultSettings);
    const first = createAppState(),
      second = createAppState();
    try {
      first.setSettings({
        resolutionScale: 0.25,
        gi: { enabled: !defaults.gi.enabled },
      });
      expect(second.store.resolutionScale).toBe(defaults.resolutionScale);
      expect(second.store.gi.enabled).toBe(defaults.gi.enabled);
      expect(defaultSettings).toEqual(defaults);
      const third = createAppState();
      expect(third.store.resolutionScale).toBe(defaults.resolutionScale);
      expect(third.store.gi.enabled).toBe(defaults.gi.enabled);
      third.disposeState();
    } finally {
      first.disposeState();
      second.disposeState();
    }
  });
  it('validates experimental transport transactionally and preserves records for pause/display edits', () => {
    const state = createAppState();
    try {
      state.setSettings({ gi: { enabled: true } });
      expect(state.store.transport.method).toBe(TransportMethod.Off);
      expect(classifySettings({ gi: { enabled: true } })).toBe('resources');
      const giRevision = state.runtime.historyRevision;
      state.setRuntime('counter', 12);
      state.setSettings({
        gi: { gain: 0.5, paused: true },
      });
      expect(state.runtime.counter).toBe(12);
      expect(state.runtime.historyRevision).toBe(giRevision);
      state.setSettings({ gi: { gain: 1, paused: false } });
      state.setSettings({
        transport: { method: TransportMethod.Deterministic },
      });
      state.setSettings({ blitView: BlitView.TransportResidual });
      state.setSettings({ transport: { method: TransportMethod.Off } });
      expect(state.store.gi.enabled).toBe(true);
      expect(state.store.blitView).toBe(BlitView.Image);
      state.setSettings({ gi: { enabled: false } });
      expect(() =>
        state.setSettings({
          transport: { method: TransportMethod.Deterministic, verification: 0 },
        })
      ).toThrow('verification');
      expect(state.store.transport.method).toBe(TransportMethod.Off);
      state.setSettings({
        transport: { method: TransportMethod.Deterministic },
      });
      const revision = state.runtime.historyRevision;
      state.setSettings({ transport: { paused: true } });
      state.setSettings({ exposure: 2 });
      expect(state.runtime.historyRevision).toBe(revision);
      state.setSettings({ transport: { step: 0.002, verification: 0.5 } });
      expect(state.runtime.historyRevision).toBe(revision);
      expect(() =>
        state.setSettings({ shadingModel: ShadingModel.MetallicRoughness })
      ).toThrow('diffuse');
      expect(state.store.shadingModel).toBe(ShadingModel.Diffuse);
      state.setSettings({
        transport: {
          correctness: TransportCorrectness.Consistency,
          verification: 0,
        },
      });
      expect(state.runtime.historyRevision).toBeGreaterThan(revision);
      expect(
        classifySettings({
          transport: { method: TransportMethod.Off },
          bvh: { maxDepth: 8 },
        })
      ).toBe('acceleration');
    } finally {
      state.disposeState();
    }
  });
  it('validates numbers and structural constraints', () => {
    expect(() => normalizeSettings(defaultSettings, { exposure: NaN })).toThrow(
      'finite'
    );
    expect(() =>
      normalizeSettings(defaultSettings, {
        camera: {
          near: 10,
          far: 1,
        },
      })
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
    state.setSettings({
      gi: { coherentSampling: !defaultSettings.gi.coherentSampling },
    });
    expect(state.store.gBuffer).toBe(buffers);
    expect(state.runtime.counter).toBe(12);
    state.setSettings({
      camera: {
        speed: 4,
      },
    });
    expect(state.runtime.counter).toBe(12);
    state.setSettings({
      gi: {
        bouncesDepth: 5,
      },
    });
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
      neighborSamples: defaultSettings.gBuffer.neighborSamples,
      graceSamples: defaultSettings.gBuffer.graceSamples,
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
    state.setSettings({
      camera: { fov: Math.PI / 2, fovOrientation: FovOrientation.Horizontal },
    });
    state.setView([640, 360]);
    const m = state.viewProjectionMatrix(),
      p = [-0.5, -0.3, -2, 1];
    const projected = Array.from(
      { length: 4 },
      (_, row) =>
        m[row] * p[0] +
        m[4 + row] * p[1] +
        m[8 + row] * p[2] +
        m[12 + row] * p[3]
    );
    expect((projected[0] / projected[3] + 1) * 320).toBeCloseTo(240);
    expect((projected[1] / projected[3] + 1) * 180).toBeCloseTo(132);
    state.disposeState();
  });
  it('rejects the removed diagnostic ID without renumbering saved views', () => {
    expect(BlitView.SampleVariance).toBe(8);
    expect(BlitView.TransportWeight).toBe(9);
    expect(() =>
      normalizeSettings(defaultSettings, JSON.parse('{"blitView":7}'))
    ).toThrow('Invalid setting: blitView');
  });
});
