import {
  createAppState,
  defaultSettings,
  SampleRetention,
  TransportMethod,
  SamplingMethod,
  MeshLightSampling,
} from '../../src/store';
/** Fixtures declare their baseline independently of interactive app defaults. */
export const testSettings = {
  ...structuredClone(defaultSettings),
  directionalSamples: false,
  meshLightSampling: MeshLightSampling.Area,
  resolutionScale: 1,
  reprojection: {
    ...defaultSettings.reprojection,
    secondaryPlanes: false,
    secondaryViews: false,
    secondaryDepthResolution: 128,
    layerResolutionScale: 1,
    cellFootprint: 1.5,
  },
  reconstructionOptions: {
    ...defaultSettings.reconstructionOptions,
    emaEnabled: false,
    fillHoles: false,
  },
  multiview: {
    ...structuredClone(defaultSettings.multiview),
    reprojectionCapacityScale: 1,
  },
  pixelRenderProbability: 1,
  rayBudget: { ...defaultSettings.rayBudget, enabled: false },
  sampling: {
    ...defaultSettings.sampling,
    method: SamplingMethod.WhiteNoise,
    giBlueNoiseBase: false,
  },
  gi: {
    ...defaultSettings.gi,
    enabled: false,
    bouncesDepth: 4,
    coherentSampling: true,
  },
  transport: { ...defaultSettings.transport, method: TransportMethod.Off },
  gBuffer: {
    ...defaultSettings.gBuffer,
    samples: 4,
    policy: SampleRetention.ReplaceOldest,
  },
};
export function createTestState() {
  const state = createAppState();
  state.setSettings(testSettings);
  return state;
}
