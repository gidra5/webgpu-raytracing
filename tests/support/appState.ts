import {
  createAppState,
  defaultSettings,
  EMAMotionMode,
  SampleRetention,
  TransportMethod,
  SamplingMethod,
} from '../../src/store';
/** Fixtures declare their baseline independently of interactive app defaults. */
export const testSettings = {
  ...structuredClone(defaultSettings),
  resolutionScale: 1,
  reconstructionOptions: {
    ...defaultSettings.reconstructionOptions,
    emaEnabled: false,
    emaRate: 0.05,
    emaReprojection: true,
    emaMotionMode: EMAMotionMode['Discard history'],
    emaMotionPixels: 32,
    fillHoles: false,
  },
  multiview: { ...structuredClone(defaultSettings.multiview), enabled: false },
  pixelRenderProbability: 1,
  sampling: { method: SamplingMethod.WhiteNoise, giBlueNoiseBase: false },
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
