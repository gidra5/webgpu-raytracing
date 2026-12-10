/** Sampling algorithms share semantic dimensions; discrete control draws stay independent. */
export enum SamplingMethod {
  FAST,
  STBN,
  Stratified,
  Sobol,
  WhiteNoise,
  RSequence,
}
export enum SamplingPass {
  Camera,
  Reprojection,
  GIObservation,
  GIInitialization,
  GIWalk,
  PixelGate,
  GISharedBase,
}
export enum SampleDimension {
  Film = 0,
  Lens = 2,
  BSDF = 4,
  Lobe = 6,
  LightChoice = 7,
  LightPoint = 8,
  Environment = 10,
  Roulette = 12,
  PixelGate = 224,
  GISharedBase = 232,
  // Hashed control draw, outside the bounded low-discrepancy dimensions.
  Visibility = 256,
  CacheReuse = 257,
}
export const BOUNCE_DIMENSIONS = 12;
export const SOBOL_DIMENSIONS = 256;
export type SamplingStatus = {
  requested: SamplingMethod;
  active: SamplingMethod;
  resolvedSeed: number;
  frame: number;
  observationBase: number;
  profile: string;
  revision: string;
  atlasSha256: string;
  fallback: string;
  giBlueNoiseBase: boolean;
};
export const initialSamplingStatus: SamplingStatus = {
  requested: SamplingMethod.FAST,
  active: SamplingMethod.Sobol,
  resolvedSeed: 0,
  frame: 0,
  observationBase: 0,
  profile: '',
  revision: '',
  atlasSha256: '',
  fallback: '',
  giBlueNoiseBase: false,
};

export function samplingHash(value: number) {
  value = Math.imul(value ^ (value >>> 16), 0x7feb352d);
  value = Math.imul(value ^ (value >>> 15), 0x846ca68b);
  return (value ^ (value >>> 16)) >>> 0;
}
export const unitFloat = (bits: number) => (bits >>> 8) / 16777216;

/** Sampling time is not accumulation age: animation and reprojection may clear history. */
export class SamplingClock {
  frame = 0;
  observationBase = 0;
  resolvedSeed = 0;
  private configuredSeed = -1;
  private method = -1;
  configure(seed: number, method: SamplingMethod) {
    if (seed === this.configuredSeed && method === this.method) return false;
    this.configuredSeed = seed;
    this.method = method;
    this.restart();
    return true;
  }
  restart() {
    this.frame = 0;
    this.observationBase = 0;
    this.resolvedSeed =
      this.configuredSeed > 0
        ? this.configuredSeed >>> 0
        : crypto.getRandomValues(new Uint32Array(1))[0];
  }
  advance(samplesPerFrame: number) {
    // All callers consume a unique interval even if individual pixels skip work.
    if (
      this.frame === 0xffffffff ||
      this.observationBase > 0xffffffff - samplesPerFrame
    ) {
      this.frame = 0;
      this.observationBase = 0;
      this.resolvedSeed = samplingHash(this.resolvedSeed + 1);
    } else {
      this.frame++;
      this.observationBase += samplesPerFrame;
    }
  }
}
