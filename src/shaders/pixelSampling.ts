import { SamplingPass, SampleDimension } from '../sampling/types';
/** One stateless Bernoulli decision per film pixel/frame, shared by all layers. */
export default /* wgsl */ `
  fn pixelRenders(pixel:vec2u)->bool {
    return sampleScalarAt(SampleContext(pixel,0u,${SamplingPass.PixelGate}u,0u,0u),${SampleDimension.PixelGate}u)<frame.renderProbability;
  }
`;
