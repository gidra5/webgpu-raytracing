import { SamplingPass, SampleDimension } from '../sampling/types';
/** A uniform random translation on the unit torus preserves each pixel's PDF.
 * Neighboring pixels share that translation, with small independent offsets.
 * Moving the 8px tile boundaries each frame reduces persistent block patterns. */
export const giSamplingModule = (indexed = false) => /* wgsl */ `
  fn giSamplingHash(value:u32)->u32 {
    var h=value;h=(h^(h>>16u))*0x7feb352du;h=(h^(h>>15u))*0x846ca68bu;return h^(h>>16u);
  }
  fn giCoherent2(original:vec2f,pixel:vec2u,seedValue:u32,depthLayer:u32,extent:vec2u,salt:u32)->vec2f {
    let phase=vec2u(giSamplingHash(seedValue^0xf35115a1u),giSamplingHash(seedValue^0x6935fa69u))%vec2u(8);
    let tile=(pixel+phase)/vec2u(8);
    let grid=(extent+vec2u(7))/vec2u(8)+vec2u(1);
    let key=tile.x+tile.y*grid.x+depthLayer*grid.x*grid.y;
    var base=vec2f(vec2u(giSamplingHash(key^seedValue^salt)>>8u,giSamplingHash(key^seedValue^salt^0x68bc21ebu)>>8u))/16777216.0;
    ${indexed ? `if sampling.configuration.w!=0u{base=samplePairAt(SampleContext(tile,depthLayer,${SamplingPass.GISharedBase}u,salt,0u),${SampleDimension.GISharedBase}u);}` : ''}
    // A tiny negative value can round fract() to exactly 1 in f32.
    return min(fract(base+(original-0.5)*0.05),vec2f(0.99999994));
  }
`;
export default giSamplingModule();
