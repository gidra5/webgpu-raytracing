import {
  SamplingMethod,
  SamplingPass,
  SampleDimension,
  BOUNCE_DIMENSIONS,
} from '../sampling/types';

/** Addressed samples never depend on how many random draws another branch used. */
const samplingWGSL = /* wgsl */ `
  // sequence: seed, sampling frame, camera observation base, active backend.
  // configuration: mask width, height, slices, coherent-GI blue-base flag.
  struct SamplingParameters {sequence:vec4u,configuration:vec4u,sobol:array<vec4u,2048>,rSequence:array<vec4u,64>}
  struct SampleContext {pixel:vec2u,depthLayer:u32,stream:u32,observation:u32,vertex:u32}
  var<private> sampleContext:SampleContext;
  fn samplingHash(value:u32)->u32 {
    var h=value;h=(h^(h>>16u))*0x7feb352du;h=(h^(h>>15u))*0x846ca68bu;return h^(h>>16u);
  }
  fn samplingUnit(value:u32)->f32 {return f32(value>>8u)/16777216.0;}
  fn beginSampling(pixel:vec2u,depthLayer:u32,stream:u32,observation:u32) {
    sampleContext=SampleContext(pixel,depthLayer,stream,observation,0u);
  }
  fn samplingSequence(c:SampleContext)->u32 {
    return select(sampling.sequence.y,sampling.sequence.z+c.observation,c.stream==${SamplingPass.Camera}u);
  }
  fn samplingKey(c:SampleContext,dimension:u32)->u32 {
    var key=sampling.sequence.x^((c.pixel.x+c.pixel.y*viewport.x)*0x9e3779b9u);
    key^=(c.depthLayer*0x68bc21ebu)^(c.stream*0x02e5be93u)^(dimension*0x967a889bu);
    if c.stream!=${SamplingPass.Camera}u{key^=c.observation*0x368cc8b7u;}
    return samplingHash(key);
  }
  fn independentSample(c:SampleContext,dimension:u32)->u32 {
    return samplingHash(samplingKey(c,dimension)^(samplingSequence(c)*0x27780373u)^0xa511e9b3u);
  }
  fn independent1D(dimension:u32)->f32 {
    return samplingUnit(independentSample(sampleContext,dimension+sampleContext.vertex*${BOUNCE_DIMENSIONS}u));
  }
  fn sobolSample(index:u32,dimension:u32,key:u32)->f32 {
    var result=0u;var bits=index;var bit=0u;
    while bits!=0u {
      if (bits&1u)!=0u {let at=dimension*32u+bit;result^=sampling.sobol[at/4u][at%4u];}
      bits>>=1u;bit++;
    }
    // Laine-Karras fast Owen-style scramble, as used by PBRT's Sobol sampler.
    result=reverseBits(result);result^=result*0x3d20adeau;result+=key;
    result*=((key>>16u)|1u);result^=result*0x05526c56u;result^=result*0x53a22864u;
    return samplingUnit(reverseBits(result));
  }
  fn hilbertOffset(index:u32,size:u32)->vec2u {
    var value=index;var x=0i;var y=0i;
    for(var scale=1u;scale<size;scale*=2u) {
      let rx=(value/2u)&1u;let ry=(value^rx)&1u;
      if ry==0u {if rx==1u{x=i32(scale)-1-x;y=i32(scale)-1-y;}let swap=x;x=y;y=swap;}
      x+=i32(scale*rx);y+=i32(scale*ry);value/=4u;
    }return vec2u(u32(x),u32(y));
  }
  fn maskAddress(c:SampleContext,dimension:u32,bank:u32)->vec3i {
    let size=sampling.configuration.x;let depth=sampling.configuration.z;
    let stream=samplingHash(sampling.sequence.x^(c.stream*0x9e3779b9u)^(c.depthLayer*0x68bc21ebu)^(dimension*0x967a889bu)^(c.observation*0x368cc8b7u));
    let cycle=sampling.sequence.y/depth;
    // Golden-ratio coprime + Hilbert bijection from the published FAST demo.
    let coprime=select(10127u,1u,size!=128u);
    let shift=hilbertOffset((cycle*coprime+stream)%(size*size),size);
    let pixel=(c.pixel+shift)%vec2u(size);
    return vec3i(i32(pixel.x+bank*size),i32(pixel.y),i32((sampling.sequence.y+stream)%depth));
  }
  fn maskValue(c:SampleContext,dimension:u32,bank:u32)->vec4u {
    let at=maskAddress(c,dimension,bank);return textureLoad(samplingMasks,at.xy,at.z,0);
  }
  fn sampleScalarAt(c:SampleContext,dimension:u32)->f32 {
    let key=samplingKey(c,dimension);let index=samplingSequence(c);let method=sampling.sequence.w;
    let jitter=samplingUnit(independentSample(c,dimension));
    if method<=${SamplingMethod.STBN}u {
      return min((f32(maskValue(c,dimension,0u).x)+jitter)/256.0,0.99999994);
    }
    if method==${SamplingMethod.Stratified}u {
      let permutation=samplingHash(key^(index/16u));let cell=((index%16u)*((permutation>>4u)|1u)+permutation)&15u;
      return (f32(cell)+jitter)/16.0;
    }
    if method==${SamplingMethod.Sobol}u{return sobolSample(index,dimension,key);}
    if method==${SamplingMethod.RSequence}u {
      let increment=sampling.rSequence[dimension/4u][dimension%4u];
      return samplingUnit(index*increment+key+0x80000000u);
    }
    return jitter;
  }
  fn samplePairAt(c:SampleContext,dimension:u32)->vec2f {
    let method=sampling.sequence.w;
    let jitter=vec2f(samplingUnit(independentSample(c,dimension)),samplingUnit(independentSample(c,dimension+1u)));
    if method<=${SamplingMethod.STBN}u {
      return min((vec2f(maskValue(c,dimension,1u).xy)+jitter)/256.0,vec2f(0.99999994));
    }
    if method==${SamplingMethod.Stratified}u {
      let index=samplingSequence(c);let key=samplingHash(samplingKey(c,dimension)^(index/16u));
      let cell=((index%16u)*((key>>4u)|1u)+key)&15u;
      return (vec2f(f32(cell%4u),f32(cell/4u))+jitter)/4.0;
    }
    return vec2f(sampleScalarAt(c,dimension),sampleScalarAt(c,dimension+1u));
  }
  fn sample1D(dimension:u32)->f32{return sampleScalarAt(sampleContext,dimension+sampleContext.vertex*${BOUNCE_DIMENSIONS}u);}
  fn sample2D(dimension:u32)->vec2f{return samplePairAt(sampleContext,dimension+sampleContext.vertex*${BOUNCE_DIMENSIONS}u);}
  fn nativeCosineAt(c:SampleContext,dimension:u32)->vec3f {
    let code=maskValue(c,dimension,2u).xyz;
    return normalize(vec3f(vec2f(code.xy)/255.0*2.0-1.0,max(f32(code.z)/255.0*2.0-1.0,1e-7)));
  }
  fn sampleDiffuseDirection(normal:vec3f)->vec3f {
    if sampling.sequence.w<=${SamplingMethod.STBN}u {
      let d=nativeCosineAt(sampleContext,${SampleDimension.BSDF}u+sampleContext.vertex*${BOUNCE_DIMENSIONS}u);
      let axis=select(vec3f(0,1,0),vec3f(1,0,0),abs(normal.y)>0.99);
      let tangent=normalize(cross(axis,normal));let bitangent=cross(normal,tangent);
      return normalize(tangent*d.x+bitangent*d.y+normal*d.z);
    }
    return sample_cosine_weighted_hemisphere(sample2D(${SampleDimension.BSDF}u),1.0,normal);
  }
  fn sampleLensPosition(square:bool)->vec2f {
    if !square&&sampling.sequence.w<=${SamplingMethod.STBN}u {
      if sampling.sequence.w==${SamplingMethod.FAST}u {
        let disk=vec2f(maskValue(sampleContext,${SampleDimension.Lens}u,3u).xy)/255.0*2.0-1.0;
        return disk/max(1.0,length(disk));
      }
      return nativeCosineAt(sampleContext,${SampleDimension.Lens}u).xy;
    }
    let u=sample2D(${SampleDimension.Lens}u);
    return select(sample_incircle(u),sample_insquare(u),square);
  }
`;
// Specialize the large production shader; compiling all backends through its
// nested GI walks is expensive on D3D12. The small sampler fixture tests the
// uniform-selected version as well, against the same algorithms.
export const samplingModule = (method: SamplingMethod) =>
  samplingWGSL.replaceAll('sampling.sequence.w', `${method}u`);
export default samplingWGSL;
