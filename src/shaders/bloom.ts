import { BloomEstimator, type RendererSettings } from '../store';

/** Packed luminance pyramid, with one independent tree per depth layer. */
export function bloomLayout(width: number, height: number, layers: number) {
  const levels: { width: number; height: number; offset: number }[] = [];
  let size = 0;
  while (true) {
    levels.push({ width, height, offset: size });
    size += width * height * layers;
    if (width === 1 && height === 1) break;
    width = Math.ceil(width / 2);
    height = Math.ceil(height / 2);
  }
  return { levels, bytes: size * 4 };
}

export function bloomCommon(
  options: RendererSettings['bloom'],
  normalized: boolean,
  apertureFactor: number
) {
  return /* wgsl */ `
const PI=3.141592653589793;
const scale=${Number(options.radius).toExponential()};
const threshold=${Number(options.threshold).toExponential()};
const apertureFactor=${Number(apertureFactor).toExponential()};
var<private> rngState:u32;
fn random()->f32 {
  rngState=rngState*747796405u+2891336453u;
  var word=((rngState>>((rngState>>28u)+4u))^rngState)*277803737u;
  word=(word>>22u)^word;
  return (f32(word>>9u)+0.5)/8388608.0;
}
fn lum(c:vec3f)->f32 {return dot(c,vec3f(0.2126,0.7152,0.0722));}
fn source(p:vec2i,layer:u32)->vec3f {
  let v=textureLoad(inputImage,p,layer);
  var c=v.rgb${normalized ? '' : '/max(v.a,1.0)'};
  // Invalid observations and nonfinite path contributions cannot enter the tree.
  if any(c!=c)||any(abs(c)>vec3f(1e30)){return vec3f(0);}
  c=max(c,vec3f(0));
  return c*(max(0.0,lum(c)-threshold)/max(lum(c),1e-30));
}
fn sinc(x:f32)->f32 {
  if abs(x)<1e-4{return 1.0;}
  return sin(PI*x)/(PI*x);
}
fn kernel(d:vec2f)->f32 {
  let f=d/scale;
  let dimensions=textureDimensions(apertureSpectrum);
  let uv=fract(f/f32(APERTURE_SIZE))*vec2f(dimensions);
  let extent=vec2i(dimensions);let p=vec2i(floor(uv))%extent;let t=fract(uv);
  let a=textureLoad(apertureSpectrum,p,0).r;
  let b=textureLoad(apertureSpectrum,(p+vec2i(1,0))%extent,0).r;
  let c=textureLoad(apertureSpectrum,(p+vec2i(0,1))%extent,0).r;
  let e=textureLoad(apertureSpectrum,(p+vec2i(1,1))%extent,0).r;
  let spectrum=mix(mix(a,b,t.x),mix(c,e,t.x),t.y);
  let cell=vec2f(sinc(f.x/f32(APERTURE_SIZE)),sinc(f.y/f32(APERTURE_SIZE)));
  return spectrum*cell.x*cell.x*cell.y*cell.y/(scale*scale);
}
// Exact probability mass of a rounded Cauchy variate; unbounded offsets
// outside the viewport are null samples (zero padding, without edge clamping).
fn cauchyMass(d:f32)->f32 {
  return (atan((d+0.5)/scale)-atan((d-0.5)/scale))/PI;
}
fn bloomTarget(p:vec2i,x:vec2i,layer:u32)->f32 {
  // The floor preserves support when reusing across diffraction zeros.
  // A strictly positive support term also covers sources that were black in
  // the historical frame and become bright now. RGB always uses the true K.
  return lum(source(p,layer))*(kernel(vec2f(x-p))+0.1/f32(viewport.x*viewport.y))+1e-6/f32(viewport.x*viewport.y);
}
`;
}

export function bloomSamplingTree(
  levels: ReturnType<typeof bloomLayout>['levels']
) {
  const top = levels.at(-1)!;
  return /* wgsl */ `
fn imageTotal(layer:u32)->f32 {return weights[${top.offset}u+layer];}
fn imageSample(layer:u32)->vec2i {
  var p=vec2u(0);
  ${levels
    .slice(0, -1)
    .reverse()
    .map(
      (l) => `
  {
    let base=p*2u;
    var w:array<f32,4>;
    for(var i=0u;i<4u;i++) {
      let q=base+vec2u(i%2u,i/2u);
      if all(q<vec2u(${l.width},${l.height})) {
        w[i]=weights[${l.offset}u+layer*${l.width * l.height}u+q.y*${l.width}u+q.x];
      }
    }
    let sum=w[0]+w[1]+w[2]+w[3];
    var t=random()*sum;var selected=0u;
    for(var i=0u;i<4u;i++){if w[i]>0.0{selected=i;if t<w[i]{break;}t-=w[i];}}
    p=base+vec2u(selected%2u,selected/2u);
  }`
    )
    .join('\n')}
  return vec2i(p);
}
fn proposal(x:vec2i,layer:u32)->vec2i {
  let strategy=random();
  if strategy<0.45&&imageTotal(layer)>0.0{return imageSample(layer);}
  if strategy<0.9&&strategy>=0.45 {
    return x+vec2i(round(scale*tan(PI*(vec2f(random(),random())-0.5))));
  }
  return vec2i(vec2f(random(),random())*vec2f(viewport));
}
fn density(p:vec2i,x:vec2i,layer:u32)->f32 {
  let total=imageTotal(layer);
  var imagePDF=0.0;
  if total>0.0{imagePDF=weights[layer*viewport.x*viewport.y+u32(p.y)*viewport.x+u32(p.x)]/total;}
  let uniformWeight=select(0.55,0.1,total>0.0);
  let d=vec2f(p-x);
  return 0.45*imagePDF+0.45*cauchyMass(d.x)*cauchyMass(d.y)+uniformWeight/f32(viewport.x*viewport.y);
}
`;
}

export function bloomCandidates(options: RendererSettings['bloom']) {
  return /* wgsl */ `
@compute @workgroup_size(8,8)
fn main(@builtin(global_invocation_id) id:vec3u) {
  if any(id.xy>=viewport){return;}
  let x=vec2i(id.xy);let layer=id.z;
  let idx=(layer*viewport.y+id.y)*viewport.x+id.x;
  rngState=idx^frame.seed^0x85ebca6bu;
  var sum=0.0;var selected=vec2i(-1);var selectedTarget=0.0;
  var estimate=vec3f(0);
  for(var i=0u;i<${options.samples}u;i++) {
    let p=proposal(x,layer);
    if any(p<vec2i(0))||any(p>=vec2i(viewport)){continue;}
    let pdf=density(p,x,layer);
    ${
      options.estimator === BloomEstimator.AperturePair
        ? `
    let a=aperturePosition(vec2f(random(),random()),true);
    let b=aperturePosition(vec2f(random(),random()),true);
    let cosine=cos(2.0*PI*dot(vec2f(x-p)/scale,a-b));
    ${
      options.apertureVarianceReduction
        ? `
    // Use the shared aperture spectrum as a numerical control variate.
    // Its interpolation error is the same approximation used by the PSF path.
    // The residual is bounded relative to K and cannot darken the source.
    let k=kernel(vec2f(x-p));
    let envelope=clamp(k*scale*scale/apertureFactor,0.0,1.0);
    let controlled=k*(1.0+0.5*(cosine-envelope));
    estimate+=source(p,layer)*controlled/pdf;
    `
        : `estimate+=source(p,layer)*apertureFactor*cosine/(scale*scale*pdf);`
    }

    `
        : `
    let t=bloomTarget(p,x,layer);let w=t/pdf;
    sum+=w;
    if random()*sum<w{selected=p;selectedTarget=t;}
    `
    }
  }
  ${
    options.estimator === BloomEstimator.AperturePair
      ? `textureStore(candidateImage,x,layer,vec4f(estimate/${options.samples}.0,1));`
      : `
  var represented=${options.samples}.0;
  var historyM=0.0;
  ${
    options.temporalReuse
      ? `
  if frame.reset==0u {
    let destination=bloomPreviousLocation(x,layer);
    if destination.valid {
      let old=textureLoad(previousReservoir,destination.pixel,layer);
      historyM=min(old.w,${options.samples * options.reservoirHistoryFrames}.0);
      represented+=historyM;
      let p=vec2i(old.xy);
      if historyM>0.0&&old.z>0.0&&all(p>=vec2i(0))&&all(p<vec2i(viewport)) {
        let emitter=bloomCurrentLocation(p,layer);
        if emitter.valid {
          // Move the selected source into the current image and correct for
          // its change in projected pixel area before reevaluating its target.
          let t=bloomTarget(emitter.pixel,x,layer);
          let w=t*old.z*historyM*emitter.jacobian;
          sum+=w;
          if random()*sum<w{selected=emitter.pixel;selectedTarget=t;}
        }
      }
    }
  }
  `
      : ''
  }
  var normalization=represented;
  if historyM>0.0&&frame.motion!=0u&&selectedTarget>0.0 {
    // Historical proposals cannot cover newly visible emitters. Their sample
    // count must not dilute fresh candidates selected outside that support.
    if !bloomPreviousLocation(selected,layer).valid{normalization-=historyM;}
  }
  var W=0.0;
  if selectedTarget>0.0{W=sum/(max(normalization,1.0)*selectedTarget);}
  let reservoir=vec4f(vec2f(selected),W,represented);
  textureStore(candidateImage,x,layer,reservoir);
  ${options.temporalReuse ? 'textureStore(currentReservoir,x,layer,reservoir);' : ''}`
  }
}
`;
}

export function bloomResolve(options: RendererSettings['bloom']) {
  return /* wgsl */ `
@compute @workgroup_size(8,8)
fn main(@builtin(global_invocation_id) id:vec3u) {
  if any(id.xy>=viewport){return;}
  let x=vec2i(id.xy);let layer=id.z;
  rngState=((layer*viewport.y+id.y)*viewport.x+id.x)^frame.seed^0xc2b2ae35u;
  var estimate=vec3f(0);
  ${
    options.estimator === BloomEstimator.AperturePair
      ? 'estimate=textureLoad(candidateImage,x,layer).rgb;'
      : `
  var sum=0.0;var selected=vec2i(-1);var selectedTarget=0.0;var represented=0.0;
  const neighbors=${options.spatialReuse ? 5 : 1}u;
  for(var i=0u;i<neighbors;i++) {
    var neighbor=x;
    if i>0u{neighbor=clamp(x+vec2i(round((vec2f(random(),random())-0.5)*min(4.0,scale))),vec2i(0),vec2i(viewport)-1);}
    let r=textureLoad(candidateImage,neighbor,layer);
    let p=vec2i(r.xy);
    represented+=r.w;
    if r.z<=0.0||any(p<vec2i(0)){continue;}
    // Generalized RIS: reevaluate each source at this destination and carry
    // represented candidate counts, including null candidates/reservoirs.
    let t=bloomTarget(p,x,layer);let w=t*r.z*r.w;
    sum+=w;
    if random()*sum<w{selected=p;selectedTarget=t;}
  }
  if selectedTarget>0.0 {
    estimate=source(selected,layer)*kernel(vec2f(x-selected))*sum/(max(represented,1.0)*selectedTarget);
  }
  `
  }
  let old=textureLoad(previousBloom,x,layer);
  var count=min(old.a,${options.historyFrames - 1}.0);
  if frame.reset!=0u||frame.motion!=0u{count=0.0;}
  let result=(old.rgb*count+estimate)/(count+1.0);
  // Signed aperture-pair estimates remain signed throughout accumulation.
  textureStore(outputBloom,x,layer,vec4f(result,count+1.0));
}
`;
}
