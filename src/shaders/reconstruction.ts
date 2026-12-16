import { populationConfidenceWGSL } from './reconstructionConfidence';
import {
  ReconstructionFilter as Filter,
  EMAMotionMode,
  defaultReconstructionOptions,
  type ReconstructionOptions,
} from '../store';

export function reconstructionSteps(
  filter: Filter,
  options = defaultReconstructionOptions
) {
  if (filter === Filter.GradientDomain)
    return Array<number>(options.poissonIterations).fill(1);
  return filter >= Filter.Atrous
    ? Array.from(
        { length: options.iterations },
        (_, i) => options.firstStep * options.stepScale ** i
      )
    : filter === Filter.None
      ? []
      : [1];
}
export function holeFillingSteps(options = defaultReconstructionOptions) {
  return options.fillHoles
    ? Array.from(
        { length: options.holeIterations },
        (_, i) => options.holeFirstStep * options.holeStepScale ** i
      )
    : [];
}
export function reconstructionOutputIndex(
  filter: Filter,
  options = defaultReconstructionOptions,
  diffuse = false
) {
  return (
    (reconstructionSteps(filter, options).length +
      holeFillingSteps(options).length +
      (options.emaEnabled ? 1 : 0) +
      (diffuse ? 1 : 0)) %
    2
  );
}
function binomialKernel(radius: number) {
  const weights = [1];
  for (let i = 1; i <= radius * 2; i++)
    weights.push((weights[i - 1] * (radius * 2 - i + 1)) / i);
  return weights.join(',');
}

export const reconstructionTypes = /* wgsl */ `
  struct ReconstructionPixel {
    color:vec4f, // linear radiance, variance
    moments:vec4f, // first/second luminance moments, history length, validity
    position:vec4f, // world point or environment direction, object ID bits
    normal:vec4f,
  }
  fn luminance(c:vec3f)->f32{return dot(c,vec3f(0.2126,0.7152,0.0722));}
`;

/** Geometry-only visibility for pixels with no radiance observations. These
 * anchors guide reconstruction without adding synthetic retained samples. */
export const anchorShader = (
  o: ReconstructionOptions = defaultReconstructionOptions,
  gi = false,
  presented = false,
  raster = false,
  singleDisplay = false
) => /* wgsl */ `
  @compute @workgroup_size(8,8)
  fn reconstructionAnchors(@builtin(global_invocation_id) id:vec3u) {
    if any(id.xy>=viewport){return;}
    let idx=id.x+id.y*viewport.x+id.z*viewport.x*viewport.y;
    var empty:ReconstructionPixel;
    anchorRecords[idx]=empty;
    ${
      presented
        ? 'if loadPresentedGeometry(idx).birth!=0u{return;}'
        : `for(var i=0u;i<SAMPLE_CAPACITY;i++){
      ${gi ? `let primary=loadCurrentSample(idx*SAMPLE_CAPACITY+i);if primary.birth!=0u&&(primary.gi.flags&1u)==0u{return;}` : `if loadCurrentGeometry(idx*SAMPLE_CAPACITY+i).birth!=0u{return;}`}
    }`
    }
    layer=id.z;counter=frame.counter;rng_state=seed+idx;
    let ray=cameraRay(vec2f(id.xy)+0.5,viewMatrix);
    ${
      o.neighborAnchors && !raster
        ? /* wgsl */ `
    {
    var neighbors:array<HistorySample,8>;var normals:array<vec3f,8>;var count=0u;
    for(var y=-1;y<=1;y++){for(var x=-1;x<=1;x++){
      if x==0&&y==0{continue;}let p=vec2i(id.xy)+vec2i(x,y);
      if any(p<vec2i(0))||any(p>=vec2i(viewport)){continue;}
      let bucket=u32(p.x)+u32(p.y)*viewport.x+id.z*viewport.x*viewport.y;
      for(var slot=0u;slot<${presented ? '1u' : 'SAMPLE_CAPACITY'};slot++){
        let s=${presented ? 'loadPresentedGeometry(bucket)' : `${gi ? 'loadCurrentSample' : 'loadCurrentGeometry'}(bucket*SAMPLE_CAPACITY+slot)`};
        if s.birth==0u${gi ? '||(s.gi.flags&1u)!=0u' : ''}{continue;}neighbors[count]=s;
        if s.objectIdx!=MISS_OBJECT{
          let m=models[s.objectIdx].inverseWorld;
          normals[count]=normalize(transpose(mat3x3f(m[0].xyz,m[1].xyz,m[2].xyz))*faces[s.faceIdx].plane.xyz)*select(-1.0,1.0,s.frontFace!=0u);
        }count++;break;
      }
    }}
    var best=0u;var point=vec3f(0);var normal=vec3f(0);var object=MISS_OBJECT;
    for(var i=0u;i<count;i++){
      let a=neighbors[i];var matches=0u;var sum=vec3f(0);var nsum=vec3f(0);
      let footprint=max(f32(${o.depthFloor}),length(a.position-viewMatrix[3].xyz)/f32(min(viewport.x,viewport.y)));
      for(var j=0u;j<count;j++){
        let b=neighbors[j];if a.objectIdx!=b.objectIdx{continue;}
        if a.objectIdx==MISS_OBJECT{
          if dot(a.position,b.position)<f32(${o.backgroundAgreement}){continue;}
        }else{
          if dot(normals[i],normals[j])<f32(${o.neighborNormal}){continue;}
          let delta=b.position-a.position;
          if max(abs(dot(delta,normals[i])),abs(dot(delta,normals[j])))>footprint*f32(${o.neighborDepth}){continue;}
        }
        matches++;sum+=b.position;nsum+=normals[j];
      }
      if matches>best{best=matches;point=sum/f32(matches);normal=nsum;object=a.objectIdx;}
    }
    if best>=${o.neighborMinimum}u {
      var accepted=false;
      if object==MISS_OBJECT{point=normalize(point);accepted=true;}else{
        normal=normalize(normal);let denominator=dot(ray.dir,normal);
        if abs(denominator)>1e-5 {
          let distance=dot(point-ray.pos,normal)/denominator;
          if distance>=anchorNear&&distance<=anchorFar{point=ray.pos+distance*ray.dir;accepted=true;}
        }
      }
      if accepted{
        anchorRecords[idx]=ReconstructionPixel(vec4f(0,0,0,-1),vec4f(0,0,0,1),vec4f(point,bitcast<f32>(object)),vec4f(normal,0));return;
      }
    }
    }
    `
        : ''
    }
    ${
      raster
        ? `${singleDisplay ? 'layer=displayPeel(id.xy);if layer==0xffffffffu{return;}' : ''}let surface=primaryRasterSurface(id.xy,layer);var normal=surface.normal;if dot(normal,ray.dir)>0.0{normal=-normal;}
    anchorRecords[idx]=ReconstructionPixel(vec4f(0,0,0,-1),vec4f(0,0,0,1),vec4f(surface.position,bitcast<f32>(surface.object)),vec4f(normal,0));`
        : `
    var hit=scene(ray,Interval(anchorNear,anchorFar));
    for(var peel=0u;peel<layer;peel++){
      if !hit.hit{break;}
      hit=scene(ray,Interval(hit.barycentric.x+0.00001,anchorFar));
    }
    let position=select(ray.dir,ray.pos+ray.dir*hit.barycentric.x,hit.hit);
    let object=select(MISS_OBJECT,hit.objectIdx,hit.hit);
    var normal=vec3f(0);
    if hit.hit{
      let m=models[object].inverseWorld;
      normal=normalize(transpose(mat3x3f(m[0].xyz,m[1].xyz,m[2].xyz))*faces[hit.faceIdx].plane.xyz);
      normal*=select(1.0,-1.0,dot(normal,ray.dir)>0.0);
    }
    // Negative variance means no radiance; geometry validity stays independent.
    anchorRecords[idx]=ReconstructionPixel(vec4f(0,0,0,-1),vec4f(0,0,0,1),vec4f(position,bitcast<f32>(object)),vec4f(normal,0));
`
    }
  }
`;

/** Sparse correlated shading replay. A probe per 3x3 tile carries the RNG state
 * from immediately before shading, so sampling noise cancels in the difference.
 * Based on Schied et al., Gradient Estimation for Real-Time Adaptive Temporal
 * Filtering (HPG 2018). Visibility failures request fresh history. */
export const gradientShader = (
  lens: boolean,
  o: ReconstructionOptions = defaultReconstructionOptions
) => /* wgsl */ `
  @compute @workgroup_size(8,8)
  fn reconstructionGradient(@builtin(global_invocation_id) id:vec3u) {
    let size=(viewport+vec2u(${o.gradientTileSize - 1}))/${o.gradientTileSize}u;
    if any(id.xy>=size){return;}
    layer=id.z;counter=frame.counter;
    let pixel=min(id.xy*${o.gradientTileSize}u+vec2u(${Math.floor(o.gradientTileSize / 2)}),viewport-vec2u(1));
    rng_state=seed+pixel.x+pixel.y*viewport.x+layer*viewport.x*viewport.y;
    let ray=cameraRay(vec2f(pixel)+0.5,viewMatrix);
    let shadingSeed=rng_state;
    var hit:BVHIntersectionResult;
    let color=traceReconstructionPath(&hit,ray);
    let position=select(ray.dir,ray.pos+ray.dir*hit.barycentric.x,hit.hit);
    let object=select(MISS_OBJECT,hit.objectIdx,hit.hit);
    var sample:HistorySample;sample.position=position;sample.objectIdx=object;
    ${lens ? 'sample.lens=cameraLens;' : ''}
    let old=projectHistorySampleInView(sample,previousViewInvMatrix);
    var gradient=1.0;
    if counter>0u&&old.z>0.0&&all(old.xy>=vec2f(0))&&all(old.xy<viewportf) {
      let tile=vec2u(old.xy)/${o.gradientTileSize}u;
      let p=textureLoad(previousProbes,tile,layer*5u);
      let c=textureLoad(previousProbes,tile,layer*5u+1u);
      let o=textureLoad(previousProbes,tile,layer*5u+2u);
      let d=textureLoad(previousProbes,tile,layer*5u+3u);
      if p.w==select(f32(object),-1.0,object==MISS_OBJECT)&&o.w>0.0 {
        // Evaluate the old surface from the current viewpoint; retain exactly
        // the old path's random sequence, including its light and BSDF samples.
        var replay=Ray(o.xyz,d.xyz);
        if frame.motion!=0u&&object!=MISS_OBJECT {
          replay=Ray(ray.pos,normalize(p.xyz-ray.pos));
        }
        let metadata=textureLoad(previousProbes,tile,layer*5u+4u);
        rng_state=u32(c.w)|(u32(metadata.x)<<16u);
        var replayHit:BVHIntersectionResult;
        let reevaluated=traceReconstructionPath(&replayHit,replay);
        if select(MISS_OBJECT,replayHit.objectIdx,replayHit.hit)==object${o.gradientFaceCheck ? '&&(!replayHit.hit||f32(replayHit.faceIdx)+2.0==o.w)' : ''} {
          let difference=abs(luminance(reevaluated)-luminance(c.rgb));
          gradient=clamp(difference/max(f32(${o.gradientLuminanceFloor}),max(luminance(reevaluated),luminance(c.rgb))),0.0,1.0);
        }
      }
    }
    textureStore(currentProbes,id.xy,layer*5u,vec4f(position,select(f32(object),-1.0,object==MISS_OBJECT)));
    textureStore(currentProbes,id.xy,layer*5u+1u,vec4f(color,f32(shadingSeed&65535u)));
    textureStore(currentProbes,id.xy,layer*5u+2u,vec4f(ray.pos,select(1.0,f32(hit.faceIdx)+2.0,hit.hit)));
    textureStore(currentProbes,id.xy,layer*5u+3u,vec4f(ray.dir,gradient));
    textureStore(currentProbes,id.xy,layer*5u+4u,vec4f(f32(shadingSeed>>16u),cameraLens,0));
  }
`;

export const temporalShader = (
  filter: Filter,
  independentSamples = true,
  anchors = false,
  o: ReconstructionOptions = defaultReconstructionOptions,
  confidence: 'mc' | 'gi' | 'directGI' = 'mc',
  anchorSource = 'currentReconstruction',
  directEvidence = false,
  presented = false,
  writeHistory = true
) => /* wgsl */ `
  ${reconstructionTypes}
  ${populationConfidenceWGSL(confidence === 'gi', confidence !== 'mc', presented)}
  fn index(p:vec2u,l:u32)->u32{return p.x+p.y*viewport.x+l*viewport.x*viewport.y;}
  fn representative(bucket:u32)->HistorySample {
    ${
      presented
        ? 'return loadPresentedGeometry(bucket);'
        : `for(var i=0u;i<SAMPLE_CAPACITY;i++) {
      let s=${confidence === 'gi' || confidence === 'directGI' ? 'loadCurrentSample' : 'loadCurrentGeometry'}(bucket*SAMPLE_CAPACITY+i);
      if s.birth!=0u${confidence === 'gi' || confidence === 'directGI' ? '&&(s.gi.flags&1u)==0u' : ''}{return s;}
    }
    var empty:HistorySample;return empty;`
    }
  }
  ${
    independentSamples
      ? /* wgsl */ `
  fn sampleVariance(bucket:u32,object:u32,fallback:f32)->f32 {
    var weight=0.0;var weightSquared=0.0;var mean=0.0;var m2=0.0;
    for(var i=0u;i<SAMPLE_CAPACITY;i++) {
      let s=loadCurrentSample(bucket*SAMPLE_CAPACITY+i);
      if s.birth==0u||s.objectIdx!=object||!(s.weight>0.0){continue;}
      let l=luminance(s.contribution);let nextWeight=weight+s.weight;
      let delta=l-mean;mean+=s.weight/nextWeight*delta;
      m2+=s.weight*delta*(l-mean);weight=nextWeight;weightSquared+=s.weight*s.weight;
    }
    let denominator=weight*(weight*weight-weightSquared);
    if denominator<=0.0{return fallback;}
    // Unbiased weighted sample variance divided by effective sample count.
    return max(0.0,m2*weightSquared/denominator);
  }
  `
      : ''
  }
  fn normalAt(s:HistorySample)->vec3f {
    if s.birth==0u||s.objectIdx==MISS_OBJECT{return vec3f(0);}
    let m=models[s.objectIdx].inverseWorld;
    return normalize(transpose(mat3x3f(m[0].xyz,m[1].xyz,m[2].xyz))*faces[s.faceIdx].plane.xyz)*select(-1.0,1.0,s.frontFace!=0u);
  }
  fn compatible(a:ReconstructionPixel,b:ReconstructionPixel)->bool {
    if a.moments.w==0.0||b.moments.w==0.0||((bitcast<u32>(a.position.w)==MISS_OBJECT)!=(bitcast<u32>(b.position.w)==MISS_OBJECT))${o.separateObjects ? '||bitcast<u32>(a.position.w)!=bitcast<u32>(b.position.w)' : ''}{return false;}
    if bitcast<u32>(a.position.w)==MISS_OBJECT{return dot(a.position.xyz,b.position.xyz)>=f32(${o.backgroundAgreement});}
    let delta=b.position.xyz-a.position.xyz;
    let footprint=max(f32(${o.depthFloor}),length(a.position.xyz-viewMatrix[3].xyz)/f32(min(viewport.x,viewport.y)));
    return dot(a.normal.xyz,b.normal.xyz)>=f32(${o.historyNormal})&&abs(dot(delta,a.normal.xyz))<footprint*f32(${o.historyDepth});
  }
  @compute @workgroup_size(8,8)
  fn main(@builtin(global_invocation_id) id:vec3u) {
    if any(id.xy>=viewport){return;}
    let idx=index(id.xy,id.z);
    let raw=textureLoad(rawImage,id.xy,id.z);
    let rgb=raw.rgb/max(raw.w,1.0);
    var s=representative(idx);
    let l=luminance(rgb);
    var result=ReconstructionPixel(vec4f(rgb,0),vec4f(l,l*l,1,select(0.0,1.0,s.birth!=0u)),vec4f(s.position,bitcast<f32>(s.objectIdx)),vec4f(normalAt(s),0));
    ${
      anchors
        ? /* wgsl */ `
    if s.birth==0u {
      result=${anchorSource}[idx];
      s.position=result.position.xyz;s.objectIdx=bitcast<u32>(result.position.w);
      s.birth=u32(result.moments.w>0.0);
    }
    `
        : ''
    }
    ${
      filter === Filter.GradientDomain
        ? `
    domainEdges(id,idx,s,raw);
    result.color.w=select(-1.,0.,raw.w>0.);
    `
        : `
    var population=sourcePopulation(idx);
    ${
      directEvidence
        ? `
    let directGuide=diffuseGuides[idx];
    population.effective*=max(1.0,directGuide.source.w);
    for(var channel=0u;channel<3u;channel++){
      population.revision=populationWord(population.revision,bitcast<u32>(directGuide.direct[channel]));
      population.revision=populationWord(population.revision,bitcast<u32>(directGuide.albedo[channel]));
      population.revision=populationWord(population.revision,bitcast<u32>(directGuide.emission[channel]));
    }
    population.revision=(populationWord(population.revision,bitcast<u32>(directGuide.source.w))&0x7f7fffffu)|1u;
    `
        : ''
    }result.normal.w=bitcast<f32>(population.revision);result.moments.z=population.effective;
    // A spatial moment estimate bootstraps variance after disocclusion, including
    // the one-sample case where temporal moments alone give zero variance.
    var first=0.0;var second=0.0;var count=0.0;
    for(var y=-${o.varianceRadius};y<=${o.varianceRadius};y++){for(var x=-${o.varianceRadius};x<=${o.varianceRadius};x++){
      let p=vec2i(id.xy)+vec2i(x,y);
      if any(p<vec2i(0))||any(p>=vec2i(viewport)){continue;}
      let neighbor=representative(index(vec2u(p),id.z));
      let g=ReconstructionPixel(vec4f(0),vec4f(0,0,0,select(0.0,1.0,neighbor.birth!=0u)),vec4f(neighbor.position,bitcast<f32>(neighbor.objectIdx)),vec4f(normalAt(neighbor),0));
      if !compatible(result,g){continue;}
      let value=textureLoad(rawImage,p,id.z);let lum=luminance(value.rgb/max(value.w,1.0));
      first+=lum;second+=lum*lum;count+=1.0;
    }}
    let localVariance=max(0.0,second/max(count,1.0)-pow(first/max(count,1.0),2.0));
    // With independent observations, texture contrast is not Monte Carlo noise.
    // Cached fields and one-sample buckets instead need the spatial bootstrap.
    let spatialVariance=${independentSamples ? 'sampleVariance(idx,s.objectIdx,localVariance)' : 'localVariance'}*f32(${o.varianceFloor});
    ${confidence && confidence !== 'gi' ? `let bootstrap=max(spatialVariance,select(0.0,localVariance/max(population.effective,1.0),population.effective<f32(${o.varianceWarmup})));` : ''}
    result.color.w=select(-1.0,${confidence && confidence !== 'gi' ? 'bootstrap' : 'spatialVariance'}${confidence === 'gi' ? '/sqrt(max(population.effective,1.0))' : ''},raw.w>0.0);
    ${directEvidence ? `if raw.w>0.0&&diffuseGuides[idx].source.w>=2.0{result.color.w=max(diffuseGuides[idx].direct.w,select(0.0,localVariance/max(population.effective,1.0),population.effective<f32(${o.varianceWarmup})));}` : ''}
    ${
      filter === Filter.SVGF || filter === Filter.ASVGF
        ? /* wgsl */ `
    if frame.counter>0u&&s.birth!=0u {
      let projected=projectHistorySampleInView(s,previousViewInvMatrix);
      if projected.z>0.0&&all(projected.xy>=vec2f(0))&&all(projected.xy<viewportf) {
        let origin=vec2i(floor(projected.xy-0.5));let fraction=fract(projected.xy-0.5);
        var oldColor=vec4f(0);var oldMoments=vec4f(0);var total=0.0;var bestWeight=0.0;var oldBucket=0u;var oldRevision=0u;
        for(var y=0;y<2;y++){for(var x=0;x<2;x++){
          let p=origin+vec2i(x,y);
          if any(p<vec2i(0))||any(p>=vec2i(viewport)){continue;}
          let old=previousReconstruction[index(vec2u(p),id.z)];
          if !compatible(result,old)||old.color.w<0.0{continue;}
          let weight=select(1.0-fraction.x,fraction.x,x==1)*select(1.0-fraction.y,fraction.y,y==1);
          if weight>bestWeight{bestWeight=weight;oldBucket=index(vec2u(p),id.z);oldRevision=bitcast<u32>(old.normal.w);}
          oldColor+=old.color*weight;oldMoments+=old.moments*weight;total+=weight;
        }}
        if total>0.001 {
          oldColor/=total;oldMoments/=total;
          var alpha=max(f32(${o.temporalAlpha}),1.0/min(f32(${o.maxHistory}),oldMoments.z+1.0));
          ${
            filter === Filter.ASVGF
              ? /* wgsl */ `
          // Reconstruct the sparse relative gradient with surface-aware weights.
          let tile=vec2i(id.xy/${o.gradientTileSize}u);let probeSize=vec2i((viewport+vec2u(${o.gradientTileSize - 1}))/${o.gradientTileSize}u);
          var gradient=0.0;var gradientWeight=0.0;
          for(var y=-${o.gradientRadius};y<=${o.gradientRadius};y++){for(var x=-${o.gradientRadius};x<=${o.gradientRadius};x++){
            let p=tile+vec2i(x,y);if any(p<vec2i(0))||any(p>=probeSize){continue;}
            let point=textureLoad(probes,p,id.z*5u);
            if point.w!=select(f32(s.objectIdx),-1.0,s.objectIdx==MISS_OBJECT){continue;}
            var w=exp(-f32(x*x+y*y)/f32(${2 * o.gradientSigma * o.gradientSigma}));
            if s.objectIdx!=MISS_OBJECT {
              let footprint=max(f32(${o.depthFloor}),length(s.position-viewMatrix[3].xyz)/f32(min(viewport.x,viewport.y)));
              w*=exp(-abs(dot(point.xyz-s.position,result.normal.xyz))/(footprint*f32(${o.gradientDepth})));
            }else{w*=${o.gradientBackgroundPower === 0 ? '1.0' : `pow(max(0.0,dot(point.xyz,s.position)),f32(${o.gradientBackgroundPower}))`};}

            gradient+=textureLoad(probes,p,id.z*5u+3u).w*w;gradientWeight+=w;
          }}
          alpha=max(alpha,clamp(f32(${o.gradientScale})*gradient/max(gradientWeight,0.001),0.0,1.0));
          `
              : ''
          }
          if raw.w==0.0 {
            // Reuse actual history rather than blending missing shading as black.
            result.color=oldColor;result.moments=oldMoments;
          }else{

          if population.revision==oldRevision {
            result.color=oldColor;result.moments=oldMoments;
          }else if ${confidence === 'gi' ? 'true' : 'populationsOverlap(idx,oldBucket)'} {
            // An updated overlapping population already contains the old data.
            // Use its accumulated mean and measured uncertainty once.
            if ${confidence === 'gi' ? 'true' : `population.effective<f32(${o.varianceWarmup})`}{
              result.color.w=max(result.color.w,mix(oldColor.w,result.color.w,f32(${o.momentsAlpha})));
            }
            result.moments=vec4f(l,l*l+max(0.0,result.color.w),population.effective,1);
          }else{
            let n=max(population.effective,1.0);let oldN=max(oldMoments.z,1.0);
            alpha=max(alpha,n/(n+oldN));
            result.color=vec4f(mix(oldColor.rgb,rgb,alpha),oldColor.w*(1.0-alpha)*(1.0-alpha)+result.color.w*alpha*alpha);
            let effective=1.0/((1.0-alpha)*(1.0-alpha)/oldN+alpha*alpha/n);
            let lum=luminance(result.color.rgb);
            result.moments=vec4f(lum,lum*lum+result.color.w,min(max(f32(${o.maxHistory}),n),effective),1);
          }
          }
        }
      }
    }
    `
        : ''
    }
    `
    }
    ${writeHistory ? 'currentReconstruction[idx]=result;' : ''}
    textureStore(outputImage,id.xy,id.z,result.color);
  }
`;

export const spatialShader = (
  filter: Filter,
  step: number,
  o: ReconstructionOptions = defaultReconstructionOptions,
  holesOnly = false,
  geometryOnly = false
) => /* wgsl */ `
  ${reconstructionTypes}
  @compute @workgroup_size(8,8)
  fn main(@builtin(global_invocation_id) id:vec3u) {
    let size=textureDimensions(inputImage);
    if any(id.xy>=size){return;}
    let idx=id.x+id.y*size.x+id.z*size.x*size.y;
    let center=textureLoad(inputImage,id.xy,id.z);
    let geometry=currentReconstruction[idx];
    ${holesOnly ? 'if center.w>=0.0{textureStore(outputImage,id.xy,id.z,center);return;}' : !o.fillHoles ? 'if center.w<0.0{textureStore(outputImage,id.xy,id.z,center);return;}' : ''}
    var sum=vec3f(0);var total=0.0;var variance=0.0;
    for(var y=-${filter < Filter.Atrous ? o.radius : o.waveletRadius};y<=${filter < Filter.Atrous ? o.radius : o.waveletRadius};y++){for(var x=-${filter < Filter.Atrous ? o.radius : o.waveletRadius};x<=${filter < Filter.Atrous ? o.radius : o.waveletRadius};x++){
      let p=vec2i(id.xy)+vec2i(x,y)*${step};
      if any(p<vec2i(0))||any(p>=vec2i(size)){continue;}
      let value=textureLoad(inputImage,p,id.z);
      if value.w<0.0{continue;}
      var w=1.0;
      ${filter === Filter.Tent ? `w=f32((${o.radius + 1}-abs(x))*(${o.radius + 1}-abs(y)));` : filter >= Filter.Atrous ? `let kernel=array<f32,${o.waveletRadius * 2 + 1}>(${binomialKernel(o.waveletRadius)});w=kernel[u32(x+${o.waveletRadius})]*kernel[u32(y+${o.waveletRadius})];` : filter !== Filter.Box ? `w=exp(-f32(x*x+y*y)/f32(${2 * o.gaussianSigma * o.gaussianSigma}));` : ''}
      ${
        filter >= Filter.Bilateral
          ? /* wgsl */ `
      let neighbor=currentReconstruction[u32(p.x)+u32(p.y)*size.x+id.z*size.x*size.y];
      if geometry.moments.w==0.0||neighbor.moments.w==0.0||((bitcast<u32>(geometry.position.w)==0xffffffffu)!=(bitcast<u32>(neighbor.position.w)==0xffffffffu))${o.separateObjects ? '||bitcast<u32>(geometry.position.w)!=bitcast<u32>(neighbor.position.w)' : ''}{continue;}
      if bitcast<u32>(geometry.position.w)!=0xffffffffu {
        let delta=neighbor.position.xyz-geometry.position.xyz;
        let depthScale=max(f32(${o.depthFloor}),length(geometry.position.xyz-filterView[3].xyz)/f32(min(size.x,size.y)));
        ${o.normalPower === 0 ? '' : `w*=pow(max(0.0,dot(geometry.normal.xyz,neighbor.normal.xyz)),f32(${o.normalPower}));`}
        w*=exp(-abs(dot(delta,geometry.normal.xyz))/(depthScale*f32(${step})*f32(${o.depthSigma})+f32(${o.depthFloor})));
      }
      // Filtered variance propagates between wavelet levels, but the original
      // noise estimate must keep coarse levels responsive to persistent noise.
      let noise=max(max(center.w,value.w),max(geometry.color.w,neighbor.color.w));
      let sigma=f32(${o.luminanceSigma})*sqrt(max(noise,0.0))+f32(${o.luminanceFloor});
      // A missing center has no color edge to preserve. Geometry still rejects
      // neighbors on another object or across a depth/normal discontinuity.
      ${geometryOnly ? '' : 'if center.w>=0.0{w*=exp(-abs(luminance(value.rgb)-luminance(center.rgb))/sigma);}'}
      `
          : ''
      }
      sum+=value.rgb*w;total+=w;variance+=value.w*w*w;
    }}
    var result=center;
    if total>0.0 {result=vec4f(sum/total,variance/(total*total));}
    textureStore(outputImage,id.xy,id.z,result);
  }
`;

/** Linear-HDR EMA, optionally surface-reprojected, before hole filling.
 * Inferred spatial fills never enter history. */
export const emaShader = (
  rate: number,
  o: ReconstructionOptions = defaultReconstructionOptions
) => /* wgsl */ `
  ${reconstructionTypes}
  fn emaSurfaceMatches(a:ReconstructionPixel,b:ReconstructionPixel)->bool {
    if a.moments.w==0.0||b.moments.w==0.0||bitcast<u32>(a.position.w)!=bitcast<u32>(b.position.w){return false;}
    if bitcast<u32>(a.position.w)==0xffffffffu {
      return dot(a.position.xyz,b.position.xyz)>=f32(${o.backgroundAgreement});
    }
    let delta=b.position.xyz-a.position.xyz;
    let footprint=max(f32(${o.depthFloor}),length(a.position.xyz-viewMatrix[3].xyz)/f32(min(viewport.x,viewport.y)));
    return dot(a.normal.xyz,b.normal.xyz)>=f32(${o.historyNormal})&&
      max(abs(dot(delta,a.normal.xyz)),abs(dot(delta,b.normal.xyz)))<=footprint*f32(${o.historyDepth});
  }
  fn emaHistoryPosition(geometry:ReconstructionPixel,pixel:vec2u)->vec3f {
    let center=vec2f(pixel)+0.5;
    if frame.motion==0u{return vec3f(center,1);}
    var sample:HistorySample;
    sample.position=geometry.position.xyz;sample.objectIdx=bitcast<u32>(geometry.position.w);
    let old=projectHistorySampleInView(sample,previousViewInvMatrix);
    let now=projectHistorySampleInView(sample,viewInvMatrix);
    // Preserve subpixel sample offsets when applying the surface's motion.
    return vec3f(old.xy-now.xy+center,min(old.z,now.z));
  }
  @compute @workgroup_size(8,8)
  fn main(@builtin(global_invocation_id) id:vec3u) {
    let size=textureDimensions(inputImage);if any(id.xy>=size){return;}
    let idx=id.x+id.y*size.x+id.z*size.x*size.y;
    let geometry=currentReconstruction[idx];
    let current=textureLoad(inputImage,id.xy,id.z);
    let baseRate=f32(${rate})*clamp(frame.renderProbability,0.0,1.0);
    var blendRate=baseRate;
    ${
      !o.emaReprojection || o.emaMotionMode === EMAMotionMode['Scale rate']
        ? /* wgsl */ `
    if frame.motion!=0u {
      blendRate=1.0;
      ${
        o.emaMotionMode === EMAMotionMode['Scale rate']
          ? /* wgsl */ `
      if geometry.moments.w>0.0 {
        let projected=emaHistoryPosition(geometry,id.xy);
        if projected.z>0.0 {
          let movement=length(projected.xy-(vec2f(id.xy)+0.5));
          blendRate=mix(baseRate,1.0,clamp(movement/f32(${o.emaMotionPixels}),0.0,1.0));
        }
      }
      `
          : ''
      }
    }
    `
        : ''
    }
    var previous=vec3f(0);var total=0.0;
    // View-dependent shading can reset the tracer counter on camera movement.
    // EMA can still use history in that frame.
    if (frame.counter>0u||frame.motion!=0u)&&blendRate<1.0 {
      ${
        o.emaReprojection
          ? /* wgsl */ `
      if geometry.moments.w>0.0 {
      let projected=emaHistoryPosition(geometry,id.xy);
      if projected.z>0.0&&all(projected.xy>=vec2f(0))&&all(projected.xy<viewportf) {
        let origin=vec2i(floor(projected.xy-0.5));let fraction=fract(projected.xy-0.5);
        for(var y=0;y<2;y++){for(var x=0;x<2;x++){
          let p=origin+vec2i(x,y);
          if any(p<vec2i(0))||any(p>=vec2i(size)){continue;}
          let oldGeometry=previousReconstruction[u32(p.x)+u32(p.y)*size.x+id.z*size.x*size.y];
          if !emaSurfaceMatches(geometry,oldGeometry){continue;}
          let value=textureLoad(previousEMA,p,id.z);if value.w<=0.0{continue;}
          let weight=select(1.0-fraction.x,fraction.x,x==1)*select(1.0-fraction.y,fraction.y,y==1);
          previous+=value.rgb*weight;total+=weight;
        }}
      }
      }
      `
          : /* wgsl */ `
      let value=textureLoad(previousEMA,id.xy,id.z);
      if value.w>0.0{previous=value.rgb;total=1.0;}
      `
      }
    }
    let validHistory=total>0.001;
    if validHistory{previous/=total;}
    var result=current;var history=vec4f(0);
    if current.w>=0.0 {
      if validHistory{result=vec4f(mix(previous,current.rgb,blendRate),current.w);}
      history=vec4f(result.rgb,1);
    }else if validHistory {
      result=vec4f(previous,0);history=vec4f(previous,1);
    }
    textureStore(outputImage,id.xy,id.z,result);
    textureStore(currentEMA,id.xy,id.z,history);
  }
`;
