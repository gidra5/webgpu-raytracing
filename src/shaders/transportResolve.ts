import {
  TransportMethod,
  TransportCorrectness,
  TransportCoverage,
  SampleRetention,
  type RendererSettings,
} from '../store';
import { sampleOrderWGSL } from './sampleHistory';
import transportMath from './transportMath';
import transportLighting from './transportLighting';
import transportGI from './transportGI';
export const TRANSPORT_BATCH_SIZE = 8;
// Rich per-thread records/guide state need smaller groups than the ordinary integrator.
export const TRANSPORT_WORKGROUP_SIZE = 4;
/** Pilot -> proposal/observation -> field publication are distinct GPU passes. */
export default (
  settings: RendererSettings,
  emitterCount: number,
  environment: boolean
) => {
  const t = settings.transport,
    capacity = settings.gBuffer.samples;
  // This reference integrand changes with the previous estimation field itself.
  // Fresh conditional draws avoid reusing a seed correlated with that changing target.
  const freshGraph =
    settings.gi.enabled &&
    settings.gi.bouncesDepth > 1 &&
    settings.gi.coverage === TransportCoverage.RetainedLayers &&
    t.correctness === TransportCorrectness.FiniteCorrect;
  return /* wgsl */ `
  ${sampleOrderWGSL(settings.gBuffer.policy)}
  ${transportMath}
  ${transportLighting(settings, emitterCount, environment)}
  ${transportGI(settings)}
  const TRANSPORT_SPATIAL=${t.spatial && t.method !== TransportMethod.Off};
  fn transportGuideIndex(pixel:vec2u)->u32 {
    let tiles=(viewport+vec2u(7))/8u;
    return pixel.x/8u+(pixel.y/8u)*tiles.x+layer*tiles.x*tiles.y;
  }
  fn loadTransportGuide(index:u32) {
    for(var j=0u;j<64u;j++){guideWeights[j]=currentHistory.guides[index].density[j];}
  }
  // Independent lighting RNG, uniform primary coordinates and independent camera samples.
  // Never read estimation records when constructing the guide.
  @compute @workgroup_size(8,8)
  fn pilot(@builtin(global_invocation_id) id:vec3u) {
    let tiles=(viewport+vec2u(7))/8u;if any(id.xy>=tiles)||id.z>=${settings.gBuffer.layers}u{return;}
    layer=id.z;counter=frame.counter;let index=id.x+id.y*tiles.x+id.z*tiles.x*tiles.y;
    var guide:TransportGuide;
    for(var j=0u;j<64u;j++) {
      if counter>0u {guide.density[j]=previousHistory.guides[index].density[j];guide.means[j]=previousHistory.guides[index].means[j];guide.counts[j]=previousHistory.guides[index].counts[j];}
      else{guide.density[j]=1.0;guide.means[j]=1.0;}
    }
    guide.epoch=counter+1u;
    var evaluated=false;
    if frame.paused==0u && frame.retainedOnly==0u && ${t.guideBlend > 0 && t.method !== TransportMethod.Off} {
      rng_state=seed^(index*277803737u)^0xa511e9b3u;
      let span=min(vec2u(8),viewport-id.xy*8u);
      let pixel=id.xy*8u+min(vec2u(random_2()*vec2f(span)),span-1u);
      if pixelRenders(pixel){evaluated=true;
      let u=transportUniform();let info=transportPrimary(u,pixel);
      let value=transportFullReference(info,u);
      let cell=transportCell(u);let count=guide.counts[cell]+1u;
      let luminance=max(0.0,dot(value,vec3f(0.2126,0.7152,0.0722)));
      guide.means[cell]+=(luminance-guide.means[cell])/f32(count);guide.counts[cell]=count;
      var average=0.0;for(var j=0u;j<64u;j++){average+=max(guide.means[j],1e-8)/64.0;}
      for(var j=0u;j<64u;j++){let density=0.1+0.9*max(guide.means[j],1e-8)/max(average,1e-20);guide.density[j]=mix(guide.density[j],density,${t.guideBlend});}
      }
    }
    currentHistory.guides[index]=guide;
    atomicAdd(&currentHistory.metrics[0],transportQueries.x);atomicAdd(&currentHistory.metrics[1],transportQueries.y);
    if evaluated{atomicAdd(&currentHistory.metrics[2],1u);}
  }
  fn transportCompatible(a:HistorySample,b:HistorySample)->bool {
    let footprint=max(a.transport.area/max(a.weight,1e-20),b.transport.area/max(b.weight,1e-20));
    return frame.motion==0u && distance(a.position,b.position)<=4.0*sqrt(max(footprint,1e-12)) &&
      distance(a.transport.baseColor,b.transport.baseColor)<0.1 &&
      a.birth!=0u && b.birth!=0u && a.objectIdx==b.objectIdx && a.faceIdx==b.faceIdx && a.frontFace==b.frontFace &&
      a.transport.diagnostics.w==b.transport.diagnostics.w && a.transport.diagnostics.z==b.transport.diagnostics.z && dot(a.transport.normal,b.transport.normal)>0.9 &&
      a.transport.guideIndex==b.transport.guideIndex;
  }
  fn transportPrediction(s:HistorySample,parent:HistorySample,info:TransportHit,pixel:vec2u)->vec4f {
    var cached=vec4f(0);var predicted=vec3f(0);
    if info.hit.hit {
      if transportIsIndirect(s.transport.u) {
        ${settings.gi.coverage === TransportCoverage.FullScene ? 'cached=transportEndpointIndirect(info,s.transport.u);' : 'cached=transportCachedIndirect(info,s.transport.u,pixel,false);'}
        predicted=transportBranchScale()*cached.rgb;
      }else{
        let point=offsetRay(info.position,info.geometric);
        let unoccluded=transportBranchScale()*transportDirect(info.surface,point,-info.ray.dir,s.transport.u,false);
        predicted=unoccluded;
        if transportCompatible(s,parent) && parent.transport.verified>0.0 {
          let visibility=clamp((parent.transport.observation-parent.transport.emission)/max(parent.transport.unoccluded-parent.transport.emission,vec3f(1e-8)),vec3f(0),vec3f(1));
          predicted*=visibility;
        }
      }
    }
    predicted+=transportEmission(info);
    if transportCompatible(s,parent) && !transportIsIndirect(s.transport.u) {
      let du=vec4f(s.transport.u[0]-parent.transport.u[0],s.transport.u[1]-parent.transport.u[1],s.transport.u[4]-parent.transport.u[4],s.transport.u[5]-parent.transport.u[5]);
      if length(du)<0.125 {
        let linear=parent.transport.observation+parent.transport.gradient0*du.x+parent.transport.gradient1*du.y+parent.transport.gradient2*du.z+parent.transport.gradient3*du.w;
        predicted=mix(predicted,linear,0.5);
      }
    }return vec4f(predicted,cached.a);
  }
  fn transportSource(u:Primary)->u32 {
    // Continuous endpoint coordinates share a derivative only within the same selection cell.
    // Exact light identity is supplied by the CDF selection, below.
    if transportIsIndirect(u){return 0xffffffffu;}
    return directSourceIdentity(u[3]);
  }
  fn transportObservation(old:HistorySample,parent:HistorySample,u:Primary,base:Primary,weight:f32,mass:f32,pixel:vec2u,guideIndex:u32,accepted:u32)->HistorySample {
    let info=transportPrimary(u,pixel);var s=old;var state:TransportState;
    s.position=info.position;s.objectIdx=select(MISS_OBJECT,info.hit.objectIdx,info.hit.hit);s.faceIdx=select(layer,info.hit.faceIdx,info.hit.hit);
    s.frontFace=0u;
    if info.hit.hit {let inverse=models[info.hit.objectIdx].inverseWorld;let ng=transpose(mat3x3f(inverse[0].xyz,inverse[1].xyz,inverse[2].xyz))*faces[info.hit.faceIdx].plane.xyz;s.frontFace=u32(dot(ng,info.ray.dir)<0.0);}
    state.u=u;state.base=base;state.mass=mass;state.density=${t.method === TransportMethod.Metropolis ? '0.0' : '1.0/max(weight,1e-30)'};
    state.targetDensity=transportDensity(u,TRANSPORT_SPATIAL);state.epoch=frame.counter+1u;state.generation=old.transport.generation+1u;state.guideIndex=guideIndex;
    state.geometric=info.geometric;state.normal=info.surface.normal;state.baseColor=info.surface.base;
    state.area=transportFootprint(info,u,pixel)*weight;state.emission=transportEmission(info);
    state.score=transportScore(u,TRANSPORT_SPATIAL);
    state.diagnostics=vec4u(accepted,0u,transportSource(u),u32(transportIsIndirect(u)));
    if info.hit.hit && !transportIsIndirect(u){state.unoccluded=state.emission+transportBranchScale()*transportDirect(info.surface,offsetRay(info.position,info.geometric),-info.ray.dir,u,false);}
    s.transport=state;s.weight=weight;
    transportSecondaryReady=false;
    let prediction=transportPrediction(s,parent,info,pixel);s.transport.prediction=prediction.rgb;s.transport.diagnostics.y=u32(prediction.a>0.0);
    let compatible=transportCompatible(s,parent);
    let displacement=vec4f(u[0]-parent.transport.u[0],u[1]-parent.transport.u[1],u[4]-parent.transport.u[4],u[5]-parent.transport.u[5]);
    s.transport.displacement=select(0.0,length(displacement),parent.birth>0u);
    var probability:f32=${t.verification};
    let trusted=select(compatible&&parent.transport.verified>0.0&&length(displacement)<0.125,prediction.a>0.0,transportIsIndirect(u));
    if ${t.adaptiveVerification} && probability>0.0 && !trusted{probability=1.0;}
    s.transport.verificationProbability=probability;
    let verify=random_1()<probability;
    atomicAdd(&currentHistory.metrics[3],1u);
    if verify{atomicAdd(&currentHistory.metrics[4],1u);}
    if transportIsIndirect(u){atomicAdd(&currentHistory.metrics[7],1u);if prediction.a>0.0{atomicAdd(&currentHistory.metrics[8],1u);}}
    var observation=prediction.rgb;var corrected=prediction.rgb;
    if verify {
      ${
        settings.gi.coverage === TransportCoverage.RetainedLayers
          ? `
      if transportIsIndirect(u) {observation=state.emission+transportBranchScale()*transportLayerReference(info,u,pixel);}
      else{observation=transportFullReference(info,u);}`
          : 'observation=transportFullReference(info,u);'
      }
      if probability==1.0{corrected=observation;}else{corrected+=(observation-prediction.rgb)/max(probability,1e-20);}
    }
    s.contribution=corrected;s.transport.observation=observation;s.transport.verified=select(0.0,1.0,verify);
    let error=length(observation-prediction.rgb);s.transport.uncertainty=select(1.0,error,verify);
    s.transport.residualVariance=parent.transport.residualVariance;
    if probability>0.0{s.transport.residualVariance=mix(parent.transport.residualVariance,select(0.0,error*error/probability,verify),0.25);}
    if !transportIsIndirect(u){s.transport.direct=corrected-state.emission;}
    // Regularized minimum-change secant fit to compatible, verified RGB observations.
    if compatible && length(displacement)<0.125 {
      s.transport.gradient0=parent.transport.gradient0;s.transport.gradient1=parent.transport.gradient1;s.transport.gradient2=parent.transport.gradient2;s.transport.gradient3=parent.transport.gradient3;
      if verify && parent.transport.verified>0.0 {
        let predictedDelta=parent.transport.gradient0*displacement.x+parent.transport.gradient1*displacement.y+parent.transport.gradient2*displacement.z+parent.transport.gradient3*displacement.w;
        let residual=observation-parent.transport.observation-predictedDelta;let denominator=dot(displacement,displacement)+0.001;
        s.transport.gradient0+=residual*displacement.x/denominator;s.transport.gradient1+=residual*displacement.y/denominator;
        s.transport.gradient2+=residual*displacement.z/denominator;s.transport.gradient3+=residual*displacement.w/denominator;
      }
    }return s;
  }
  fn retainTransportIndex(indices:ptr<function,array<u32,${capacity}>>,count:ptr<function,u32>,slot:u32) {
    let s=previousHistory.samples[slot];if s.birth==0u{return;}
    var insertion=0u;
    for(var i=0u;i<*count;i++) {
      let old=previousHistory.samples[(*indices)[i]];
      if old.birth==s.birth && old.identity==s.identity{return;}
      if sampleBefore(old,s){insertion++;}
    }
    if insertion>=SAMPLE_CAPACITY{return;}
    var i=min(*count,SAMPLE_CAPACITY-1u);
    while i>insertion{(*indices)[i]=(*indices)[i-1u];i--;}
    (*indices)[insertion]=slot;*count=min(*count+1u,SAMPLE_CAPACITY);
  }
  fn insertTransportRecord(bucket:u32,count:ptr<function,u32>,s:HistorySample) {
    if !(s.weight>0.0)||!all(abs(s.contribution)<vec3f(3.402823e38)){return;}
    if *count<SAMPLE_CAPACITY{currentHistory.samples[bucket*SAMPLE_CAPACITY+*count]=s;*count+=1u;return;}
    ${
      settings.gBuffer.policy === SampleRetention.KeepFirst
        ? 'return;'
        : `
    var worst=0u;
    for(var j=1u;j<SAMPLE_CAPACITY;j++){if sampleBefore(currentHistory.samples[bucket*SAMPLE_CAPACITY+worst],currentHistory.samples[bucket*SAMPLE_CAPACITY+j]){worst=j;}}
    if sampleBefore(s,currentHistory.samples[bucket*SAMPLE_CAPACITY+worst]){currentHistory.samples[bucket*SAMPLE_CAPACITY+worst]=s;}`
    }
  }
  @compute @workgroup_size(${TRANSPORT_WORKGROUP_SIZE},${TRANSPORT_WORKGROUP_SIZE})
  fn main(@builtin(global_invocation_id) id:vec3u) {
    let pixel=id.xy+frame.offset;if any(pixel>=viewport){return;}
    layer=id.z;counter=frame.counter;let idx=pixel.x+pixel.y*viewport.x+layer*viewport.x*viewport.y;
    let guideIndex=transportGuideIndex(pixel);loadTransportGuide(guideIndex);
    var selected:array<u32,${capacity}>;var count=0u;
    if counter>0u {
      for(var oldLayer=0u;oldLayer<${settings.gBuffer.layers}u;oldLayer++) {
        if frame.motion==0u && oldLayer!=layer{continue;}
        let bin=pixel.x+pixel.y*viewport.x+oldLayer*viewport.x*viewport.y;var link=atomicLoad(&currentHistory.heads[bin]);
        while link>0u {
          let slot=link-1u;
          // Moved-camera records are proposal information, never old current-view observations.
          if frame.motion!=0u || oldLayer==layer{retainTransportIndex(&selected,&count,slot);}
          link=previousHistory.links[slot];
        }
      }
    }
    rng_state=seed^(idx*747796405u)^0x63d83595u^(frame.sampleOffset*277803737u);
    let ancestorCount=count;
    if frame.sampleOffset==0u {
      for(var j=0u;j<SAMPLE_CAPACITY;j++) {
        if j<count{currentHistory.samples[idx*SAMPLE_CAPACITY+j]=previousHistory.samples[selected[j]];}
        else{currentHistory.samples[idx*SAMPLE_CAPACITY+j].birth=0u;}
      }
    }else{count=0u;for(var j=0u;j<SAMPLE_CAPACITY;j++){if currentHistory.samples[idx*SAMPLE_CAPACITY+j].birth!=0u{count++;}}}
    if pixelRenders(pixel)&&frame.retainedOnly==0u && (frame.paused==0u || counter==0u || frame.motion!=0u) {
      // Insert independent records; refinement is separate from insertion/eviction policy.
      if frame.sampleOffset==0u {
        for(var j=0u;j<${settings.gi.samplesPerBounce}u;j++) {
          ${settings.gBuffer.policy === SampleRetention.KeepFirst ? 'if count>=SAMPLE_CAPACITY{break;}' : ''}
          var initial:HistorySample;initial.birth=counter+1u;initial.identity=idx*${settings.gi.samplesPerBounce}u+j;initial.weight=1.0;
          let base=transportUniform();
          var u=base;var weight=1.0;
          ${t.method === TransportMethod.Deterministic || t.method === TransportMethod.Metropolis ? 'u=transportMap(base,TRANSPORT_SPATIAL);weight=1.0/transportDensity(u,TRANSPORT_SPATIAL);' : ''}
          var inserted=transportObservation(initial,initial,u,base,weight,1.0,pixel,guideIndex,1u);
          insertTransportRecord(idx,&count,inserted);
        }
      }
      let updates=select(min(count,${t.refinements}u),count,frame.motion!=0u||${freshGraph});
      for(var update=frame.sampleOffset;update<min(updates,frame.sampleOffset+${TRANSPORT_BATCH_SIZE}u);update++) {
        let index=select((counter*${t.refinements}u+update)%max(count,1u),update,frame.motion!=0u);
        let old=currentHistory.samples[idx*SAMPLE_CAPACITY+index];var parent=old;var u=old.transport.u;var base=old.transport.base;var weight=old.weight;var mass=old.transport.mass;var accepted=1u;
        ${
          t.method === TransportMethod.Off
            ? `let fresh=transportUniform();
             for(var d=select(2u,0u,frame.motion!=0u);d<6u;d++){u[d]=fresh[d];}
             weight=1.0;mass=1.0;`
            : t.method === TransportMethod.ScoreMixture
              ? `
        if ancestorCount>0u && !transportGuideFlat() {
          let ancestor=min(u32(random_1()*f32(ancestorCount)),ancestorCount-1u);parent=previousHistory.samples[selected[ancestor]];
          u=transportPropose(parent.transport.u,transportScore(parent.transport.u,TRANSPORT_SPATIAL),${t.step},TRANSPORT_SPATIAL);
          if !TRANSPORT_SPATIAL{u[0]=old.transport.u[0];u[1]=old.transport.u[1];}
          if !TRANSPORT_SPATIAL && frame.motion!=0u{u[0]=random_1();u[1]=random_1();}
          var density=0.1;
          for(var j=0u;j<ancestorCount;j++) {
            let center=previousHistory.samples[selected[j]];
            density+=0.9*transportKernel(u,transportDrift(center.transport.u,transportScore(center.transport.u,TRANSPORT_SPATIAL),${t.step}),${t.step},TRANSPORT_SPATIAL)/f32(ancestorCount);
          }weight=1.0/density;
        }else{let fresh=transportUniform();for(var d=select(2u,0u,TRANSPORT_SPATIAL);d<6u;d++){u[d]=fresh[d];}weight=1.0;}`
              : t.method === TransportMethod.Deterministic
                ? `
        if frame.motion!=0u||${freshGraph}{base=transportUniform();}
        u=transportMap(base,TRANSPORT_SPATIAL);weight=1.0/transportDensity(u,TRANSPORT_SPATIAL);`
                : `
        if frame.motion!=0u||${freshGraph}{base=transportUniform();u=transportMap(base,TRANSPORT_SPATIAL);mass=1.0;}
        else{${t.correctness === TransportCorrectness.FiniteCorrect ? 'mass*=transportDensity(u,TRANSPORT_SPATIAL)/max(old.transport.targetDensity,1e-20);' : 'mass=1.0;'}}
        let proposal=transportPropose(u,transportScore(u,TRANSPORT_SPATIAL),${t.step},TRANSPORT_SPATIAL);
        let forward=transportProposalPDF(proposal,u,${t.step},TRANSPORT_SPATIAL);let reverse=transportProposalPDF(u,proposal,${t.step},TRANSPORT_SPATIAL);
        let alpha=min(1.0,transportDensity(proposal,TRANSPORT_SPATIAL)*reverse/(transportDensity(u,TRANSPORT_SPATIAL)*forward));
        accepted=u32(random_1()<alpha);if accepted!=0u{u=proposal;}
        atomicAdd(&currentHistory.metrics[5],1u);atomicAdd(&currentHistory.metrics[6],accepted);
        weight=mass/transportDensity(u,TRANSPORT_SPATIAL);`
        }
        currentHistory.samples[idx*SAMPLE_CAPACITY+index]=transportObservation(old,parent,u,base,weight,mass,pixel,guideIndex,accepted);
      }
    }
    var sum=vec3f(0);var actual=0u;var geometry:Geometry;geometry.depth=1e8;
    for(var j=0u;j<SAMPLE_CAPACITY;j++) {
      let s=currentHistory.samples[idx*SAMPLE_CAPACITY+j];
      if s.birth!=0u {sum+=s.contribution*s.weight;actual++;if geometry.depth>=1e8 && s.objectIdx!=MISS_OBJECT{geometry=Geometry(s.position,distance(s.position,viewMatrix[3].xyz),s.faceIdx,s.objectIdx);}}
    }
    currentHistory.geometry[idx]=geometry;textureStore(imageTexture,pixel,layer,vec4f(sum,f32(actual)));
    atomicAdd(&currentHistory.metrics[0],transportQueries.x);atomicAdd(&currentHistory.metrics[1],transportQueries.y);
  }
  @compute @workgroup_size(16,16)
  fn publishField(@builtin(global_invocation_id) id:vec3u) {
    let pixel=id.xy+frame.offset;if any(pixel>=viewport){return;}
    let idx=pixel.x+pixel.y*viewport.x+id.z*viewport.x*viewport.y;
    var field:LightField;
    for(var j=0u;j<SAMPLE_CAPACITY;j++) {
      let s=currentHistory.samples[idx*SAMPLE_CAPACITY+j];if s.birth==0u{continue;}
      field.reflected+=(s.contribution-s.transport.emission)*s.weight;field.direct+=s.transport.direct*s.weight;field.count+=1.0;
    }
    field.reflected/=max(1.0,field.count);field.direct/=max(1.0,field.count);currentHistory.fields[idx]=field;
  }
  `;
};
