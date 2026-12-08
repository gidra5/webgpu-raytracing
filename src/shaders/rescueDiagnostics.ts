import type { RendererSettings } from '../store';
import type { SecondaryCacheLayout } from './secondaryCache';

/** Explicit development capture. Normal frames never include these kernels.
 * The surface/normal masks are counterfactuals for the earlier strict admission
 * rule; current mixed-surface ownership does not require those masks. */
export default (s: RendererSettings, r: SecondaryCacheLayout) =>
  r.diagnosticCapacity
    ? /*wgsl*/ `
  @compute @workgroup_size(64) fn rescueDiagnoseOccupancy(@builtin(global_invocation_id) id:vec3u){
    let cell=rescueInvocation(id);if cell>=CACHE_PRIMARY_CELLS+${r.cells}u{return;}
    let count=cacheCount(cell);var previous:HistorySample;var mixed=false;
    for(var k=0u;k<count;k++){
      let sample=cacheCurrent(cacheBase(cell)+k);
      if !cacheContains(sample,cell){atomicAdd(&rescueInput.counters[20],1u);}
      if k>0u{mixed=mixed||sample.objectIdx!=previous.objectIdx||sample.faceIdx!=previous.faceIdx;}previous=sample;
    }
    let groups=cacheCounts(cell);
    if groups.x>${s.gBuffer.samples}u||groups.y>${r.neighborCapacity}u||groups.z>${r.graceCapacity}u{atomicAdd(&rescueInput.counters[21],1u);}
    atomicAdd(&rescueInput.counters[22],u32(mixed));atomicAdd(&rescueInput.counters[23],groups.y);
    atomicAdd(&rescueInput.counters[25],groups.x);atomicAdd(&rescueInput.counters[26],groups.z);
    atomicAdd(&rescueInput.counters[24],u32(count>0u));
    if cell<CACHE_PRIMARY_CELLS{rescueInput.occupancy[cell]=count;}
  }
  @compute @workgroup_size(64) fn rescueDiagnose(@builtin(global_invocation_id) id:vec3u){
    let i=rescueInvocation(id);if i>=${r.primarySlots + r.slots}u{return;}
    let sample=rescueSource(i);if sample.birth==0u{return;}
    atomicAdd(&rescueInput.counters[0],1u);
    if !rescueObservationValid(sample){atomicAdd(&rescueInput.counters[2],1u);return;}
    if sample.objectIdx==MISS_OBJECT{atomicAdd(&rescueInput.counters[1],1u);return;}
    let p=rescueLocal(sample.position);let display=projectHistorySample(sample);
    if p.z<rescueConfig.bounds.z||p.z>rescueConfig.bounds.w||any(abs(p.xy/p.z)>rescueConfig.bounds.xy)||display.z<=0.0||any(display.xy<vec2f(0))||any(display.xy>=viewportf){atomicAdd(&rescueInput.counters[3],1u);return;}
    atomicAdd(&rescueInput.counters[4],1u);counter=frame.counter;
    let visible=visibleSampleLayer(sample,0xffffffffu);let primary=rescueInPrimary(sample);
    var currentCount=0u;
    if visible<${s.gBuffer.layers}u{
      let pixel=vec2u(floor(display.xy));let cell=pixel.x+pixel.y*viewport.x+visible*viewport.x*viewport.y;
      for(var k=0u;k<SAMPLE_CAPACITY;k++){currentCount+=select(0u,1u,currentSampleBirth(cell*SAMPLE_CAPACITY+k)!=0u);}
    }
    if primary{atomicAdd(&rescueInput.counters[5],1u);}
    else if visible>=${s.gBuffer.layers}u{atomicAdd(&rescueInput.counters[8],1u);}
    else if currentCount<SAMPLE_CAPACITY{atomicAdd(&rescueInput.counters[6],1u);}
    else{atomicAdd(&rescueInput.counters[7],1u);}
    let assigned=cacheOwnedByAuxiliary(i);
    if !primary{atomicAdd(&rescueInput.counters[select(10u,9u,assigned)],1u);}
    let n=rescueNormal(sample);let xz=select(1u,0u,p.y>=0.0);let yz=select(3u,2u,p.x>=0.0);
    let coord=vec3f((p.x/(p.z*rescueConfig.bounds.x)*.5+.5)*f32(rescueConfig.dims.x),(p.y/(p.z*rescueConfig.bounds.y)*.5+.5)*f32(rescueConfig.dims.y),log((rescueConfig.map.x+p.z)/(rescueConfig.map.x+rescueConfig.bounds.z))/rescueConfig.map.y*f32(rescueConfig.dims.z));
    let xzEligible=abs(n.y)>=1e-6;let yzEligible=abs(n.x)>=1e-6;var masks=vec2u(0);
    var freeLegal=0u;var freeSurfaceBlocked=0u;var full=0u;
    for(var side=0u;side<2u;side++){
      let xy=vec2i(floor(vec2f(select(coord.x,coord.y,side==1u),coord.z)));
      if any(xy<vec2i(0))||xy.x>=i32(select(rescueConfig.dims.x,rescueConfig.dims.y,side==1u))||xy.y>=i32(rescueConfig.dims.z){continue;}
      let plane=select(xz,yz,side==1u);
      for(var depth=0u;depth<${s.gBuffer.layers}u;depth++){
        if rescueMatch(sample,textureLoad(layerIdentityMaps,xy,i32(plane*${s.gBuffer.layers}u+depth),0).xy){
          masks[side]|=1u<<depth;
          if select(xzEligible,yzEligible,side==1u){
            let row=rescueConfig.planes[plane];let cell=row.y+u32(xy.x)+u32(xy.y)*row.x+depth*row.x*rescueConfig.dims.z;
            var occupied=0u;for(var k=0u;k<${r.capacity}u;k++){occupied+=select(0u,1u,rescueLoad(cell*${r.capacity}u+k,true).birth!=0u);}
            if occupied>=${r.capacity}u{full++;}
            else if occupied>0u&&!rescueMatch(sample,vec2u(rescueLoad(cell*${r.capacity}u,true).faceIdx,rescueLoad(cell*${r.capacity}u,true).objectIdx)){freeSurfaceBlocked++;}
            else{freeLegal++;}
          }
        }
      }
    }
    if !primary&&!assigned{
      if !xzEligible&&!yzEligible{atomicAdd(&rescueInput.counters[12],1u);}
      else if (select(0u,masks.x,xzEligible)|select(0u,masks.y,yzEligible))==0u{atomicAdd(&rescueInput.counters[11],1u);}
      else{atomicAdd(&rescueInput.counters[13],1u);}
    }
    let at=atomicAdd(&rescueInput.counters[14],1u);if at>=${r.diagnosticCapacity}u{atomicAdd(&rescueInput.counters[15],1u);return;}
    let flags=xz|((yz-2u)<<1u)|select(0u,4u,xzEligible)|select(0u,8u,yzEligible);
    rescueInput.records[at*8u]=vec4u(bitcast<vec3u>(sample.position),sample.faceIdx);
    rescueInput.records[at*8u+1u]=vec4u(sample.objectIdx|(sample.frontFace<<31u),sample.birth,bitcast<vec2u>(display.xy));
    rescueInput.records[at*8u+2u]=vec4u(visible,select(0u,1u,primary),select(0u,1u,assigned),rescueValue(4u+cacheMetadata(i,false)));
    rescueInput.records[at*8u+3u]=vec4u(bitcast<vec3u>(coord),flags);
    rescueInput.records[at*8u+4u]=vec4u(masks,currentCount,i);
    var previousAnchor=vec3f(-1);var query=vec3f(-1);var queryFlags=0u;
    if visible<${s.gBuffer.layers}u{
      layer=visible;let pixel=vec2u(floor(display.xy));rng_state=seed+pixel.x+pixel.y*viewport.x+visible*viewport.x*viewport.y;
      let anchor=historyAnchor(pixel).sample;previousAnchor=projectHistorySampleInView(anchor,previousViewInvMatrix);
      if anchor.objectIdx!=MISS_OBJECT{
        let a=rescueLocal(anchor.position);
        if a.z>0.0{query=vec3f((a.x/(a.z*rescueConfig.bounds.x)*.5+.5)*f32(rescueConfig.dims.x),(a.y/(a.z*rescueConfig.bounds.y)*.5+.5)*f32(rescueConfig.dims.y),log((rescueConfig.map.x+a.z)/(rescueConfig.map.x+rescueConfig.bounds.z))/rescueConfig.map.y*f32(rescueConfig.dims.z));queryFlags=16u|select(1u,0u,a.y>=0.0)|(select(1u,0u,a.x>=0.0)<<1u);}
      }
    }
    rescueInput.records[at*8u+5u]=vec4u(bitcast<vec2u>(previousAnchor.xy),bitcast<vec2u>(query.xy));
    rescueInput.records[at*8u+6u]=vec4u(bitcast<u32>(query.z),queryFlags,select(0u,1u,i<${r.primarySlots}u),i/SAMPLE_CAPACITY);
    rescueInput.records[at*8u+7u]=vec4u(bitcast<u32>(previousAnchor.z),freeLegal,freeSurfaceBlocked,full);
  }
`
    : '';
