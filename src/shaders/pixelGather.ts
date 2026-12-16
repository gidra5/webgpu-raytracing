import { sparseRecordFields } from '../sparseHistory';
import { cachePresentationSamplingWGSL } from './cachePresentation';

/** Projection writes one intrusive link per canonical point. Admission has
 * finished with its destination metadata. The pixel owns the list exclusively
 * until it replaces the head with the representative for reconstruction. */
export function pixelGatherShader(
  words: number,
  signatures: boolean,
  probability: string,
  residuals = false
) {
  const fields = sparseRecordFields(words);
  const physical = fields.physical;
  return /*wgsl*/ `
  ${cachePresentationSamplingWGSL(probability, 'sampling.sequence.x^(sampling.sequence.y*0x27780373u)')}
  fn cacheProjectPoint(point:u32){
    ${!physical && !fields.gi ? 'if (frame.padding&2u)!=0u&&pointPoolReconstructed(point){return;}' : ''}
    var sample:HistorySample;
    sample.position=bitcast<vec3f>(vec3u(pointPoolRecordWord(point,0u),pointPoolRecordWord(point,1u),pointPoolRecordWord(point,2u)));
    let p=projectHistorySample(sample);
    if !(p.z>0.)||!all(p.xy>=vec2f(0))||!all(p.xy<viewportf){return;}
    let xy=vec2u(p.xy);
    let prev=atomicExchange(&rescueInput.inverse[xy.x+xy.y*viewport.x],point+1u);
    rescueSetValue(4u+point+1u,prev);
  }
  @compute @workgroup_size(64) fn rescueProjectCandidates(@builtin(global_invocation_id) id:vec3u){
    ${
      signatures
        ? `// GI also needs a conservative identity signature for next frame's lookups.
    let cell=rescueInvocation(id);if cell>=CACHE_PRIMARY_CELLS+CACHE_AUX_CELLS{return;}
    let count=cacheCount(cell);let base=cacheBase(cell);var signature=0u;
    for(var k=0u;k<count;k++){
      let handle=cachePointHandle(base+k,true);if handle==0u{continue;}
      let point=handle-1u;
      signature|=cacheTriangleBit(pointPoolRecordWord(point,3u),pointPoolRecordWord(point,7u)&0x7fffffffu);
      cacheProjectPoint(point);
    }
    let at=(1u-rescueConfig.pad.y)*(CACHE_PRIMARY_CELLS+CACHE_AUX_CELLS)+cell;
    rescueInput.cellCounts[at]=cacheSignaturePack(rescueInput.cellCounts[at],signature);`
        : `let point=rescueInvocation(id);if pointPoolReferenced(point){cacheProjectPoint(point);}`
    }
  }

  // Visibility is lazy. An observation skipped by stochastic gathering can
  // miss a camera change, so even stationary reuse requires a recent proof.
  fn cacheVisibleNow(point:u32,sample:HistorySample)->bool{
    ${
      fields.gi
        ? `
    let flags=sample.gi.flags;
    let recent=frame.counter!=0u&&((flags>>9u)==((frame.counter-1u)&0x7fffffu));
    let stationary=frame.motion==0u&&rescueConfig.pad.x==0u&&rescueConfig.pad.z==0u;
    var layer=CACHE_NONE;
    if recent&&stationary&&(flags&8u)!=0u{
      layer=((flags>>4u)&31u)-1u;
    }else if reuseRotationLayerZero(sample){layer=0u;}
    else{layer=visibleSampleLayerGeometry(sample,CACHE_NONE);}
    giSetFlags(point|0x80000000u,giDisplayFlags(flags,layer));
    return layer==cacheDisplayLayer;`
        : `
    let at=pointPool.capacity*${words}u+point;
    let mark=pointPoolLoad(at);let result=(mark>>3u)&31u;
    let recent=frame.counter!=0u&&(mark>>8u)==((frame.counter-1u)&0xffffffu);
    var visible=false;
    if recent&&(mark&4u)!=0u&&(result&15u)==cacheDisplayLayer&&
       ${physical ? 'frame.motion==0u&&rescueConfig.pad.x==0u&&rescueConfig.pad.z==0u' : '(frame.padding&1u)!=0u&&(frame.motion==0u||coverageRotationSafe(sample,result))'}{
      visible=result<16u;
    }else{visible=visibleSampleLayerGeometry(sample,CACHE_NONE)==cacheDisplayLayer;}
    pointPoolStore(at,(mark&3u)|4u|((cacheDisplayLayer|select(16u,0u,visible))<<3u)|(frame.counter<<8u));
    return visible;`
    }
  }
  fn cacheCollectPoint(point:u32){
    var raw=pointPoolReadRecord(point,${fields.optical || fields.gradient}u);
    var sample=auxSparseDecode(raw);
    if !rescueObservationValid(sample)||sample.objectIdx==MISS_OBJECT{return;}
    ${fields.gi ? 'if (sample.gi.flags&GI_SECONDARY)!=0u&&sample.gi.lastUpdate==0u{return;}' : ''}
    ${physical ? 'if directionalEligibility(sample)==0u{return;}' : ''}
    if !cacheVisibleNow(point,sample){return;}
    ${
      fields.optical
        ? `if !directionalSameView(sample)&&pointPoolRecordWord(point,${fields.optical}u)!=0u{
      for(var w=${fields.optical}u;w<${fields.gradient}u;w++){raw[w]=pointPoolRecordWord(point,w);}
      sample=auxSparseDecode(raw);
    }`
        : ''
    }
    ${
      physical
        ? `${
            residuals
              ? `let weight=select(1.,sample.patchEvidence,sample.patchEvidence>0.);
        cacheSum+=residualPatch(point,sample,directionalPresented(sample))*weight;
        cacheObservationWeight+=weight;cacheWeight+=1.;`
              : 'let before=cacheWeight;cacheDirectionalAdd(sample);if cacheWeight==before{return;}'
          }`
        : 'cacheSum+=directionalPresented(sample);cacheWeight+=1.;'
    }
    cacheRepresentative=min(cacheRepresentative,point);
  }

  // Sample a uniform permutation without replacement. Skipping hidden entries
  // in a cyclic order would overrepresent the first point following each gap.
  fn cacheTakeCandidate(head:ptr<function,u32>,rank:u32)->u32{
    var prev=0u;var item=*head;
    for(var i=0u;i<rank;i++){prev=item;item=rescueValue(4u+item);}
    let next=rescueValue(4u+item);
    if prev==0u{*head=next;}else{rescueSetValue(4u+prev,next);}
    return item;
  }
  @compute @workgroup_size(64) fn rescueGatherPixel(@builtin(global_invocation_id) id:vec3u){
    let pixel=rescueInvocation(id);if pixel>=viewport.x*viewport.y{return;}
    // Earlier batches save fresh observations before their slots are reused.
    // After this pass the final batch only needs to fill actual holes.
    if pixel==0u{atomicStore(&rescueInput.stats[10],1u);}
    counter=frame.counter;cacheDisplayPixel=vec2u(pixel%viewport.x,pixel/viewport.x);
    cacheSum=vec3f(0);cacheWeight=0.;cacheRepresentative=CACHE_NONE;cacheBackgroundReady=false;
    var head=atomicLoad(&rescueInput.inverse[pixel]);
    cacheDisplayLayer=displayPeel(cacheDisplayPixel);
    if cacheDisplayLayer==CACHE_NONE{head=0u;}
    var remaining=0u;var stopAfter=CACHE_NONE;
    if ${probability}>0.&&head!=0u{
      var full=false;
      for(var h=head;h!=0u&&remaining<pointPool.capacity;h=rescueValue(4u+h)){
        ${
          physical
            ? `// Packet multiplicity and view-dependent direct lighting require
        // separate normalization. Conservatively collect the whole bucket.
        let point=h-1u;
        if pointPoolRecordWord(point,${fields.direction + 7}u)>1u{full=true;break;}
        if bitcast<f32>(pointPoolRecordWord(point,${fields.direction + 3}u))>0.{
          var query:HistorySample;
          query.position=bitcast<vec3f>(vec3u(pointPoolRecordWord(point,0u),pointPoolRecordWord(point,1u),pointPoolRecordWord(point,2u)));
          query.faceIdx=pointPoolRecordWord(point,3u);
          query.directionOutgoing=bitcast<vec3f>(vec3u(pointPoolRecordWord(point,${fields.direction + 8}u),pointPoolRecordWord(point,${fields.direction + 9}u),pointPoolRecordWord(point,${fields.direction + 10}u)));
          if !directionalHasCurrentDirect(query){full=true;break;}
        }`
            : ''
        }
        remaining++;
      }
      if !full{let n=cachePresentationSampleCount(remaining,pixel);if n<remaining{stopAfter=n;}}
    }
    for(var visited=0u;head!=0u&&visited<pointPool.capacity;visited++){
      var item=head;
      if stopAfter==CACHE_NONE{head=rescueValue(4u+item);}
      else{
        let u=f32(cachePresentationRandom(pixel,visited^0x63d83595u)>>8u)/16777216.;
        item=cacheTakeCandidate(&head,min(remaining-1u,u32(u*f32(remaining))));
        remaining--;
      }
      cacheCollectPoint(item-1u);
      if u32(cacheWeight)>=stopAfter{break;}
    }
    // The display peel selects visibility. Reconstruction has just one image.
    cacheDisplayLayer=0u;cachePresent(pixel);
  }
  `;
}
