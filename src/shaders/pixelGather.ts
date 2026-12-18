import { footprintShader } from './patchFootprint';
import { sparseRecordFields } from '../sparseHistory';
import { cachePresentationSamplingWGSL } from './cachePresentation';

/** Projection writes one intrusive link per canonical point. Admission has
 * finished with its destination metadata. The pixel owns the list exclusively
 * until it replaces the head with the representative for reconstruction. */
export function pixelGatherShader(
  words: number,
  signatures: boolean,
  probability: string,
  residuals = false,
  aperture = false
) {
  const fields = sparseRecordFields(words);
  const physical = fields.physical;
  const canFilter =
    'gaussian' in fields && fields.gaussian && fields.gi && !aperture;
  const visibilityFields = [
    0,
    1,
    2,
    3,
    4,
    5,
    6,
    7,
    8,
    fields.direction + 3,
    fields.direction + 8,
    fields.direction + 9,
    fields.direction + 10,
    fields.state + 1,
    fields.flags,
  ];
  const gather = (test: boolean) => /*wgsl*/ `
  @compute @workgroup_size(64) fn ${test ? 'rescueGatherChecked' : 'rescueGatherVisible'}(@builtin(global_invocation_id) id:vec3u){
    let index=rescueInvocation(id);
    if index==0u{atomicStore(&rescueInput.stats[10],1u);}
    let pixel=cacheBucket(index,true);
    if pixel==CACHE_NONE{return;}
    counter=frame.counter;
    cacheDisplayPixel=vec2u(pixel%viewport.x,pixel/viewport.x);
    cacheRepresentative=CACHE_NONE;
    var head=atomicLoad(&rescueInput.inverse[pixel]);
    ${
      test
        ? `cacheDisplayLayer=displayPeel(cacheDisplayPixel);
    if cacheDisplayLayer==CACHE_NONE{head=0u;}`
        : ''
    }
    for(var visited=0u;head!=0u&&visited<pointPool.capacity;visited++){
      let point=head-1u;
      head=rescueValue(4u+head);
      ${test ? 'if !cacheCheckPoint(point){continue;}' : ''}
      cacheAddVisible(point,auxSparseDecode(pointPoolReadRecord(point,${words}u)));
    }
    cacheDisplayLayer=0u;cachePresent(pixel);
  }`;
  return /*wgsl*/ `
  ${cachePresentationSamplingWGSL(probability, 'sampling.sequence.x^(sampling.sequence.y*0x27780373u)')}
  ${
    aperture
      ? `// Draw once per patch per frame. The two passes use the same variates
  // for the projected bucket, visibility ray and conditional radiance query.
  fn cacheLens(point:u32)->vec2f{
    let bits=vec2u(cachePresentationRandom(point,0xa404b317u),cachePresentationRandom(point,0x14f20cabu));
    return 2.*aperturePosition(vec2f(bits>>vec2u(8))/16777216.,false);
  }`
      : ''
  }
  fn cacheProjectPoint(point:u32){
    ${!physical && !fields.gi ? 'if (frame.padding&2u)!=0u&&pointPoolReconstructed(point){return;}' : ''}
    var sample:HistorySample;
    sample.position=bitcast<vec3f>(vec3u(pointPoolRecordWord(point,0u),pointPoolRecordWord(point,1u),pointPoolRecordWord(point,2u)));
    ${aperture ? 'sample.lens=cacheLens(point);' : ''}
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
    let cell=rescueInvocation(id);
    ${physical ? 'if (rescueConfig.pad.z>>8u)!=0u&&pointPoolReferenced(cell)&&cacheOwnerPacked(cell+1u)==3u{cacheProjectPoint(cell);}' : ''}
    if cell>=CACHE_PRIMARY_CELLS+CACHE_AUX_CELLS{return;}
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
      aperture
        ? 'return visibleSampleLayerGeometry(sample,CACHE_NONE)==cacheDisplayLayer;'
        : fields.gi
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
  ${physical ? footprintShader : ''}
  ${
    fields.gi
      ? `
  // On unchanged frames the previous pixel list and its visibility proofs
  // remain valid. Advance only the proofs the last gather actually wrote.
  @compute @workgroup_size(64) fn rescueKeepVisibility(@builtin(global_invocation_id) id:vec3u){
    let point=rescueInvocation(id);
    if !pointPoolReferenced(point){return;}
    let flags=pointPoolRecordWord(point,${fields.flags}u);
    if (flags&8u)!=0u && (flags>>9u)==((frame.counter-1u)&0x7fffffu){
      giSetFlags(point|0x80000000u,(flags&511u)|(frame.counter<<9u));
    }
  }`
      : ''
  }
  fn cacheAcceptPoint(point:u32,sample:HistorySample)->bool{
    if !rescueObservationValid(sample)||sample.objectIdx==MISS_OBJECT{return false;}
    ${fields.gi ? 'if (sample.gi.flags&GI_SECONDARY)!=0u&&sample.gi.lastUpdate==0u{return false;}' : ''}
    ${physical ? 'if directionalEligibility(sample)==0u{return false;}' : ''}
    return cacheVisibleNow(point,sample);
  }
  fn cacheCollectPoint(point:u32){
    var raw=pointPoolReadRecord(point,${fields.optical || fields.gradient}u);
    var sample=auxSparseDecode(raw);
    ${aperture ? 'sample.lens=cacheLens(point);' : ''}
    if !cacheAcceptPoint(point,sample){return;}
    ${
      fields.optical
        ? `if !directionalSameView(sample)&&pointPoolRecordWord(point,${fields.optical}u)!=0u{
      for(var w=${fields.optical}u;w<${fields.gradient}u;w++){raw[w]=pointPoolRecordWord(point,w);}
      sample=auxSparseDecode(raw);
    }`
        : ''
    }
    cacheAddVisible(point,sample);
  }
  fn cacheAddVisible(point:u32,sample:HistorySample){
    ${
      physical
        ? `let observation=patchFootprint(sample,cacheDisplayPixel,${aperture ? 'sample.lens' : 'vec2f(0)'});${
            residuals
              ? `let weight=observation.w;
        cacheSum+=residualPatch(point,sample,observation.rgb)*weight;
        cacheObservationWeight+=weight;cacheWeight+=1.;`
              : 'cacheSum+=observation.rgb*observation.w;cacheObservationWeight+=observation.w;cacheWeight+=1.;'
          }`
        : 'cacheSum+=directionalPresented(sample);cacheWeight+=1.;'
    }
    cacheRepresentative=min(cacheRepresentative,point);
  }
  ${
    canFilter
      ? `
  fn cacheCheckPoint(point:u32)->bool{
    // Decode the same layout, fetching just the validity, identity, side,
    // angular support and previous GI proof used by cacheAcceptPoint.
    var w:array<u32,${words}>;
    ${visibilityFields.map((i) => `w[${i}]=pointPoolRecordWord(point,${i}u);`).join('\n')}
    return cacheAcceptPoint(point,auxSparseDecode(w));
  }
  fn cacheBucket(index:u32,consume:bool)->u32{
    if pointPool.capacity<=(viewport.x*viewport.y)/4u{
      if index>=pointPool.capacity{return CACHE_NONE;}
      if consume{return atomicExchange(&rescueInput.offerCounts[index],0u)-1u;}
      return atomicLoad(&rescueInput.offerCounts[index])-1u;
    }
    return select(CACHE_NONE,index,index<viewport.x*viewport.y);
  }
  @compute @workgroup_size(64) fn rescueFilterPixel(@builtin(global_invocation_id) id:vec3u,@builtin(num_workgroups) dims:vec3u){
    let width=64u/dims.z;
    if id.x%64u>=width{return;}
    let pixel=cacheBucket(rescueInvocation(id)+id.z*width,false);
    if pixel==CACHE_NONE{return;}
    var head=atomicLoad(&rescueInput.inverse[pixel]);
    if head==0u{return;}
    counter=frame.counter;
    cacheDisplayPixel=vec2u(pixel%viewport.x,pixel/viewport.x);
    cacheDisplayLayer=displayPeel(cacheDisplayPixel);
    if cacheDisplayLayer==CACHE_NONE{atomicStore(&rescueInput.inverse[pixel],0u);return;}
    // One owner per bucket. Splice out rejected points in place, retaining
    // the floating-point summation order and the original sparse index.
    var previous=0u;
    for(var visited=0u;head!=0u&&visited<pointPool.capacity;visited++){
      let next=rescueValue(4u+head);
      if cacheCheckPoint(head-1u){previous=head;}
      else if previous==0u{atomicStore(&rescueInput.inverse[pixel],next);}
      else{rescueSetValue(4u+previous,next);}
      head=next;
    }
  }
  ${gather(true)}
  ${gather(false)}
  `
      : ''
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
  // On sparse frames avoid launching the full visibility and patch shader
  // for empty buckets. Each nonempty list has a unique first point, so its
  // handle indexes an idle admission counter without a global append cursor.
  @compute @workgroup_size(64) fn rescueIndexPixels(@builtin(global_invocation_id) id:vec3u){
    let pixel=rescueInvocation(id);if pixel>=viewport.x*viewport.y{return;}
    let head=atomicLoad(&rescueInput.inverse[pixel]);
    if head!=0u{atomicStore(&rescueInput.offerCounts[head-1u],pixel+1u);return;}
    counter=frame.counter;cacheDisplayPixel=vec2u(pixel%viewport.x,pixel/viewport.x);
    cacheDisplayLayer=0u;cacheRepresentative=CACHE_NONE;
    cachePresent(pixel);
  }
  // Preserve the per-pixel linked lists. Compact only their pixel IDs,
  // keeping nearby camera rays together regardless of point allocation order.
  var<workgroup> tileOccupancy:atomic<u32>;
  var<workgroup> tileBase:u32;
  @compute @workgroup_size(16,16) fn rescueIndexTile(
      @builtin(workgroup_id) group:vec3u,@builtin(num_workgroups) dims:vec3u,
      @builtin(local_invocation_id) lane:vec3u){
    let tile=group.x+group.y*dims.x;
    let columns=(viewport.x+15u)/16u;
    let xy=vec2u(tile%columns,tile/columns)*16u+lane.xy;
    let pixel=xy.x+xy.y*viewport.x;
    var offset=CACHE_NONE;
    if all(xy<viewport)&&atomicLoad(&rescueInput.inverse[pixel])!=0u{
      offset=atomicAdd(&tileOccupancy,1u);
    }
    workgroupBarrier();
    if all(lane.xy==vec2u(0)){
      let count=atomicLoad(&tileOccupancy);
      if count>0u{tileBase=atomicAdd(&rescueInput.offerCounts[pointPool.capacity],count);}
    }
    workgroupBarrier();
    if any(xy>=viewport){return;}
    if offset!=CACHE_NONE{
      atomicStore(&rescueInput.offerCounts[tileBase+offset],pixel+1u);
      return;
    }
    counter=frame.counter;cacheDisplayPixel=xy;
    cacheDisplayLayer=0u;cacheRepresentative=CACHE_NONE;
    cachePresent(pixel);
  }
  @compute @workgroup_size(64) fn rescueGatherPixel(@builtin(global_invocation_id) id:vec3u){
    let index=rescueInvocation(id);
    // Earlier batches save fresh observations before their slots are reused.
    // After this pass the final batch only needs to fill actual holes.
    if index==0u{atomicStore(&rescueInput.stats[10],1u);}
    var pixel=index;
    if pointPool.capacity<=(viewport.x*viewport.y)/4u{
      if index>=pointPool.capacity{return;}
      let entry=atomicExchange(&rescueInput.offerCounts[index],0u);
      if entry==0u{return;}pixel=entry-1u;
    }else if index>=viewport.x*viewport.y{return;}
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
