export type CachePresentationLevel = { count: number; offset: number };
export function cachePresentationLayout(count: number) {
  const levels: CachePresentationLevel[] = [{ count, offset: 0 }];
  let words = 0;
  while (count > 256) {
    count = Math.ceil(count / 256);
    levels.push({ count, offset: words });
    words += count;
  }
  return { levels, words };
}

/** Choose work independently of RGB, then rotate the list uniformly. Conditional
 * on any selected count, every observation has the same inclusion probability,
 * so the collected sum / actual count still estimates the full pixel mean. */
export function cachePresentationSamplingWGSL(
  probability: string,
  sequence = 'frame.counter'
) {
  return /*wgsl*/ `
  fn cachePresentationHash(value:u32)->u32{
    var x=value;x=(x^(x>>16u))*0x7feb352du;x=(x^(x>>15u))*0x846ca68bu;return x^(x>>16u);
  }
  fn cachePresentationRandom(cell:u32,stream:u32)->u32{
    return cachePresentationHash(cell^cachePresentationHash(${sequence})^stream);
  }
  fn cachePresentationSampleCount(count:u32,cell:u32)->u32{
    let p=clamp(${probability},0.,1.);
    if count<=1u||p<=0.{return count;}if p>=1.{return 1u;}
    // Invert the geometric CDF once instead of drawing after each sample.
    // The small-p series avoids rounding 1-p to one in native f32.
    var logContinue=-p*(1.+p*(.5+p/3.));if p>=.01{logContinue=log(1.-p);}
    let u=f32((cachePresentationRandom(cell,0xa511e9b3u)>>8u)+1u)/16777216.;
    return 1u+u32(min(f32(count-1u),floor(log(u)/logContinue)));
  }
  fn cachePresentationSampleStart(count:u32,cell:u32)->u32{
    if count<=1u||${probability}<=0.{return 0u;}
    let u=f32(cachePresentationRandom(cell,0x63d83595u)>>8u)/16777216.;
    return min(count-1u,u32(u*f32(count)));
  }
  `;
}

/** The retired admission payload stores one classified source per observation.
 * Counts become cursors only after all lighting/importance work has finished. */
export function cachePresentationShader(
  levels: CachePresentationLevel[],
  groups: number,
  outputs: string,
  presentationOnly: boolean,
  stopProbability?: string,
  samplingSequence?: string,
  sampleValue = 'sample.contribution',
  sampleAccumulate?: string,
  viewSpecificDirect = false,
  multiplicity?: { recordWords: number; word: number },
  sampleReader = 'cacheCurrent(source)'
) {
  return /*wgsl*/ `
  ${stopProbability ? cachePresentationSamplingWGSL(stopProbability, samplingSequence) : ''}
  var<workgroup> cachePresentationPrefix:array<u32,256>;
  fn cachePresentationScan(value:u32,local:u32)->u32{
    cachePresentationPrefix[local]=value;workgroupBarrier();
    for(var offset=1u;offset<256u;offset*=2u){
      var before=0u;if local>=offset{before=cachePresentationPrefix[local-offset];}
      workgroupBarrier();cachePresentationPrefix[local]+=before;workgroupBarrier();
    }
    return cachePresentationPrefix[local]-value;
  }
  ${levels
    .map(
      (level, i) => /*wgsl*/ `
  @compute @workgroup_size(256) fn rescuePresentationScan${i}(@builtin(workgroup_id) group:vec3u,@builtin(local_invocation_id) local:vec3u){
    let block=group.x+group.y*${groups}u;let index=block*256u+local.x;
    var value=0u;if index<${level.count}u{value=${i === 0 ? 'atomicLoad(&rescueInput.inverse[index])&0x7fffffffu' : `presentationScratch[${level.offset}u+index]`};}
    let offset=cachePresentationScan(value,local.x);
    if index<${level.count}u{${i === 0 ? `atomicStore(&rescueInput.offerCounts[index],offset${viewSpecificDirect ? '|(atomicLoad(&rescueInput.inverse[index])&0x80000000u)' : ''});atomicStore(&rescueInput.inverse[index],0u);` : `presentationScratch[${level.offset}u+index]=offset;`}}
    ${i + 1 < levels.length ? `if local.x==255u&&block<${levels[i + 1].count}u{presentationScratch[${levels[i + 1].offset}u+block]=cachePresentationPrefix[255];}` : ''}
  }
  `
    )
    .join('')}
  ${levels
    .slice(0, -1)
    .map(
      (level, i) => /*wgsl*/ `
  @compute @workgroup_size(64) fn rescuePresentationOffset${i}(@builtin(global_invocation_id) id:vec3u){
    let index=rescueInvocation(id);if index>=${level.count}u{return;}
    let offset=presentationScratch[${levels[i + 1].offset}u+index/256u];
    ${i === 0 ? 'atomicAdd(&rescueInput.offerCounts[index],offset);' : `presentationScratch[${level.offset}u+index]+=offset;`}
  }
  `
    )
    .join('')}
  @compute @workgroup_size(64) fn rescuePresentationScatter(@builtin(global_invocation_id) id:vec3u){
    let cell=rescueInvocation(id);if cell>=CACHE_PRIMARY_CELLS+CACHE_AUX_CELLS{return;}
    let base=cacheBase(cell);let count=cacheCount(cell);
    for(var k=0u;k<count;k++){
      let source=base+k;cacheBindPoint(source,true);if cacheBoundPoint==0u{continue;}
      let destination=rescueValue(4u+cacheMetadata(source,true));if destination>=${levels[0].count}u{continue;}
      ${
        multiplicity && stopProbability
          ? `// Uniform packet stopping cannot preserve unequal proposal multiplicities.
      // Reuse the existing full-collection tag, after coverage work has finished.
      if ${stopProbability}>0.&&pointPoolLoad((cacheBoundPoint-1u)*${multiplicity.recordWords}u+${multiplicity.word}u)>1u{atomicOr(&rescueInput.offerCounts[destination],0x80000000u);}`
          : ''
      }
      let offset=(atomicLoad(&rescueInput.offerCounts[destination])${viewSpecificDirect ? '&0x7fffffffu' : ''})+atomicAdd(&rescueInput.inverse[destination],1u);
      atomicStore(&rescueInput.transient[rescueOfferIndex(offset)],source);
    }
  }
  @compute @workgroup_size(64) fn rescueComposeClassified(@builtin(global_invocation_id) id:vec3u){
    let pixel=rescueInvocation(id);if pixel>=viewport.x*viewport.y{return;}
    cacheBackgroundReady=false;counter=frame.counter;${presentationOnly ? '' : 'cacheDisplay=true;'}
    cacheDisplayPixel=vec2u(pixel%viewport.x,pixel/viewport.x);
    for(var output=0u;output<${outputs};output++){
      let cell=pixel+output*viewport.x*viewport.y;cacheDisplayLayer=output;
      cacheSum=vec3f(0);cacheWeight=0.;cacheRepresentative=CACHE_NONE;
      let taggedOffset=atomicLoad(&rescueInput.offerCounts[cell]);let offset=taggedOffset${viewSpecificDirect ? '&0x7fffffffu' : ''};let count=atomicLoad(&rescueInput.inverse[cell]);cacheExpected=count;
      ${stopProbability ? `let collected=${viewSpecificDirect ? 'select(cachePresentationSampleCount(count,cell),count,(taggedOffset&0x80000000u)!=0u)' : 'cachePresentationSampleCount(count,cell)'};var start=0u;if collected<count{start=cachePresentationSampleStart(count,cell);}` : 'let collected=count;'}
      for(var k=0u;k<collected;k++){
        ${stopProbability ? 'var index=start+k;if index>=count{index-=count;}' : 'let index=k;'}
        let source=atomicLoad(&rescueInput.transient[rescueOfferIndex(offset+index)]);cacheBindPoint(source,true);
        let sample=${sampleReader};${sampleAccumulate ?? `cacheSum+=${sampleValue};cacheWeight+=1.;`}cacheRepresentative=min(cacheRepresentative,source);
      }
      cachePresent(cell);
    }
  }
  `;
}
