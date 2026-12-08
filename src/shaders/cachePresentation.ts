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

/** The retired admission payload stores one classified source per observation.
 * Counts become cursors only after all lighting/importance work has finished. */
export function cachePresentationShader(
  levels: CachePresentationLevel[],
  groups: number,
  outputs: string,
  presentationOnly: boolean
) {
  return /*wgsl*/ `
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
    if index<${level.count}u{${i === 0 ? 'atomicStore(&rescueInput.offerCounts[index],offset);atomicStore(&rescueInput.inverse[index],0u);' : `presentationScratch[${level.offset}u+index]=offset;`}}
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
      let offset=atomicLoad(&rescueInput.offerCounts[destination])+atomicAdd(&rescueInput.inverse[destination],1u);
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
      let offset=atomicLoad(&rescueInput.offerCounts[cell]);let count=atomicLoad(&rescueInput.inverse[cell]);cacheExpected=count;
      for(var k=0u;k<count;k++){
        let source=atomicLoad(&rescueInput.transient[rescueOfferIndex(offset+k)]);cacheBindPoint(source,true);
        let sample=cacheCurrent(source);cacheSum+=sample.contribution;cacheWeight+=1.;cacheRepresentative=min(cacheRepresentative,source);
      }
      cachePresent(cell);
    }
  }
  `;
}
