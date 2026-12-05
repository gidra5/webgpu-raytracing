/** Source-population confidence. GI update evidence is deliberately kept
 * distinct from independent Monte Carlo sample count. No frame-age counter. */
export function populationConfidenceWGSL(
  gi: boolean,
  giRecords = gi,
  presented = false
) {
  return /* wgsl */ `
  struct SourcePopulation {revision:u32,effective:f32}
  fn populationWord(h:u32,v:u32)->u32{return (h^v)*16777619u;}
  fn sourcePopulation(bucket:u32)->SourcePopulation {
    ${
      presented
        ? `
    let sample=loadPresentedGeometry(bucket);
    let pixel=vec2u(bucket%viewport.x,(bucket/viewport.x)%viewport.y);
    let raw=textureLoad(rawImage,pixel,bucket/(viewport.x*viewport.y));
    if raw.w<=0.||sample.birth==0u{return SourcePopulation(0u,0.);}
    var h=populationWord(2166136261u,sample.birth);
    h=populationWord(h,sample.objectIdx);h=populationWord(h,sample.faceIdx);h=populationWord(h,sample.frontFace);
    for(var i=0u;i<3u;i++){h=populationWord(h,bitcast<u32>(sample.position[i]));h=populationWord(h,bitcast<u32>(raw[i]));}
    return SourcePopulation((populationWord(h,bitcast<u32>(raw.w))&0x7f7fffffu)|1u,raw.w);
    `
        : `
    var revision=0u;var weight=0.0;var squared=0.0;var updates=0.0;
    for(var i=0u;i<SAMPLE_CAPACITY;i++){
      let s=loadCurrentSample(bucket*SAMPLE_CAPACITY+i);
      if s.birth==0u||!(s.weight>0.0)${giRecords ? '||(s.gi.flags&1u)!=0u' : ''}{continue;}
      ${
        gi
          ? `
      // Multiple pixel references can point to one evolving GI node.
      var duplicate=false;
      for(var j=0u;j<i;j++){
        let other=loadCurrentSample(bucket*SAMPLE_CAPACITY+j);
        if other.birth!=0u&&(other.gi.flags&1u)==0u&&other.objectIdx==s.objectIdx&&other.faceIdx==s.faceIdx&&other.frontFace==s.frontFace&&all(other.position==s.position){duplicate=true;break;}
      }
      if duplicate{continue;}
      `
          : ''
      }
      var h=populationWord(2166136261u,${gi ? '0u' : 's.birth'});
      h=populationWord(h,s.objectIdx);h=populationWord(h,s.faceIdx);h=populationWord(h,s.frontFace);
      h=populationWord(h,bitcast<u32>(s.position.x));h=populationWord(h,bitcast<u32>(s.position.y));h=populationWord(h,bitcast<u32>(s.position.z));
      h=populationWord(h,bitcast<u32>(s.contribution.x));h=populationWord(h,bitcast<u32>(s.contribution.y));h=populationWord(h,bitcast<u32>(s.contribution.z));
      h=populationWord(h,bitcast<u32>(s.weight));
      ${gi ? 'h=populationWord(h,s.gi.updates);h=populationWord(h,s.gi.lastUpdate);updates+=s.weight*f32(s.gi.updates+1u);' : ''}
      revision+=h;weight+=s.weight;squared+=s.weight*s.weight;
    }
    if weight==0.0{return SourcePopulation(0u,0.0);}
    // Order independent, finite when bitcast into the spare normal word.
    revision=(populationWord(revision,bitcast<u32>(weight))&0x7f7fffffu)|1u;
    let effective=weight*weight/max(squared,1e-20);
    return SourcePopulation(revision,effective${gi ? '*max(1.0,updates/weight)' : ''});`
    }
  }
  fn populationsOverlap(bucket:u32,oldBucket:u32)->bool {
    ${
      presented
        ? `// The displayed cache can share observations across frames. Do not
    // manufacture independent evidence from unrelated primary storage buckets.
    return true;`
        : `
    for(var i=0u;i<SAMPLE_CAPACITY;i++){
      let s=loadCurrentSample(bucket*SAMPLE_CAPACITY+i);if s.birth==0u{continue;}
      for(var j=0u;j<SAMPLE_CAPACITY;j++){
        let old=loadPreviousSample(oldBucket*SAMPLE_CAPACITY+j);if old.birth==0u{continue;}
        if s.birth==old.birth&&s.objectIdx==old.objectIdx&&s.faceIdx==old.faceIdx&&s.frontFace==old.frontFace&&all(s.position==old.position){return true;}
      }
    }return false;`
    }
  }
`;
}
