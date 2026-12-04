import { viewportSampleCapacity, type RendererSettings } from '../store';

type Layout = {
  slots: number;
  cells: number;
  primarySlots: number;
  capacity: number;
  visibility: number;
  flags: number;
  migration: {
    pages: { pageWords: number };
    layout: { starts: number; items: number };
  };
  projection: {
    pages: { pageWords: number };
    layout: { starts: number; items: number };
  };
};
/** Add auxiliary storage to the ordinary history path. These kernels never
 * estimate lighting, average sample positions, or broaden pixel ownership.
 */
export default (s: RendererSettings, r: Layout, groups: number) => /*wgsl*/ `
  fn rescueInvocation(id:vec3u)->u32{return id.x+id.y*${groups}u*64u;}
  fn rescueLoad(slot:u32,current:bool)->HistorySample {
    let at=slot*10u;var words:array<u32,10>;
    for(var k=0u;k<10u;k++){if current{words[k]=atomicLoad(&rescueCurrent.values[at+k]);}else{words[k]=rescuePrevious.values[at+k];}}
    var sample:HistorySample;sample.position=bitcast<vec3f>(vec3u(words[0],words[1],words[2]));sample.faceIdx=words[3];
    sample.contribution=bitcast<vec3f>(vec3u(words[4],words[5],words[6]));sample.objectIdx=select(words[7]&0x7fffffffu,words[7],words[7]==0xffffffffu);sample.frontFace=select(words[7]>>31u,0u,words[7]==0xffffffffu);
    sample.birth=words[8];sample.priority=words[9];sample.weight=1.0;return sample;
  }
  fn rescueStore(slot:u32,sample:HistorySample){
    let at=slot*10u;let p=bitcast<vec3u>(sample.position);let color=bitcast<vec3u>(sample.contribution);
    atomicStore(&rescueCurrent.values[at],p.x);atomicStore(&rescueCurrent.values[at+1u],p.y);atomicStore(&rescueCurrent.values[at+2u],p.z);atomicStore(&rescueCurrent.values[at+3u],sample.faceIdx);
    atomicStore(&rescueCurrent.values[at+4u],color.x);atomicStore(&rescueCurrent.values[at+5u],color.y);atomicStore(&rescueCurrent.values[at+6u],color.z);atomicStore(&rescueCurrent.values[at+7u],sample.objectIdx|(sample.frontFace<<31u));
    atomicStore(&rescueCurrent.values[at+8u],sample.birth);atomicStore(&rescueCurrent.values[at+9u],sample.priority);
    atomicAnd(&rescueCurrent.values[${r.slots * 10}u+slot/32u],~(1u<<(slot%32u)));
  }
  fn rescueSame(a:HistorySample,b:HistorySample)->bool{return a.birth==b.birth&&a.priority==b.priority&&a.objectIdx==b.objectIdx&&a.faceIdx==b.faceIdx&&a.frontFace==b.frontFace&&all(a.position==b.position);}
  fn rescueSource(i:u32)->HistorySample{if i<${r.primarySlots}u{return loadPreviousSample(i);}return rescueLoad(i-${r.primarySlots}u,false);}
  fn rescueLocal(p:vec3f)->vec3f{let local=(viewInvMatrix*vec4f(p,1)).xyz;return vec3f(local.xy,-local.z);}
  fn rescueNormal(s:HistorySample)->vec3f{let n=(viewInvMatrix*vec4f(worldNormalForGeometry(Geometry(s.position,1,s.faceIdx,s.objectIdx)),0)).xyz;return vec3f(n.xy,-n.z);}
  fn rescueObservationValid(s:HistorySample)->bool{return s.birth!=0u&&all(abs(s.position)<vec3f(3.402823e38))&&all(abs(s.contribution)<vec3f(3.402823e38));}
  fn rescueValid(s:HistorySample)->bool{return s.objectIdx!=MISS_OBJECT&&rescueObservationValid(s);}
  fn rescueProjectionWord(i:u32)->u32{if i<${r.projection.pages.pageWords}u{return rescueProjection.values[i];}return rescueProjection1.values[i-${r.projection.pages.pageWords}u];}
  fn rescueMigrationWord(i:u32)->u32{if i<${r.migration.pages.pageWords}u{return rescueMigration.values[i];}return rescueMigration1.values[i-${r.migration.pages.pageWords}u];}
  fn rescueProject(slot:u32,current:bool){
    if slot>=${r.slots}u{return;}rescueInput.values[4u+slot]=0xffffffffu;rescueInput.values[${r.visibility}u+slot]=0u;
    let sample=rescueLoad(slot,current);if !rescueObservationValid(sample){return;}
    let p=projectHistorySample(sample);if !all(abs(p)<vec3f(3.402823e38))||p.z<=0.0||any(p.xy<vec2f(0))||any(p.xy>=viewportf){return;}
    // Auxiliary cache-layer numbers never establish camera visibility.
    let depth=visibleSampleLayer(sample,0xffffffffu);if depth>=${s.gBuffer.layers}u{return;}
    let pixel=vec2u(floor(p.xy));rescueInput.values[4u+slot]=pixel.x+pixel.y*viewport.x;rescueInput.values[${r.visibility}u+slot]=depth+1u;
  }
  @compute @workgroup_size(64) fn rescueProjectPrevious(@builtin(global_invocation_id) id:vec3u){rescueProject(rescueInvocation(id),false);}
  @compute @workgroup_size(64) fn rescueProjectCurrent(@builtin(global_invocation_id) id:vec3u){rescueProject(rescueInvocation(id),true);}
  @compute @workgroup_size(64) fn rescueClassifyPrimary(@builtin(global_invocation_id) id:vec3u){
    let slot=rescueInvocation(id);if slot>=${r.primarySlots}u{return;}rescueInput.values[${r.flags}u+slot]=0u;
    counter=frame.counter;if counter==0u||previousSampleBirth(slot)==0u{return;}
    let sample=loadPreviousGeometry(slot);let oldLayer=slot/(viewport.x*viewport.y*SAMPLE_CAPACITY);
    let depth=visibleSampleLayer(sample,oldLayer);if depth<${s.gBuffer.layers}u{rescueInput.values[${r.flags}u+slot]=depth+1u;}
  }
  fn rescuePrimaryMatches(slot:u32,depth:u32)->bool{return rescueInput.values[${r.flags}u+slot]==depth+1u;}
  fn rescueGather(pixel:vec2u,depth:u32,selected:ptr<function,array<HistorySample,${viewportSampleCapacity(s)}>>,count:ptr<function,u32>){
    let key=pixel.x+pixel.y*viewport.x;let start=rescueProjectionWord(${r.projection.layout.starts}u+key);let end=rescueProjectionWord(${r.projection.layout.starts}u+key+1u);
    for(var k=start;k<end;k++){let slot=rescueProjectionWord(${r.projection.layout.items}u+k);if rescueInput.values[${r.visibility}u+slot]!=depth+1u{continue;}
      let sample=rescueLoad(slot,false);var duplicate=false;for(var i=0u;i<*count;i++){duplicate=duplicate||rescueSame(sample,(*selected)[i]);}if !duplicate{retainSample(selected,count,sample);}
    }
  }
  fn rescueInPrimary(sample:HistorySample)->bool{
    let p=projectHistorySample(sample);if p.z<=0.0||any(p.xy<vec2f(0))||any(p.xy>=viewportf){return false;}
    let pixel=vec2u(floor(p.xy));let key=pixel.x+pixel.y*viewport.x;
    for(var depth=0u;depth<${s.gBuffer.layers}u;depth++){for(var k=0u;k<SAMPLE_CAPACITY;k++){
      let slot=(key+depth*viewport.x*viewport.y)*SAMPLE_CAPACITY+k;if currentSampleBirth(slot)!=0u&&rescueSame(sample,loadCurrentGeometry(slot)){return true;}
    }}return false;
  }
  fn rescueMatch(sample:HistorySample,identity:vec2u)->bool{
    if identity.y==0xffffffffu{return true;}if identity.y!=sample.objectIdx{return false;}if identity.x==sample.faceIdx{return true;}
    let f=faces[identity.x];let m=models[identity.y];let p=(m.world*vec4f(f.p0,1)).xyz;
    let n=normalize(transpose(mat3x3f(m.inverseWorld[0].xyz,m.inverseWorld[1].xyz,m.inverseWorld[2].xyz))*f.plane.xyz);
    let normal=worldNormalForGeometry(Geometry(sample.position,1,sample.faceIdx,sample.objectIdx));
    let tolerance=max(rescueConfig.map.z,2e-6*max(1.0,length(p)));
    return abs(dot(n,normal))>.95&&abs(dot(n,sample.position-p))<=tolerance;
  }
  fn rescueAssignment(i:u32,retry:bool){
    if i>=${r.primarySlots + r.slots}u{return;}
    let previousBucket=rescueInput.values[4u+i];rescueInput.values[4u+i]=0xffffffffu;
    if retry{if rescueInput.values[${r.flags}u+i]!=0u||previousBucket==0xffffffffu{return;}}
    else{rescueInput.values[${r.flags}u+i]=0u;}
    if frame.counter==0u{return;}
    let sample=rescueSource(i);if !rescueValid(sample)||rescueInPrimary(sample){return;}
    let p=rescueLocal(sample.position);if p.z<rescueConfig.bounds.z||p.z>rescueConfig.bounds.w||any(abs(p.xy/p.z)>rescueConfig.bounds.xy){return;}
    let n=rescueNormal(sample);let m=vec3f(p.z*n.xy,dot(n,vec3f(p.xy/p.z,1))*(rescueConfig.map.x+p.z)*rescueConfig.map.y);
    let xz=select(1u,0u,p.y>=0.0);let yz=select(3u,2u,p.x>=0.0);
    var planes=array<u32,2>(xz,yz);
    if abs(m.x)*2.0*rescueConfig.bounds.x/f32(rescueConfig.dims.x)>abs(m.y)*2.0*rescueConfig.bounds.y/f32(rescueConfig.dims.y){planes=array<u32,2>(yz,xz);}
    let w=log((rescueConfig.map.x+p.z)/(rescueConfig.map.x+rescueConfig.bounds.z))/rescueConfig.map.y;
    for(var choice=0u;choice<2u;choice++){let plane=planes[choice];let row=rescueConfig.planes[plane];
      if retry&&previousBucket>=row.y&&previousBucket<row.y+row.x*rescueConfig.dims.z*rescueConfig.dims.w{continue;}
      if select(abs(n.x),abs(n.y),plane<2u)<1e-6{continue;}
      let u=select(p.y/(p.z*rescueConfig.bounds.y),p.x/(p.z*rescueConfig.bounds.x),plane<2u);
      let xy=vec2i(floor(vec2f((u*.5+.5)*f32(row.x),w*f32(rescueConfig.dims.z))));
      if any(xy<vec2i(0))||xy.x>=i32(row.x)||xy.y>=i32(rescueConfig.dims.z){continue;}
      for(var depth=0u;depth<rescueConfig.dims.w;depth++){
        let identity=textureLoad(rescueIdentities,xy,i32(plane*rescueConfig.dims.w+depth),0).xy;
        if !rescueMatch(sample,identity){continue;}
        rescueInput.values[4u+i]=row.y+u32(xy.x)+u32(xy.y)*row.x+depth*row.x*rescueConfig.dims.z;return;
      }
    }
  }
  @compute @workgroup_size(64) fn rescueAssign(@builtin(global_invocation_id) id:vec3u){rescueAssignment(rescueInvocation(id),false);}
  @compute @workgroup_size(64) fn rescueRetry(@builtin(global_invocation_id) id:vec3u){rescueAssignment(rescueInvocation(id),true);}
  fn rescueRetention(cell:u32,retry:bool){
    if cell>=${r.cells}u{return;}
    let start=rescueMigrationWord(${r.migration.layout.starts}u+cell);let end=rescueMigrationWord(${r.migration.layout.starts}u+cell+1u);
    let base=cell*${r.capacity}u;var count=0u;
    for(var k=0u;k<${r.capacity}u;k++){
      if retry{if rescueLoad(base+k,true).birth!=0u{count++;}}
      else{atomicStore(&rescueCurrent.values[(base+k)*10u+8u],0u);}
    }
    for(var k=start;k<end;k++){let candidate=rescueMigrationWord(${r.migration.layout.items}u+k);let sample=rescueSource(candidate);
      if retry&&count>=${r.capacity}u{break;}
      var duplicate=false;var insertion=0u;for(var n=0u;n<count;n++){let old=rescueLoad(base+n,true);duplicate=duplicate||rescueSame(sample,old);if sampleBefore(old,sample){insertion++;}}if duplicate{continue;}
      // An empty raster cell can be anchored by a retained point. Do not mix a
      // different surface into that cell merely because rasterization missed it.
      if count>0u{let anchor=rescueLoad(base,true);if !rescueMatch(sample,vec2u(anchor.faceIdx,anchor.objectIdx)){continue;}}
      if insertion>=${r.capacity}u{continue;}
      // Stream into this thread's owned output range. G*N can be much larger
      // than N, so avoid a large per-invocation private HistorySample array.
      var at=min(count,${r.capacity - 1}u);while at>insertion{rescueStore(base+at,rescueLoad(base+at-1u,true));at--;}
      rescueStore(base+insertion,sample);count=min(count+1u,${r.capacity}u);
    }
    for(var k=start;k<end;k++){let candidate=rescueMigrationWord(${r.migration.layout.items}u+k);let sample=rescueSource(candidate);
      for(var n=0u;n<count;n++){if rescueSame(sample,rescueLoad(base+n,true)){rescueInput.values[${r.flags}u+candidate]=1u;break;}}
    }
  }
  @compute @workgroup_size(64) fn rescueRetain(@builtin(global_invocation_id) id:vec3u){rescueRetention(rescueInvocation(id),false);}
  @compute @workgroup_size(64) fn rescueRetainAlternatives(@builtin(global_invocation_id) id:vec3u){rescueRetention(rescueInvocation(id),true);}
  @compute @workgroup_size(64) fn rescueOverflowCandidates(@builtin(global_invocation_id) id:vec3u){
    let i=rescueInvocation(id);if i>=${r.primarySlots + r.slots}u{return;}
    var keep=false;if frame.counter>0u&&rescueInput.values[${r.flags}u+i]==0u{let sample=rescueSource(i);keep=rescueObservationValid(sample)&&!rescueInPrimary(sample);}
    rescueInput.values[4u+i]=select(0xffffffffu,0u,keep);
  }
  @compute @workgroup_size(64) fn rescueOverflowSlots(@builtin(global_invocation_id) id:vec3u){
    let i=rescueInvocation(id);if i>=${r.slots}u{return;}
    rescueInput.values[${4 + r.primarySlots + r.slots}u+i]=select(0xffffffffu,1u,rescueLoad(i,true).birth==0u);
  }
  @compute @workgroup_size(64) fn rescuePreserveUnassigned(@builtin(global_invocation_id) id:vec3u){
    let i=rescueInvocation(id);let pending=rescueMigrationWord(${r.migration.layout.starts}u+1u)-rescueMigrationWord(${r.migration.layout.starts}u);
    let free=rescueMigrationWord(${r.migration.layout.starts}u+2u)-rescueMigrationWord(${r.migration.layout.starts}u+1u);
    if i==0u{rescueInput.values[1]=pending;rescueInput.values[2]=free;rescueInput.values[3]=pending-min(pending,free);}
    if i>=min(pending,free){return;}
    let source=rescueMigrationWord(${r.migration.layout.items}u+rescueMigrationWord(${r.migration.layout.starts}u)+i);
    let slot=rescueMigrationWord(${r.migration.layout.items}u+rescueMigrationWord(${r.migration.layout.starts}u+1u)+i)-${r.primarySlots + r.slots}u;
    rescueStore(slot,rescueSource(source));atomicOr(&rescueCurrent.values[${r.slots * 10}u+slot/32u],1u<<(slot%32u));
  }
  @compute @workgroup_size(64) fn rescueCompose(@builtin(global_invocation_id) id:vec3u){
    let i=rescueInvocation(id);if i>=viewport.x*viewport.y*${s.gBuffer.layers}u{return;}
    let key=i%(viewport.x*viewport.y);let depth=i/(viewport.x*viewport.y);var sum=vec3f(0);var weight=0.0;
    for(var k=0u;k<SAMPLE_CAPACITY;k++){let slot=i*SAMPLE_CAPACITY+k;if currentSampleBirth(slot)!=0u{sum+=loadCurrentRadiance(slot);weight+=1.0;}}
    let start=rescueProjectionWord(${r.projection.layout.starts}u+key);let end=rescueProjectionWord(${r.projection.layout.starts}u+key+1u);
    for(var k=start;k<end;k++){let slot=rescueProjectionWord(${r.projection.layout.items}u+k);if rescueInput.values[${r.visibility}u+slot]!=depth+1u{continue;}sum+=rescueLoad(slot,true).contribution;weight+=1.0;}
    textureStore(imageTexture,vec2u(key%viewport.x,key/viewport.x),depth,vec4f(sum,weight));
  }
`;
