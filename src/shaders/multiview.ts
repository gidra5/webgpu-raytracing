import multiviewPages from './multiviewPages';
import multiviewCoordinates from './multiviewCoordinates';
import type { RendererSettings } from '../store';
import { usesLegacyGI, SampleRetention, ProjectionType } from '../store';

export default function multiview(
  s: RendererSettings,
  maxGroups = 65535,
  paged = [false, false, false]
) {
  const gi = usesLegacyGI(s),
    lens = s.camera.circleOfConfusion > 0,
    reservoir = s.gBuffer.policy === SampleRetention.UniformReservoir;
  return /* wgsl */ `
  fn mvInvocation(id:vec3u,size:u32)->u32{return id.x+id.y*${maxGroups}u*size;}
  const MV_FLAG=0x80000000u;const MV_MASK=0x7fffffffu;const MV_NONE=0xffffffffu;
  struct MVParameters {c:array<vec4u,16>,views:array<vec4f,24>,datasets:array<vec4u,1920>}
  struct MVWords {values:array<u32>}
  struct MVAtomicWords {values:array<atomic<u32>>}
  ${multiviewPages(paged)}
  fn mvArchived(slot:u32)->bool{return (slot&MV_FLAG)!=0u&&slot!=MV_NONE;}
  fn mvOwner(i:u32)->u32{return ${gi ? 'mvSampleWord(mvParameters.c[3].x+i)' : 'i'};}
  fn mvRead3(offset:u32)->vec3f{return vec3f(bitcast<f32>(mvSampleWord(offset)),bitcast<f32>(mvSampleWord(offset+1u)),bitcast<f32>(mvSampleWord(offset+2u)));}
  fn mvLoadGeometry(i:u32)->HistorySample {
    var s:HistorySample;
    s.position=mvRead3(mvParameters.c[1].x+i*3u);s.faceIdx=mvSampleWord(mvParameters.c[1].y+i*2u);
    let object=mvSampleWord(mvParameters.c[1].y+i*2u+1u);s.objectIdx=select(object&MV_MASK,MISS_OBJECT,object==MISS_OBJECT);s.frontFace=select(object>>31u,0u,object==MISS_OBJECT);
    s.birth=mvSampleWord(mvParameters.c[1].z+i);s.weight=1.0;
    ${reservoir ? 's.priority=mvSampleWord(mvParameters.c[2].x+i);' : ''}
    ${lens ? 'let atLens=mvParameters.c[2].z+i*2u;s.lens=vec2f(bitcast<f32>(mvSampleWord(atLens)),bitcast<f32>(mvSampleWord(atLens+1u)));' : ''}
    return s;
  }
  fn mvLoad(i:u32)->HistorySample {
    var s=mvLoadGeometry(i);let owner=mvOwner(i);
    s.contribution=mvRead3(mvParameters.c[1].w+owner*3u);
    ${gi ? 'let at=mvParameters.c[2].y+owner*3u;s.gi=GIState(mvSampleWord(at),mvSampleWord(at+1u),0u,mvSampleWord(mvParameters.c[2].y+i*3u+2u));' : ''}
    return s;
  }
  fn mvHashWord(h:u32,word:u32)->u32 {var x=word;x=(x^(x>>16u))*2246822519u;x=(x^(x>>13u))*3266489917u;return (h^(x^(x>>16u)))*16777619u;}
  fn mvHash(s:HistorySample,reference:bool)->u32 {
    let p=select(bitcast<vec3u>(s.position),vec3u(0),s.position==vec3f(0));
    var h=mvHashWord(2166136261u,p.x);h=mvHashWord(h,p.y);h=mvHashWord(h,p.z);h=mvHashWord(h,s.objectIdx);h=mvHashWord(h,s.faceIdx);h=mvHashWord(h,s.frontFace);
    if reference {${!gi ? 'h=mvHashWord(h,s.birth);h=mvHashWord(h,s.priority);' : ''}${lens ? 'h=mvHashWord(h,select(bitcast<u32>(s.lens.x),0u,s.lens.x==0.0));h=mvHashWord(h,select(bitcast<u32>(s.lens.y),0u,s.lens.y==0.0));' : ''}}
    return h;
  }
  fn mvSame(a:HistorySample,b:HistorySample,reference:bool)->bool {
    if a.objectIdx!=b.objectIdx||a.faceIdx!=b.faceIdx||a.frontFace!=b.frontFace||any(a.position!=b.position){return false;}
    if reference{${!gi ? 'if a.birth!=b.birth||a.priority!=b.priority{return false;}' : ''}${lens ? 'if any(a.lens!=b.lens){return false;}' : ''}}
    return true;
  }
  fn mvFind(s:HistorySample,reference:bool)->u32 {
    let count=mvParameters.c[3].w;let base=select(mvParameters.c[3].y,mvParameters.c[3].z,reference);var cell=mvHash(s,reference)%count;
    for(var probe=0u;probe<count;probe++){let i=mvIndexWord(base+cell);if i==0u{return MV_NONE;}if mvSame(s,mvLoad(i-1u),reference){return i-1u;}cell=(cell+1u)%count;}return MV_NONE;
  }
  fn mvMain(i:u32)->u32{let value=mvWord(mvParameters.c[6].y+mvOwner(i));return select(MV_NONE,~value,value!=0u);}
  fn mvMark(slot:u32,s:HistorySample){
    let reference=mvFind(s,true);mvPut(mvParameters.c[6].x+slot,select(0u,reference+1u,reference!=MV_NONE));
    let field=${gi ? 'mvFind(s,false)' : 'reference'};if field!=MV_NONE{mvMax(mvParameters.c[6].y+mvOwner(field),~slot);}
  }
  fn mvCurrentOwner(slot:u32)->u32{let i=mvOwner(slot&MV_MASK);let main=mvMain(i);return select(i|MV_FLAG,main,main!=MV_NONE);}
  ${
    gi
      ? /*wgsl*/ `
  fn mvState(i:u32)->GIState{let at=mvParameters.c[2].y+mvOwner(i)*3u;return GIState(mvSampleWord(at),mvSampleWord(at+1u),0u,mvSampleWord(at+2u));}
  fn mvCurrentState(slot:u32)->GIState{let owner=mvCurrentOwner(slot);if !mvArchived(owner){return currentHistory.states[owner];}return mvState(owner&MV_MASK);}
  fn mvNeighbor(slot:u32,n:u32)->GINeighbor {
    let i=mvOwner(slot&MV_MASK);let at=mvParameters.c[2].w+(i*mvParameters.c[9].z+n)*2u;
    return GINeighbor(mvSampleWord(at)|MV_FLAG,mvSampleWord(at+1u));
  }
  fn mvPublish(slot:u32,delta:vec3f){
    let index=mvOwner(slot&MV_MASK);if !all(abs(delta)<vec3f(3.402823e38)){return;}
    for(var c=0u;c<3u;c++){
      let at=mvParameters.c[6].z+index*5u+c;var old=mvWord(at);
      loop{let next=bitcast<f32>(old)+delta[c];if !(abs(next)<3.402823e38){mvPut(mvParameters.c[6].z+index*5u+4u,1u);atomicAdd(&currentHistory.giMetrics[13],1u);return;}let x=mvExchange(at,old,bitcast<u32>(next));if x.exchanged{break;}old=x.old_value;}
    }
    mvAdd(mvParameters.c[6].z+index*5u+3u,1u);
  }
  `
      : ''
  }
  fn mvCurrentSample(slot:u32)->HistorySample {
    let i=slot&MV_MASK;var s=mvLoad(i);let main=mvMain(i);
    if main!=MV_NONE{let color=currentHistory.radiance[main];s.contribution=vec3f(color.x,color.y,color.z);${gi ? 's.gi.updates=currentHistory.states[main].updates;s.gi.lastUpdate=currentHistory.states[main].lastUpdate;' : ''}}
    return s;
  }
  fn mvFinalSample(i:u32)->HistorySample{
    var s=mvCurrentSample(i|MV_FLAG);
    ${gi ? `if mvMain(i)==MV_NONE{let at=mvParameters.c[6].z+mvOwner(i)*5u;let count=mvWord(at+3u);if count>0u&&mvWord(at+4u)==0u{let delta=vec3f(bitcast<f32>(mvWord(at)),bitcast<f32>(mvWord(at+1u)),bitcast<f32>(mvWord(at+2u)))/f32(count);let next=s.contribution+delta;if all(abs(next)<vec3f(3.402823e38)){s.contribution=next;s.gi.updates++;s.gi.lastUpdate=counter+1u;}}}` : ''}
    return s;
  }
  ${multiviewCoordinates}
  fn mvLookupCell(dataset:u32,pixel:vec2i)->u32{
    let d=mvParameters.datasets[dataset*4u];let e=mvParameters.datasets[dataset*4u+1u];
    if any(pixel<vec2i(0))||pixel.x>=i32(d.w)||pixel.y>=i32(e.x){return MV_NONE;}
    let base=mvParameters.c[4].z+e.z;
    if e.w==0u {let value=mvIndexWord(base+u32(pixel.x)+u32(pixel.y)*d.w);return select(MV_NONE,value-1u,value!=0u);}
    let xy=vec2u(pixel);let columns=(d.w+7u)/8u;let tile=xy.x/8u+(xy.y/8u)*columns;
    let bit=xy.x%8u+(xy.y%8u)*8u;let low=mvIndexWord(base+tile*3u);let high=mvIndexWord(base+tile*3u+1u);let word=select(low,high,bit>=32u);
    if (word&(1u<<(bit%32u)))==0u{return MV_NONE;}
    let rank=select(0u,countOneBits(low),bit>=32u)+countOneBits(word&((1u<<(bit%32u))-1u));
    let offset=mvIndexWord(base+tile*3u+2u)+rank;let tiles=columns*((e.x+7u)/8u);
    return mvIndexWord(base+tiles*3u+offset)-1u;
  }
  fn mvLookup(hit:BVHIntersectionResult,ray:Ray)->u32 {
    let position=ray.pos+ray.dir*hit.barycentric.x;let camera=mvCamera(position,1);let view=mvViewOwner(camera);let local=mvView(camera,view);
    let bounds=mvParameters.views[view*4u];if local.z<bounds.z||local.z>bounds.w{return MV_NONE;}
    let normal=worldNormalForGeometry(Geometry(position,1,hit.faceIdx,hit.objectIdx));let side=u32(dot(normal,ray.dir)<0.0);
    var best=MV_NONE;var distance=3.402823e38;
    for(var dataset=0u;dataset<mvParameters.c[4].x;dataset++){
      let d=mvParameters.datasets[dataset*4u];let e=mvParameters.datasets[dataset*4u+1u];if d.x!=view{continue;}
      let q=mvPlaneCoordinates(local,view,d.y);if q.z<0.0{continue;}let cell=mvCell(q,d,e);
      for(var y=-1i;y<=1i;y++){for(var x=-1i;x<=1i;x++){
        let bucket=mvLookupCell(dataset,cell+vec2i(x,y));if bucket==MV_NONE{continue;}
        let at=mvParameters.c[4].w+bucket*8u;let start=mvIndexWord(at);let count=mvIndexWord(at+1u);
        for(var k=0u;k<count;k++){let i=mvIndexWord(mvParameters.c[9].y+start+k);let s=mvLoad(i);
          if s.objectIdx!=hit.objectIdx||s.faceIdx!=hit.faceIdx||s.frontFace!=side{continue;}
          let separation=length(s.position-position);if separation<distance{distance=separation;best=i|MV_FLAG;}
        }
      }}
    }return best;
  }
  fn mvBucketFull(i:u32)->bool{return (mvIndexWord(mvParameters.c[15].z+i/32u)&(1u<<(i%32u)))!=0u;}
  ${
    gi
      ? `fn mvWorkKey(s:HistorySample)->u32{return mvHashWord(mvHash(s,true),frame.counter^0x69c42d37u);}
  // The small viewport workset schedules GI; it never limits cache retention.
  fn mvRetainWorkset(selected:ptr<function,array<HistorySample,${s.gBuffer.samples}>>,count:ptr<function,u32>,s:HistorySample){
    let key=mvWorkKey(s);var insertion=0u;for(var i=0u;i<*count;i++){if mvWorkKey((*selected)[i])<key{insertion++;}}
    if insertion>=SAMPLE_CAPACITY{return;}var i=min(*count,SAMPLE_CAPACITY-1u);while i>insertion{(*selected)[i]=(*selected)[i-1u];i--;}(*selected)[insertion]=s;*count=min(*count+1u,SAMPLE_CAPACITY);
  }`
      : ''
  }
  fn mvGatherPrimary(pixel:vec2u,depth:u32,selected:ptr<function,array<HistorySample,${s.gBuffer.samples}>>,count:ptr<function,u32>)->bool{
    var visible=0u;var full=true;
    ${s.camera.projectionType === ProjectionType.Orthographic ? `for(var k=0u;k<mvParameters.c[15].y;k++){let i=mvIndexWord(mvParameters.c[15].x+k);let sample=mvLoad(i);if mvBackgroundMatches(sample,pixel,depth){visible++;full=full&&mvBucketFull(i);${gi ? 'mvRetainWorkset' : 'retainSample'}(selected,count,sample);}}` : ''}
    let p=pixel.x+pixel.y*viewport.x;let start=mvWord(mvParameters.c[5].y+p);let end=mvWord(mvParameters.c[5].y+p+1u);
    for(var k=start;k<end;k++){
      let i=mvWord(mvParameters.c[5].w+k);
      if (mvWord(mvParameters.c[10].w+i)&(1u<<depth))==0u{continue;}
      let sample=mvLoad(i);if !all(abs(sample.contribution)<vec3f(3.402823e38)){continue;}
      visible++;full=full&&mvBucketFull(i);${gi ? 'mvRetainWorkset' : 'retainSample'}(selected,count,sample);
    }
    return visible>0u&&full;
  }
  ${
    s.camera.projectionType === ProjectionType.Orthographic
      ? `
  // An orthographic environment ray has no finite pixel position: its direction
  // is shared across origins. Reuse that field only where the actual camera ray
  // is unobstructed, without broadening any finite surface sample's footprint.
  fn mvBackgroundMatches(sample:HistorySample,pixel:vec2u,depth:u32)->bool {
    var uv=2.0*(vec2f(pixel)+vec2f(.5))-viewportf;
    uv/=${s.camera.fovOrientation === 1 ? 'viewportf.y' : s.camera.fovOrientation === 2 ? 'length(viewportf)' : 'viewportf.x'};
    var local=thinLensRay(vec3f(0,0,-1),${lens ? 'sample.lens' : 'vec2f(0)'});local.pos+=cameraRayPosition(uv);
    let ray=ray_transform(local,viewMatrix);if any(ray.dir!=sample.position){return false;}
    var interval=Interval(f32(${s.camera.near}),f32(${s.camera.far}));
    for(var peel=0u;peel<=depth;peel++){let hit=scene(ray,interval);if !hit.hit{return true;}interval.min=hit.barycentric.x+0.00001;}
    return false;
  }`
      : ''
  }
  @compute @workgroup_size(64) fn mvCountPixels(@builtin(global_invocation_id) id:vec3u){
    let i=mvInvocation(id,64u);if i>=mvParameters.c[0].x{return;}
    mvPut(mvParameters.c[10].w+i,0u);
    let s=mvLoadGeometry(i);let p=projectHistorySample(s);
    if !all(abs(p)<vec3f(3.402823e38))||p.z<=0.0||any(p.xy<vec2f(0))||any(p.xy>=viewportf){return;}
    // Reject clipped points before tracing; classify each remaining point once.
    // Later gathers use a cheap mask, preserving exact subpixel visibility.
    var mask=0u;
    if s.objectIdx==MISS_OBJECT{
      for(var depth=0u;depth<${s.gBuffer.layers}u;depth++){
        if visibleSampleLayer(s,depth)==depth{mask=((1u<<${s.gBuffer.layers}u)-1u)&(0xffffffffu<<depth);break;}
      }
    }else{
      let depth=visibleSampleLayer(s,0u);if depth<${s.gBuffer.layers}u{mask=1u<<depth;}
    }
    mvPut(mvParameters.c[10].w+i,mask);if mask==0u{return;}
    let pixel=vec2u(floor(p.xy));mvAdd(mvParameters.c[5].x+pixel.x+pixel.y*viewport.x,1u);
  }
  var<workgroup> mvScan:array<u32,256>;
  @compute @workgroup_size(256) fn mvScanPixels(@builtin(global_invocation_id) id:vec3u,@builtin(local_invocation_index) local:u32,@builtin(workgroup_id) group:vec3u){
    var count=0u;if mvInvocation(id,256u)<mvParameters.c[0].w{count=mvWord(mvParameters.c[5].x+mvInvocation(id,256u));}mvScan[local]=count;workgroupBarrier();
    for(var stride=1u;stride<256u;stride*=2u){var add=0u;if local>=stride{add=mvScan[local-stride];}workgroupBarrier();mvScan[local]+=add;workgroupBarrier();}
    if mvInvocation(id,256u)<mvParameters.c[0].w{mvPut(mvParameters.c[5].y+mvInvocation(id,256u),mvScan[local]-count);}
    if local==255u{mvPut(mvParameters.c[10].x+(group.x+group.y*${maxGroups}u),mvScan[255]);}
  }
  @compute @workgroup_size(1) fn mvScanBlocks(){
    let blocks=(mvParameters.c[0].w+255u)/256u;var total=0u;
    for(var i=0u;i<blocks;i++){let count=mvWord(mvParameters.c[10].x+i);mvPut(mvParameters.c[10].x+blocks+i,total);total+=count;}
    mvPut(mvParameters.c[5].y+mvParameters.c[0].w,total);
  }
  @compute @workgroup_size(64) fn mvAddPixelBlocks(@builtin(global_invocation_id) id:vec3u){if mvInvocation(id,64u)>=mvParameters.c[0].w{return;}let blocks=(mvParameters.c[0].w+255u)/256u;mvAdd(mvParameters.c[5].y+mvInvocation(id,64u),mvWord(mvParameters.c[10].x+blocks+mvInvocation(id,64u)/256u));}
  @compute @workgroup_size(64) fn mvScatterPixels(@builtin(global_invocation_id) id:vec3u){
    if mvInvocation(id,64u)>=mvParameters.c[0].x{return;}let i=mvInvocation(id,64u);if mvWord(mvParameters.c[10].w+i)==0u{return;}let s=mvLoadGeometry(i);let p=projectHistorySample(s);
    if p.z<=0.0||any(p.xy<vec2f(0))||any(p.xy>=viewportf){return;}let pixel=vec2u(floor(p.xy));let key=pixel.x+pixel.y*viewport.x;
    let offset=mvAdd(mvParameters.c[5].z+key,1u);mvPut(mvParameters.c[5].w+mvWord(mvParameters.c[5].y+key)+offset,mvInvocation(id,64u));
  }
  @compute @workgroup_size(64) fn mvCompose(@builtin(global_invocation_id) id:vec3u){
    let index=mvInvocation(id,64u);if index>=mvParameters.c[0].w*mvParameters.c[9].w{return;}let key=index%mvParameters.c[0].w;layer=index/mvParameters.c[0].w;counter=frame.counter;
    let pixel=vec2u(key%viewport.x,key/viewport.x);let start=mvWord(mvParameters.c[5].y+key);let end=mvWord(mvParameters.c[5].y+key+1u);var sum=vec3f(0);var weight=0.0;

      for(var k=start;k<end;k++){let i=mvWord(mvParameters.c[5].w+k);
        // Cache layers never establish display visibility. The exact camera ray
        // must see this point at the requested camera peel, even at subpixel edges.
        if (mvWord(mvParameters.c[10].w+i)&(1u<<layer))==0u{continue;}
        let s=mvFinalSample(i);
        ${gi ? 'if (s.gi.flags&GI_SECONDARY)!=0u&&s.gi.lastUpdate==0u{continue;}' : ''}
        if all(abs(s.contribution)<vec3f(3.402823e38)){sum+=s.contribution;weight+=1.0;}
      }
    let fresh=mvParameters.c[10].z+index*4u;sum+=vec3f(bitcast<f32>(mvWord(fresh)),bitcast<f32>(mvWord(fresh+1u)),bitcast<f32>(mvWord(fresh+2u)));weight+=f32(mvWord(fresh+3u));
    ${s.camera.projectionType === ProjectionType.Orthographic ? 'for(var k=0u;k<mvParameters.c[15].y;k++){let sample=mvLoad(mvIndexWord(mvParameters.c[15].x+k));if mvBackgroundMatches(sample,pixel,layer){sum+=sample.contribution;weight+=1.0;}}' : ''}
    textureStore(imageTexture,pixel,layer,vec4f(sum,weight));
  }
  fn mvWriteTransfer(at:u32,source:u32,s:HistorySample){
    mvPut(at,source);mvPut(at+1u,bitcast<u32>(s.position.x));mvPut(at+2u,bitcast<u32>(s.position.y));mvPut(at+3u,bitcast<u32>(s.position.z));mvPut(at+4u,s.faceIdx);
    mvPut(at+5u,bitcast<u32>(s.contribution.x));mvPut(at+6u,bitcast<u32>(s.contribution.y));mvPut(at+7u,bitcast<u32>(s.contribution.z));mvPut(at+8u,select(s.objectIdx|(s.frontFace<<31u),MISS_OBJECT,s.objectIdx==MISS_OBJECT));mvPut(at+9u,s.birth);mvPut(at+10u,s.priority);
    ${gi ? 'mvPut(at+11u,s.gi.updates);mvPut(at+12u,s.gi.lastUpdate);mvPut(at+13u,s.gi.flags);' : ''}
    ${lens ? 'mvPut(at+15u,bitcast<u32>(s.lens.x));mvPut(at+16u,bitcast<u32>(s.lens.y));' : ''}
    var normal=vec3f(0);if s.objectIdx!=MISS_OBJECT{normal=worldNormalForGeometry(Geometry(s.position,1,s.faceIdx,s.objectIdx));}
    mvPut(at+17u,bitcast<u32>(normal.x));mvPut(at+18u,bitcast<u32>(normal.y));mvPut(at+19u,bitcast<u32>(normal.z));
    ${
      gi
        ? `for(var n=0u;n<mvParameters.c[9].z;n++){
      var edge:GINeighbor;
      if mvArchived(source){edge=mvNeighbor(source,n);let remembered=mvWord(mvParameters.c[6].w+mvOwner(source&MV_MASK));if remembered>0u&&n==frame.counter%max(1u,mvParameters.c[9].z){edge=GINeighbor(remembered-1u,1u);}}
      else if source<mvParameters.c[0].z{edge=currentHistory.giNeighbors[currentNodeSlot(source)*${Math.max(1, s.gi.cacheSize)}u+n];}
      var endpoint=edge.slot;if edge.valid!=0u&&!mvArchived(endpoint){let origin=mvWord(mvParameters.c[6].x+endpoint);if origin>0u{endpoint=(origin-1u)|MV_FLAG;}}
      mvPut(at+21u+n*2u,endpoint);mvPut(at+22u+n*2u,edge.valid);
    }`
        : ''
    }
  }
  fn mvFresh(bucket:u32,s:HistorySample){
    if !all(abs(s.contribution)<vec3f(3.402823e38))||mvFind(s,true)!=MV_NONE{return;}
    let at=mvParameters.c[10].z+bucket*4u;
    for(var c=0u;c<3u;c++){mvPut(at+c,bitcast<u32>(bitcast<f32>(mvWord(at+c))+s.contribution[c]));}mvPut(at+3u,mvWord(at+3u)+1u);
    let index=mvAdd(mvParameters.c[7].x,1u);if index<mvParameters.c[7].z{mvWriteTransfer(mvParameters.c[7].y+index*mvParameters.c[7].w,0x40000000u|bucket,s);}
  }
  fn mvObserve(s:HistorySample){
    if !all(abs(s.contribution)<vec3f(3.402823e38)){return;}
    let index=mvAdd(mvParameters.c[7].x,1u);
    if index<mvParameters.c[7].z{mvWriteTransfer(mvParameters.c[7].y+index*mvParameters.c[7].w,0x40000000u,s);}
  }
  @compute @workgroup_size(64) fn mvExport(@builtin(global_invocation_id) id:vec3u){
    counter=frame.counter;var sample:HistorySample;var source=mvInvocation(id,64u);
    if mvInvocation(id,64u)<mvParameters.c[0].z{
      if currentSampleBirth(mvInvocation(id,64u))==0u{return;}sample=loadCurrentSample(mvInvocation(id,64u));
      if sample.birth!=counter+1u ${gi ? '&&sample.gi.lastUpdate!=counter+1u' : ''}{return;}
    }else{
      let i=mvInvocation(id,64u)-mvParameters.c[0].z;if i>=mvParameters.c[0].x{return;}
      ${gi ? 'if mvOwner(i)!=i||mvWord(mvParameters.c[6].z+i*5u+3u)==0u{return;}sample=mvFinalSample(i);source=i|MV_FLAG;' : 'return;'}
    }
    if !all(abs(sample.contribution)<vec3f(3.402823e38)){mvAdd(3,1u);return;}
    let index=mvAdd(mvParameters.c[7].x,1u);if index>=mvParameters.c[7].z{return;}
    mvWriteTransfer(mvParameters.c[7].y+index*mvParameters.c[7].w,source,sample);
  }
  // Geometry discovery uses the same scene traversal/cutout rules, without lighting.
  @compute @workgroup_size(64) fn mvGeometry(@builtin(global_invocation_id) id:vec3u){
    let invocation=mvInvocation(id,64u);if invocation>=mvHeader(1u){return;}let job=invocation+mvHeader(0u);
    var low=0u;var high=mvParameters.c[4].x;
    while low<high{let middle=(low+high)/2u;if mvParameters.datasets[middle*4u+2u].y<=job{low=middle+1u;}else{high=middle;}}
    if low>=mvParameters.c[4].x{return;}let dataset=low;let jobs=mvParameters.datasets[dataset*4u+2u];let index=job-jobs.x;
    let d=mvParameters.datasets[dataset*4u];let e=mvParameters.datasets[dataset*4u+1u];
    if index>=d.w*e.x{return;}let pixel=vec2u(index%d.w,index/d.w);let bounds=mvParameters.views[d.x*4u];
    let u=(2.0*(f32(pixel.x)+0.5)/f32(d.w)-1.0)*select(bounds.y,bounds.x,d.y<3u);
    var origin=vec3f(0);var direction:vec3f;var near=0.0;var far=0.0;
    if d.y==0u {let v=(2.0*(f32(pixel.y)+0.5)/f32(e.x)-1.0)*bounds.y;direction=normalize(vec3f(u,v,1));near=bounds.z/direction.z;far=bounds.w/direction.z;}
    else{let z=mvDepthInverse((f32(pixel.y)+0.5)/f32(e.x),d.x);let sign=select(-1.0,1.0,d.y==1u||d.y==3u);if d.y<3u{origin=vec3f(u*z,0,z);direction=vec3f(0,sign,0);far=bounds.y*z;}else{origin=vec3f(0,u*z,z);direction=vec3f(sign,0,0);far=bounds.x*z;}}
    let ray=Ray(mvWorld(origin,d.x,1),normalize(mvWorld(direction,d.x,0)));var interval=Interval(near,far);var hit:BVHIntersectionResult;
    for(var peel=0u;peel<jobs.w;peel++){
    hit=scene(ray,interval);if !hit.hit{return;}interval.min=hit.barycentric.x+max(f32(${s.reprojection.pointAccuracy}),abs(hit.barycentric.x)*1e-6);
    if peel<d.z{continue;}
    let position=ray.pos+ray.dir*hit.barycentric.x;let local=mvView(mvCamera(position,1),d.x);
    if mvViewOwner(mvCamera(position,1))!=d.x||(d.y==2u&&local.y>=0.0)||(d.y==4u&&local.x>=0.0){continue;}
    let normal=worldNormalForGeometry(Geometry(position,1,hit.faceIdx,hit.objectIdx));
    let output=mvAdd(mvParameters.c[8].x,1u);if output>=mvParameters.c[8].z{continue;}
    let at=mvParameters.c[8].y+output*10u;mvPut(at,dataset+peel-d.z);mvPut(at+1u,pixel.x+pixel.y*65536u);
    mvPut(at+2u,bitcast<u32>(position.x));mvPut(at+3u,bitcast<u32>(position.y));mvPut(at+4u,bitcast<u32>(position.z));
    mvPut(at+5u,bitcast<u32>(normal.x));mvPut(at+6u,bitcast<u32>(normal.y));mvPut(at+7u,bitcast<u32>(normal.z));mvPut(at+8u,hit.faceIdx);mvPut(at+9u,hit.objectIdx);
    }
  }
  `;
}
