import { sparseRecordFields } from '../sparseHistory';
import { planarVisibilityWGSL } from '../shaders/planarPath';
import { opticalReconnectWGSL } from '../shaders/opticalReconnect';

/** The tracing pass already publishes its complete suffix observations into
 * fresh records. Differentiate these immutable observations in a separate
 * kernel, rather than retaining AD temporaries beside BVH/path state. */
export function rayOpticsWGSL(
  words: number,
  capacity: number,
  vertices: number
) {
  const f = sparseRecordFields(words);
  if (!f.optical) return '';
  return /*wgsl*/ `
${opticalReconnectWGSL}
fn opticalRetained(handle:u32)->HistorySample{
  return auxSparseDecode(pointPoolReadRecord(handle-1u,${f.gradient}u));
}
const OPTICAL_SUFFIX_CANDIDATES=4u;
struct OpticalSuffixCandidates{handles:array<u32,4>,ranks:array<f32,4>}
fn opticalSuffix(hit:HistorySample,depth:u32,index:u32)->OpticalSuffixCandidates{
  var selected:OpticalSuffixCandidates;for(var k=0u;k<OPTICAL_SUFFIX_CANDIDATES;k++){selected.ranks[k]=f32max;}
  let identity=hit.objectIdx|(hit.frontFace<<31u);
  for(var plane=0u;plane<rescueConfig.pad.w;plane++){
    let q=cacheCoordinates(hit,plane,false);if !(q.z>0.)||!all(abs(q)<vec3f(f32max)){continue;}
    for(var layer=0u;layer<cacheGIPlaneLayers(plane);layer++){
      let size=cacheLayerSize(plane,layer);let mid=vec2i(floor(cacheLayerXY(q.xy,plane,layer)));
      for(var y=-1;y<=1;y++){for(var x=-1;x<=1;x++){
        let xy=mid+vec2i(x,y);if any(xy<vec2i(0))||any(xy>=vec2i(size)){continue;}
        let cell=cacheCell(plane,vec2u(xy),layer);let range=cacheCurrentCellPoints(cell);
        for(var k=0u;k<cacheCount(cell);k++){
          let handle=cacheCurrentCellPoint(range,k);if handle==0u{continue;}
          // A retained point may be referenced by several planes/cells. Its
          // immutable candidate key cannot improve after its first selection.
          var duplicate=false;for(var j=0u;j<OPTICAL_SUFFIX_CANDIDATES;j++){duplicate=duplicate||selected.handles[j]==handle;}if duplicate{continue;}
          if !pointPoolReferenced(handle-1u)||pointPoolReconstructed(handle-1u){continue;}
          let record=handle-1u;
          let face=pointPoolRecordWord(record,3u);let signature=pointPoolRecordWord(record,${f.optical}u);
          if pointPoolRecordWord(record,7u)!=identity||signature==0u{continue;}
          let planar=(signature&0x80000000u)!=0u&&pointPoolRecordWord(record,${f.optical + 86}u)==OPTICAL_PLANAR_MAGIC;
          if face!=hit.faceIdx{
            if !planar||faces[face].materialIdx!=faces[hit.faceIdx].materialIdx{continue;}
            let normal=planarNormal(face,hit.objectIdx,hit.frontFace);let targetNormal=planarNormal(hit.faceIdx,hit.objectIdx,hit.frontFace);
            if dot(normal-targetNormal,normal-targetNormal)>1e-12||abs(dot(hit.position-planarPoint(face,hit.objectIdx),normal))>2e-5*max(1.,length(hit.position)){continue;}
          }
          let state=pointPoolRecordWord(record,${f.connection + 14}u);let length=state&CONNECTION_DEPTH;
          if length==0u||length>CONNECTION_DEPTH-depth||pointPoolRecordWord(record,${f.connection + 15}u)>=frame.counter+1u{continue;}
          let event=pointPoolRecordWord(record,${f.optical + 2}u)&0xffu;if event!=hit.optical.event{continue;}
          // Keep the scan to identity/chart words. Decode the coefficient
          // payload and validate the selected path once, outside these loops.
          if !planar{
            var candidate=hit;candidate.position=bitcast<vec3f>(vec3u(pointPoolRecordWord(record,0u),pointPoolRecordWord(record,1u),pointPoolRecordWord(record,2u)));
            candidate.directionOutgoing=bitcast<vec3f>(vec3u(pointPoolRecordWord(record,${f.direction + 8}u),pointPoolRecordWord(record,${f.direction + 9}u),pointPoolRecordWord(record,${f.direction + 10}u)));
            let radius=bitcast<f32>(pointPoolRecordWord(record,${f.optical + 1}u));
            if any(abs(opticalDelta(candidate,hit.position,hit.directionOutgoing))>vec4f(radius)){continue;}
          }
          let weight=f32(pointPoolRecordWord(record,${f.connection + 16}u));if !(weight>0.)||weight>=2147483648.{continue;}
          // A weighted exponential race gives repeated references to the same
          // stable point the same key. Multiple planes cannot multiply its
          // statistical mass. Selection never favors radiance or path depth.
          let rank=-log(max(1e-8,rayTargetUnit(index^(handle*0x9e3779b9u)^(frame.counter*0x68bc21ebu))))/weight;
          var insertion=OPTICAL_SUFFIX_CANDIDATES;
          for(var j=0u;j<OPTICAL_SUFFIX_CANDIDATES;j++){if rank<selected.ranks[j]{insertion=j;break;}}
          if insertion<OPTICAL_SUFFIX_CANDIDATES{
            for(var j=OPTICAL_SUFFIX_CANDIDATES-1u;j>insertion;j--){selected.handles[j]=selected.handles[j-1u];selected.ranks[j]=selected.ranks[j-1u];}
            selected.handles[insertion]=handle;selected.ranks[insertion]=rank;
          }
        }
      }}
    }
  }return selected;
}
fn opticalTransportSuffix(original:HistorySample,hit:HistorySample)->HistorySample{
  var suffix=original;let planar=opticalIsPlanar(suffix.optical);
  if planar{
    // Adjacent triangles may belong to the same flat interface. Retarget each
    // crossed seam to actual mesh geometry, never extend a finite pane.
    var model=suffix.optical;model.data[1]=hit.faceIdx;
    model=opticalPlanarFaces(model,hit.position,hit.directionOutgoing);
    if model.signature==0u{suffix.optical.signature=0u;return suffix;}
    let mapped=planarRay(model,hit.position,hit.directionOutgoing);
    if !mapped.valid{suffix.optical.signature=0u;return suffix;}
    // A changed terminal ray needs a fresh endpoint observation. Its entire
    // specular prefix is still reusable; do not copy lighting from a different
    // diffuse point or turn a former environment miss into assumed visibility.
    if specularComplete(suffix)&&model.data[60]!=3u&&!planarAligned(model,mapped){
      suffix.connection.state&=~(CONNECTION_CLOSED|CONNECTION_RESOLVED);suffix.directionUpdates=0u;model.data[60]=0u;
    }
    if !specularSameQuery(original,hit)&&!planarPrefixVisible(model,hit.position,hit.directionOutgoing){suffix.optical.signature=0u;return suffix;}
    let last=(model.data[0]-1u)*3u;suffix.connection.face=model.data[1u+last];suffix.connection.object=model.data[2u+last]&0x0fffffffu;suffix.optical=model;
  }
  let scatter=opticalScatterValue(suffix,hit.position,hit.directionOutgoing);
  // The retargeted planar map was already evaluated and bounds-checked above.
  // Curved maps still need their Taylor-neighborhood transport test.
  if suffix.connection.state==0u||(!planar&&!opticalCanTransport(suffix,hit.position,hit.directionOutgoing))||!scatter.valid||distance(scatter.direction,hit.direction)>1e-4{suffix.optical.signature=0u;}
  return suffix;
}
fn opticalFresh(index:u32)->HistorySample{
  if index>=${capacity * vertices}u{var empty:HistorySample;return empty;}
  let base=index*${words}u;var raw:array<u32,${words}>;
  // Read no coefficient words that another optical invocation may write.
  for(var w=0u;w<${f.optical}u;w++){raw[w]=rescueInput.fresh[base+w];}
  var sample=auxSparseDecode(raw);let event=rescueInput.fresh[base+${f.optical + 2}u];sample.optical.event=select(event&0xffu,event,event==0xffffffffu);sample.optical.data[60]=planarTerminationKind(event);return sample;
}
fn opticalFreshIndex(slot:u32,vertex:u32)->u32{if vertex>=${vertices}u{return ${capacity * vertices}u;}if vertex==0u{return slot;}return ${capacity}u+slot*${vertices - 1}u+vertex-1u;}
fn opticalWriteAnchor(slot:u32,vertex:u32,anchor:HistorySample){if vertex<${vertices}u{rescueWriteFresh(opticalFreshIndex(slot,vertex),anchor);}}
fn opticalWriteFresh(index:u32,model:OpticalPath,update:bool){
  var ready=model;
  if opticalIsPlanar(ready)&&!planarHasReference(ready){
    let sample=opticalFresh(index);let reference=planarRay(ready,sample.position,sample.directionOutgoing);
    if reference.valid{ready=planarCacheReference(ready,reference.weight);}
  }
  let base=index*${words}u;rescueInput.fresh[base+${f.optical}u]=ready.signature;rescueInput.fresh[base+${f.optical + 1}u]=bitcast<u32>(ready.radius);
  // Continuation roots are never a sibling's downstream vertex. Other event
  // tags remain immutable because sibling suffix models consume those tags.
  if update{rescueInput.fresh[base+${f.optical + 2}u]=ready.event;}
  for(var w=0u;w<84u;w++){rescueInput.fresh[base+${f.optical + 3}u+w]=ready.data[w];}
}
fn opticalPlanarFinish(model:OpticalPath,sample:HistorySample,tail:HistorySample)->OpticalPath{
  if (sample.connection.state&CONNECTION_CLOSED)!=0u{
    // Absorption/backface termination without a captured endpoint is neither
    // an environment miss nor a roulette decision. Do not invent a sky anchor.
    if sample.optical.data[60]==0u{var invalid=model;invalid.signature=0u;return invalid;}
    return planarAnchor(model,sample.connection.direction,0xffffffffu,0u,0u,sample.optical.data[60]);
  }
  if (sample.connection.state&CONNECTION_RESOLVED)!=0u&&tail.birth!=0u&&!connectionReflective(tail.faceIdx){return planarAnchor(model,tail.position,tail.faceIdx,tail.objectIdx,tail.frontFace,1u);}
  return model;
}
@compute @workgroup_size(64) fn rayBuildOptics(@builtin(global_invocation_id) id:vec3u){
  let index=rescueInvocation(id);if index>=${capacity * vertices}u{return;}
  var sample=opticalFresh(index);if sample.birth==0u||sample.connection.state==0u||!connectionReflective(sample.faceIdx){return;}
  let slot=select((index-${capacity}u)/${Math.max(1, vertices - 1)}u,index,index<${capacity}u);
  let vertex=select(1u+(index-${capacity}u)%${Math.max(1, vertices - 1)}u,0u,index<${capacity}u);
  var result:OpticalPath;var source:HistorySample;var update=false;var extend=false;
  if (sample.directionObservations&SPECULAR_UPDATE)!=0u{
    let handle=sample.directionObservations&0x7fffffffu;if handle==0u{return;}
    source=auxSparseDecode(pointPoolReadRecord(handle-1u,${f.gradient}u));
    if source.birth!=sample.birth||!specularSameQuery(source,sample){return;}
    update=true;extend=(sample.connection.state&CONNECTION_DEPTH)>(source.connection.state&CONNECTION_DEPTH);
    if !extend||${vertices}u<2u||sample.optical.event==0xffffffffu{
      result=source.optical;if sample.optical.event==0xffffffffu{result.signature=0u;}
      if opticalIsPlanar(result)&&sample.optical.event!=0xffffffffu{result=opticalPlanarFinish(result,sample,opticalFresh(opticalFreshIndex(slot,1u)));}
      opticalWriteFresh(index,result,true);return;
    }
  }
  if !update&&sample.optical.event==0u{return;}
  if update&&extend&&connectionPending(sample.connection)&&source.optical.signature!=0u{
    let hit=opticalFresh(opticalFreshIndex(slot,1u));
    if hit.birth!=0u&&hit.optical.event>0u&&hit.optical.event<=5u{
      let candidates=opticalSuffix(hit,source.connection.state&CONNECTION_DEPTH,index);
      var suffix:HistorySample;
      for(var attempt=0u;attempt<OPTICAL_SUFFIX_CANDIDATES;attempt++){
        let handle=candidates.handles[attempt];if handle==0u{break;}
        suffix=opticalTransportSuffix(opticalRetained(handle),hit);
        if suffix.optical.signature!=0u{break;}
      }
      if suffix.optical.signature!=0u{
        var factor=vec3f(1);
        let uncorrected=source.connection.weight*hit.directionTransport;
        for(var c=0u;c<3u;c++){if abs(uncorrected[c])>1e-12{factor[c]=sample.connection.weight[c]/uncorrected[c];}}
        var model:OpticalPath;var packet=sample.connection;
        let flat=opticalReconnectPlanar(source,suffix,hit,factor);
        if flat.model.signature!=0u{
          model=flat.model;packet.origin=flat.origin;packet.direction=flat.direction;packet.weight=flat.weight;packet.direct=flat.direct;
        }else{
          // Only maps that need polynomial coefficients pay for ten scalar
          // directional jets. Short exact flat lists carry no such payload.
          var diagonal:array<vec4f,12>;
          for(var mode=0u;mode<10u;mode++){
            opticalMode(mode);let t=opticalReconnect(source,suffix,hit,factor);opticalCollectConnection(t,&model,&diagonal,mode);
            if mode==0u{packet.origin=ovValue(t.p);packet.direction=normalize(ovValue(t.d));packet.weight=ovValue(t.w);packet.direct=ovValue(t.a);}
            if model.signature==0u{break;}
          }
        }
        if model.signature!=0u&&all(abs(packet.weight)<vec3f(f32max))&&all(abs(packet.direct)<vec3f(f32max))&&planarOnFace(packet.origin,suffix.connection.face,suffix.connection.object){
          packet.face=suffix.connection.face;packet.object=suffix.connection.object;
          packet.state=(suffix.connection.state&~CONNECTION_DEPTH)|((source.connection.state&CONNECTION_DEPTH)+(suffix.connection.state&CONNECTION_DEPTH));
          sample.directionUpdates=u32(specularComplete(suffix));
          if sample.directionUpdates!=0u{var tail=vec3f(0);for(var c=0u;c<3u;c++){if abs(suffix.connection.weight[c])>1e-12{tail[c]=(suffix.contribution[c]-suffix.connection.direct[c])/suffix.connection.weight[c];}}sample.contribution=packet.direct+packet.weight*tail;}
          if !all(abs(sample.contribution)<vec3f(f32max)){var invalid:OpticalPath;opticalWriteFresh(index,invalid,true);return;}
          sample.connection=packet;sample.optical=model;
          // Only staged roots are rewritten; sibling geometry/event headers
          // stay immutable for the other optical invocations.
          rescueWriteFresh(index,sample);return;
        }
      }
    }
  }
  if update&&opticalIsPlanar(source.optical){
    let next=opticalFresh(opticalFreshIndex(slot,1u));
    result=planarAppend(source.optical,next.faceIdx,next.objectIdx,next.frontFace,next.optical.event,next.directionPDF,next.directionDirect);
    if next.birth!=0u&&result.signature!=0u{result=opticalPlanarFinish(result,sample,opticalFresh(opticalFreshIndex(slot,2u)));opticalWriteFresh(index,result,true);return;}
  }
  if !update{
    result=planarRoot(sample);var tail:HistorySample;
    if result.signature!=0u{
      for(var n=vertex+1u;n<${vertices}u;n++){
        let next=opticalFresh(opticalFreshIndex(slot,n));if next.birth==0u{break;}
        if !connectionReflective(next.faceIdx){tail=next;break;}
        result=planarAppend(result,next.faceIdx,next.objectIdx,next.frontFace,next.optical.event,next.directionPDF,next.directionDirect);if result.signature==0u{break;}
      }
      if result.signature!=0u{result=opticalPlanarFinish(result,sample,tail);opticalWriteFresh(index,result,false);return;}
    }
  }
  var diagonal:array<vec4f,12>;
  for(var mode=0u;mode<10u;mode++){
    opticalMode(mode);var t:OpticalTrace;
    if update{
      t=opticalLoad(source);let next=opticalFresh(opticalFreshIndex(slot,1u));
      if next.birth==0u{t.signature=0u;}else{
        t=opticalExtend(t,next.position,next.faceIdx,next.objectIdx,next.frontFace,next.direction,next.directionPDF,next.directionDirect,next.optical.event,next.directionTransport);
        if t.signature!=0u{let base=ovValue(t.w);var factor=vec3f(1);for(var c=0u;c<3u;c++){if abs(base[c])>1e-12{factor[c]=sample.connection.weight[c]/base[c];}}t.w=ovMul(t.w,ov(factor));}
      }
    }else{
      t=opticalRoot(sample);
      for(var n=vertex+1u;n<${vertices}u;n++){
        let next=opticalFresh(opticalFreshIndex(slot,n));if next.birth==0u||!connectionReflective(next.faceIdx){break;}
        if next.optical.event==0u{t.signature=0u;break;}
        t=opticalExtend(t,next.position,next.faceIdx,next.objectIdx,next.frontFace,next.direction,next.directionPDF,next.directionDirect,next.optical.event,next.directionTransport);
      }
    }
    opticalCollect(t,&result,&diagonal,mode);if result.signature==0u{break;}
  }
  opticalWriteFresh(index,result,update);
}
${planarVisibilityWGSL}
// A flat optical interface may span many triangles. Resolve a crossed seam
// with a short normal probe in that object only, without extending a finite
// mirror/glass pane beyond its actual mesh.
fn opticalPlanarFaces(model:OpticalPath,position:vec3f,outgoing:vec3f)->OpticalPath{
  var m=model;var p=position;var d=-outgoing;var signature=0u;
  for(var k=0u;k<m.data[0];k++){
    var face=m.data[1u+k*3u];let packed=m.data[2u+k*3u];let object=packed&0x0fffffffu;let side=packed>>31u;let event=(packed>>28u)&7u;let n=planarNormal(face,object,side);
    if k>0u{p+=d*(dot(planarPoint(face,object)-p,n)/dot(d,n));}
    if !planarOnFace(p,face,object){
      let epsilon=2e-5*max(1.,length(p));let hit=traceObject(Ray(p+n*epsilon,-n),object,Interval(epsilon*.99,epsilon*1.01),false,2u);
      if !hit.hit||faces[hit.faceIdx].materialIdx!=faces[face].materialIdx||!planarInterface(hit.faceIdx,object,event){m.signature=0u;return m;}
      let candidate=planarNormal(hit.faceIdx,object,side);
      if dot(candidate-n,candidate-n)>1e-12||!planarOnFace(p,hit.faceIdx,object){m.signature=0u;return m;}
      face=hit.faceIdx;m.data[1u+k*3u]=face;
    }
    if k==0u{signature=0x80000000u|max(1u,((face*0x9e3779b9u)^(object*0x85ebca6bu)^event)&0x7fffffffu);}
    else{signature=0x80000000u|max(1u,((signature*0x01000193u)^face^(object*0x9e3779b9u)^(event<<24u))&0x7fffffffu);}
    if event==3u{let material=materials[faces[face].materialIdx];let eta=select(max(1.0001,material.ior),1./max(1.0001,material.ior),side!=0u);d=normalize(refract(d,n,eta));}
    else{d=reflect(d,n);}
  }m.signature=signature;return m;
}
fn opticalOutsideViewport(sample:HistorySample)->bool{
  let projected=projectHistorySample(sample);if projected.z<=0.{return true;}
  // An uncertain projection must stay eligible. The one-pixel border also
  // keeps subpixel edge observations through the presenter's footprint.
  if !all(abs(projected)<vec3f(f32max)){return false;}
  return any(projected.xy<vec2f(-1))||any(projected.xy>=viewportf+vec2f(1));
}
@compute @workgroup_size(64) fn rayReprojectPlanar(@builtin(global_invocation_id) id:vec3u){
  let point=rescueInvocation(id);if !pointPoolReferenced(point){return;}
  if (pointPoolRecordWord(point,${f.optical}u)&0x80000000u)==0u||pointPoolRecordWord(point,${f.optical + 86}u)!=OPTICAL_PLANAR_MAGIC{return;}
  var sample=auxSparseDecode(pointPoolReadRecord(point,${words}u));
  if !specularComplete(sample){return;}let mapped=planarSolve(sample,viewMatrix[3].xyz,false);
  // Failed validation must also disable the small-displacement presentation
  // fallback, which otherwise reuses the same rejected path on a later frame.
  if !mapped.valid{pointPoolRecordStore(point,${f.optical}u,0u);return;}
  var solvedSample=sample;solvedSample.position=mapped.position;
  // Keep the immutable old-query packet while neither root can contribute.
  // Solve before culling so a large translation can bring a new root on screen.
  if opticalOutsideViewport(sample)&&opticalOutsideViewport(solvedSample){return;}
  let model=opticalPlanarFaces(sample.optical,mapped.position,mapped.outgoing);
  if model.signature==0u||!planarVisible(model,mapped.position,mapped.outgoing){pointPoolRecordStore(point,${f.optical}u,0u);return;}
  let weight=planarPayloadWeight(sample,mapped.ray);var tail=vec3f(0);for(var c=0u;c<3u;c++){if abs(sample.connection.weight[c])>1e-12{tail[c]=(sample.contribution[c]-sample.connection.direct[c])/sample.connection.weight[c];}}
  sample.contribution=sample.connection.direct+weight*tail;sample.connection.weight=weight;
  sample.optical=planarCacheReference(model,mapped.ray.weight);sample.faceIdx=model.data[1];sample.position=mapped.position;sample.directionOutgoing=mapped.outgoing;sample.direction=mapped.ray.rootDirection;sample.directionTransport=mapped.ray.rootWeight;
  sample.connection.origin=mapped.ray.origin;sample.connection.direction=mapped.ray.direction;
  let last=(model.data[0]-1u)*3u;sample.connection.face=model.data[1u+last];sample.connection.object=model.data[2u+last]&0x0fffffffu;
  var encoded=auxSparseEncode(sample);
  // The exact optical map is independent of its query origin. Fitted RGB
  // coefficients are not, so let their normal fit rebuild them at this point.
  for(var k=${f.gradient}u;k<${words}u;k++){encoded[k]=0u;}pointPoolWrite(point,encoded);
}
`;
}
