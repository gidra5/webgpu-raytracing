import { sparseRecordFields } from '../sparseHistory';
import { planarVisibilityWGSL } from '../shaders/planarPath';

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
  let base=index*${words}u;rescueInput.fresh[base+${f.optical}u]=model.signature;rescueInput.fresh[base+${f.optical + 1}u]=bitcast<u32>(model.radius);
  // Continuation roots are never a sibling's downstream vertex. Other event
  // tags remain immutable because sibling suffix models consume those tags.
  if update{rescueInput.fresh[base+${f.optical + 2}u]=model.event;}
  for(var w=0u;w<84u;w++){rescueInput.fresh[base+${f.optical + 3}u+w]=model.data[w];}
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
    let at=(handle-1u)*${words}u;var raw:array<u32,${words}>;
    for(var w=0u;w<${f.gradient}u;w++){raw[w]=pointPoolLoad(at+w);}source=auxSparseDecode(raw);
    if source.birth!=sample.birth||!specularSameQuery(source,sample){return;}
    update=true;extend=(sample.connection.state&CONNECTION_DEPTH)>(source.connection.state&CONNECTION_DEPTH);
    if !extend||${vertices}u<2u||sample.optical.event==0xffffffffu{
      result=source.optical;if sample.optical.event==0xffffffffu{result.signature=0u;}
      if opticalIsPlanar(result)&&sample.optical.event!=0xffffffffu{result=opticalPlanarFinish(result,sample,opticalFresh(opticalFreshIndex(slot,1u)));}
      opticalWriteFresh(index,result,true);return;
    }
  }
  if !update&&sample.optical.event==0u{return;}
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
@compute @workgroup_size(64) fn rayReprojectPlanar(@builtin(global_invocation_id) id:vec3u){
  let point=rescueInvocation(id);if !pointPoolReferenced(point){return;}let at=point*${words}u;
  if (pointPoolLoad(at+${f.optical}u)&0x80000000u)==0u||pointPoolLoad(at+${f.optical + 86}u)!=OPTICAL_PLANAR_MAGIC{return;}
  var raw:array<u32,${words}>;for(var k=0u;k<${words}u;k++){raw[k]=pointPoolLoad(at+k);}var sample=auxSparseDecode(raw);
  if !specularComplete(sample){return;}let mapped=planarSolve(sample,viewMatrix[3].xyz,false);
  // Failed validation must also disable the small-displacement presentation
  // fallback, which otherwise reuses the same rejected path on a later frame.
  if !mapped.valid{pointPoolStore(at+${f.optical}u,0u);return;}
  let model=opticalPlanarFaces(sample.optical,mapped.position,mapped.outgoing);
  if model.signature==0u||!planarVisible(model,mapped.position,mapped.outgoing){pointPoolStore(at+${f.optical}u,0u);return;}
  let weight=planarPayloadWeight(sample,mapped.ray);var tail=vec3f(0);for(var c=0u;c<3u;c++){if abs(sample.connection.weight[c])>1e-12{tail[c]=(sample.contribution[c]-sample.connection.direct[c])/sample.connection.weight[c];}}
  sample.contribution=sample.connection.direct+weight*tail;sample.connection.weight=weight;
  sample.optical=model;sample.faceIdx=model.data[1];sample.position=mapped.position;sample.directionOutgoing=mapped.outgoing;sample.direction=mapped.ray.rootDirection;sample.directionTransport=mapped.ray.rootWeight;
  sample.connection.origin=mapped.ray.origin;sample.connection.direction=mapped.ray.direction;
  let last=(model.data[0]-1u)*3u;sample.connection.face=model.data[1u+last];sample.connection.object=model.data[2u+last]&0x0fffffffu;
  let encoded=auxSparseEncode(sample);for(var k=0u;k<${f.gradient}u;k++){pointPoolStore(at+k,encoded[k]);}
  // The exact optical map is independent of its query origin. Fitted RGB
  // coefficients are not, so let their normal fit rebuild them at this point.
  for(var k=${f.gradient}u;k<${words}u;k++){pointPoolStore(at+k,0u);}
}
`;
}
