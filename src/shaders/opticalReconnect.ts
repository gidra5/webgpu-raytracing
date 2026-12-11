/** Compose cached optical maps in the differentiation pass. No path array or
 * persistent work queue is needed: both inputs are immutable retained points. */
export const opticalReconnectWGSL = /*wgsl*/ `
fn opticalCanTransport(sample:HistorySample,position:vec3f,outgoing:vec3f)->bool{
  if sample.optical.signature==0u||sample.connection.state==0u{return false;}
  if opticalIsPlanar(sample.optical){return planarRay(sample.optical,position,outgoing).valid;}
  return all(abs(opticalDelta(sample,position,outgoing))<=vec4f(sample.optical.radius));
}
fn opticalCollectConnection(t:OpticalTrace,model:ptr<function,OpticalPath>,diagonal:ptr<function,array<vec4f,12>>,mode:u32){
  // A tiny (even zero) transport neighborhood is still useful for exact-ray
  // reconnection. Validate/pack coefficients without enlarging that domain.
  var packed=t;packed.radius=max(t.radius,1e-6);opticalCollect(packed,model,diagonal,mode);(*model).radius=min((*model).radius,t.radius);
}
struct OpticalPlanarConnection{model:OpticalPath,origin:vec3f,direction:vec3f,weight:vec3f,direct:vec3f}
fn opticalReconnectPlanar(source:HistorySample,suffix:HistorySample,hit:HistorySample,factor:vec3f)->OpticalPlanarConnection{
  var result:OpticalPlanarConnection;
  if !opticalIsPlanar(source.optical)||!opticalIsPlanar(suffix.optical)||source.optical.data[0]+suffix.optical.data[0]>18u{return result;}
  // Build the exact representation first. A local-lighting term or an
  // unsupported interface leaves the composed-jet fallback responsible.
  var model=source.optical;
  for(var k=0u;k<suffix.optical.data[0];k++){
    let packed=suffix.optical.data[2u+3u*k];model=planarAppend(model,suffix.optical.data[1u+3u*k],packed&0x0fffffffu,packed>>31u,(packed>>28u)&7u,select(bitcast<f32>(suffix.optical.data[3u+3u*k]),hit.directionPDF,k==0u),select(vec3f(0),hit.directionDirect,k==0u));
    if model.signature==0u{return result;}
  }
  // The physical trace starts at an offset endpoint. Recover the unoffset
  // bridge intersection just as opticalExtend does, rather than baking that
  // offset's tangential displacement into every reconnected mirror copy.
  let parent=planarRay(source.optical,source.position,source.directionOutgoing);
  if !parent.valid||distance(parent.rootDirection,source.direction)>1e-4||distance(parent.rootWeight,source.directionTransport)>1e-4{return result;}
  let normal=worldNormalForGeometry(Geometry(hit.position,1.,hit.faceIdx,hit.objectIdx));let den=dot(parent.direction,normal);if abs(den)<1e-4{return result;}
  let p=parent.origin+parent.direction*(dot(hit.position-parent.origin,normal)/den);let incoming=-parent.direction;
  let bridge=opticalScatterValue(hit,p,incoming);
  if !bridge.valid||distance(bridge.direction,hit.direction)>1e-4||distance(bridge.weight,hit.directionTransport)>1e-4{return result;}
  let mapped=planarRay(suffix.optical,p,incoming);if !mapped.valid{return result;}
  // Both stored payloads may include roulette/proposal compensation. The
  // suffix root is sampled by this job, so mapped.weight excludes it.
  let reference=planarReference(suffix,false);
  if !reference.valid{return result;}var parentWeight=parent.weight;var compensation=vec3f(1);
  for(var c=0u;c<3u;c++){
    if abs(parent.weight[c])>1e-12{parentWeight[c]*=source.connection.weight[c]/parent.weight[c];}
    if abs(reference.weight[c])>1e-12{compensation[c]=suffix.connection.weight[c]/reference.weight[c];}
  }
  result.origin=mapped.origin;result.direction=normalize(mapped.direction);
  result.weight=parentWeight*bridge.weight*factor*compensation*mapped.weight;result.direct=source.connection.direct+parentWeight*hit.directionDirect;
  for(var k=55u;k<=60u;k++){model.data[k]=suffix.optical.data[k];}result.model=planarCacheReference(model,parent.weight*bridge.weight*mapped.weight);return result;
}
fn opticalJetDelta(sample:HistorySample,p:OpticalVector,outgoing:OpticalVector)->array<OpticalNumber,4>{
  let bary=opticalBary(p,sample.faceIdx,sample.objectIdx);let origin=opticalBary(ov(sample.position),sample.faceIdx,sample.objectIdx);
  let u=ojSub(bary.x,origin.x);let v=ojSub(bary.y,origin.y);let f=faces[sample.faceIdx];
  let a=faceVertexTexture(f,1u)-faceVertexTexture(f,0u);let b=faceVertexTexture(f,2u)-faceVertexTexture(f,0u);
  var uv=OpticalVector(u,v,oj(0.));if abs(a.x*b.y-a.y*b.x)>max(1e-20,length(a)*length(b)*1e-6){uv=ovAdd(ovScale(ov(vec3f(a,0)),u),ovScale(ov(vec3f(b,0)),v));}
  let q=ovTransform(transpose(opticalBasis(sample.directionOutgoing)),outgoing);let den=ojAdd(oj(1.),q.z);
  return array<OpticalNumber,4>(uv.x,uv.y,ojDiv(q.x,den),ojDiv(q.y,den));
}
fn opticalPolynomial(sample:HistorySample,delta:array<OpticalNumber,4>)->OpticalTrace{
  var features:array<OpticalNumber,14>;for(var k=0u;k<4u;k++){features[k]=delta[k];}
  for(var k=0u;k<10u;k++){let ij=opticalPair(k);features[4u+k]=ojScale(ojMul(delta[ij.x],delta[ij.y]),select(1.,.5,ij.x==ij.y));}
  let base=array<vec3f,4>(sample.connection.origin,sample.connection.direction,sample.connection.weight,sample.connection.direct);var components:array<OpticalNumber,12>;
  for(var c=0u;c<12u;c++){var value=oj(base[c/3u][c%3u]);for(var k=0u;k<14u;k++){let pair=unpack2x16float(sample.optical.data[c*7u+k/2u]);value=ojAdd(value,ojScale(features[k],pair[k%2u]));}components[c]=value;}
  var t:OpticalTrace;t.p=OpticalVector(components[0],components[1],components[2]);t.d=ovNormalize(OpticalVector(components[3],components[4],components[5]));t.w=OpticalVector(components[6],components[7],components[8]);t.a=OpticalVector(components[9],components[10],components[11]);return t;
}
fn opticalReconnect(source:HistorySample,suffix:HistorySample,hit:HistorySample,factor:vec3f)->OpticalTrace{
  var t=opticalLoad(source);if t.signature==0u{return t;}
  let n=worldNormalForGeometry(Geometry(hit.position,1.,hit.faceIdx,hit.objectIdx));let den=ovDot(t.d,ov(n));
  if abs(den.v)<1e-4{t.signature=0u;return t;}
  let travel=ojDiv(ovDot(ovSub(ov(hit.position),t.p),ov(n)),den);let p=ovAdd(t.p,ovScale(t.d,travel));let incoming=ovScale(t.d,oj(-1.));
  // The cached root event is conditioned on the event just sampled at this
  // traced hit. Its downstream map excludes that root's proposal multiplier.
  t=opticalExtend(t,hit.position,hit.faceIdx,hit.objectIdx,hit.frontFace,hit.direction,hit.directionPDF,hit.directionDirect,hit.optical.event,hit.directionTransport);
  if t.signature==0u{return t;}t.w=ovMul(t.w,ov(factor));
  if opticalIsPlanar(suffix.optical){
    // Evaluate flat suffixes exactly, including Snell refraction. Once the
    // combined list outgrows its inline capacity it becomes a composed jet.
    // Seam retargeting preserves each interface plane/material, but its new
    // triangle need not contain the old query. Recover the old proposal's
    // compensation on those planes without imposing the new triangle bounds.
    let reference=planarReference(suffix,false);var compensation=vec3f(1);
    for(var c=0u;c<3u;c++){if abs(reference.weight[c])>1e-12{compensation[c]=suffix.connection.weight[c]/reference.weight[c];}}
    t.w=ovMul(t.w,ov(compensation));
    for(var k=1u;k<suffix.optical.data[0];k++){
      let face=suffix.optical.data[1u+3u*k];let packed=suffix.optical.data[2u+3u*k];let object=packed&0x0fffffffu;let side=packed>>31u;let event=(packed>>28u)&7u;let normal=planarNormal(face,object,side);
      let point=ovValue(t.p)+ovValue(t.d)*(dot(planarPoint(face,object)-ovValue(t.p),normal)/dot(ovValue(t.d),normal));
      var query:HistorySample;query.position=point;query.faceIdx=face;query.objectIdx=object;query.frontFace=side;query.directionPDF=bitcast<f32>(suffix.optical.data[3u+3u*k]);query.optical.event=event;
      let scatter=opticalScatterValue(query,point,-ovValue(t.d));if !scatter.valid{t.signature=0u;return t;}
      t=opticalExtend(t,point,face,object,side,scatter.direction,query.directionPDF,vec3f(0),event,scatter.weight);if t.signature==0u{return t;}
    }
  }else{
    let delta=opticalJetDelta(suffix,p,incoming);
    for(var k=0u;k<4u;k++){
      let margin=suffix.optical.radius-abs(delta[k].v);if margin<0.{t.signature=0u;return t;}t.radius=min(t.radius,opticalBound(delta[k],margin));
    }
    let mapped=opticalPolynomial(suffix,delta);t.a=ovAdd(t.a,ovMul(t.w,mapped.a));t.w=ovMul(t.w,mapped.w);t.p=mapped.p;t.d=mapped.d;
  }
  t.signature=max(1u,((t.signature*0x01000193u)^suffix.optical.signature)&0x7fffffffu);
  return t;
}
`;
