import { SampleDimension } from '../sampling/types';

export const specularQueryWGSL = /*wgsl*/ `
fn specularSameQuery(a:HistorySample,b:HistorySample)->bool{
  return a.objectIdx==b.objectIdx&&a.faceIdx==b.faceIdx&&a.frontFace==b.frontFace&&all(a.position==b.position)&&all(a.directionOutgoing==b.directionOutgoing);
}
`;
export const specularStatisticsWGSL = /*wgsl*/ `
// The high bit is used only by a staged continuation update, never a retained
// mass. It addresses its original point without conflating two pending paths.
const SPECULAR_UPDATE=0x80000000u;
// xyz is an additive term; w scales a fresh estimate. Conditional expectation
// is the fresh target for any baseline, including biased finite-cache contents.
fn specularReusePlan(baseline:vec3f,draw:f32)->vec4f{
  if draw<.5{return vec4f(baseline,0);}
  return vec4f(-baseline,2.);
}
${specularQueryWGSL}
fn specularComplete(s:HistorySample)->bool{return s.connection.state!=0u&&!connectionPending(s.connection)&&s.directionUpdates>0u;}
fn specularEquivalent(a:HistorySample,b:HistorySample)->bool{
  if !specularSameQuery(a,b)||!specularComplete(a)||!specularComplete(b){return false;}
  // Continuous packets must still support presentation's BRDF reweighting.
  if (a.directionPDF>0.||b.directionPDF>0.)&&(a.directionPDF!=b.directionPDF||!all(a.direction==b.direction)){return false;}
  if a.optical.signature!=b.optical.signature||a.optical.event!=b.optical.event{return false;}
  // Geometry and throughput are deterministic. Local lighting derivatives
  // remain statistical payload and must not block an otherwise valid merge.
  if a.optical.signature!=0u{for(var k=0u;k<63u;k++){if a.optical.data[k]!=b.optical.data[k]{return false;}}}
  let x=a.connection;let y=b.connection;
  return all(a.directionTransport==b.directionTransport)&&all(a.directionDirect==b.directionDirect)&&x.state==y.state&&x.face==y.face&&x.object==y.object&&all(x.origin==y.origin)&&all(x.direction==y.direction)&&all(x.weight==y.weight)&&all(x.direct==y.direct);
}
fn specularMass(s:HistorySample)->u32{return select(s.directionObservations,0u,(s.directionObservations&SPECULAR_UPDATE)!=0u);}
fn specularMerge(a:HistorySample,b:HistorySample)->HistorySample{
  var result=a;let mass=f32(specularMass(a))+f32(specularMass(b));
  if result.optical.signature!=0u{result.optical.radius=min(a.optical.radius,b.optical.radius);}
  if mass>0.{let alpha=f32(specularMass(b))/mass;result.contribution=mix(a.contribution,b.contribution,alpha);result.directionDirect=mix(a.directionDirect,b.directionDirect,alpha);
    if result.optical.signature!=0u&&!opticalIsPlanar(result.optical){for(var k=63u;k<84u;k++){result.optical.data[k]=pack2x16float(mix(unpack2x16float(a.optical.data[k]),unpack2x16float(b.optical.data[k]),alpha));}}
  }
  result.directionUpdates=a.directionUpdates+min(b.directionUpdates,0x7fffffffu-a.directionUpdates);
  result.directionObservations=specularMass(a)+min(specularMass(b),0x7fffffffu-specularMass(a));
  return result;
}
`;

/** A transport prefix, not an in-flight path: only its last outgoing ray persists. */
export const specularConnectionWGSL = /*wgsl*/ `
const CONNECTION_DEPTH=0x00ffffffu;
const CONNECTION_DELTA=0x20000000u;
const CONNECTION_CLOSED=0x40000000u;
const CONNECTION_RESOLVED=0x80000000u;
fn connectionReflective(face:u32)->bool{let m=materials[faces[face].materialIdx];return m.metallic>0.||m.transmission>0.;}
fn connectionPending(c:SpecularConnection)->bool{return c.state!=0u&&(c.state&(CONNECTION_CLOSED|CONNECTION_RESOLVED))==0u;}
${specularStatisticsWGSL}
fn connectionRay(c:SpecularConnection)->Ray{
  let n=worldNormalForGeometry(Geometry(c.origin,1.,c.face,c.object));
  return Ray(offsetRay(c.origin,select(-n,n,dot(n,c.direction)>=0.)),c.direction);
}
fn connectionHash(c:SpecularConnection)->u32{
  let p=bitcast<vec3u>(c.direction);return (p.x*0x9e3779b9u)^(p.y*0x85ebca6bu)^(p.z*0xc2b2ae35u);
}
fn connectionNewer(a:SpecularConnection,b:SpecularConnection)->bool{
  if a.state==0u{return false;}if b.state==0u{return true;}
  let ad=a.state&CONNECTION_DEPTH;let bd=b.state&CONNECTION_DEPTH;
  if ad!=bd{return ad>bd;}
  if a.frame!=b.frame{return a.frame>b.frame;}
  let ar=(a.state&(CONNECTION_CLOSED|CONNECTION_RESOLVED))!=0u;let br=(b.state&(CONNECTION_CLOSED|CONNECTION_RESOLVED))!=0u;
  if ar!=br{return ar;}return connectionHash(a)<connectionHash(b);
}
`;

/** Reverse folding compresses every specular suffix without a second path array. */
export function specularCommitWGSL(
  vertices: number,
  emitters: number,
  optical = false
) {
  return /*wgsl*/ `
fn waveCommit(slot:u32){
  let job=rayJob.data;var suffix=job.terminal.xyz;
  var nextConnection:SpecularConnection;var nextReflective=false;
  var nextLocal=vec3f(0);var nextEdge=vec3f(0);
  var firstLocal=vec3f(0);var firstEdge=vec3f(0);var firstValid=false;
  for(var n=job.stage.w;n>0u;n--){
    let index=n-1u;let v=job.vertices[index];let incoming=suffix;
    suffix=v.local.xyz+v.edge.xyz*incoming;
    var c:SpecularConnection;let reflective=connectionReflective(v.identity.x);
    if reflective&&abs(v.edge.w)>0.&&any(v.edge.xyz!=vec3f(0)){
      c=SpecularConnection(v.point.xyz,directionalUnpack(vec2f(v.local.w,v.emission.w)),vec3f(1),vec3f(0),v.identity.x,v.identity.y,1u|select(0u,CONNECTION_DELTA,v.edge.w<0.),frame.counter+1u);
      if n<job.stage.w{
        if nextReflective&&nextConnection.state!=0u{
          c=nextConnection;c.direct=nextLocal+nextEdge*c.direct;c.weight=nextEdge*c.weight;
          c.state=(c.state&~CONNECTION_DEPTH)|min(CONNECTION_DEPTH,(c.state&CONNECTION_DEPTH)+1u);
        }else{c.state|=CONNECTION_RESOLVED;}
      }else if job.stage.x==0u&&job.hitIds.z==0u{c.state|=CONNECTION_CLOSED;}else if job.stage.z==1u&&rayCachedConnection.state==0u{c.state|=CONNECTION_RESOLVED;}else if job.stage.z==1u{c=rayCachedConnection;c.state=(c.state&~CONNECTION_DEPTH)|min(CONNECTION_DEPTH,(c.state&CONNECTION_DEPTH)+1u);c.frame=frame.counter+1u;}
    }else if reflective{
      c=SpecularConnection(v.point.xyz,vec3f(0),vec3f(0),vec3f(0),v.identity.x,v.identity.y,1u|CONNECTION_CLOSED,frame.counter+1u);
    }
    if index==0u{firstLocal=v.local.xyz;firstEdge=v.edge.xyz;firstValid=reflective&&abs(v.edge.w)>0.&&any(v.edge.xyz!=vec3f(0));}
    if abs(v.edge.w)>0.&&(!rayConnectionActive||index<${vertices - 1}u){
      var direct=v.local.xyz;
      ${emitters > 0 ? 'if index>0u&&job.vertices[index-1u].edge.w>=0.{direct+=v.emission.xyz;}' : ''}
      rayPublishVertex(slot,index+u32(rayConnectionActive),job.metadata.x,select(rayJob.selected,CACHE_NONE,rayConnectionActive),rayJob.serial,v.point,v.identity,incoming,directionalUnpack(vec2f(v.local.w,v.emission.w)),v.edge.w,direct,v.outgoing.xyz,v.transport.xyz,c${optical ? ',opticalVertexTag(job,index)' : ''});
    }
    ${
      optical
        ? `else if !reflective{
      // Emissive/absorbing endpoints need no lighting observation, but their
      // geometry anchors planar reprojection. The staged-update sentinel with
      // handle zero excludes this scratch record from admission/presentation.
      var anchor:HistorySample;anchor.position=v.point.xyz;anchor.faceIdx=v.identity.x;anchor.objectIdx=v.identity.y;anchor.frontFace=v.identity.z;anchor.birth=frame.counter+1u;anchor.directionObservations=SPECULAR_UPDATE;opticalWriteAnchor(slot,index+u32(rayConnectionActive),anchor);
    }`
        : ''
    }
    nextConnection=c;nextReflective=reflective;nextLocal=v.local.xyz;nextEdge=v.edge.xyz;
  }
  if rayConnectionActive{
    var sample:HistorySample;sample.position=rayConnectionSource.position;sample.faceIdx=rayConnectionSource.face;sample.objectIdx=rayConnectionSource.object;sample.frontFace=rayConnectionSource.side;sample.priority=rayConnectionSource.priority;sample.contribution=rayConnectionSource.value;sample.directionDirect=rayConnectionSource.direct;sample.direction=rayConnectionSource.direction;sample.directionPDF=rayConnectionSource.pdf;sample.directionOutgoing=rayConnectionSource.outgoing;sample.directionTransport=rayConnectionSource.transport;sample.weight=1.;var c=rayConnectionSource.connection;var observed=true;
    if job.stage.w>0u&&connectionReflective(job.vertices[0].identity.x){
      let v=job.vertices[0];c.direct+=c.weight*firstLocal;
      if firstValid{
        c.weight*=firstEdge;c.origin=v.point.xyz;c.direction=directionalUnpack(vec2f(v.local.w,v.emission.w));c.face=v.identity.x;c.object=v.identity.y;
        c.state=min(CONNECTION_DEPTH,(c.state&CONNECTION_DEPTH)+1u)|select(0u,CONNECTION_DELTA,v.edge.w<0.);observed=false;
        // Attenuated prefixes use roulette without a fixed length limit.
        // Lossless mirrors survive, so exact cyclic prefixes can reconnect.
        if (c.state&CONNECTION_DEPTH)>8u{let survival=clamp(max(c.weight.x,max(c.weight.y,c.weight.z)),.05,1.);
          if independent1D(${SampleDimension.Roulette}u)>survival{c.state|=CONNECTION_CLOSED;sample.contribution=c.direct;observed=true;${optical ? 'sample.optical.event=OPTICAL_ROULETTE_TAG;' : ''}}else{c.weight/=survival;}
        }
      }else{c.weight=vec3f(0);c.state|=CONNECTION_CLOSED;sample.contribution=c.direct;}
    }else{
      sample.contribution=c.direct+c.weight*suffix;
      c.state|=select(CONNECTION_CLOSED,CONNECTION_RESOLVED,job.stage.w>0u);
    }
    ${
      optical
        ? `// The construction pass copies or extends the source model directly
    // from its stable handle. Do not keep its 348-byte payload live in tracing.
    if job.stage.x==0u&&job.hitIds.z==0u{sample.optical.event=OPTICAL_ENVIRONMENT_TAG;}
    if job.stage.z==1u||(job.stage.w>0u&&connectionReflective(job.vertices[0].identity.x)&&!firstValid){sample.optical.event=0xffffffffu;}`
        : ''
    }
    c.frame=frame.counter+1u;sample.connection=c;sample.directionUpdates=u32(observed);sample.directionObservations=SPECULAR_UPDATE|((rayJob.selected&0x7fffffffu)+1u);sample.birth=rayConnectionSource.birth;
    if all(abs(sample.contribution)<vec3f(f32max))&&all(abs(c.direct)<vec3f(f32max))&&all(abs(c.weight)<vec3f(f32max)){rescueWriteFresh(slot,sample);}
  }
  rayReleaseObservation(job.metadata.x,rayJob.serial);
}
`;
}
