import { replaceShaderFunction } from './directionalDerivatives';
/** A hemisphere stereographic chart has two coordinates and no azimuth seam.
 * The basis follows the oriented geometric triangle, independently of camera. */
export function cacheExactShader(directional: boolean, physical = false) {
  if (physical)
    return `fn cacheExact(a:HistorySample,b:HistorySample)->bool{
    if !specularSameQuery(a,b){return false;}
    if a.connection.state==0u&&b.connection.state==0u{return all(a.direction==b.direction);}
    return specularEquivalent(a,b);
  }`;
  return `fn cacheExact(a:HistorySample,b:HistorySample)->bool{return a.objectIdx==b.objectIdx&&a.faceIdx==b.faceIdx&&a.frontFace==b.frontFace&&all(a.position==b.position)${directional ? '&&all(a.direction==b.direction)' : ''}${physical ? '&&all(a.directionOutgoing==b.directionOutgoing)' : ''};}`;
}
export const directionalSurfaceWGSL = /*wgsl*/ `
  fn directionalPack(n:vec3f)->vec2f{
    let p=n.xy/max(abs(n.x)+abs(n.y)+abs(n.z),1e-30);
    return select(p,(1.-abs(p.yx))*select(vec2f(-1),vec2f(1),p>=vec2f(0)),n.z<0.);
  }
  fn directionalUnpack(p:vec2f)->vec3f{
    var n=vec3f(p,1.-abs(p.x)-abs(p.y));
    let t=max(-n.z,0.);n.x+=select(t,-t,n.x>=0.);n.y+=select(t,-t,n.y>=0.);return normalize(n);
  }
  fn directionalNormal(sample:HistorySample)->vec3f{
    var n=worldNormalForGeometry(Geometry(sample.position,1.,sample.faceIdx,sample.objectIdx));
    if sample.frontFace==0u{n=-n;}return n;
  }
  fn directionalCoordinates(sample:HistorySample)->vec2f{
    let n=directionalNormal(sample);let axis=select(vec3f(0,1,0),vec3f(1,0,0),abs(n.y)>.99);
    let t=normalize(cross(axis,n));let b=cross(n,t);
    return vec2f(dot(sample.direction,t),dot(sample.direction,b))/max(1e-6,1.+abs(dot(n,sample.direction)));
  }
  fn directionalCompatible(a:HistorySample,b:HistorySample)->bool{
    let n=directionalNormal(a);return (dot(n,a.direction)<0.)==(dot(n,b.direction)<0.);
  }
  fn directionalSurface(sample:HistorySample)->Surface{
    let face=faces[sample.faceIdx];let local=(models[sample.objectIdx].inverseWorld*vec4f(sample.position,1)).xyz-face.p0;
    let xx=dot(face.e1,face.e1);let xy=dot(face.e1,face.e2);let yy=dot(face.e2,face.e2);let d=max(xx*yy-xy*xy,1e-30);
    let uv=vec2f((yy*dot(local,face.e1)-xy*dot(local,face.e2))/d,(xx*dot(local,face.e2)-xy*dot(local,face.e1))/d);
    let normal=directionalNormal(sample);let eyeRay=Ray(viewMatrix[3].xyz,normalize(sample.position-viewMatrix[3].xyz));
    let hit=BVHIntersectionResult(true,vec3f(distance(sample.position,viewMatrix[3].xyz),uv),sample.faceIdx,sample.objectIdx);
    surfaceLod=textureLOD(hit,eyeRay);
    var surface=surfaceAt(hit,Ray(sample.position+normal,-normal));
    surface.metallic=-1.;return surface;
  }
`;
export const directionalSamplesWGSL =
  directionalSurfaceWGSL +
  /*wgsl*/ `
  fn directionalPresented(sample:HistorySample)->vec3f{
    if !(sample.directionPDF>0.){return vec3f(0);}
    let surface=directionalSurface(sample);let outgoing=normalize(viewMatrix[3].xyz-sample.position);
    let cosine=max(0.,dot(surface.normal,sample.direction));
    return sample.directionDirect+brdf(surface,outgoing,sample.direction)*sample.contribution*(cosine/sample.directionPDF);
  }
`;

/** A negative proposal PDF marks a discrete mirror/transmission event. Its
 * cached transport packet is usable only for the outgoing direction sampled.
 * Continuous proposals retain their original PDF when reweighted for a new view. */
export function directionalSamplesShader(physical: boolean, optical = false) {
  if (!physical) return directionalSamplesWGSL;
  let source = directionalSamplesWGSL
    .replace(
      'surfaceAt(hit,Ray(sample.position+normal,-normal))',
      'surfaceAt(hit,eyeRay)'
    )
    .replace('surface.metallic=-1.;', '');
  source = replaceShaderFunction(
    source,
    'directionalPresented',
    `fn directionalObservation(sample:HistorySample)->DirectionalObservation{
    let eligibility=directionalEligibility(sample);if eligibility==0u{return DirectionalObservation(vec3f(0),vec3f(0),false,false);}
    let outgoing=normalize(viewMatrix[3].xyz-sample.position);
    ${optical ? 'if !directionalSameView(sample){let shifted=opticalEvaluate(sample,sample.position,outgoing);if shifted.valid{return DirectionalObservation(shifted.radiance,vec3f(0),true,true);}if eligibility==2u&&!shifted.eligible{return DirectionalObservation(vec3f(0),vec3f(0),false,false);}}' : ''}
    let surface=directionalSurface(sample);
    if sample.directionPDF<0.{return DirectionalObservation(surface.emission+sample.directionTransport*sample.contribution,sample.directionDirect-surface.emission,true,true);}
    // NEE at glossy points is view dependent too. Preserve exact emission;
    // use the stored direct observation only for its original outgoing ray.
    let value=surface.emission+brdf(surface,outgoing,sample.direction)*sample.contribution*max(0.,dot(surface.normal,sample.direction))/sample.directionPDF;
    return DirectionalObservation(value,sample.directionDirect-surface.emission,surface.metallic<0.||directionalSameView(sample),true);
  }`
  );
  return (
    source +
    `
  struct DirectionalObservation{value:vec3f,direct:vec3f,hasDirect:bool,valid:bool}
  fn directionalPresented(sample:HistorySample)->vec3f{let value=directionalObservation(sample);return value.value+select(vec3f(0),value.direct,value.hasDirect);}
  fn directionalSameView(sample:HistorySample)->bool{
    let delta=normalize(viewMatrix[3].xyz-sample.position)-sample.directionOutgoing;
    return dot(delta,delta)<=1e-12;
  }
  fn directionalHasCurrentDirect(sample:HistorySample)->bool{
    return materials[faces[sample.faceIdx].materialIdx].metallic<0.||directionalSameView(sample);
  }
  // 2 defers the changed-view discrete event's decision to the optical map.
  // Collection evaluates that map once, using its result for both eligibility
  // and radiance; the standalone census only needs the validity decision.
  fn directionalEligibility(sample:HistorySample)->u32{
    // A partial chain has no lighting observation yet. Its reservoir mass is
    // retained for completion, but cannot dilute completed presentation samples.
    if connectionPending(sample.connection){return 0u;}
    let m=materials[faces[sample.faceIdx].materialIdx];
    if sample.directionPDF>0.{
      // Earlier direct-only fallback packets used a continuous PDF. Such a
      // proposal cannot exist on a purely discrete material; reject it.
      if m.metallic>=0.&&(m.transmission>=1.||(m.metallic>=1.&&m.roughness<=.001&&m.textureLayers.z<0)){return 0u;}
      return 1u;
    }
    if !(sample.directionPDF<0.){return 0u;}
    if m.metallic<0.||directionalSameView(sample){return 1u;}
    return ${optical ? '2u' : '0u'};
  }
  fn directionalEligible(sample:HistorySample)->bool{
    let eligibility=directionalEligibility(sample);
    return eligibility==1u${optical ? '||(eligibility==2u&&opticalCanReproject(sample,sample.position,normalize(viewMatrix[3].xyz-sample.position)))' : ''};
  }
  // Used by optional Taylor cache fill: choose a current-view BSDF event,
  // then reconstruct its incoming radiance from a compatible direction chart.
  fn directionalInitialize(point:HistorySample)->HistorySample{
    var sample=point;let outgoing=normalize(viewMatrix[3].xyz-point.position);
    sample.frontFace=u32(dot(worldNormalForGeometry(Geometry(point.position,1.,point.faceIdx,point.objectIdx)),outgoing)>0.);
    let surface=directionalSurface(sample);let next=sampleBSDF(surface,outgoing);
    sample.direction=next.direction;sample.directionPDF=select(next.pdf,-next.pdf,next.delta);
    sample.directionOutgoing=outgoing;sample.directionTransport=next.weight;sample.directionDirect=surface.emission;
    return sample;
  }
  `
  );
}
