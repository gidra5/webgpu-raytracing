/** A hemisphere stereographic chart has two coordinates and no azimuth seam.
 * The basis follows the oriented geometric triangle, independently of camera. */
export function cacheExactShader(directional: boolean) {
  return `fn cacheExact(a:HistorySample,b:HistorySample)->bool{return a.objectIdx==b.objectIdx&&a.faceIdx==b.faceIdx&&a.frontFace==b.frontFace&&all(a.position==b.position)${directional ? '&&all(a.direction==b.direction)' : ''};}`;
}
export const directionalSamplesWGSL = /*wgsl*/ `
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
    return vec2f(dot(sample.direction,t),dot(sample.direction,b))/max(1e-6,1.+dot(n,sample.direction));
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
  fn directionalPresented(sample:HistorySample)->vec3f{
    if !(sample.directionPDF>0.){return vec3f(0);}
    let surface=directionalSurface(sample);let outgoing=normalize(viewMatrix[3].xyz-sample.position);
    let cosine=max(0.,dot(surface.normal,sample.direction));
    return sample.directionDirect+brdf(surface,outgoing,sample.direction)*sample.contribution*(cosine/sample.directionPDF);
  }
`;
