import { ProjectionType, type RendererSettings } from '../store';
export const giSurfaceModule = (settings: RendererSettings) => /*wgsl*/ `
  struct GIParameters {gain:f32,offset:f32,exponent:f32,layerProbability:f32,coupling:f32,references:f32,walkDepth:u32,paused:u32,warmStart:u32,pad0:u32,pad1:u32,pad2:u32}
  struct GIRecordSurface {hit:BVHIntersectionResult,ray:Ray,surface:Surface,geometric:vec3f,flags:u32,position:vec3f}
  fn giSurface(s:HistorySample)->GIRecordSurface {
    let face=faces[s.faceIdx];let model=models[s.objectIdx];
    let p=(model.inverseWorld*vec4f(s.position,1)).xyz-faceVertex(face,0u);
    let xx=dot(face.e1,face.e1);let xy=dot(face.e1,face.e2);let yy=dot(face.e2,face.e2);
    let denominator=max(xx*yy-xy*xy,1e-30);
    let uv=vec2f((yy*dot(p,face.e1)-xy*dot(p,face.e2))/denominator,(xx*dot(p,face.e2)-xy*dot(p,face.e1))/denominator);
    var normal=normalize(transpose(mat3x3f(model.inverseWorld[0].xyz,model.inverseWorld[1].xyz,model.inverseWorld[2].xyz))*face.plane.xyz);
    // Single-sided exit peels still store the outward radiance field. Its
    // shading hemisphere and ray-origin offset must agree after reprojection.
    if s.frontFace==0u&&materials[face.materialIdx].doubleSided!=0u{normal=-normal;}
    let ray=Ray(s.position+normal,-normal);
    let hit=BVHIntersectionResult(true,vec3f(1,uv),s.faceIdx,s.objectIdx);
    var lodHit=hit;lodHit.barycentric.x=distance(s.position,viewMatrix[3].xyz);
    let cameraRay=Ray(viewMatrix[3].xyz,${settings.camera.projectionType === ProjectionType.Orthographic ? 'normalize(-viewMatrix[2].xyz)' : 'normalize(s.position-viewMatrix[3].xyz)'});
    surfaceLod=textureLOD(lodHit,cameraRay);
    var surface=surfaceAt(hit,ray);surface.metallic=-1.0;
    return GIRecordSurface(hit,ray,surface,normal,s.gi.flags,s.position);
  }
  fn giEmission(s:HistorySample)->vec3f {
    let material=materials[faces[s.faceIdx].materialIdx];
    if all(material.emission==vec3f(0)){return vec3f(0);}
    if material.textureLayers.w<0{return material.emission;}
    // Textured emission still uses the same UVs and footprint as the full surface.
    return giSurface(s).surface.emission;
  }

`;
