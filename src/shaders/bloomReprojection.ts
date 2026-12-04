import {
  FovOrientation,
  ProjectionType,
  type RendererSettings,
} from '../store';
import reproject from './reprojection';

export const bloomReprojectionTypes = /* wgsl */ `
struct BloomSurface {
  position:vec3f, object:u32,
  normal:vec3f, valid:u32,
  lens:vec2f,
}
struct BloomMapping {pixel:vec2i,jacobian:f32,valid:bool}
`;

/** A standalone bloom fixture has no geometry; retain only stationary history. */
export const stationaryBloomMapping = /* wgsl */ `
${bloomReprojectionTypes}
fn bloomPreviousLocation(p:vec2i,layer:u32)->BloomMapping {
  return BloomMapping(p,1.0,frame.motion==0u);
}
fn bloomCurrentLocation(p:vec2i,layer:u32)->BloomMapping {
  return BloomMapping(p,1.0,frame.motion==0u);
}
`;

/** The provider supplies current/previous BloomSurface records and camera matrices.
 * Source and destination pixel centers move with their retained world positions;
 * the same retained lens coordinates are used in both projections. */
export function bloomReprojectionShader(settings: RendererSettings) {
  const camera = settings.camera;
  const sensor =
    camera.fovOrientation === FovOrientation.Vertical
      ? 'viewportf.y'
      : camera.fovOrientation === FovOrientation.Diagonal
        ? 'length(viewportf)'
        : 'viewportf.x';
  const footprint =
    camera.projectionType === ProjectionType.Orthographic
      ? `${Number(camera.orthographicSize).toExponential()}/${sensor}`
      : `length(a.position-viewMatrix[3].xyz)*${Number(camera.projectionType === ProjectionType.Fisheye ? camera.fov : 2 * Math.tan(camera.fov / 2)).toExponential()}/${sensor}`;
  return /* wgsl */ `
const viewportf=vec2f(viewport);const jitter=vec2f(0);
${reproject(settings)}
fn bloomProject(g:BloomSurface,previous:bool)->vec3f {
  var s:HistorySample;s.position=g.position;s.objectIdx=g.object;
  ${camera.circleOfConfusion > 0 ? 's.lens=g.lens;' : ''}
  if previous{return projectHistorySampleInView(s,previousViewInvMatrix);}
  return projectHistorySampleInView(s,viewInvMatrix);
}
fn bloomSurfacesMatch(a:BloomSurface,b:BloomSurface)->bool {
  if a.valid==0u||b.valid==0u||a.object!=b.object{return false;}
  if a.object==MISS_OBJECT {
    return dot(normalize(a.position),normalize(b.position))>=cos(min(1.0,2.0*${Number(camera.fov).toExponential()}/${sensor}));
  }
  let agreement=dot(a.normal,b.normal);
  if agreement<0.8{return false;}
  let delta=a.position-b.position;
  let footprint=max(1e-5,${footprint});
  let tolerance=max(${Number(settings.reprojection.pointAccuracy).toExponential()},length(a.position)*2e-6)
    +footprint*(0.1+sqrt(max(0.0,1.0-agreement*agreement)));
  return max(abs(dot(delta,a.normal)),abs(dot(delta,b.normal)))<=tolerance;
}
fn bloomProjectionArea(g:BloomSurface,previous:bool)->f32 {
  let center=bloomProject(g,previous);
  if center.z<=0.0{return 0.0;}
  var normal=g.normal;var step=max(1e-4,length(g.position-viewMatrix[3].xyz)*0.001);
  if g.object==MISS_OBJECT{normal=normalize(g.position);step=0.001;}
  let axis=select(vec3f(0,1,0),vec3f(1,0,0),abs(normal.y)>0.9);
  let tangent=normalize(cross(axis,normal));let bitangent=cross(normal,tangent);
  var a=g;var b=g;a.position+=tangent*step;b.position+=bitangent*step;
  let pa=bloomProject(a,previous);let pb=bloomProject(b,previous);
  if min(pa.z,pb.z)<=0.0{return 0.0;}
  let da=pa.xy-center.xy;let db=pb.xy-center.xy;
  return abs(da.x*db.y-da.y*db.x);
}
fn bloomMap(p:vec2i,layer:u32,forward:bool)->BloomMapping {
  let invalid=BloomMapping(vec2i(-1),0.0,false);
  if frame.motion==0u{return BloomMapping(p,1.0,true);}
  var g:BloomSurface;
  if forward{g=bloomPreviousSurface(p,layer);}else{g=bloomCurrentSurface(p,layer);}
  if g.valid==0u{return invalid;}
  let before=bloomProject(g,forward);let after=bloomProject(g,!forward);
  let location=vec2f(p)+0.5+after.xy-before.xy;
  if min(before.z,after.z)<=0.0||any(location<vec2f(0))||any(location>=viewportf){return invalid;}
  let q=vec2i(floor(location));var other:BloomSurface;
  if forward{other=bloomCurrentSurface(q,layer);}else{other=bloomPreviousSurface(q,layer);}
  if !bloomSurfacesMatch(g,other){return invalid;}
  // Reject ambiguous silhouettes, layer changes and lens samples whose reverse
  // connection no longer reaches the original pixel footprint.
  let reverseBefore=bloomProject(other,!forward);let reverseAfter=bloomProject(other,forward);
  let roundTrip=vec2f(q)+0.5+reverseAfter.xy-reverseBefore.xy;
  if min(reverseBefore.z,reverseAfter.z)<=0.0||any(abs(roundTrip-(vec2f(p)+0.5))>vec2f(1.0)){return invalid;}
  let fromArea=bloomProjectionArea(g,forward);let toArea=bloomProjectionArea(g,!forward);
  if min(fromArea,toArea)<=1e-12{return invalid;}
  let jacobian=toArea/fromArea;
  if !(jacobian>=0.0625&&jacobian<=16.0){return invalid;}
  return BloomMapping(q,jacobian,true);
}
fn bloomPreviousLocation(p:vec2i,layer:u32)->BloomMapping{return bloomMap(p,layer,false);}
fn bloomCurrentLocation(p:vec2i,layer:u32)->BloomMapping{return bloomMap(p,layer,true);}
`;
}
