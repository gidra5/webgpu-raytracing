import {
  FovOrientation,
  ProjectionType,
  type RendererSettings,
} from '../store';
/** Native-f32 projection for the existing pinhole perspective/orthographic path. */
export default (settings: RendererSettings) => {
  const camera = settings.camera;
  const sensor =
    camera.fovOrientation === FovOrientation.Vertical
      ? 'viewportf.y'
      : camera.fovOrientation === FovOrientation.Diagonal
        ? 'length(viewportf)'
        : 'viewportf.x';
  return /* wgsl */ `
fn projectHistorySample(s:HistorySample)->vec3f {
 let background=s.objectIdx==MISS_OBJECT;
 let p=(viewInvMatrix*vec4f(s.position,select(1.0,0.0,background))).xyz;
 let z=-p.z;if !(z>0.0){return vec3f(-1);}
 if !background&&(z<${camera.near}||z>${camera.far}){return vec3f(-1);}
 let point=p-vec3f(select(jitter/viewportf,vec2f(0),background),0);
 ${
   camera.projectionType === ProjectionType.Orthographic
     ? `if background{return vec3f(-1);}
 let uv=point.xy/f32(${camera.orthographicSize / 2});`
     : `let uv=point.xy/(z*tan(f32(${camera.fov / 2})));`
 }
 return vec3f(uv*${sensor}*0.5+viewportf*0.5,z);
}`;
};
