import {
  FovOrientation,
  ProjectionType,
  type RendererSettings,
} from '../store';

/** Project each retained position with native WGSL vectors and matrices. */
export default (settings: RendererSettings) => {
  const camera = settings.camera;
  const sensor =
    camera.fovOrientation === FovOrientation.Vertical
      ? 'viewportf.y'
      : camera.fovOrientation === FovOrientation.Diagonal
        ? 'length(viewportf)'
        : 'viewportf.x';
  return /* wgsl */ `
  fn projectHistorySampleInView(s:HistorySample,inverseView:mat4x4f)->vec3f {
    let background=s.objectIdx==MISS_OBJECT;
    let cameraPoint=(inverseView*vec4f(s.position,select(1.0,0.0,background))).xyz;
    let z=-cameraPoint.z;
    ${
      camera.projectionType === ProjectionType.Fisheye &&
      camera.circleOfConfusion === 0
        ? 'if length(cameraPoint)<=1e-20{return vec3f(-1);}'
        : 'if !(z>0.0){return vec3f(-1);}'
    }
    let lens=${camera.circleOfConfusion > 0 ? `s.lens*${camera.circleOfConfusion}` : 'vec2f(0)'};
    let distance=${
      camera.projectionType === ProjectionType.Orthographic
        ? `abs(z)*sqrt(1.0+dot(lens,lens)/f32(${camera.focusDistance ** 2}))`
        : 'length(cameraPoint-vec3f(lens,0))'
    };
    if !background&&(distance<${camera.near}||distance>${camera.far}){return vec3f(-1);}
    let shift=select(jitter/viewportf,vec2f(0),background);
    var local=cameraPoint-vec3f(shift,0);
    let depth=${camera.projectionType === ProjectionType.Fisheye ? 'length(local)' : 'z'};
    var uv:vec2f;
    ${
      camera.projectionType === ProjectionType.Orthographic
        ? `
    if background{return vec3f(-1);}
    uv=(local.xy-lens*(1.0+local.z/${camera.focusDistance}))/f32(${camera.orthographicSize / 2});
    `
        : `
    ${camera.circleOfConfusion > 0 ? `local=vec3f(lens,0)+(local-select(vec3f(lens,0),vec3f(0),background))*(-${camera.focusDistance}/local.z);` : ''}
    ${
      camera.projectionType === ProjectionType.Fisheye
        ? `
    let direction=normalize(local);
    uv=vec2f(asin(clamp(direction.x,-1.0,1.0)),atan2(direction.y,-direction.z))/f32(${camera.fov / 2});
    `
        : camera.projectionType === ProjectionType.Panini
          ? `
    let horizontal=max(length(local.xz),1e-20);
    let x=local.x/horizontal;let y=local.y/horizontal;let forward=-local.z/horizontal;
    let d=f32(${camera.paniniDistance});
    let scale=f32(${camera.fov / 2})*atan2(sin(f32(${camera.fov / 2})),cos(f32(${camera.fov / 2}))+d);
    uv=vec2f(atan2(x,forward+d),atan(y/(forward+d*f32(${1 - camera.verticalCompression}))))/max(scale,1e-20);
    `
          : `uv=local.xy/(-local.z*tan(f32(${camera.fov / 2})));`
    }
    `
    }
    return vec3f(uv*${sensor}*0.5+viewportf*0.5,depth);
  }
  fn projectHistorySample(s:HistorySample)->vec3f {
    return projectHistorySampleInView(s,viewInvMatrix);
  }
`;
};
