import {
  FovOrientation,
  ProjectionType,
  type RendererSettings,
} from '../store';

/** Forward-project retained positions without sampling/interpolating geometry. */
export default (settings: RendererSettings) => /* wgsl */ `
  fn projectHistorySample(s:HistorySample)->vec3f {
    let background=s.objectIdx==MISS_OBJECT;
    let point=vec4f(s.position,select(1.0,0.0,background));
    var cameraPoint:F64_4;
    if ${settings.reprojection.doubleAccuracy} {
      cameraPoint=matmul_4x4(F64_4x4(viewInvMatrix,viewInvMatrixLo),split_4(point));
    } else {cameraPoint=F64_4(viewInvMatrix*point,vec4f(0));}
    let z=-(cameraPoint.hi.z+cameraPoint.lo.z);
    if !(z>0.0) {return vec3f(-1,-1,-1);}
    if !background && (z<${settings.camera.near} || z>${settings.camera.far}) {return vec3f(-1,-1,-1);}
    let shift=select(jitter/viewportf,vec2f(0),background);
    let p=sub_3(F64_3(cameraPoint.hi.xyz,cameraPoint.lo.xyz),split_3(vec3f(shift,0)));
    ${
      settings.camera.projectionType === ProjectionType.Orthographic
        ? `
      if background {return vec3f(-1,-1,-1);}
      let sensor=${settings.camera.fovOrientation === FovOrientation.Vertical ? 'viewportf.y' : settings.camera.fovOrientation === FovOrientation.Diagonal ? 'length(viewportf)' : 'viewportf.x'};
      let xy=(p.hi.xy+p.lo.xy)/${settings.camera.orthographicSize / 2}*sensor*0.5+viewportf*0.5;
      return vec3f(xy,z);`
        : `
      let projected=matmul_3x4(F64_3x4(reprojectionFrustrum,reprojectionFrustrumLo),p);
      let pixel=merge_2(div_2(F64_2(projected.hi.xy,projected.lo.xy),F64_2(projected.hi.zw,projected.lo.zw)));
      return vec3f(pixel,z);`
    }
  }
`;
