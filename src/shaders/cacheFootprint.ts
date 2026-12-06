/** Geometry of one cell in (x/z, y/z, log-depth) coordinates. Depth is z
 * for XY, signed y/z for XZ, and signed x/z for YZ. All planes use the same
 * triangle-plane evaluation; no triangle identity is needed for admission. */
export const cacheFootprintWGSL = /*wgsl*/ `
  fn cameraFootprintRay(pixel:vec2u,bounds:vec4f,dims:vec2u,corner:u32)->vec3f{
    return vec3f(((vec2f(pixel)+vec2f(f32(corner&1u),f32((corner>>1u)&1u)))/vec2f(dims)*2.-1.)*bounds.xy,1);
  }
  // Vertices of the finite tangent-plane patch: four pixel corners and the
  // intersections of four angular edges with the near/far depth limits.
  // Fixed candidates avoid mutable polygon arrays in the production kernel.
  fn cameraFootprintCandidate(pixel:vec2u,equation:vec4f,bounds:vec4f,dims:vec2u,index:u32)->vec4f{
    if abs(equation.w)<1e-20{return vec4f(0);}
    if index<4u{
      let ray=cameraFootprintRay(pixel,bounds,dims,index);let divisor=dot(equation.xyz,ray);
      if abs(divisor)<1e-20{return vec4f(0);}let z=equation.w/divisor;
      return vec4f(ray*z,select(0.,1.,z>=bounds.z&&z<=bounds.w));
    }
    let edge=(index-4u)/2u;let corner=edge^(edge>>1u);let next=(edge+1u)%4u;let other=next^(next>>1u);
    let a=cameraFootprintRay(pixel,bounds,dims,corner);let b=cameraFootprintRay(pixel,bounds,dims,other);
    let da=dot(equation.xyz,a);let db=dot(equation.xyz,b);if abs(db-da)<1e-20{return vec4f(0);}
    let z=select(bounds.z,bounds.w,(index&1u)!=0u);let t=(equation.w/z-da)/(db-da);
    return vec4f(mix(a,b,clamp(t,0.,1.))*z,select(0.,1.,t>=0.&&t<=1.));
  }
  struct CameraFootprintPatch{points:array<vec3f,12>,count:u32}
  fn cameraFootprintPatch(pixel:vec2u,equation:vec4f,bounds:vec4f,dims:vec2u)->CameraFootprintPatch{
    var result:CameraFootprintPatch;
    for(var k=0u;k<12u;k++){let p=cameraFootprintCandidate(pixel,equation,bounds,dims,k);if p.w!=0.{result.points[result.count]=p.xyz;result.count++;}}
    return result;
  }
  fn footprintSize(plane:u32,dims:vec3u)->vec2u{
    return select(vec2u(select(dims.y,dims.x,plane<3u),dims.z),dims.xy,plane==0u);
  }
  fn footprintPoint(plane:u32,uv:vec2f,equation:vec4f,bounds:vec4f,map:vec2f,dims:vec3u)->vec4f{
    let size=footprintSize(plane,dims);
    if plane==0u{
      let angular=(uv/vec2f(size)*2.-1.)*bounds.xy;let ray=vec3f(angular,1.);
      let divisor=dot(equation.xyz,ray);if abs(divisor)<1e-12{return vec4f(0);}
      let z=equation.w/divisor;return vec4f(ray*z,select(0.,1.,z>0.));
    }
    let z=(map.x+bounds.z)*exp(uv.y/f32(size.y)*map.y)-map.x;
    let u=(uv.x/f32(size.x)*2.-1.)*select(bounds.y,bounds.x,plane<3u);
    if plane<3u{
      if abs(equation.y)<1e-12{return vec4f(0);}
      return vec4f(u*z,(equation.w-z*(equation.x*u+equation.z))/equation.y,z,1.);
    }
    if abs(equation.x)<1e-12{return vec4f(0);}
    return vec4f((equation.w-z*(equation.y*u+equation.z))/equation.x,u*z,z,1.);
  }
  fn footprintDepth(plane:u32,p:vec3f)->f32{
    if plane==0u{return p.z;}
    return select(-1.,1.,plane%2u==1u)*select(p.x,p.y,plane<3u)/p.z;
  }
  fn footprintInterval(plane:u32,xy:vec2u,width:f32,equation:vec4f,bounds:vec4f,map:vec2f,dims:vec3u)->vec3f{
    let size=vec2f(footprintSize(plane,dims));
    let low=max(vec2f(0),vec2f(xy)+.5-width*.5);let high=min(size,vec2f(xy)+.5+width*.5);
    var minimum=3.402823e38;var maximum=-3.402823e38;
    var divisorSign=0.;
    for(var corner=0u;corner<4u;corner++){
      let uv=vec2f(select(low.x,high.x,(corner&1u)!=0u),select(low.y,high.y,(corner&2u)!=0u));
      if plane==0u{
        let divisor=dot(equation.xyz,vec3f((uv/size*2.-1.)*bounds.xy,1));
        if corner==0u{divisorSign=divisor;}
        if divisor*divisorSign<=0.{return vec3f(0);}
      }
      let point=footprintPoint(plane,uv,equation,bounds,map,dims);
      if point.w==0.||!all(abs(point.xyz)<vec3f(3.402823e38)){return vec3f(0);}
      let depth=footprintDepth(plane,point.xyz);minimum=min(minimum,depth);maximum=max(maximum,depth);
    }
    let limit=select(select(bounds.x,bounds.y,plane<3u),bounds.w,plane==0u);
    minimum=max(minimum,select(0.,bounds.z,plane==0u));maximum=min(maximum,limit);
    return vec3f(minimum,maximum,select(0.,1.,minimum<=maximum));
  }
`;
