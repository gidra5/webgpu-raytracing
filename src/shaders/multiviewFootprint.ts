/** Actual triangle/cell clipping in positive-forward view coordinates. This
 * shares the coordinate functions with the cache. No square-pixel or universal
 * depth-span approximation is used. Return (near,far,valid).
 */
export default /*wgsl*/ `
  fn mvTriangleInterval(triangle:array<vec3f,3>,view:u32,plane:u32,size:vec2u,cell:vec2u)->vec3f {
    let bounds=mvParameters.views[view*4u];
    let half=select(bounds.y,bounds.x,plane<3u);
    let u0=(2.0*f32(cell.x)/f32(size.x)-1.0)*half;
    let u1=(2.0*f32(cell.x+1u)/f32(size.x)-1.0)*half;
    var clips:array<vec4f,12>;
    clips[0]=vec4f(0,0,1,-bounds.z);clips[1]=vec4f(0,0,-1,bounds.w);
    clips[2]=vec4f(1,0,bounds.x,0);clips[3]=vec4f(-1,0,bounds.x,0);
    clips[4]=vec4f(0,1,bounds.y,0);clips[5]=vec4f(0,-1,bounds.y,0);
    if plane<3u{clips[6]=vec4f(1,0,-u0,0);clips[7]=vec4f(-1,0,u1,0);}
    else{clips[6]=vec4f(0,1,-u0,0);clips[7]=vec4f(0,-1,u1,0);}
    var boundaries=10u;
    if plane==0u {
      let v0=(2.0*f32(cell.y)/f32(size.y)-1.0)*bounds.y;
      let v1=(2.0*f32(cell.y+1u)/f32(size.y)-1.0)*bounds.y;
      clips[8]=vec4f(0,1,-v0,0);clips[9]=vec4f(0,-1,v1,0);
    }else{
      clips[8]=vec4f(0,0,1,-mvDepthInverse(f32(cell.y)/f32(size.y),view));
      clips[9]=vec4f(0,0,-1,mvDepthInverse(f32(cell.y+1u)/f32(size.y),view));
      let sign=select(-1.0,1.0,plane==1u||plane==3u);
      clips[10]=select(vec4f(sign,0,0,0),vec4f(0,sign,0,0),plane<3u);boundaries=11u;
    }
    var polygon:array<vec3f,16>;var output:array<vec3f,16>;var count=3u;
    polygon[0]=triangle[0];polygon[1]=triangle[1];polygon[2]=triangle[2];
    for(var boundary=0u;boundary<boundaries;boundary++){
      var nextCount=0u;
      for(var i=0u;i<count;i++){
        let a=polygon[i];let b=polygon[(i+1u)%count];
        let da=dot(vec4f(a,1),clips[boundary]);let db=dot(vec4f(b,1),clips[boundary]);
        if da>=0.0{output[nextCount]=a;nextCount++;}
        if (da<0.0&&db>0.0)||(da>0.0&&db<0.0){output[nextCount]=a+(b-a)*(da/(da-db));nextCount++;}
      }
      if nextCount==0u{return vec3f(0);}polygon=output;count=nextCount;
    }
    var minimum=3.402823e38;var maximum=-3.402823e38;
    for(var i=0u;i<count;i++){
      let depth=mvPlaneCoordinates(polygon[i],view,plane).z;
      if !(abs(depth)<3.402823e38){return vec3f(0);}
      minimum=min(minimum,depth);maximum=max(maximum,depth);
    }
    let upper=select(select(bounds.x,bounds.y,plane<3u),1.0,plane==0u);
    let padding=2e-7*max(1e-4,max(abs(minimum),abs(maximum)));
    return vec3f(max(0.0,minimum-padding),min(upper,maximum+padding),1);
  }
`;
