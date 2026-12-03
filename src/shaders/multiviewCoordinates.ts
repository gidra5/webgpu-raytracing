/** Shared native-f32 cache coordinate mathematics. */
export default /* wgsl */ `  fn mvView(p:vec3f,id:u32)->vec3f{
    switch id{case 0u:{return p;}case 1u:{return vec3f(-p.x,p.y,-p.z);}case 2u:{return vec3f(-p.z,p.y,p.x);}case 3u:{return vec3f(p.z,p.y,-p.x);}case 4u:{return vec3f(p.x,-p.z,p.y);}default:{return vec3f(p.x,p.z,-p.y);}}
  }
  fn mvFromView(p:vec3f,id:u32)->vec3f{
    switch id{case 0u:{return p;}case 1u:{return vec3f(-p.x,p.y,-p.z);}case 2u:{return vec3f(p.z,p.y,-p.x);}case 3u:{return vec3f(-p.z,p.y,p.x);}case 4u:{return vec3f(p.x,p.z,-p.y);}default:{return vec3f(p.x,-p.z,p.y);}}
  }
  fn mvCamera(p:vec3f,w:f32)->vec3f{let q=(viewInvMatrix*vec4f(p,w)).xyz;return vec3f(q.xy,-q.z);}
  fn mvWorld(p:vec3f,view:u32,w:f32)->vec3f{let q=mvFromView(p,view);return (viewMatrix*vec4f(q.xy,-q.z,w)).xyz;}
  fn mvViewOwner(p:vec3f)->u32{
    let cfg=bitcast<vec4f>(mvParameters.c[11]);let q=abs(p)/vec3f(cfg.xy,1);
    if q.z>=q.x&&q.z>=q.y{return select(1u,0u,p.z>=0.0);}if q.x>=q.y{return select(3u,2u,p.x>=0.0);}return select(5u,4u,p.y>=0.0);
  }
  fn mvExpm1(x:f32)->f32{if abs(x)<0.001{return x*(1.0+x*(0.5+x*(1.0/6.0+x/24.0)));}return exp(x)-1.0;}
  fn mvLog1p(x:f32)->f32{if abs(x)<0.001{return x*(1.0+x*(-0.5+x*(1.0/3.0-x/4.0)));}return log(1.0+x);}
  fn mvDepth(z:f32,id:u32)->f32{let a=mvParameters.views[id*4u];let b=mvParameters.views[id*4u+1u];return mvLog1p((z-a.z)/(b.x+a.z))/b.y;}
  fn mvDepthInverse(w:f32,id:u32)->f32{let a=mvParameters.views[id*4u];let b=mvParameters.views[id*4u+1u];return a.z+(b.x+a.z)*mvExpm1(w*b.y);}
  fn mvPlaneCoordinates(p:vec3f,view:u32,plane:u32)->vec3f{
    let q=vec3f(p.xy/p.z,mvDepth(p.z,view));if plane==0u{return q;}
    if plane<3u{return vec3f(q.x,q.z,q.y*select(-1.0,1.0,plane==1u));}return vec3f(q.y,q.z,q.x*select(-1.0,1.0,plane==3u));
  }
  fn mvCell(q:vec3f,d:vec4u,e:vec4u)->vec2i{
    let bounds=mvParameters.views[d.x*4u];let half=select(bounds.y,bounds.x,d.y<3u);
    let uv=vec2f(q.x/half*0.5+0.5,select(q.y,q.y/bounds.y*0.5+0.5,d.y==0u));let size=vec2f(f32(d.w),f32(e.x));
    if any(uv<vec2f(-1e-6))||any(uv>vec2f(1.000001)){return vec2i(-1);}
    return vec2i(clamp(floor(uv*size),vec2f(0),size-1.0));
  }
`;
