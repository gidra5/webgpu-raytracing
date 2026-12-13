/** Adapter to the current multiview cell/triangle geometry. Lighting records,
 * ownership and radiance occupancy never participate in boundary extraction. */
export const visibilityGeometryWGSL = (
  native = true,
  raster = false
) => /*wgsl*/ `
fn vdKind(plane:u32)->u32{return ${native ? 'cacheKind(plane)' : 'plane'};}
fn vdPlaneConfig(plane:u32)->RescueConfig{return ${native ? 'cachePlaneConfig(plane,false)' : 'rescueConfig'};}
fn vdLocal(p:vec3f,plane:u32)->vec3f{return ${native ? 'cacheLocal(p,plane,false)' : 'rescueLocal(p)'};}
fn vdWorld(p:vec3f,plane:u32)->vec3f{return ${native ? 'cacheWorld(p,plane)' : '(viewMatrix*vec4f(p.xy,-p.z,1)).xyz'};}
fn vdSurface(cell:u32)->VDSurface{
 var s:VDSurface;let id=cacheIdentity(cell);s.face=id.x;s.object=id.y;if id.y==MISS_OBJECT{return s;}
 let anchor=cacheAnchorFor(cell);if anchor.point.w!=1u{return s;}
 s.position=bitcast<vec3f>(anchor.point.xyz);s.normal=worldNormalForGeometry(Geometry(s.position,1.,id.x,id.y));s.valid=1u;
 s.cutout=u32(materials[faces[id.x].materialIdx].alphaCutoff>=0.);return s;
}
fn vdTriangle(face:u32,object:u32,k:u32)->vec3f{return (models[object].world*vec4f(faceVertex(faces[face],k),1)).xyz;}
fn vdPoint(cell:u32,uv:vec2f)->vec4f{
 let info=cacheInfo(cell);let g=cacheGeometry(cell);if dot(g.xyz,g.xyz)==0.{return vec4f(0);}
 var c=vdPlaneConfig(info.x);c.dims=vec4u(cacheLayerDims(info.x,info.w,c.dims.xyz),c.dims.w);
 let p=footprintPoint(vdKind(info.x),uv,cacheEquation(cell),c.bounds,c.map.xy,c.dims.xyz);
 if p.w==0.||!all(abs(p.xyz)<vec3f(3.402823e38))||p.z<c.bounds.z||p.z>c.bounds.w{return vec4f(0);}
 return vec4f(vdWorld(p.xyz,info.x),1.);
}
fn vdProject(cell:u32,world:vec3f)->vec3f{
 let info=cacheInfo(cell);var sample:HistorySample;sample.position=world;sample.objectIdx=0u;let q=cacheCoordinates(sample,info.x,false);
 return vec3f(cacheLayerXY(q.xy,info.x,info.w),q.z);
}
fn vdDepth(cell:u32,world:vec3f)->f32{let info=cacheInfo(cell);return footprintDepth(vdKind(info.x),vdLocal(world,info.x));}
fn vdHit(cell:u32,a:vec3f,d:vec3f,limit:f32)->bool{
 let id=cacheIdentity(cell);if id.y==MISS_OBJECT{return false;}let model=models[id.y];
 let ray=Ray((model.inverseWorld*vec4f(a,1)).xyz,(model.inverseWorld*vec4f(d,0)).xyz);
 let hit=rayIntersectGeometry(ray,faces[id.x],Interval(.00001,limit));if !hit.hit{return false;}
 let info=cacheInfo(cell);let q=vdProject(cell,a+d*hit.barycentric.x);
 return q.z>0.&&all(q.xy>=vec2f(info.yz))&&all(q.xy<vec2f(info.yz)+1.);
}
fn vdExact(a:vec3f,d:vec3f,limit:f32)->bool{return sceneAnyHit(Ray(a,d),limit);}
${
  raster
    ? `
fn vlRasterWord(plane:u32,xy:vec2u,layer:u32,word:u32)->vec4f{
 let info=vec4u(plane,xy,layer);var p=cacheRasterPixel(info);let kind=vdKind(plane);
 ${native ? 'let view=cachePlaneKinds[plane].x;if view!=0u{let c=cachePlaneConfig(plane,false);if kind>0u{p.y+=c.dims.y+(kind-1u)*c.dims.z;}return vrView(view,p,layer,word);}' : ''}
 return vrForward(kind,p,layer,word);
}
fn vlRasterModel(q:VDQuery)->VLLocal{
 let packed=bitcast<u32>(q.normalB.w);let plane=packed&65535u;let layer=packed>>16u;let p=bitcast<u32>(q.normalA.w);let xy=vec2u(p&65535u,p>>16u);
 let a=vlRasterWord(plane,xy,layer,0u);let b=vlRasterWord(plane,xy,layer,1u);let equation=vlRasterWord(plane,xy,layer,2u);let center=vlRasterWord(plane,xy,layer,3u);
 var m:VLLocal;let status=u32(abs(a.w));let state=select(status,3u,status==4u);
 m.edge.a=vec4f(a.xyz,1);m.edge.b=vec4f(b.xyz,1);var inside=vec3f(0);let tangent=b.xyz-a.xyz;if dot(tangent,tangent)>1e-20{inside=normalize(cross(equation.xyz,tangent))*sign(a.w);}
 m.edge.inside=vec4f(inside,select(0.,1.,status==4u));m.edge.identity=vec4u(bitcast<u32>(q.b.w),0xffffffffu,0xffffffffu,state);
 m.plane=equation;m.center=vec4f(center.xyz,b.w);m.bounds=VDBounds(vec4f(center.xyz-vec3f(center.w),0),vec4f(center.xyz+vec3f(center.w),0));return m;
}
`
    : ''
}
`;
