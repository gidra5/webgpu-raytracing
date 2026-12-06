import { viewBasisWGSL, type RescueViewLayout } from '../cacheViews';

/** View descriptors specialize the same cell/gather pipeline. Only projection
 * and geometry addressing differ; admission, quotas and lighting stay shared. */
export function cacheViewProjection(
  layout: RescueViewLayout,
  width: number,
  height: number,
  layers: number
) {
  const p = layout.planes,
    axes = layout.cache.views.map((v) => v.axes);
  const primaryAux = p.some((g) => g.view === 0);
  return /*wgsl*/ `
  ${viewBasisWGSL}
  const CACHE_VIEW_PLANES=${p.length + 1}u;
  const cachePlaneKinds=array<vec2u,${p.length + 1}>(vec2u(0),${p.map((g) => `vec2u(${g.view}u,${g.kind}u)`).join(',')});
  const cachePlaneGrids=array<vec4u,${p.length}>(${p.map((g) => `vec4u(${g.first}u,${g.width}u,${g.height}u,${g.layers}u)`).join(',')});
  const cachePlaneChains=array<u32,${p.length}>(${p.map((g) => `${g.chain}u`).join(',')});
  const cacheViewAxes=array<vec3u,6>(${axes.map((a, i) => (i === 0 ? `vec3u(${width}u,${height}u,${layout.depth}u)` : `vec3u(${a.u}u,${a.v}u,${a.w}u)`)).join(',')});
  fn cacheKind(plane:u32)->u32{return cachePlaneKinds[plane].y;}
  fn cachePlaneLayers(plane:u32)->u32{if plane==0u{return ${layers}u;}return cachePlaneGrids[plane-1u].w;}
  fn cachePlaneConfig(plane:u32,previous:bool)->RescueConfig{
    var c=rescueConfig;if previous{c=rescuePreviousConfig;}
    let view=cachePlaneKinds[plane].x;let a=c.bounds.x;let b=c.bounds.y;var scale=1.;
    if view>=2u&&view<4u{scale=a;c.bounds.x=1./a;c.bounds.y=b/a;}
    else if view>=4u{scale=b;c.bounds.x=a/b;c.bounds.y=1./b;}
    c.bounds.z*=scale;c.bounds.w*=scale;c.map.x*=scale;c.dims=vec4u(cacheViewAxes[view],cachePlaneLayers(plane));return c;
  }
  fn cacheLocal(p:vec3f,plane:u32,previous:bool)->vec3f{var inverse=viewInvMatrix;if previous{inverse=previousViewInvMatrix;}let q=(inverse*vec4f(p,1)).xyz;return cacheViewPoint(vec3f(q.xy,-q.z),cachePlaneKinds[plane].x);}
  fn cacheLocalNormal(n:vec3f,plane:u32)->vec3f{let q=(viewInvMatrix*vec4f(n,0)).xyz;return cacheViewPoint(vec3f(q.xy,-q.z),cachePlaneKinds[plane].x);}
  fn cacheWorld(p:vec3f,plane:u32)->vec3f{let q=cacheFromView(p,cachePlaneKinds[plane].x);return (viewMatrix*vec4f(q.xy,-q.z,1)).xyz;}
  fn cacheCoordinates(sample:HistorySample,plane:u32,previous:bool)->vec3f{
    let c=cachePlaneConfig(plane,previous);let q=cacheLocal(sample.position,plane,previous);let z=q.z;
    if !(z>=c.bounds.z&&z<=c.bounds.w){return vec3f(-1);}
    let kind=cacheKind(plane);if kind==0u{return vec3f((q.xy/(z*c.bounds.xy)*.5+.5)*vec2f(c.dims.xy),z);}
    let w=log((c.map.x+z)/(c.map.x+c.bounds.z))/c.map.y;
    let horizontal=select(q.y/c.bounds.y,q.x/c.bounds.x,kind<3u)/z;
    return vec3f((horizontal*.5+.5)*f32(select(c.dims.y,c.dims.x,kind<3u)),w*f32(c.dims.z),z);
  }
  fn cacheInfo(cell:u32)->vec4u{
    if cell<CACHE_PRIMARY_CELLS{let pixel=cell%(${width * height}u);return vec4u(0u,pixel%${width}u,pixel/${width}u,cell/${width * height}u);}
    let local=cell-CACHE_PRIMARY_CELLS;var low=0u;var high=${p.length}u;
    while low+1u<high{let mid=(low+high)/2u;if cachePlaneGrids[mid].x<=local{low=mid;}else{high=mid;}}
    let g=cachePlaneGrids[low];let q=local-g.x;return vec4u(low+1u,q%g.y,(q/g.y)%g.z,q/(g.y*g.z));
  }
  fn cacheCell(plane:u32,xy:vec2u,depth:u32)->u32{if plane==0u{return xy.x+xy.y*${width}u+depth*${width * height}u;}let g=cachePlaneGrids[plane-1u];return CACHE_PRIMARY_CELLS+g.x+xy.x+xy.y*g.y+depth*g.y*g.z;}
  fn cacheLayerChain(plane:u32,xy:vec2u)->u32{if plane==0u{return xy.x+xy.y*${width}u;}return cachePlaneChains[plane-1u]+xy.x+xy.y*cachePlaneGrids[plane-1u].y;}
  fn cacheInDomain(sample:HistorySample)->bool{
    let q=rescueLocal(sample.position);let view=cacheViewOwner(q,rescueConfig.bounds.xy);
    for(var plane=0u;plane<CACHE_VIEW_PLANES;plane++){if cachePlaneKinds[plane].x!=view{continue;}let c=cachePlaneConfig(plane,false);let local=cacheLocal(sample.position,plane,false);return local.z>=c.bounds.z&&local.z<=c.bounds.w&&all(abs(local.xy/local.z)<=c.bounds.xy);}
    return false;
  }
  fn cacheCore(sample:HistorySample,cell:u32)->bool{
    let info=cacheInfo(cell);var q=cacheCoordinates(sample,info.x,false);if info.x==0u{q=projectHistorySample(sample);}
    return all(q.xy>=vec2f(info.yz))&&all(q.xy<vec2f(info.yz)+1.);
  }
  fn cachePackedCell(cell:u32)->vec4u{let info=cacheInfo(cell);let c=cachePlaneConfig(info.x,false);let kind=cacheKind(info.x);var xy=info.yz;if kind>0u{xy.y+=c.dims.y+(kind-1u)*c.dims.z;}return cachePackedView(cachePlaneKinds[info.x].x,vec2i(xy),info.w);}
  fn cacheIdentity(cell:u32)->vec2u{let info=cacheInfo(cell);if info.x==0u{return textureLoad(primaryIdentityMaps,vec2i(info.yz),i32(info.w),0).xy;}${primaryAux ? `if cachePlaneKinds[info.x].x==0u{return textureLoad(layerIdentityMaps,vec2i(info.yz),i32((cacheKind(info.x)-1u)*${layers}u+info.w),0).xy;}` : ''}return cachePackedCell(cell).yz;}
  fn cacheGeometry(cell:u32)->vec4f{
    let info=cacheInfo(cell);if info.x==0u{return textureLoad(primaryGeometryMaps,vec2i(info.yz),i32(info.w),0);}${primaryAux ? `if cachePlaneKinds[info.x].x==0u{return textureLoad(layerGeometryMaps,vec2i(info.yz),i32((cacheKind(info.x)-1u)*${layers}u+info.w),0);}` : ''}
    let packed=cachePackedCell(cell);if packed.z==MISS_OBJECT{return vec4f(0);}
    return vec4f(worldNormalForGeometry(Geometry(vec3f(0),1.,packed.y,packed.z)),bitcast<f32>(packed.x));
  }
  fn cacheEquation(cell:u32)->vec4f{let info=cacheInfo(cell);let g=cacheGeometry(cell);if dot(g.xyz,g.xyz)==0.{return vec4f(0);}let id=cacheIdentity(cell);let n=cacheLocalNormal(g.xyz,info.x);let point=cacheLocal((models[id.y].world*vec4f(faces[id.x].p0,1)).xyz,info.x,false);return vec4f(n,dot(n,point));}
  fn cacheComputeDepthInterval(cell:u32)->vec3f{
    let info=cacheInfo(cell);let kind=cacheKind(info.x);let c=cachePlaneConfig(info.x,false);let equation=cacheEquation(cell);if dot(equation.xyz,equation.xyz)==0.{return vec3f(0);}
    var range=footprintInterval(kind,info.yz,CACHE_FOOTPRINT,equation,c.bounds,c.map.xy,c.dims.xyz);if range.z==0.{return range;}
    let center=footprintPoint(kind,vec2f(info.yz)+.5,equation,c.bounds,c.map.xy,c.dims.xyz);let depth=footprintDepth(kind,center.xyz);let epsilon=max(c.map.z*select(1./center.z,1.,kind==0u),2e-6*max(1.,abs(depth)));range.x-=epsilon;range.y+=epsilon;return range;
  }
  fn cacheDepthInterval(cell:u32)->vec3f{let r=rescueInput.intervals[cell];return vec3f(r,select(0.,1.,r.x<=r.y));}
  fn cacheContains(sample:HistorySample,cell:u32)->bool{
    if sample.objectIdx==MISS_OBJECT{return false;}let info=cacheInfo(cell);let view=cachePlaneKinds[info.x].x;
    if cacheViewOwner(rescueLocal(sample.position),rescueConfig.bounds.xy)!=view{return false;}
    let q=cacheCoordinates(sample,info.x,false);if q.z<=0.||!all(abs(q)<vec3f(3.402823e38)){return false;}
    let c=cachePlaneConfig(info.x,false);let local=cacheLocal(sample.position,info.x,false);if any(abs(local.xy/local.z)>c.bounds.xy){return false;}
    let kind=cacheKind(info.x);if kind>0u{let positive=select(local.x>=0.,local.y>=0.,kind<3u);if positive!=(kind%2u==1u){return false;}}
    let delta=q.xy-(vec2f(info.yz)+.5);if any(delta<vec2f(-CACHE_FOOTPRINT*.5))||any(delta>=vec2f(CACHE_FOOTPRINT*.5)){return false;}
    let r=cacheDepthInterval(cell);let depth=footprintDepth(kind,local);return r.z!=0.&&depth>=r.x&&depth<r.y;
  }
  fn cacheAnchorSample(a:CacheAnchor)->HistorySample{var s:HistorySample;s.position=bitcast<vec3f>(a.point.xyz);s.objectIdx=select(MISS_OBJECT,0u,a.point.w==1u);return s;}
  fn cacheAnchorFor(cell:u32)->CacheAnchor{
    let info=cacheInfo(cell);if info.x==0u{let s=primaryRasterSurface(info.yz,info.w);return CacheAnchor(vec4u(bitcast<vec3u>(s.position),select(1u,2u,s.object==MISS_OBJECT)),vec4f(s.normal,0));}
    let g=cacheGeometry(cell);if dot(g.xyz,g.xyz)==0.{return CacheAnchor(vec4u(0),vec4f(0));}
    let c=cachePlaneConfig(info.x,false);let point=footprintPoint(cacheKind(info.x),vec2f(info.yz)+.5,cacheEquation(cell),c.bounds,c.map.xy,c.dims.xyz);
    if point.w==0.{return CacheAnchor(vec4u(0),vec4f(0));}return CacheAnchor(vec4u(bitcast<vec3u>(cacheWorld(point.xyz,info.x)),1u),vec4f(g.xyz,0));
  }
`;
}

export const cacheViewBounds = /*wgsl*/ `
  fn cacheClippedFootprintBounds(n:vec3f,d:f32,plane:u32,current:bool)->vec4i{
    cacheBoundsMinimum=vec2f(3.402823e38);cacheBoundsMaximum=vec2f(-3.402823e38);
    // Presentation queries only current forward-view planes. Every accepted
    // candidate is already inside their common near/far range.
    for(var k=0u;k<12u;k++){
      let p=cameraFootprintCandidate(cacheDisplayPixel,vec4f(n,d),rescueConfig.bounds,viewport,k);
      if p.w!=0.{cacheBoundsProject(cacheWorld(p.xyz,0u),plane,current);}
    }
    if any(cacheBoundsMinimum>cacheBoundsMaximum){return vec4i(1,1,0,0);}
    return vec4i(vec2i(floor(cacheBoundsMinimum-.5-CACHE_FOOTPRINT*.5)),vec2i(floor(cacheBoundsMaximum-.5+CACHE_FOOTPRINT*.5))+1);
  }
  fn cacheBoundsProject(world:vec3f,plane:u32,current:bool){
    let c=cachePlaneConfig(plane,!current);let p=cacheLocal(world,plane,!current);if p.z<c.bounds.z*(1.-1e-5){return;}let z=max(p.z,c.bounds.z);let kind=cacheKind(plane);
    var xy=(p.xy/(z*c.bounds.xy)*.5+.5)*vec2f(c.dims.xy);
    if kind>0u{let u=select(p.y/c.bounds.y,p.x/c.bounds.x,kind<3u)/z;xy=vec2f((u*.5+.5)*f32(select(c.dims.y,c.dims.x,kind<3u)),log((c.map.x+z)/(c.map.x+c.bounds.z))/c.map.y*f32(c.dims.z));}
    if all(abs(xy)<vec2f(3.402823e38)){cacheBoundsMinimum=min(cacheBoundsMinimum,xy);cacheBoundsMaximum=max(cacheBoundsMaximum,xy);}
  }
  fn cacheVolumeBounds(cell:u32,plane:u32,current:bool)->vec4i{
    let info=cacheInfo(cell);let range=cacheDepthInterval(cell);if range.z==0.{return vec4i(1,1,0,0);}
    let c=cachePlaneConfig(info.x,false);let queryConfig=cachePlaneConfig(plane,!current);let kind=cacheKind(info.x);let size=vec2f(footprintSize(kind,c.dims.xyz));
    let lo=max(vec2f(0),vec2f(info.yz)+.5-CACHE_FOOTPRINT*.5);let hi=min(size,vec2f(info.yz)+.5+CACHE_FOOTPRINT*.5);
    var vertices:array<vec3f,8>;var depths:array<f32,8>;cacheBoundsMinimum=vec2f(3.402823e38);cacheBoundsMaximum=vec2f(-3.402823e38);
    for(var corner=0u;corner<8u;corner++){
      let uv=vec2f(select(lo.x,hi.x,(corner&1u)!=0u),select(lo.y,hi.y,(corner&2u)!=0u));let depth=select(range.x,range.y,(corner&4u)!=0u);var p:vec3f;
      if kind==0u{p=vec3f((uv/size*2.-1.)*c.bounds.xy,1)*depth;}else{let z=(c.map.x+c.bounds.z)*exp(uv.y/size.y*c.map.y)-c.map.x;let u=(uv.x/size.x*2.-1.)*select(c.bounds.y,c.bounds.x,kind<3u);let outward=select(-depth,depth,kind%2u==1u);p=select(vec3f(outward*z,u*z,z),vec3f(u*z,outward*z,z),kind<3u);}
      let world=cacheWorld(p,info.x);vertices[corner]=world;depths[corner]=cacheLocal(world,plane,!current).z;cacheBoundsProject(world,plane,current);
    }
    for(var corner=0u;corner<8u;corner++){for(var axis=1u;axis<=4u;axis*=2u){if (corner&axis)!=0u{continue;}let other=corner|axis;let a=depths[corner]-queryConfig.bounds.z;let b=depths[other]-queryConfig.bounds.z;if a*b<0.{cacheBoundsProject(mix(vertices[corner],vertices[other],a/(a-b)),plane,current);}}}
    if any(cacheBoundsMinimum>cacheBoundsMaximum){return vec4i(1,1,0,0);}return vec4i(vec2i(floor(cacheBoundsMinimum-.5-CACHE_FOOTPRINT*.5))+1,vec2i(floor(cacheBoundsMaximum-.5+CACHE_FOOTPRINT*.5)));
  }
  fn cacheFootprintBounds(anchor:HistorySample,normal:vec3f,plane:u32,current:bool)->vec4i{
    if !cacheDisplay{return cacheVolumeBounds(cacheDestination,plane,current);}
    let queryConfig=cachePlaneConfig(plane,!current);let kind=cacheKind(plane);let size=footprintSize(kind,queryConfig.dims.xyz);
    if anchor.objectIdx==MISS_OBJECT{return vec4i(1,1,0,0);}
    let n=cacheLocalNormal(normal,0u);let p=rescueLocal(anchor.position);let d=dot(n,p);
    cacheBoundsMinimum=vec2f(3.402823e38);cacheBoundsMaximum=vec2f(-3.402823e38);
    var vertices:array<vec3f,4>;var depths:array<f32,4>;
    for(var k=0u;k<4u;k++){
      let uv=vec2f(cacheDisplayPixel)+vec2f(f32(k&1u),f32((k>>1u)&1u));let ray=vec3f((uv/viewportf*2.-1.)*rescueConfig.bounds.xy,1);let divisor=dot(n,ray);
      if abs(divisor)<1e-12||d/divisor<rescueConfig.bounds.z||d/divisor>rescueConfig.bounds.w{return cacheClippedFootprintBounds(n,d,plane,current);}
      let world=cacheWorld(ray*(d/divisor),0u);vertices[k]=world;depths[k]=cacheLocal(world,plane,!current).z;cacheBoundsProject(world,plane,current);
    }
    for(var k=0u;k<4u;k++){for(var axis=1u;axis<=2u;axis*=2u){if (k&axis)!=0u{continue;}let other=k|axis;let a=depths[k]-queryConfig.bounds.z;let b=depths[other]-queryConfig.bounds.z;if a*b<0.{cacheBoundsProject(mix(vertices[k],vertices[other],a/(a-b)),plane,current);}}}
    if any(cacheBoundsMinimum>cacheBoundsMaximum){return vec4i(1,1,0,0);}return vec4i(vec2i(floor(cacheBoundsMinimum-.5-CACHE_FOOTPRINT*.5)),vec2i(floor(cacheBoundsMaximum-.5+CACHE_FOOTPRINT*.5))+1);
  }
`;
