export type MipBuild = {
  /** Emit the leaf equations as part of the first reduction. */
  fused?: boolean;
  /** Derive equations on demand instead of retaining a leaf buffer. */
  direct?: boolean;
  /** Address an 8x8 tile per workgroup, without grid binary search. */
  addressed?: boolean;
  /** Share a 16x16 block of equations plus one row and column of neighbors. */
  shared?: boolean;
  /** Pack outward-rounded gradient intervals into two half pairs. */
  packed?: boolean;
  /** Reduce three levels per dispatch. All levels stay queryable. */
  multi?: boolean;
  /** Permit a seam across instances only when both height tests pass. */
  geometricSeams?: boolean;
  /** Forward front conservative raster supplement, absolute or relative inverse depth. */
  conservative?: 'depth' | 'relative' | 'clipped';
  /** Collect whole-footprint triangle lists before building the hierarchy. */
  footprints?: boolean;
  /** Diagnostic list capacity per largest-plane cell, pooled in stripes. */
  listCapacity?: number;
  source?: 'triangle' | 'depth' | 'compact';
};

export function mipProgram(b: MipBuild) {
  if (b.footprints && (b.source || b.direct || b.conservative))
    throw Error(
      'Footprint resolution needs its own full-precision leaf storage.'
    );
  const listCapacity = b.footprints ? (b.listCapacity ?? 8) : 0;
  if (
    b.footprints &&
    (!Number.isInteger(listCapacity) || listCapacity < 1 || listCapacity > 256)
  )
    throw Error('Select 1 to 256 pooled fragments per cell.');
  return {
    footprints: !!b.footprints,
    listCapacity,
    source: b.source,
    conservative: b.conservative,
    geometricSeams: !!b.geometricSeams,
    fused: !b.footprints && !!(b.source || b.fused || b.direct),
    direct: b.source ? b.source !== 'compact' : !!b.direct,
    addressed: !!(b.addressed || b.shared || b.multi),
    shared: !b.footprints && !!b.shared,
    packed: !!b.packed,
    multi: !b.footprints && !!b.multi,
  };
}

// Camera-relative equations per triangle instance. Other views are
// signed permutations, so only the normal changes at lookup.
const trianglePlanes = /*wgsl*/ `
@compute @workgroup_size(64) fn vmTriangles(@builtin(global_invocation_id) id:vec3u){
 let i=vmIndex(id);if i>=VM_TRIANGLES{return;}
 var lo=0u;var hi=VM_OBJECTS;
 while hi-lo>1u{
   let mid=(lo+hi)/2u;
   if vmLayout[VM_OFFSETS+mid].x<=i{lo=mid;}else{hi=mid;}
 }
 let model=models[lo];let face=model.faces.offset+(i-vmLayout[VM_OFFSETS+lo].x);
 if materials[faces[face].materialIdx].alphaCutoff>=0.{
   vmLeaves[i]=vec4f(0);return;
 }
 let n=worldNormalForGeometry(Geometry(vec3f(0),1.,face,lo));
 let local=(viewInvMatrix*vec4f(n,0)).xyz;
 let p=(viewInvMatrix*vec4f((model.world*vec4f(faces[face].p0,1)).xyz,1)).xyz;
 vmLeaves[i]=vec4f(local.xy,-local.z,dot(local,p));
}
`;

// Keep full precision and identity during reduction. Compensate the
// intercept for the slope error at the projected cell center.
const compactLeaves = /*wgsl*/ `
fn vmSaveLeaf(g:vec4u,p:vec2u,s:VMLeaf){
 var pair=vec2u(0u,s.object);
 if s.object<VM_INVALID{
  if any(abs(s.model.xy)>vec2f(65504)){
    pair.y=0xfffffffdu;
  }else{
    pair.x=pack2x16float(s.model.xy);
    let c=vmDomain((vec2f(p)+.5)/vec2f(g.yz),vdKind(g.w),vdPlaneConfig(g.w));
    pair.y=bitcast<u32>(s.model.z+dot(s.model.xy-unpack2x16float(pair.x),c));
  }
 }
 vmLeaves[vmAt(g,p)]=pair;
}
fn vmCompactLeaf(grid:u32,g:vec4u,p:vec2u)->VMLeaf{
 let pair=vmLeaves[vmAt(g,p)];
 if pair.y>=VM_INVALID{return VMLeaf(vec3f(0),pair.y);}
 if pair.y==0xfffffffdu{return vmFromRaster(grid,g,p);}
 return VMLeaf(vec3f(unpack2x16float(pair.x),bitcast<f32>(pair.y)),0u);
}
`;

// Forward maps contain normals. Secondary atlases recover normals from
// primitive IDs. Use the full-resolution raster location of a scaled cell.
const rasterDepth = /*wgsl*/ `
 let geom=cacheGeometryInfo(info);
 let normal=cacheLocalNormal(geom.xyz,g.w);
 let c=vdPlaneConfig(g.w);
 let k=vdKind(g.w);
 let uv=(vec2f(cacheRasterPixel(info))+.5)/vec2f(footprintSize(k,c.dims.xyz));
 let d=vmDomain(uv,k,c);
 var pos=vec3f(d,1.)*geom.w;
 if k!=0u{
   let h=select(-geom.w,geom.w,k%2u==1u);
   pos=select(vec3f(h,d.x,1),vec3f(d.x,h,1),k<3u)/(-d.y);
 }
 let n=vec4f(normal,dot(normal,pos));
`;

const halfStorage = /*wgsl*/ `
struct VMStored { depths:vec2f, low:u32, high:u32, bits:u32 }
// Reserve the outermost half values for unbounded slopes. Avoid depending
// on subnormal half support. Move one half ULP if nearest rounded inward.
fn vmOutward(v:vec2f,upper:bool)->u32 {
  let a=select(-v,v,upper);
  let tiny=vec2f(0.00006103515625);
  let safe=select(a,select(vec2f(0),tiny,a>vec2f(0)),abs(a)<tiny);
  let h=pack2x16float(clamp(safe,vec2f(-65472),vec2f(65504)));
  let r=unpack2x16float(h);
  let bits=vec2u(h&65535u,h>>16u);
  let bumped=select(bits,bits+select(vec2u(1),vec2u(0xffffffffu),r<vec2f(0)),(r<a)&(r<vec2f(65504)));
  return bumped.x|(bumped.y<<16u);
}
fn vmUnpack(h:u32)->vec2f {
  let a=unpack2x16float(h);
  return select(a,vec2f(VM_INF),a>=vec2f(65504));
}
fn vmStore(i:u32,n:VMNode) {
 vmNodes[i]=VMStored(n.depths,vmOutward(n.low,false),vmOutward(n.high,true),n.bits);
}
fn vmLoad(i:u32)->VMNode {
 let n=vmNodes[i];
 return VMNode(n.depths,-vmUnpack(n.low),vmUnpack(n.high),n.bits,0u);
}
`;
const fullStorage = /*wgsl*/ `
fn vmStore(i:u32,n:VMNode){vmNodes[i]=n;}
fn vmLoad(i:u32)->VMNode{return vmNodes[i];}
`;
// A triangle is affine in (x/z, y/z, -1/z), including on side projections.
// Logarithmic z only addresses the raster. Slopes and line tests use -1/z.
// Each tile carries its internal mask and the masks across its right and top
// borders. Reducing only the four interiors would lose every other seam.
export const visibilityMipWGSL = (
  b: ReturnType<typeof mipProgram>,
  native: boolean
) => /*wgsl*/ `
struct VMLeaf { model:vec3f, object:u32 }
struct VMNode { depths:vec2f, low:vec2f, high:vec2f, bits:u32, pad:u32 }
${b.packed ? halfStorage : fullStorage}
struct VMConfig { first:u32, count:u32, level:u32, prune:u32 }
struct VMSegment { a:vec4f,b:vec4f,na:vec4f,nb:vec4f }
const VM_MISSING=0xffffffffu;
const VM_INVALID=0xfffffffeu;
const VM_FULL=511u; // continuity, four convexity and four concavity bits
const VM_INF=1e30;
fn vmIndex(id:vec3u)->u32{return id.x+id.y*65535u*64u;}
fn vmGrid(i:u32,level:u32)->vec4u{return vmLayout[level*VM_GRIDS+i];}
fn vmFind(cell:u32,level:u32)->u32{
 var lo=0u;var hi=VM_GRIDS;
 while hi-lo>1u{let mid=(lo+hi)/2u;if vmGrid(mid,level).x<=cell{lo=mid;}else{hi=mid;}}
 return lo;
}
fn vmXY(grid:vec4u,i:u32)->vec2u{return vec2u((i-grid.x)%grid.y,(i-grid.x)/grid.y);}
fn vmAt(grid:vec4u,p:vec2u)->u32{return grid.x+p.x+grid.y*p.y;}
fn vmDomain(uv:vec2f,k:u32,c:RescueConfig)->vec2f{
 let xy=(2.*uv-1.)*c.bounds.xy;
 if k==0u{return xy;}
 let z=(c.map.x+c.bounds.z)*exp(uv.y*c.map.y)-c.map.x;
 return vec2f(select(xy.y,xy.x,k<3u),-1./z);
}
fn vmModel(n:vec4f,k:u32)->vec3f{
 if k==0u{return -n.xyz/n.w;}
 let h=select(n.yx,n.xy,k<3u);
 return -select(-1.,1.,k%2u==1u)*vec3f(h.x,n.w,n.z)/h.y;
}
fn vmValidEquation(identity:vec2u,n:vec4f,k:u32)->VMLeaf{
 let divisor=select(select(n.x,n.y,k<3u),n.w,k==0u);
 if abs(divisor)<1e-10{
   return VMLeaf(vec3f(0),VM_INVALID);
 }
 let model=vmModel(n,k);
 return VMLeaf(model,select(VM_INVALID,identity.y,all(abs(model)<vec3f(1e15))));
}

fn vmEquation(identity:vec2u,n:vec4f,k:u32)->VMLeaf{
 if materials[faces[identity.x].materialIdx].alphaCutoff>=0.{return VMLeaf(vec3f(0),VM_INVALID);}
 return vmValidEquation(identity,n,k);
}
${b.source === 'triangle' ? trianglePlanes : b.source === 'compact' ? compactLeaves : ''}
// Use the grid address already known to the reducer. The five-plane shader
// only exposes the linear-index geometry helpers.
fn vmFromRaster(grid:u32,g:vec4u,p:vec2u)->VMLeaf {
 ${
   native
     ? `let info=vec4u(g.w,p,grid-vmPlanes[g.w].x);
 let identity=cacheIdentityInfo(info);`
     : `let cell=vmAt(g,p);let identity=cacheIdentity(cell);`
 }
 if identity.y==MISS_OBJECT{return VMLeaf(vec3f(0),VM_MISSING);}
 ${
   b.source === 'triangle'
     ? `
 let t=vmLayout[VM_OFFSETS+identity.y].x+(identity.x-models[identity.y].faces.offset);
 let eq=vmLeaves[t];
 let n=vec4f(cacheViewPoint(eq.xyz,cachePlaneKinds[g.w].x),eq.w);
 return vmValidEquation(identity,n,vdKind(g.w));`
     : (b.source === 'depth'
         ? rasterDepth
         : native
           ? 'let n=cacheEquationInfo(info,cacheGeometryInfo(info));'
           : 'let n=cacheEquation(cell);') +
       'return vmEquation(identity,n,vdKind(g.w));'
 }
}
fn vmRead(grid:u32,g:vec4u,p:vec2u)->VMLeaf{
 ${
   b.direct
     ? 'return vmFromRaster(grid,g,p);'
     : `${b.fused ? 'if all(g.yz==vec2u(1)){return vmFromRaster(grid,g,p);}' : ''}
${b.source === 'compact' ? 'return vmCompactLeaf(grid,g,p);' : 'return vmLeaves[vmAt(g,p)];'}`
 }
}
${
  b.fused || b.footprints
    ? ''
    : `@compute @workgroup_size(64) fn vmExtract(@builtin(global_invocation_id) id:vec3u){
 ${
   b.addressed
     ? `let group=id.x/64u+id.y*65535u;
 if group>=vmConfig.count{return;}
 let tile=vmLayout[vmConfig.first+group];let g=vmGrid(tile.x,0u);
 let p=tile.yz+vec2u(id.x%8u,(id.x/8u)%8u);if any(p>=g.yz){return;}
 vmLeaves[vmAt(g,p)]=vmFromRaster(tile.x,g,p);`
     : `
 let i=vmIndex(id);if i>=vmConfig.count{return;}
 let identity=cacheIdentity(i);
 if identity.y==MISS_OBJECT{vmLeaves[i]=VMLeaf(vec3f(0),VM_MISSING);return;}
 vmLeaves[i]=vmEquation(identity,cacheEquation(i),vdKind(cacheInfo(i).x));`
 }
}`
}
${b.shared ? 'var<workgroup> vmTile:array<VMLeaf,289>;' : ''}
fn vmSource(grid:u32,g:vec4u,p:vec2u,local:vec2u)->VMLeaf{
 return ${b.shared ? 'vmTile[local.x+17u*local.y]' : b.fused ? 'vmFromRaster(grid,g,p)' : 'vmRead(grid,g,p)'};
}
fn vmHeight(s:VMLeaf,xy:vec2f)->f32{return dot(s.model,vec3f(xy,1));}
fn vmSeam(a:VMLeaf,b:VMLeaf,start:vec2f,end:vec2f,vertical:bool)->u32{
 if max(a.object,b.object)>=VM_INVALID${b.geometricSeams ? '' : '||a.object!=b.object'}{return 0u;}
 let delta=b.model-a.model;
 let scale=max(1.,max(abs(vmHeight(a,start)),abs(vmHeight(a,end))));
 if max(abs(dot(delta,vec3f(start,1))),abs(dot(delta,vec3f(end,1))))>2e-5*scale{return 0u;}
 // Slopes along x, y, x+y and x-y. Orient the crossing from a to b.
 let d=select(vec4f(delta.x,0.,delta.x+delta.y,delta.x-delta.y),
              vec4f(0.,delta.y,delta.x+delta.y,delta.y-delta.x),vertical);
 let weights=vec4u(1,2,4,8);
 let eps=vec4f(2e-5*max(1.,length(a.model.xy)));
 return 1u|(dot(weights,vec4u(d>=-eps))<<1u)|(dot(weights,vec4u(d<=eps))<<5u);
}
fn vmEmpty()->VMNode{
 return VMNode(vec2f(VM_INF,-VM_INF),vec2f(VM_INF),vec2f(-VM_INF),0u,0u);
}
fn vmBase(grid:u32,g:vec4u,p:vec2u,s:VMLeaf,lp:vec2u,borders:bool)->VMNode{
 ${
   b.footprints
     ? 'return vfBase(g,p,s,borders);'
     : `
 if s.object==VM_MISSING{return vmEmpty();}
 if s.object==VM_INVALID{return VMNode(vec2f(-VM_INF,VM_INF),vec2f(0),vec2f(0),0u,0u);}
 let c=vdPlaneConfig(g.w);let k=vdKind(g.w);
 let lo=vmDomain(vec2f(p)/vec2f(g.yz),k,c);
 let hi=vmDomain(vec2f(p+1u)/vec2f(g.yz),k,c);
 let middle=vmHeight(s,.5*(lo+hi));let extent=.5*dot(abs(s.model.xy),hi-lo);
 var flags=VM_FULL;
 if borders && p.x+1u<g.y{flags|=vmSeam(s,vmSource(grid,g,p+vec2u(1,0),lp+vec2u(1,0)),vec2f(hi.x,lo.y),hi,false)<<9u;}
 if borders && p.y+1u<g.z{flags|=vmSeam(s,vmSource(grid,g,p+vec2u(0,1),lp+vec2u(0,1)),vec2f(lo.x,hi.y),hi,true)<<18u;}
 return VMNode(vec2f(middle-extent,middle+extent),s.model.xy,s.model.xy,flags,0u);`
 }
}

// A group reduces an 8x8 parent tile. A second scratch array prevents
// clobbering neighboring inputs while building the next 4x4 and 2x2 tiles.
${b.multi ? 'var<workgroup> vmBlock:array<VMNode,80>;' : ''}
fn vmFold(index:u32,l:u32,pos:vec2u,local:vec2u,step:u32)->VMNode{
 let child=vmGrid(index,l-1u);
 let xy=2u*pos;let end=min(xy+2u,child.yz);
 ${b.footprints ? 'var gap=vec2f(-VM_INF,VM_INF);' : ''}
 var node=vmEmpty();var inside=VM_FULL;var right=VM_FULL;var top=VM_FULL;
 for(var y=xy.y;y<end.y;y++){for(var x=xy.x;x<end.x;x++){
  let p=vec2u(x,y);var v:VMNode;
  let lp=local*2u+(p-xy);
  if l==1u{
    let s=vmSource(index,child,p,lp);
    ${b.source === 'compact' ? 'vmSaveLeaf(child,p,s);' : b.fused && !b.direct ? 'vmLeaves[vmAt(child,p)]=s;' : ''}
    v=vmBase(index,child,p,s,lp,true);
  }${
    b.multi
      ? `else if step>0u{
    v=vmBlock[select(lp.x+lp.y*8u,64u+lp.x+lp.y*4u,step==2u)];
  }`
      : ''
  }else{v=vmLoad(vmAt(child,p));}
  ${
    b.footprints
      ? `let w=vfGap[vmAt(child,p)+select(VM_CELLS,0u,l==1u)];
  gap=vec2f(max(gap.x,w.x),min(gap.y,w.y));`
      : ''
  }
  node.depths=vec2f(min(node.depths.x,v.depths.x),max(node.depths.y,v.depths.y));
  node.low=min(node.low,v.low);node.high=max(node.high,v.high);
  inside&=v.bits;
  if x+1u<end.x{inside&=v.bits>>9u;}else{right&=v.bits>>9u;}
  if y+1u<end.y{inside&=v.bits>>18u;}else{top&=v.bits>>18u;}
 }}
 ${b.footprints ? 'vfGap[VM_CELLS+vmAt(vmGrid(index,l),pos)]=gap;' : ''}
 node.bits=inside|(right<<9u)|(top<<18u);return node;
}
@compute @workgroup_size(64) fn vmReduce(@builtin(global_invocation_id) id:vec3u){
 let l=vmConfig.level;
 ${
   !b.addressed
     ? `
 let lane=vmIndex(id);if lane>=vmConfig.count{return;}
 let i=lane+vmConfig.first;let index=vmFind(i,l);
 let pos=vmXY(vmGrid(index,l),i);
 vmStore(i,vmFold(index,l,pos,vec2u(0),0u));`
     : `
 let group=id.x/64u+id.y*65535u;let lane=id.x%64u;
 // Padded groups must also participate in every barrier.
 let activeGroup=group<vmConfig.count;
 let tile=vmLayout[vmConfig.first+min(group,vmConfig.count-1u)];
 let index=tile.x;let local=vec2u(lane%8u,lane/8u);
 let parent=vmGrid(index,l);let pos=tile.yz+local;
 ${
   b.shared
     ? `
 if l==1u{
   let child=vmGrid(index,0u);
   for(var i=lane;i<289u;i+=64u){
     let p=tile.yz*2u+vec2u(i%17u,i/17u);
     if all(p<child.yz){vmTile[i]=${b.fused ? 'vmFromRaster' : 'vmRead'}(index,child,p);}
   }
   workgroupBarrier();
 }`
     : ''
 }
 if activeGroup && all(pos<parent.yz){
   let result=vmFold(index,l,pos,local,0u);
   vmStore(vmAt(parent,pos),result);
   ${b.multi ? 'vmBlock[lane]=result;' : ''}
 }
 ${
   b.multi
     ? `
 for(var j=1u;j<3u;j++){
    workgroupBarrier();
    let w=8u>>j;
    if activeGroup && lane<w*w && max(parent.y,parent.z)>(1u<<(j-1u)){
      let g=vmGrid(index,l+j);
      let sub=vec2u(lane%w,lane/w);
      let p=(tile.yz>>vec2u(j))+sub;
      if all(p<g.yz){
        let n=vmFold(index,l+j,p,sub,j);
        vmStore(vmAt(g,p),n);
        if j==1u{vmBlock[64u+lane]=n;}
      }
    }
 }`
     : ''
 }`
 }
}
`;
