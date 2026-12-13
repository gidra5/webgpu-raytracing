import type { visibilityLayout } from './types';
type Layout = ReturnType<typeof visibilityLayout>;

/** Geometry adapter supplies vdSurface, vdPoint, vdTriangle, vdHit and vdExact.
 * No query uses BVH traversal except the separately dispatched reference entry. */
export function visibilityShader(layout: Layout) {
  const grids = layout.grids;
  return /*wgsl*/ `
struct VDSurface{position:vec3f,face:u32,normal:vec3f,object:u32,valid:u32,cutout:u32}
struct VDBoundary{a:vec4f,b:vec4f,inside:vec4f,identity:vec4u}
struct VDBounds{lo:vec4f,hi:vec4f}
struct VDNode{surface:VDBounds,edge:VDBounds}
struct VDHeader{count:atomic<u32>,complex:atomic<u32>,pad:vec2u}
struct VDQuery{a:vec4f,b:vec4f,normalA:vec4f,normalB:vec4f}
struct VDResult{value:vec4f,ga:vec4f,gb:vec4f,a:vec4f,b:vec4f,identity:vec4u,detail:vec4f,pad:vec4f}
struct VDConfig{mode:u32,level:u32,grid:u32,count:u32}
const vdGrid=array<vec4u,${grids.length}>(${grids.map((g) => `vec4u(${g.first}u,${g.width}u,${g.height}u,${g.plane}u)`).join(',')});
const vdRoots=array<u32,${grids.length}>(${grids.map((g) => `${g.root}u`).join(',')});
const vdBase=array<u32,${grids.length}>(${grids.map((g) => `${g.base}u`).join(',')});
const vdLayers=array<u32,${grids.length}>(${grids.map((g) => `${g.layer}u`).join(',')});
const vdLevel=array<vec4u,${layout.levels.length}>(${layout.levels.map((l) => `vec4u(${l.offset}u,${l.width}u,${l.height}u,${l.previous}u)`).join(',')});
fn vdInfo(cell:u32)->vec4u{for(var grid=0u;grid<${grids.length}u;grid++){let g=vdGrid[grid];if cell>=g.x&&cell<g.x+g.y*g.z{let p=cell-g.x;return vec4u(grid,p%g.y,p/g.y,g.w);}}return vec4u(0);}
fn vdEmpty()->VDBounds{return VDBounds(vec4f(vec3f(3.402823e38),0),vec4f(vec3f(-3.402823e38),0));}
fn vdUnion(a:VDBounds,b:VDBounds)->VDBounds{return VDBounds(vec4f(min(a.lo.xyz,b.lo.xyz),bitcast<f32>(bitcast<u32>(a.lo.w)|bitcast<u32>(b.lo.w))),vec4f(max(a.hi.xyz,b.hi.xyz),0));}
fn vdExpand(a:VDBounds,p:vec3f)->VDBounds{return vdUnion(a,VDBounds(vec4f(p,bitcast<f32>(1u)),vec4f(p,0)));}
fn vdTolerance(p:vec3f)->f32{return max(1e-5,2e-6*max(1.,length(p)));}
fn vdClip(a:vec2f,b:vec2f,lo:vec2f,hi:vec2f)->vec2f{
 var t=vec2f(0,1);let d=b-a;
 for(var axis=0u;axis<2u;axis++){if abs(d[axis])<1e-12{if a[axis]<lo[axis]||a[axis]>hi[axis]{return vec2f(1,0);}}
 else{let u=(vec2f(lo[axis],hi[axis])-a[axis])/d[axis];t=vec2f(max(t.x,min(u.x,u.y)),min(t.y,max(u.x,u.y)));}}return t;
}
fn vdBoundary(cell:u32)->VDBoundary{
 var result:VDBoundary;result.identity=vec4u(cell,0xffffffffu,0xffffffffu,0u);
 let info=vdInfo(cell);let g=vdGrid[info.x];let s=vdSurface(cell);if s.valid==0u{return result;}
 result.identity.yz=vec2u(s.face,s.object);if s.cutout!=0u{result.identity.w=2u;return result;}
 let center=vec2f(info.yz)+.5;var transition=vec2f(0);var transitions=0u;
 for(var side=0u;side<4u;side++){
  let delta=vec2i(select(-1,1,(side&1u)!=0u)*select(1,0,side<2u),select(-1,1,(side&1u)!=0u)*select(0,1,side<2u));
  let xy=vec2i(info.yz)+delta;if any(xy<vec2i(0))||any(xy>=vec2i(g.yz)){continue;}
  let other=vdSurface(g.x+u32(xy.x)+u32(xy.y)*g.y);var continuous=false;
  if other.valid!=0u{
   let tolerance=max(vdTolerance(s.position),vdTolerance(other.position));
   continuous=other.object==s.object&&abs(dot(s.normal,other.position-s.position))<=tolerance&&abs(dot(other.normal,s.position-other.position))<=tolerance&&dot(s.normal,other.normal)>.9999;
   // The farther sheet does not invent another copy of its foreground edge.
   if !continuous&&vdDepth(cell,other.position)<vdDepth(cell,s.position)-tolerance{continue;}
  }
  if !continuous{transition+=center+vec2f(delta)*.5;transitions++;}
 }
 if transitions==0u{return result;}transition/=f32(transitions);
 var best=1e30;var selected=false;var ambiguous=false;
 for(var edge=0u;edge<3u;edge++){
  let a=vdTriangle(s.face,s.object,edge);let b=vdTriangle(s.face,s.object,(edge+1u)%3u);
  let qa=vdProject(cell,a);let qb=vdProject(cell,b);if qa.z<=0.||qb.z<=0.{continue;}
  let clip=vdClip(qa.xy,qb.xy,vec2f(info.yz),vec2f(info.yz)+1.);if clip.x>=clip.y{continue;}
  let pa=mix(qa.xy,qb.xy,clip.x);let pb=mix(qa.xy,qb.xy,clip.y);let tangent=pb-pa;
  if dot(tangent,tangent)<1e-8{continue;}
  let at=clamp(dot(transition-pa,tangent)/dot(tangent,tangent),0.,1.);let score=distance(transition,pa+at*tangent);
  // Intersect projected endpoints with the foreground plane, including log-depth planes.
  let wa=vdPoint(cell,pa);let wb=vdPoint(cell,pb);if wa.w==0.||wb.w==0.{continue;}
  if selected&&abs(score-best)<.08{ambiguous=true;}
  if score<best{
   ambiguous=selected&&abs(score-best)<.08;best=score;selected=true;result.a=wa;result.b=wb;
   let mid=(wa.xyz+wb.xyz)*.5;let centroid=(vdTriangle(s.face,s.object,0u)+vdTriangle(s.face,s.object,1u)+vdTriangle(s.face,s.object,2u))/3.;
   var inside=normalize(cross(s.normal,wb.xyz-wa.xyz));if dot(inside,centroid-mid)<0.{inside=-inside;}result.inside=vec4f(inside,0);
  }
 }
 result.identity.w=select(2u,1u,selected&&!ambiguous&&best<=.8);return result;
}
@compute @workgroup_size(64) fn vdClassify(@builtin(global_invocation_id) id:vec3u){
 let cell=id.x+id.y*65535u*64u;if cell>=${layout.cells}u{return;}let edge=vdBoundary(cell);vdCells[cell]=edge.identity.w;
 if edge.identity.w==1u{atomicAdd(&vdHeader.count,1u);}if edge.identity.w==2u{atomicAdd(&vdHeader.complex,1u);}
}
@compute @workgroup_size(64) fn vdScatter(@builtin(global_invocation_id) id:vec3u){
 let cell=id.x+id.y*65535u*64u;if cell>=${layout.cells}u||vdCells[cell]!=1u{return;}
 let index=atomicAdd(&vdHeader.count,1u);vdEdges[index]=vdBoundary(cell);vdCells[cell]=index+4u;
}
fn vdPatchBounds(cell:u32)->VDBounds{
 var bounds=vdEmpty();let s=vdSurface(cell);if s.valid==0u{return bounds;}let info=vdInfo(cell);var count=0u;
 for(var corner=0u;corner<4u;corner++){let p=vdPoint(cell,vec2f(info.yz)+vec2f(f32(corner&1u),f32(corner>>1u)));if p.w!=0.{bounds=vdExpand(bounds,p.xyz);count++;}}
 var triangle=vdEmpty();for(var k=0u;k<3u;k++){triangle=vdExpand(triangle,vdTriangle(s.face,s.object,k));}
 if count<4u{return triangle;}
 bounds.lo=vec4f(max(bounds.lo.xyz,triangle.lo.xyz),bounds.lo.w);bounds.hi=vec4f(min(bounds.hi.xyz,triangle.hi.xyz),0);return bounds;
}
@compute @workgroup_size(64) fn vdBuildBase(@builtin(global_invocation_id) id:vec3u){
 let tile=id.x+id.y*65535u*64u;let grid=vdConfig.grid;let g=vdGrid[grid];let size=(g.yz+vec2u(7))/8u;if tile>=size.x*size.y{return;}
 let xy=vec2u(tile%size.x,tile/size.x)*8u;var node=VDNode(vdEmpty(),vdEmpty());
 for(var y=0u;y<8u;y++){for(var x=0u;x<8u;x++){let p=xy+vec2u(x,y);if any(p>=g.yz){continue;}let cell=g.x+p.x+p.y*g.y;
  let bounds=vdPatchBounds(cell);node.surface=vdUnion(node.surface,bounds);let state=vdCells[cell];
  if state>=4u{let edge=vdEdges[state-4u];node.edge=vdExpand(vdExpand(node.edge,edge.a.xyz),edge.b.xyz);}
  // Separate real boundaries (bit 1) from uncertain patches (bit 2). Only
  // real boundaries participate in the global nearest-boundary search.
  if state==2u{var uncertain=bounds;uncertain.lo.w=bitcast<f32>(2u);node.edge=vdUnion(node.edge,uncertain);}
 }}vdNodes[vdBase[grid]+tile]=node;
}
@compute @workgroup_size(64) fn vdReduce(@builtin(global_invocation_id) id:vec3u){
 let index=id.x;let level=vdLevel[vdConfig.level];if index>=level.y*level.z{return;}let previous=vdLevel[vdConfig.level-1u];let xy=vec2u(index%level.y,index/level.y)*2u;
 var node=VDNode(vdEmpty(),vdEmpty());for(var y=0u;y<2u;y++){for(var x=0u;x<2u;x++){let p=xy+vec2u(x,y);if any(p>=previous.yz){continue;}let child=vdNodes[previous.x+p.x+p.y*previous.y];node.surface=vdUnion(node.surface,child.surface);node.edge=vdUnion(node.edge,child.edge);}}vdNodes[level.x+index]=node;
}
fn vdBoxHit(bounds:VDBounds,a:vec3f,d:vec3f,limit:f32)->bool{
 if any(bounds.lo.xyz>bounds.hi.xyz){return false;}var lo=0.;var hi=limit;
 for(var axis=0u;axis<3u;axis++){if abs(d[axis])<1e-20{if a[axis]<bounds.lo[axis]||a[axis]>bounds.hi[axis]{return false;}}else{let pair=(vec2f(bounds.lo[axis],bounds.hi[axis])-a[axis])/d[axis];lo=max(lo,min(pair.x,pair.y));hi=min(hi,max(pair.x,pair.y));}}return lo<=hi;
}
fn vdBoxDistance(bounds:VDBounds,a:vec3f,b:vec3f)->f32{
 if any(bounds.lo.xyz>bounds.hi.xyz){return 3.402823e38;}let gap=max(vec3f(0),max(bounds.lo.xyz-max(a,b),min(a,b)-bounds.hi.xyz));return length(gap);
}
struct VDClosest{distance:f32,signed:f32,s:f32,t:f32,n:vec3f,valid:bool}
fn vdClosest(a:vec3f,b:vec3f,edge:VDBoundary)->VDClosest{
 var result:VDClosest;result.distance=3.402823e38;let d=b-a;let e=edge.b.xyz-edge.a.xyz;let w=a-edge.a.xyz;
 let aa=dot(d,d);let bb=dot(d,e);let cc=dot(e,e);let ff=dot(d,w);let gg=dot(e,w);let det=aa*cc-bb*bb;
 if aa<1e-20||cc<1e-20{return result;}
 var s=0.;if det>1e-8*aa*cc{s=clamp((bb*gg-cc*ff)/det,0.,1.);}var t=clamp((bb*s+gg)/cc,0.,1.);s=clamp((bb*t-ff)/aa,0.,1.);t=clamp((bb*s+gg)/cc,0.,1.);
 result.s=s;result.t=t;let delta=a+s*d-edge.a.xyz-t*e;result.distance=length(delta);
 if det<=1e-8*aa*cc{return result;}var n=normalize(cross(d,e));let orientation=dot(n,edge.inside.xyz);if abs(orientation)<1e-5{return result;}if orientation>0.{n=-n;}
 result.n=n;result.signed=dot(w,n);result.valid=s>1e-5&&s<1.-1e-5&&t>1e-5&&t<1.-1e-5;return result;
}
fn vdEquivalent(a:VDBoundary,b:VDBoundary)->bool{
 if a.identity.z!=b.identity.z{return false;}let e=a.b.xyz-a.a.xyz;let lengthE=length(e);let f=b.b.xyz-b.a.xyz;if lengthE<1e-10||length(f)<1e-10{return false;}
 let n=e/lengthE;let tolerance=max(vdTolerance(a.a.xyz),vdTolerance(b.a.xyz))*4.;let interval=vec2f(dot(b.a.xyz-a.a.xyz,n),dot(b.b.xyz-a.a.xyz,n));
 let connected=min(interval.x,interval.y)<=lengthE+tolerance&&max(interval.x,interval.y)>=-tolerance;
 return connected&&abs(dot(n,normalize(f)))>.9999&&length(cross(b.a.xyz-a.a.xyz,n))<=tolerance&&dot(a.inside.xyz,b.inside.xyz)>.999;
}
@compute @workgroup_size(64) fn vdQuery(@builtin(global_invocation_id) id:vec3u){
 let index=id.x;if index>=vdConfig.count{return;}let query=vdQueries[index];var result:VDResult;result.value=vec4f(1.,1.,3.402823e38,bitcast<f32>(33u));result.identity=vec4u(0xffffffffu);
 var a=query.a.xyz;var b=query.b.xyz;let original=b-a;let originalLength=length(original);
 if !(originalLength>1e-8){result.value.w=bitcast<f32>(37u);vdResults[index]=result;return;}
 let d=original/originalLength;if dot(query.normalA.xyz,query.normalA.xyz)>.5{a=offsetRay(a,select(-query.normalA.xyz,query.normalA.xyz,dot(query.normalA.xyz,d)>=0.));}if dot(query.normalB.xyz,query.normalB.xyz)>.5{b=offsetRay(b,select(query.normalB.xyz,-query.normalB.xyz,dot(query.normalB.xyz,d)>=0.));}
 let limit=dot(b-a,d)-1e-5;let radius=query.a.w;var nearest=3.402823e38;var second=3.402823e38;var best:VDBoundary;var closest:VDClosest;var blocked=false;var complex=false;var cutout=false;
 for(var grid=0u;grid<${grids.length}u;grid++){
  var stack:array<vec4u,96>;var top=1u;let g=vdGrid[grid];stack[0]=vec4u(vdRoots[grid],0u,0u,0u);
  loop{if top==0u{break;}top--;let entry=stack[top];let node=vdNodes[entry.x];let surface=!blocked&&vdBoxHit(node.surface,a,d,limit);
   let kinds=bitcast<u32>(node.edge.lo.w);let edgeDistance=vdBoxDistance(node.edge,a,b);
   let edges=((kinds&1u)!=0u&&edgeDistance<=max(nearest,radius))||((kinds&2u)!=0u&&edgeDistance<=radius);
   if !surface&&!edges{continue;}
   var level=0u;for(var k=0u;k<${layout.levels.length}u;k++){let l=vdLevel[k];if entry.x>=l.x&&entry.x<l.x+l.y*l.z{level=k;break;}}
   if entry.x>=vdBase[grid]&&entry.x<vdBase[grid]+((g.y+7u)/8u)*((g.z+7u)/8u){
    let tile=entry.x-vdBase[grid];let width=(g.y+7u)/8u;let xy=vec2u(tile%width,tile/width)*8u;
    for(var y=0u;y<8u;y++){for(var x=0u;x<8u;x++){let p=xy+vec2u(x,y);if any(p>=g.yz){continue;}let cell=g.x+p.x+p.y*g.y;
     if surface&&vdHit(cell,a,d,limit){blocked=true;}
     if !edges{continue;}let state=vdCells[cell];if state==2u&&vdBoxDistance(vdPatchBounds(cell),a,b)<=radius{complex=true;cutout=cutout||vdSurface(cell).cutout!=0u;}
     if state<4u{continue;}let edge=vdEdges[state-4u];let candidate=vdClosest(a,b,edge);
     if candidate.distance<nearest{if nearest<3.402823e38&&!vdEquivalent(best,edge){second=min(second,nearest);}best=edge;closest=candidate;nearest=candidate.distance;}
     else if candidate.distance<second&&!vdEquivalent(best,edge){second=candidate.distance;}
    }}
   }else{
    let l=vdLevel[level];let previous=vdLevel[level-1u];let relative=entry.x-l.x;let xy=vec2u(relative%l.y,relative/l.y)*2u;
    for(var y=0u;y<2u;y++){for(var x=0u;x<2u;x++){let p=xy+vec2u(x,y);if all(p<previous.yz){if top<96u{stack[top]=vec4u(previous.x+p.x+p.y*previous.y,0,0,0);top++;}else{complex=true;}}}}
   }
  }
 }
 result.value.x=select(1.,0.,blocked);result.value.y=result.value.x;result.value.z=nearest;var flags=1u;
 if complex{flags|=2u;}if cutout{flags|=8u;}if second<=radius{flags|=16u;}
 if nearest<3.402823e38{
  result.a=best.a;result.b=best.b;result.identity=best.identity;result.ga=vec4f(0);result.gb=vec4f(0);result.detail=vec4f(closest.signed,closest.s,closest.t,0);
  let consistent=(closest.signed>=0.)==!blocked;
  if radius>0.&&closest.valid&&!complex&&second>radius&&consistent{
   let u=clamp(closest.signed/radius,-1.,1.);let root=sqrt(max(0.,1.-u*u));result.value.y=.5+(asin(u)+u*root)/3.141592653589793;
   let derivative=2.*root/(3.141592653589793*radius);result.ga=vec4f(closest.n*(derivative*(1.-closest.s)),0);result.gb=vec4f(closest.n*(derivative*closest.s),0);
  }else{flags|=32u;if !closest.valid{flags|=4u;}}
 }else{flags|=32u;}
 result.value.w=bitcast<f32>(flags);vdResults[index]=result;
}
@compute @workgroup_size(64) fn vdReference(@builtin(global_invocation_id) id:vec3u){let i=id.x;if i>=vdConfig.count{return;}let q=vdQueries[i];let delta=q.b.xyz-q.a.xyz;let lengthD=length(delta);var visible=0.;if lengthD>1e-8{var a=q.a.xyz;var b=q.b.xyz;let d=delta/lengthD;if dot(q.normalA.xyz,q.normalA.xyz)>.5{a=offsetRay(a,select(-q.normalA.xyz,q.normalA.xyz,dot(q.normalA.xyz,d)>=0.));}if dot(q.normalB.xyz,q.normalB.xyz)>.5{b=offsetRay(b,select(q.normalB.xyz,-q.normalB.xyz,dot(q.normalB.xyz,d)>=0.));}visible=select(1.,0.,vdExact(a,d,dot(b-a,d)-1e-5));}vdResults[i].detail.w=visible;}
`;
}
