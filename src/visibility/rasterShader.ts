/** Fragment-quad local models. Quad values belong to this primitive (including
 * helper invocations), not resolved neighboring G-buffer fragments. */
export const rasterVisibilityWGSL = /*wgsl*/ `
struct VRModel { a:vec4f,b:vec4f,plane:vec4f,center:vec4f }
fn vrChoose(a:VRModel,b:VRModel,p:vec3f)->VRModel{
 if abs(b.a.w)!=2.{return a;}if abs(a.a.w)!=2.{return b;}
 let da=distance(p,(a.a.xyz+a.b.xyz)*.5);let db=distance(p,(b.a.xyz+b.b.xyz)*.5);if db<da{return b;}return a;
}
fn vrBuild(world:vec3f,normal:vec3f,bary:vec3f,vertices:mat3x3f,valid:bool,cutout:bool)->VRModel{
 let dx=dpdx(world);let dy=dpdy(world);let dbx=dpdx(bary);let dby=dpdy(bary);
 let footprint=max(1e-7,min(length(dx),length(dy)));let reach=max(length(dx),length(dy))*2.;
 var model=VRModel(vec4f(0,0,0,1),vec4f(0,0,0,footprint*.75),vec4f(normal,dot(normal,world)),vec4f(world,reach));
 // Explicit helper-lane coverage instead of querying a neighboring framebuffer.
 let coverage=u32(valid&&all(bary>=vec3f(-1e-6)));
 let cx=quadSwapX(coverage);let cy=quadSwapY(coverage);let cd=quadSwapDiagonal(coverage);
 var best=3.402823e38;var selected=false;
 for(var edge=0u;edge<3u;edge++){
  let gradient=length(vec2f(dbx[edge],dby[edge]));let pixels=abs(bary[edge])/max(gradient,1e-12);
  if pixels>2.||gradient<1e-12{continue;}
  let ia=(edge+1u)%3u;let ib=(edge+2u)%3u;let a=vertices[ia];let b=vertices[ib];let tangent=b-a;let len=length(tangent);
  if len<1e-8{continue;}let axis=tangent/len;let along=dot(world-a,axis);let lo=max(0.,along-reach);let hi=min(len,along+reach);
  if lo>=hi{continue;}
  if selected&&abs(pixels-best)<.1{model.a.w=3.;continue;}
  if pixels<best{best=pixels;selected=true;let pa=a+axis*lo;let pb=a+axis*hi;let inside=cross(normal,axis);let orientation=select(-1.,1.,dot(inside,vertices[edge]-(pa+pb)*.5)>=0.);
   model.a=vec4f(pa,orientation*2.);model.b=vec4f(pb,footprint*.75);
  }
 }
 // Quad exchanges move a compatible primitive boundary model to all four
 // invocations. All swaps execute before discard, in uniform control flow.
 let ax=quadSwapX(model.a);let bx=quadSwapX(model.b);let px=quadSwapX(model.plane);let mx=quadSwapX(model.center);
 let ay=quadSwapY(model.a);let by=quadSwapY(model.b);let py=quadSwapY(model.plane);let my=quadSwapY(model.center);
 let ad=quadSwapDiagonal(model.a);let bd=quadSwapDiagonal(model.b);let pd=quadSwapDiagonal(model.plane);let md=quadSwapDiagonal(model.center);
 let uncertain=model.a.w==3.;
 model=vrChoose(model,VRModel(ax,bx,px,mx),world);model=vrChoose(model,VRModel(ay,by,py,my),world);model=vrChoose(model,VRModel(ad,bd,pd,md),world);
 model.plane=vec4f(normal,dot(normal,world));model.center=vec4f(world,reach);
 if uncertain||cutout||(coverage!=0u&&(cx==0u||cy==0u||cd==0u)&&abs(model.a.w)!=2.){model.a.w=select(3.,4.,cutout);}
 return model;
}
`;
