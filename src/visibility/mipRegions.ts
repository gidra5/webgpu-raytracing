// A stable rank index over the first five levels of the front camera.
// Each word covers 32 tiles, with an inclusive population prefix. The
// selector can choose a region before choosing either endpoint.
export const mipRegionsWGSL = /*wgsl*/ `
struct VMRegionWord { mask:u32, prefix:u32 }
var<workgroup> vmMask:atomic<u32>;
var<workgroup> vmTotals:array<u32,256>;

fn vmRegionCoord(index:u32)->vec3u{
 var k=index;
 for(var l=1u;l<=VM_REGION_LEVELS;l++){
   let g=vmGrid(0u,l);
   if k<g.y*g.z{return vec3u(k%g.y,k/g.y,l);}
   k-=g.y*g.z;
 }
 return vec3u(0);
}
fn vmRegionBits(pos:vec3u)->u32{
 return vmLoad(vmAt(vmGrid(0u,pos.z),pos.xy)).bits;
}
@compute @workgroup_size(32) fn vmRegionMask(@builtin(global_invocation_id) id:vec3u,@builtin(local_invocation_index) lane:u32){
 let i=id.x+id.y*65535u*32u;
 if i<VM_REGION_TILES{
   let pos=vmRegionCoord(i);
   let bits=vmRegionBits(pos);
   let down=(bits>>5u)&15u;
   let curve=down&~(bits>>1u);
   let origin=pos.xy<<vec2u(pos.z);
   if (bits&1u)!=0u && select(down,curve,VM_STRICT)!=0u && any(origin+1u<vmGrid(0u,0u).yz){
     atomicOr(&vmMask,1u<<lane);
   }
 }
 workgroupBarrier();
 if lane==0u && i<VM_REGION_TILES{vmRegions[i/32u].mask=atomicLoad(&vmMask);}
}
fn vmRegionMass(mask:u32)->u32{return select(countOneBits(mask),mask,VM_ALIGNMENT);}
@compute @workgroup_size(256) fn vmRegionPrefix(@builtin(local_invocation_index) lane:u32){
 let span=(VM_REGION_WORDS+255u)/256u;
 let start=lane*span;let end=min(start+span,VM_REGION_WORDS);
 var n=0u;
 for(var k=start;k<end;k++){n+=vmRegionMass(vmRegions[k].mask);}
 vmTotals[lane]=n;
 workgroupBarrier();
 for(var d=1u;d<256u;d*=2u){
   var add=0u;
   if lane>=d{add=vmTotals[lane-d];}
   workgroupBarrier();
   vmTotals[lane]+=add;
   workgroupBarrier();
 }
 var prefix=vmTotals[lane]-n;
 for(var k=start;k<end;k++){
   prefix+=vmRegionMass(vmRegions[k].mask);
   vmRegions[k].prefix=prefix;
 }
}
fn vmRegionWordAt(rank:u32)->u32{
 var lo=0u;var hi=VM_REGION_WORDS-1u;
 while lo<hi{
   let mid=(lo+hi)/2u;
   if vmRegions[mid].prefix<=rank{lo=mid+1u;}else{hi=mid;}
 }
 return lo;
}
fn vmRegionPick(rank:u32)->vec3u{
 let lo=vmRegionWordAt(rank);
 let w=vmRegions[lo];var m=w.mask;
 let skip=countOneBits(m)-(w.prefix-rank);
 for(var j=0u;j<skip;j++){m&=m-1u;}
 return vmRegionCoord(32u*lo+countTrailingZeros(m));
}
fn vmRandomBits(state:ptr<function,u32>)->u32{
 *state=(*state)*747796405u+2891336453u;
 let v=(((*state)>>(((*state)>>28u)+4u))^(*state))*277803737u;
 return v^(v>>22u);
}
fn vmRegionRandom(state:ptr<function,u32>,n:u32)->u32{
 return vmRandomBits(state)%n;
}
// Match the directional tests used for clearance. Along an exact axis
// or diagonal one bit suffices, between them require both brackets.
fn vmRegionDirection(delta:vec2i)->u32{
 let d=abs(delta);
 let axis=select(2u,1u,d.x>=d.y);
 let diag=select(8u,4u,delta.x*delta.y>=0);
 if min(d.x,d.y)==0{return axis;}
 if d.x==d.y{return diag;}
 return axis|diag;
}
@compute @workgroup_size(64) fn vmRegionPairs(@builtin(global_invocation_id) id:vec3u){
 let i=vmIndex(id);if i>=vmConfig.count{return;}
 vmResults[i]=vec4u(0);
 let g=vmGrid(0u,0u);let c=vdPlaneConfig(0u);
 let a=vdLocal(vmInputs[i].a.xyz,0u);
 var seed=i^VM_REGION_SEED;
 let n=vmRegions[VM_REGION_WORDS-1u].prefix;
 if n==0u{return;}
 var best=vec4u(0);var score=0.;
 var source=vec2u(0);
 if VM_FIXED{
   if a.z<=0.{return;}
   let uv=vmUV(a,0u,c);
   if any(uv<vec2f(0))||any(uv>=vec2f(1)){return;}
   source=min(vec2u(uv*vec2f(g.yz)),g.yz-1u);
 }
 for(var attempt=0u;attempt<VM_REGION_TRIES;attempt++){
   var pos=vec3u(0);
   if VM_FIXED{
     let l=1u+vmRegionRandom(&seed,VM_REGION_LEVELS);
     pos=vec3u(source>>vec2u(l),l);
   }else{
     pos=vmRegionPick(vmRegionRandom(&seed,n));
   }
   let flags=vmRegionBits(pos);
   let down=(flags>>5u)&15u;
   if (flags&1u)==0u||down==0u{continue;}
   let origin=pos.xy<<vec2u(pos.z);
   let size=min(g.yz-origin,vec2u(1u<<pos.z));
   let count=size.x*size.y;if count<2u{continue;}
   var first=0u;
   if VM_FIXED{first=source.x-origin.x+(source.y-origin.y)*size.x;}
   else{first=vmRegionRandom(&seed,count);}
   var second=vmRegionRandom(&seed,count-1u);
   if second>=first{second++;}
   let p=origin+vec2u(first%size.x,first/size.x);
   let q=origin+vec2u(second%size.x,second/size.x);
   let offsetPixels=vec2i(q)-vec2i(p);
   let mask=vmRegionDirection(offsetPixels);
   if (down&mask)!=mask{continue;}
   let u=vmRead(0u,g,p);let v=vmRead(0u,g,q);
   if max(u.object,v.object)>=VM_INVALID{continue;}
   let x=vmDomain((vec2f(p)+.5)/vec2f(g.yz),0u,c);
   let y=vmDomain((vec2f(q)+.5)/vec2f(g.yz),0u,c);
   let h=vmHeight(u,x);let z=vmHeight(v,y);
   if max(h,z)>=0.{continue;}
   let d=normalize(vec3f(y,1.)/(-z)-vec3f(x,1.)/(-h));
   let ca=dot(d,normalize(u.model));let cb=dot(-d,normalize(v.model));
   if min(ca,cb)>.05 && ca*cb>score{
     score=ca*cb;
     best=vec4u(1u,vmAt(g,p),vmAt(g,q),u32(round(length(vec2f(offsetPixels)))));
     if !VM_BEST{break;}
   }
 }
 vmResults[i]=best;
}
`;
