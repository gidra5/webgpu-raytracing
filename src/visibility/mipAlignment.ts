// Four potential links per 2x2 group of children. Link 0/1 goes
// horizontally on row 0/1, link 2/3 vertically on column 0/1.
// Child representatives are actual raster locations, even for odd grids.
export const mipAlignmentWGSL = /*wgsl*/ `
fn vmChildPixel(pos:vec3u,size:vec2u,corner:u32)->vec2u{
 let halfSize=1u<<(pos.z-1u);
 let lo=(pos.xy<<vec2u(pos.z))+halfSize*vec2u(corner&1u,corner>>1u);
 if any(lo>=size){return size;}
 return lo+(min(size-lo,vec2u(halfSize))-1u)/2u;
}
fn vmLinkStart(j:u32)->u32{return select(j*2u,j-2u,j>=2u);}
fn vmLinkWeight(g:vec4u,pos:vec3u,p:vec2u,q:vec2u,j:u32,flags:u32)->u32{
 if any(p>=g.yz)||any(q>=g.yz){return 0u;}
 let need=1u|select(32u,64u,j>=2u);
 let continuous=(flags&need)==need;
 if !continuous && (!VM_SPLIT||(flags&1u)!=0u){return 0u;}
 let a=vmRead(0u,g,p);let b=vmRead(0u,g,q);
 if max(a.object,b.object)>=VM_INVALID{return 0u;}
 let c=vdPlaneConfig(0u);
 let x=vmDomain((vec2f(p)+.5)/vec2f(g.yz),0u,c);
 let y=vmDomain((vec2f(q)+.5)/vec2f(g.yz),0u,c);
 let h=vmHeight(a,x);let z=vmHeight(b,y);
 if max(h,z)>=0.{return 0u;}
 let d=normalize(vec3f(y,1.)/(-z)-vec3f(x,1.)/(-h));
 let ca=dot(d,normalize(a.model));let cb=dot(-d,normalize(b.model));
 if !(min(ca,cb)>.05){return 0u;}
 if !continuous{
   let eps=2e-7*max(1.,max(abs(h),abs(z)));
   if !vmSplitClear(0u,g,pos.z,p,q,vec3f(x,h),vec3f(y,z),eps,true){return 0u;}
 }
 if VM_CONSERVATIVE || VM_GUARD{
   let size=vec2f(g.yz);
   if !vmChord(0u,vec3f(x,h),vec3f(y,z),(vec2f(p)+.5)/size,(vec2f(q)+.5)/size,true){return 0u;}
 }
 let cosine=clamp(ca*cb,0.,1.);
 let weight=select(cosine,cosine*cosine,VM_SQUARED);
 return select(max(1u,u32(round(255.*weight))),1u,VM_UNIFORM_LINKS);
}
fn vmWeightSum(packed:u32)->u32{
 let halves=(packed&0x00ff00ffu)+((packed>>8u)&0x00ff00ffu);
 return (halves&65535u)+(halves>>16u);
}
@compute @workgroup_size(32) fn vmAlignmentMap(@builtin(global_invocation_id) id:vec3u,@builtin(local_invocation_index) lane:u32){
 let i=id.x+id.y*65535u*32u;
 if i<VM_REGION_TILES{
   let pos=vmRegionCoord(i);
   let g=vmGrid(0u,0u);let flags=vmRegionBits(pos);
   var packed=0u;
   for(var j=0u;j<4u;j++){
     let start=vmLinkStart(j);let end=start+select(1u,2u,j>=2u);
     let w=vmLinkWeight(g,pos,vmChildPixel(pos,g.yz,start),vmChildPixel(pos,g.yz,end),j,flags);
     packed|=w<<(j*8u);
   }
   vmLinks[i]=packed;
   if packed!=0u{atomicAdd(&vmMask,vmWeightSum(packed));}
 }
 workgroupBarrier();
 if lane==0u && i<VM_REGION_TILES{vmRegions[i/32u].mask=atomicLoad(&vmMask);}
}
// Rejection removes the modulo bias in a bounded integer draw.
fn vmLinkRandom(state:ptr<function,u32>,n:u32)->u32{
 let cutoff=(0u-n)%n;
 loop{
   let v=vmRandomBits(state);
   if v>=cutoff{return v%n;}
 }
}
@compute @workgroup_size(64) fn vmLinkPairs(@builtin(global_invocation_id) id:vec3u){
 let i=vmIndex(id);if i>=vmConfig.count{return;}
 vmResults[i]=vec4u(0);
 let total=vmRegions[VM_REGION_WORDS-1u].prefix;
 if total==0u{return;}
 var rng=i+VM_REGION_SEED*0x9e3779b9u;
 var rank=vmLinkRandom(&rng,total);
 let word=vmRegionWordAt(rank);
 let w=vmRegions[word];
 rank-=w.prefix-w.mask;
 let end=min(32u*word+32u,VM_REGION_TILES);
 for(var k=32u*word;k<end;k++){
   let packed=vmLinks[k];let sum=vmWeightSum(packed);
   if rank>=sum{rank-=sum;continue;}
   let pos=vmRegionCoord(k);
   let g=vmGrid(0u,0u);
   for(var j=0u;j<4u;j++){
     let weight=(packed>>(8u*j))&255u;
     if rank>=weight{rank-=weight;continue;}
     let start=vmLinkStart(j);
     let p=vmChildPixel(pos,g.yz,start);
     let q=vmChildPixel(pos,g.yz,start+select(1u,2u,j>=2u));
     let ids=vec2u(vmAt(g,p),vmAt(g,q));
     let reverse=(vmRandomBits(&rng)&1u)!=0u;
     vmResults[i]=vec4u(1u|(weight<<2u),select(ids,ids.yx,reverse),max(q.x-p.x,q.y-p.y));
     return;
   }
 }
}
`;
