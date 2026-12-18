// One spatial hierarchy of connection segments, queried by changed instances.
// It only exists when path jobs are enabled. Dynamic poses rebuild it in GPU
// scratch from the current seams, including dormant, previously occluded ones.
const MAX_BOXES = 256;
export function inverseLayout(capacity: number) {
  const depth = Math.min(
    4,
    Math.max(1, Math.ceil(Math.log(capacity / 4) / Math.log(8)))
  );
  const leaves = 8 ** depth,
    firstLeaf = (leaves - 1) / 7;
  return {
    depth,
    firstLeaf,
    frontier: Math.min(64, leaves),
    size: 32 * (MAX_BOXES + firstLeaf + leaves + capacity),
  };
}

// Six floats per world box. Group excess boxes conservatively rather than
// dropping an occluder. A missing or invalid list requests a full retest.
export function packObstacles(boxes?: Float32Array) {
  if (!boxes?.length || boxes.length % 6) return;
  const count = Math.min(MAX_BOXES, boxes.length / 6);
  const result = new Float32Array(count * 8);
  for (let i = 0; i < boxes.length / 6; i++) {
    const offset = (i % count) * 8;
    for (let c = 0; c < 3; c++) {
      const lo = boxes[i * 6 + c],
        hi = boxes[i * 6 + 3 + c];
      if (!Number.isFinite(lo) || !Number.isFinite(hi) || lo > hi) return;
      result[offset + c] = i < count ? lo : Math.min(result[offset + c], lo);
      result[offset + c + 4] =
        i < count ? hi : Math.max(result[offset + c + 4], hi);
    }
  }
  return result;
}

export const inverseStages = ['segmentBounds', 'segmentInsert', 'segmentQuery'];
export function inverseShader(capacity: number) {
  const { depth, firstLeaf, frontier } = inverseLayout(capacity);
  return /* wgsl */ `
struct Obstacle{lo:vec3f,hi:vec3f}
struct SegmentNode{negLo:array<atomic<u32>,3>,head:atomic<u32>,hi:array<atomic<u32>,3>,pad:u32}
struct Segment{a:vec3f,next:u32,b:vec3f,valid:u32}
struct SegmentBVH{
 boxes:array<Obstacle,${MAX_BOXES}>,
 nodes:array<SegmentNode,${firstLeaf + 8 ** depth}>,
 segments:array<Segment>,
}
// Float-flip gives an unsigned total order. Complement the lower bound so
// both extrema can use atomicMax against a cleared word.
fn spatialKey(v:f32)->u32{
 let u=bitcast<u32>(v);return select(u^0x80000000u,~u,(u>>31u)!=0u);
}
fn spatialValue(v:u32)->f32{return bitcast<f32>(select(~v,v^0x80000000u,(v>>31u)!=0u));}
fn segmentInclude(h:u32,a:vec3f,b:vec3f){
 for(var c=0u;c<3u;c++){
   atomicMax(&inverseTree.nodes[h].negLo[c],~spatialKey(min(a[c],b[c])));
   atomicMax(&inverseTree.nodes[h].hi[c],spatialKey(max(a[c],b[c])));
 }
}
fn segmentBox(h:u32)->Obstacle{
 var box:Obstacle;
 for(var c=0u;c<3u;c++){
   box.lo[c]=spatialValue(~atomicLoad(&inverseTree.nodes[h].negLo[c]));
   box.hi[c]=spatialValue(atomicLoad(&inverseTree.nodes[h].hi[c]));
 }
 return box;
}
@compute @workgroup_size(64) fn segmentBounds(@builtin(global_invocation_id) id:vec3u){
 let i=id.x;if i>=pathStage.params.w||pathNodes[i].count==0u{return;}
 let pair=clusterSeam(i);
 if !pathAlive(pair.x)||!pathAlive(pair.y){return;}
 let p=pathRead(pair.x);let q=pathRead(pair.y);
 if p.objectIdx==0xffffffffu||q.objectIdx==0xffffffffu{return;}
 let a=offsetRay(shiftedOrigin(p,pathNodes[i].donorUV),directionalNormal(p));
 let b=offsetRay(q.position,pathReceiverNormal(q,pathNodes[i].seam));
 inverseTree.segments[i]=Segment(a,0u,b,1u);
 let center=.5*(a+b);segmentInclude(0u,center,center);
 // A moving endpoint changes the entire segment, even for a static blocker.
 // Query its unoffset location too, via a conservative expansion below.
}
@compute @workgroup_size(64) fn segmentInsert(@builtin(global_invocation_id) id:vec3u){
 let i=id.x;if i>=pathStage.params.w{return;}
 let s=inverseTree.segments[i];if s.valid==0u{return;}
 let scene=segmentBox(0u);
 let unit=(.5*(s.a+s.b)-scene.lo)/max(scene.hi-scene.lo,vec3f(1e-10));
 let pad=vec3f(.005*distance(s.a,s.b));
 let xyz=vec3u(clamp(unit,vec3f(0),vec3f(.999999))*${2 ** depth}.);
 var h=0u;
 for(var k=${depth}u;k>0u;k--){
   let bit=(xyz>>vec3u(k-1u))&vec3u(1);
   h=8u*h+1u+bit.x+2u*bit.y+4u*bit.z;
   if h>=${(frontier - 1) / 7}u{segmentInclude(h,min(s.a,s.b)-pad,max(s.a,s.b)+pad);}
 }
 inverseTree.segments[i].next=atomicExchange(&inverseTree.nodes[h].head,i+1u);
}
fn crossesObstacle(s:Segment,obstacle:Obstacle)->bool{
 var box=obstacle;let radius=vec3f(.005*distance(s.a,s.b));box.lo-=radius;box.hi+=radius;
 var lo=0.;var hi=1.;
 for(var c=0u;c<3u;c++){
   let d=s.b[c]-s.a[c];
   if abs(d)<1e-20{
     if s.a[c]<box.lo[c]||s.a[c]>box.hi[c]{return false;}
   }else{
     let a=(box.lo[c]-s.a[c])/d;let b=(box.hi[c]-s.a[c])/d;
     lo=max(lo,min(a,b));hi=min(hi,max(a,b));
   }
 }
 return lo<=hi+1e-6;
}
// Independent lanes traverse disjoint subtrees, without a stack or a CPU
// readback. Overlapping queries set the same bit and never duplicate rays.
@compute @workgroup_size(64) fn segmentQuery(@builtin(global_invocation_id) id:vec3u){
 let q=id.x/${frontier}u;if q>=pathStage.params.x{return;}
 var box=inverseTree.boxes[q];
 let pad=vec3f(.001)+max(abs(box.lo),abs(box.hi))*.0001;
 box.lo-=pad;box.hi+=pad;
 let start=${(frontier - 1) / 7}u+id.x%${frontier}u;var h=start;
 loop{
   if atomicLoad(&inverseTree.nodes[h].hi[0])!=0u{
     let node=segmentBox(h);
     if all(node.lo<=box.hi)&&all(node.hi>=box.lo){
       if h<${firstLeaf}u{h=h*8u+1u;continue;}
       var link=atomicLoad(&inverseTree.nodes[h].head);
       while link!=0u{
         let i=link-1u;let s=inverseTree.segments[i];
         if crossesObstacle(s,box){atomicStore(&pathScratch.slots[i].writer,1u);}
         link=s.next;
       }
     }
   }
   while h!=start&&(h&7u)==0u{h=(h-1u)/8u;}
   if h==start{break;}
   h++;
 }
}
`;
}
