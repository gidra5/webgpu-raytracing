// Shared by inline payload and depth-only refinement. Inactive tiles drop
// out monotonically, so later rounds only visit the previous active list.
export const tileBindings = /*wgsl*/ `@group(0)@binding(9)var<storage,read> tileInput:array<u32>;
struct Tiles {count:atomic<u32>,width:atomic<u32>,height:u32,one:u32,ids:array<u32>}
@group(0)@binding(10)var<storage,read_write> tileOutput:Tiles;
@group(0)@binding(11)var rangeBase:texture_storage_2d<rg32float,write>;
var<workgroup> nearBits:atomic<u32>;
var<workgroup> farBits:atomic<u32>;
`;
export const classifyTiles = /*wgsl*/ `
 let size=textureDimensions(rangeBase);
 var tile=group.xy;
 var listed=true;
 if params.index!=0u{
  let index=group.x*tileInput[2]+group.y;
  listed=index<tileInput[0];
  if listed{
   let linear=tileInput[4u+index];
   tile=vec2u(linear%size.x,linear/size.x);
  }
 }
 if listed{classify(vec3u(tile*8u+lane.xy,0));}
 // Fuse the next level-zero range summary and tile compaction into
 // classification. A tile that just finished clears its old range once.
 workgroupBarrier();
 if listed && lane.x+lane.y==0u && (params.phase&1u)==0u{
  let far=atomicLoad(&farBits);
  var span=vec2f(3.402823e38);
  if far!=0u{
   span=vec2f(bitcast<f32>(~atomicLoad(&nearBits)),-bitcast<f32>(far));
   let idx=atomicAdd(&tileOutput.count,1u);
   tileOutput.ids[idx]=tile.y*size.x+tile.x;
   atomicMax(&tileOutput.width,idx/tileOutput.height+1u);
  }
  textureStore(rangeBase,tile,vec4f(span,0,0));
 }`;
