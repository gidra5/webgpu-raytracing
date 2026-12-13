import { viewBasisWGSL } from '../cacheViews';
import { RASTER_CHUNK_TRIANGLES } from '../rasterChunks';
import { geometryMapShader, peelLimitWGSL } from './geometryMaps';
import structs from './structs';

export function stackLayout(k: number, variant?: string) {
  if (variant !== 'Stack' && variant !== 'Wide') return;
  return {
    inline: variant === 'Wide' ? 2 * k : k,
    extra: variant === 'Wide' ? 5 : 7,
    capacity: k + 4,
  };
}

const node = 'struct Node{depth:u32,token:u32,next:u32}';
// Layer-major inline hits. Allocate additional records from striped lists only
// for pixels with more fragments than slots. The next pass follows the links.
export function stackFragment(
  textureCount: number,
  packed: boolean,
  inline: number,
  local = false,
  direct = false,
  scaled = false,
  materialClass?: number,
  order = false,
  spillMargin = 0
) {
  return geometryMapShader(textureCount, packed, local, true, {
    direct,
    chunkToken: true,
    order,
    orderedBinding: order,
    materialClass,
    declarations: /*wgsl*/ `
  ${scaled ? '@group(1)@binding(5)var grid:texture_2d<u32>;' : ''}
  ${
    spillMargin
      ? `
  @group(1)@binding(6)var previousTail:texture_2d_array<${packed ? 'u32' : 'f32'}>;
  // A cutoff only affects overflow. The first inline records and every
  // hardware front candidate remain eligible, including on disocclusion.
  fn acceptSpill(cell:vec4u, depth:f32)->bool{
    let dims=textureDimensions(previousTail);
    let at=cell.y+countOneBits(cell.x)-1u;
    let xy=vec2i(i32(at%dims.x),i32((at/dims.x)%dims.y));
    let h=textureLoad(previousTail,xy,i32(at/(dims.x*dims.y)),0);
    let prior=${packed ? 'select(bitcast<f32>(h.x),0.,h.z==0xffffffffu)' : 'h.w'};
    return prior<=0. || depth<=prior*${spillMargin}+0.0001;
  }
  `
      : ''
  }
  struct StackHeader{count:atomic<u32>,head:atomic<u32>}
  ${node}
  struct Pool{cursor:array<atomic<u32>,256>,nodes:array<Node>}
  @group(1)@binding(0)var<uniform> region:vec4u;
  ${local ? '@group(1)@binding(4)var<storage,read_write> modelsByHit:array<VRModel>;' : ''}
  @group(1)@binding(1)var<storage,read_write> headers:array<StackHeader>;
  @group(1)@binding(2)var<storage,read_write> hits:array<vec2u>;
  @group(1)@binding(3)var<storage,read_write> pool:Pool;
  `,
    accepted: /*wgsl*/ `
  if select((v.clip.z<1.),(v.clip.z>0.),${packed} || raster.plane==4u){
   let extent=region.xy;let xy=vec2u(v.clip.xy)-vec2u(0,region.w);let px=xy.x+xy.y*extent.x;
   ${scaled ? 'let cell=textureLoad(grid,vec2i(v.clip.xy),0); if cell.x!=0u{' : ''}
   ${spillMargin ? `if region.z==0u || atomicLoad(&headers[px].count)<${inline}u || acceptSpill(cell,depth){` : ''}
   let d=bitcast<u32>(max(0.,depth));let t=atomicAdd(&headers[px].count,1u);
   if t<${inline}u{let slot=${scaled ? `cell.z+t*(arrayLength(&hits)/${inline}u)` : 'px+t*extent.x*extent.y'};hits[slot]=vec2u(d,v.token);${local ? 'modelsByHit[slot]=quad;' : ''}}
   else{
    let stripe=(px^(px>>8u))&255u;
    let i=atomicAdd(&pool.cursor[stripe],1u)*256u+stripe;
    if i<arrayLength(&pool.nodes){
     let prev=atomicExchange(&headers[px].head,i+1u);
     pool.nodes[i]=Node(d,v.token,prev);${local ? 'modelsByHit[arrayLength(&hits)+i]=quad;' : ''}
    }
   }
   ${spillMargin ? '}' : ''}
   ${scaled ? '}' : ''}
  }`,
  });
}
export const stackInputs = /*wgsl*/ `
${node}
struct Pool{cursor:array<u32,256>,nodes:array<Node>}
@group(0)@binding(1)var<storage,read> headers:array<vec2u>;
@group(0)@binding(2)var<storage,read> hits:array<vec2u>;
@group(0)@binding(3)var<storage,read> pool:Pool;
`;

// A few extra slots absorb coplanar and near-coincident surfaces. Keep the
// smallest primitive token on exact depth ties, independent of arrival order.
export function sortStack(
  { inline, capacity }: NonNullable<ReturnType<typeof stackLayout>>,
  measure: boolean,
  local: boolean,
  scaled = false
) {
  const unroll = (f: (i: number) => string) =>
    Array.from({ length: capacity }, (_, i) => f(i)).join('\n');
  return /*wgsl*/ `
 var sorted:array<${local ? 'vec3u' : 'vec2u'},${capacity}>;
 ${unroll((i) => `sorted[${i}]=${local ? 'vec3u' : 'vec2u'}(INVALID);`)}
 var cursor=headers[px].y;
 ${
   measure
     ? `if n>0u{atomicAdd(&stats[0],1u);}
 if n>${inline}u{atomicAdd(&stats[1],1u);atomicAdd(&stats[2],n-${inline}u);}`
     : ''
 }
 for(var t=0u;t<n;t++){
  var pair:${local ? 'vec3u' : 'vec2u'};
  if t<${inline}u{let slot=${scaled ? `cell.z+t*(arrayLength(&hits)/${inline}u)` : 'px+t*params.size.x*params.size.y'};pair=${local ? 'vec3u(hits[slot],slot)' : 'hits[slot]'};}
  else{
   if cursor==0u{${measure ? 'atomicAdd(&stats[3],1u);' : ''}break;}
   let slot=cursor-1u;let item=pool.nodes[slot];cursor=item.next;pair=${local ? 'vec3u(item.depth,item.token,arrayLength(&hits)+slot)' : 'vec2u(item.depth,item.token)'};
  }
  if pair.x<=limit||pair.x>sorted[${capacity - 1}].x{continue;}
  ${unroll(
    (i) => `{
    let old=sorted[${i}];let before=pair.x<old.x;
    sorted[${i}]=select(select(old,pair,before),${local ? 'select(old,pair,pair.y<old.y)' : 'min(old,pair)'},old.x==pair.x);
    pair=select(select(pair,old,before),${local ? 'vec3u' : 'vec2u'}(INVALID),old.x==pair.x);
  }`
  )}
 }
 var more=n>${capacity}u && sorted[${capacity - 1}].x!=INVALID;
 n=min(n,${capacity}u);
 `;
}

// Separation can skip a long run of nearby depths, especially at grazing
// angles. If the sorted prefix runs out, select from the original hits again.
export function nextStackPair(
  inline: number,
  rescan: boolean,
  local: boolean,
  scaled = false
) {
  if (!rescan)
    return /*wgsl*/ `
 let selected=sorted[i];i++;
 let d=selected.x;let token=selected.y;
 if d==INVALID{i=n;break;}
 if d<=limit{continue;}`;
  return /*wgsl*/ `
 var selected=${local ? 'vec3u' : 'vec2u'}(INVALID);
 if i<n{
  selected=sorted[i];i++;
 }else{
  var link=headers[px].y;
  for(var t=0u;t<headers[px].x;t++){
   var candidate:${local ? 'vec3u' : 'vec2u'};
   if t<${inline}u{let slot=${scaled ? `cell.z+t*(arrayLength(&hits)/${inline}u)` : 'px+t*params.size.x*params.size.y'};candidate=${local ? 'vec3u(hits[slot],slot)' : 'hits[slot]'};}
   else{
    if link==0u{break;}
    let slot=link-1u;let item=pool.nodes[slot];link=item.next;candidate=${local ? 'vec3u(item.depth,item.token,arrayLength(&hits)+slot)' : 'vec2u(item.depth,item.token)'};
   }
   if candidate.x>limit && (candidate.x<selected.x || (candidate.x==selected.x && candidate.y<selected.y)){
    selected=candidate;
   }
  }
 }
 let d=selected.x;let token=selected.y;
 if d==INVALID{i=n;more=false;break;}
 if d<=limit{continue;}`;
}

export function depthFinish(
  common: string,
  packed: boolean,
  stack?: ReturnType<typeof stackLayout>,
  measure = false,
  rescan = false,
  local = false,
  experiment?: {
    inputs: string;
    order?: boolean;
    sort: string;
    next: string;
    setup?: string;
    entry?: string;
    output?: string;
    skip?: string;
    count?: string;
    inspect?: string;
  },
  scaled = false,
  ordered = false
) {
  const dst = scaled ? 'vec2i(dest.xy),dest.z' : 'p,layer';
  return /*wgsl*/ `
${common}
${ordered ? '@group(0)@binding(17)var<storage,read> faceOrder:array<u32>;' : ''}
${scaled ? '@group(0)@binding(16)var grid:texture_2d<u32>;' : ''}
${structs}
${viewBasisWGSL}
struct Projection{bounds:vec4f,map:vec4f,dims:vec4u,origin:vec4u,planes:array<vec4f,7>}
struct Chunk{lo:vec3f,first:u32,hi:vec3f,count:u32}
@group(0)@binding(0)var<uniform> params:Params;
${
  stack
    ? (experiment?.inputs ?? stackInputs)
    : `@group(0)@binding(1)var<storage,read> winners:array<u32>;
@group(0)@binding(2)var<storage,read> depths:array<u32>;
@group(0)@binding(3)var<storage,read> status:array<Pixel>;`
}
${measure ? '@group(0)@binding(13)var<storage,read_write> stats:array<atomic<u32>>;' : ''}
@group(0)@binding(4)var<storage,read> domains:array<Projection>;
@group(0)@binding(5)var<storage,read> chunks:array<Chunk>;
@group(0)@binding(6)var<storage,read> refs:array<vec2u>;
@group(0)@binding(7)var<storage,read> faces:array<Face>;
@group(0)@binding(8)var<storage,read> models:array<Model>;
@group(0)@binding(9)var<uniform> cameraInverse:mat4x4f;
@group(0)@binding(10)var front:texture_2d<${packed ? 'u32' : 'f32'}>;
@group(0)@binding(11)var outputMap:texture_storage_2d_array<${packed ? 'rgba32uint' : 'rgba32float'},write>;
${packed ? '' : '@group(0)@binding(12)var outputIds:texture_storage_2d_array<rg32uint,write>;'}
${
  local
    ? `struct Payload{words:array<vec4f,4>}
@group(0)@binding(14)var<storage,read> modelsByHit:array<Payload>;
@group(0)@binding(15)var outputModels:texture_storage_2d_array<rgba32float,write>;`
    : ''
}
// Supply the same projection fields used by the raster separation function.
struct Config{bounds:vec4f,map:vec4f,dims:vec4u,pad:vec4u,planes:array<vec4u,4>}
struct PassConfig{plane:u32}
var<private>config:Config;
var<private>raster:PassConfig;
${peelLimitWGSL(packed)}
@compute @workgroup_size(8,8)fn ${measure ? 'measureStack' : 'finish'}(${experiment?.entry ?? '@builtin(global_invocation_id)id:vec3u){'}
 if any(id.xy>=params.size){return;}
 let px=id.y*params.size.x+id.x;let base=px;let absolute=id.xy${stack ? '+vec2u(0u,params.phase)' : ''};let p=vec2i(absolute);
 ${scaled ? 'let cell=textureLoad(grid,p,0);if cell.x==0u{return;} let last=32u-countLeadingZeros(cell.x);' : ''}
 let head=textureLoad(front,p,0);
 let fd=${packed ? 'head.x' : 'bitcast<u32>(max(0.,head.w))'};
 var n=select(${stack ? (experiment?.count ?? 'headers[px].x') : 'status[px].count'},0u,${packed ? 'head.z==INVALID' : 'dot(head.xyz,head.xyz)==0.'});
 ${experiment?.setup ?? ''}
 var pixel=vec2f(0.);
 if n>1u{
  for(var i=0u;i<arrayLength(&domains);i++){
   let a=domains[i];let xy=absolute-a.origin.xy;
   if a.origin.z!=params.index || any(xy>=a.dims.xy){continue;}
   pixel=vec2f(xy)+.5;config.bounds=a.bounds;config.map=a.map;config.pad.x=a.dims.z;
   raster.plane=select(a.dims.w-1u,4u,a.dims.w==0u);
   if raster.plane<4u{
    config.planes[raster.plane]=a.dims;
    // Each auxiliary grid spans one camera axis and the depth axis.
    // span() reads dims.x for horizontal grids and dims.y for vertical.
    config.dims=vec4u(a.dims.x,a.dims.x,a.dims.y,K);
   }
   break;
  }
 }
 var limit=fd;
 if n>1u{limit=${packed ? 'head.w' : 'bitcast<u32>(peelLimit(pixel,head.w,head.xyz))'};}
 ${stack ? (experiment?.sort ?? sortStack(stack, measure, local, scaled)) : ''}
 var i=0u;
 for(var layer=0u;layer<K-1u;layer++){
  ${scaled ? 'if layer+1u>=last{break;}' : ''}
  ${experiment?.skip ?? ''}
  var h=vec4u(0u,INVALID,INVALID,0u);var normal=vec3f(0.);${local ? 'var model:Payload;' : ''}
  while i<n${stack && rescan ? ' || more' : ''}{
   ${
     stack
       ? (experiment?.next ??
         nextStackPair(stack.inline, rescan, local, scaled))
       : `let at=depthAt(base,i,params.size);i++;let d=depths[at];if d<=limit{continue;}
   let token=~winners[at];if token==INVALID{continue;}`
   }
   ${local ? 'model=modelsByHit[selected.z];' : ''}
   let refId=refs[token/${RASTER_CHUNK_TRIANGLES}u];
   let face=${ordered || experiment?.order ? 'faceOrder[' : ''}chunks[refId.x].first+token%${RASTER_CHUNK_TRIANGLES}u${ordered || experiment?.order ? ']' : ''};
   let m=models[refId.y].inverseWorld;
   normal=normalize(transpose(mat3x3f(m[0].xyz,m[1].xyz,m[2].xyz))*faces[face].plane.xyz);
   limit=bitcast<u32>(peelLimit(pixel,bitcast<f32>(d),normal));
   h=vec4u(d,face,refId.y,select(limit,0u,layer==K-2u));break;
  }
  ${experiment?.inspect ?? ''}
  ${experiment?.output ?? ''}
  ${
    scaled
      ? `
  if (cell.x&(2u<<layer))==0u{continue;}
  let dims=textureDimensions(outputMap);
  let addr=cell.y+countOneBits(cell.x&((2u<<layer)-1u));
  let dest=vec3u(addr%dims.x,(addr/dims.x)%dims.y,addr/(dims.x*dims.y));`
      : ''
  }
  ${local ? 'for(var j=0u;j<4u;j++){textureStore(outputModels,p,layer*4u+j,model.words[j]);}' : ''}
  ${
    packed
      ? `textureStore(outputMap,${dst},h);`
      : `textureStore(outputMap,${dst},vec4f(normal,bitcast<f32>(h.x)));
  textureStore(outputIds,${dst},vec4u(h.yz,0u,0u));`
  }
 }
}`;
}
