import { referenceDepth } from './sequential-reference';
import { tileBindings, classifyTiles } from './adaptive-tiles';
import { RASTER_CHUNK_TRIANGLES } from '../../src/rasterChunks';
import type { MarkMode } from './adaptive-marks';
import { viewBasisWGSL } from '../../src/cacheViews';
import { geometryMapShader } from '../../src/shaders/geometryMaps';

export function binShaders(
  k: number,
  packed: boolean,
  visibility: boolean,
  strict: boolean,
  textureCount: number,
  rows: number,
  neighbors = true,
  implicitCold = false,
  upper = false,
  compact = false,
  marking?: MarkMode,
  maskWords = 0,
  options:
    | { planar: boolean; backward: boolean; focus: boolean; scaled: boolean }
    | undefined = undefined
) {
  const {
    planar = false,
    backward = false,
    focus = false,
    scaled = false,
  } = options ?? {};
  const b = Math.ceil(k / 2);
  const marked = !!maskWords;
  const hybrid = marking === 'hybrid';
  const common = /*wgsl*/ `
const K=${k}u;
const B=${b}u;
const INF=0x7f7fffffu;
const INVALID=0xffffffffu;
// Half-open intervals in the monotonic bit representation of positive f32.
// Fragments share counts, extrema and spill metadata. Each payload has one writer.
struct MarkHit { x:u32,y:u32 }
struct Bin {lo:u32,hi:u32,n:atomic<u32>,low:atomic<u32>,high:atomic<u32>${hybrid ? ',hits:array<MarkHit,2>' : compact ? '' : ',spillHead:atomic<u32>,exhausted:atomic<u32>'}}
struct Hit {key:vec4u, normalAndZ:vec4f ${visibility ? ', model:array<vec4f,4>' : ''}}
// Link zero ends a chain. The allocator is striped to spread contention.
// Payloads are read only after rasterization, never by other fragments.
struct Spill {cursor:array<atomic<u32>,256>,previous:array<u32>}
struct Pixel {count:u32,uncertain:u32}
struct Params {size:vec2u,index:u32,phase:u32}
// Layer-major scratch keeps adjacent pixels together in each depth slice.
${scaled ? '@group(0)@binding(13)var<storage,read> addresses:array<u32>;' : ''}
fn binCount(px:u32)->u32{return ${scaled ? 'addresses[px]&15u' : 'B'};}
fn depthCount(px:u32)->u32{return min(K,2u*binCount(px));}
fn binAt(px:u32,i:u32,size:vec2u)->u32{return ${scaled ? '(addresses[px]>>4u)+i' : planar ? 'px+i*size.x*size.y' : 'px*B+i'};}
fn depthAt(px:u32,i:u32,size:vec2u)->u32{return ${scaled ? '(addresses[px]>>4u)*2u+i' : planar ? 'px+i*size.x*size.y' : 'px*K+i'};}
fn inRange(d:u32,lo:u32,hi:u32)->bool{return d>=lo && d<hi;}
`;
  function fragment(
    mode: 'materialize' | 'collect' | 'retry' | 'hardware' | 'fallback'
  ) {
    const materialize = mode === 'materialize';
    const discovery = marked && !materialize;
    const hardware = mode === 'hardware',
      fallback = mode === 'fallback';
    const record = `vec4u(d,v.face,v.object,bitcast<u32>(peelLimit(pixel,depth,normal)))`;
    const output = `vec4f(normal,v.clip.z)`;
    const row =
      hardware && rows > 1
        ? '(params.index%' + rows + 'u)*params.size.y'
        : undefined;
    const head = `let at=vec2u(v.clip.xy)-vec2u(0u,${row ?? '0u'});let px=at.x+at.y*params.size.x;let d=bitcast<u32>(max(0.,depth));`;
    return geometryMapShader(textureCount, packed, visibility, true, {
      rowOffset: row,
      acceptDepth: fallback ? referenceDepth(packed).acceptDepth : undefined,
      chunkToken: materialize || discovery,
      markedDraw:
        materialize && marked
          ? marking === 'chunks'
            ? 'chunks'
            : 'triangles'
          : undefined,
      declarations:
        (fallback ? referenceDepth(packed).declarations : '') +
        common.replace('@group(0)@binding(13)', '@group(1)@binding(4)') +
        `
 @group(1)@binding(0)var<uniform>params:Params;
 ${materialize ? '@group(1)@binding(1)var<storage,read_write> winners:array<atomic<u32>>;' : '@group(1)@binding(1)var<storage,read_write> bins:array<Bin>;'}
 @group(1)@binding(2)var<storage,read_write> candidates:array<${compact ? 'u32' : 'Hit'}>;
 @group(1)@binding(3)var<storage,read> status:array<Pixel>;
 ${scaled ? '' : '@group(1)@binding(4)var<storage,read_write> ' + (marked ? 'marks:array<atomic<u32>>' : 'spill:Spill') + ';'}`,
      output: hardware
        ? '@location(0) key:vec4u,@location(1) normalAndZ:vec4f'
        : undefined,
      result: hardware ? `Fragment(${record},${output}` : undefined,
      accepted:
        head +
        (materialize
          ? `
 // Bin scratch now holds one deterministic primitive token per selected depth.
 // Keep the hardware front draw independent of depth selection.
 if select((v.clip.z<1.),(v.clip.z>0.),${packed} || raster.plane==4u){
  for(var i=0u;i<status[px].count;i++){
   let index=depthAt(px,i,params.size);let z=candidates[index];
   if d==z{atomicMax(&winners[index],~v.token);break;}
   if d<z{break;}
  }
 }
 `
          : fallback
            ? `if status[px].uncertain==0u{discard;}`
            : hardware
              ? `if select(v.clip.z>=1.,v.clip.z<=0.,${packed} || raster.plane==4u){discard;}let j=px*B+params.index;if !inRange(d,bins[j].lo,bins[j].hi){discard;}`
              : `
 // A zeroed pixel on the initial draw has implicit cold intervals.
 // On subsequent draws zero instead means the pixel already resolved.
 let live=binCount(px);
 var startBin=0u;
 let cold=${implicitCold && mode === 'collect'} && live>0u && bins[binAt(px,0u,params.size)].hi==0u;
 if cold && live>1u{
  var t=depth/select(config.bounds.x,config.bounds.y,raster.plane<2u);
  if raster.plane==4u{
   t=(log(depth)-log(config.bounds.z))/(log(config.bounds.w)-log(config.bounds.z));
  }
  startBin=min(u32(clamp(t,0.,1.)*f32(live)),live-1u);
 }
 for(var i=startBin;i<live;i++){
  let j=binAt(px,i,params.size);
  if !cold && !inRange(d,bins[j].lo,bins[j].hi){continue;}
  if select(v.clip.z>=1.,v.clip.z<=0.,${packed} || raster.plane==4u){break;}
  ${
    discovery
      ? `
  let prevMin=~atomicMax(&bins[j].low,~d);
  let prevMax=atomicMax(&bins[j].high,d);
  let ticket=atomicAdd(&bins[j].n,1u);
  let bit=params.index*${maskWords * 32}u+${marking === 'chunks' ? 'v.token/' + RASTER_CHUNK_TRIANGLES + 'u' : 'v.token'};
  ${hybrid ? 'if ticket<2u{bins[j].hits[ticket]=MarkHit(d,bit);break;}' : ''}
  if d<=prevMin || d>=prevMax{atomicOr(&marks[bit>>5u],1u<<(bit&31u));}
  `
      : compact
        ? `atomicMax(&bins[j].low,~d);atomicMax(&bins[j].high,d);atomicAdd(&bins[j].n,1u);`
        : `let prevMin=~atomicMax(&bins[j].low,~d);
  let prevMax=atomicMax(&bins[j].high,d);
  let ticket=atomicAdd(&bins[j].n,1u);
  // A fragment strictly inside both running extrema cannot win. Keep ties
  // so ambiguous endpoints get the same treatment as in endpoint replay.
  if ticket>=2u && d>prevMin && d<prevMax{break;}
  let hit=Hit(${record},${output}${visibility ? ',array<vec4f,4>(quad.a,quad.b,quad.plane,quad.center)' : ''});
  if ticket==0u{candidates[j]=hit;}
  else{
   let stripe=(px^(px>>8u))&255u;
   let idx=atomicAdd(&spill.cursor[stripe],1u)*256u+stripe;
   if idx<arrayLength(&spill.previous){
    spill.previous[idx]=atomicExchange(&bins[j].spillHead,idx+1u);
    candidates[params.size.x*params.size.y*B+idx]=hit;
   }else{atomicStore(&bins[j].exhausted,1u);}
  }`
  }
  break;
 }
 `),
    });
  }

  const setup = /*wgsl*/ `
${common}
${viewBasisWGSL}
struct Projection{bounds:vec4f,map:vec4f,dims:vec4u,origin:vec4u,planes:array<vec4f,7>}
@group(0)@binding(0)var<uniform>params:Params;
@group(0)@binding(1)var<storage,read_write> bins:array<Bin>;
@group(0)@binding(2)var<storage,read_write> status:array<Pixel>;
@group(0)@binding(3)var<storage,read> domains:array<Projection>;
@group(0)@binding(4)var<storage,read_write> prediction:array<atomic<u32>>;
@group(0)@binding(5)var old:texture_2d_array<${packed ? 'u32' : 'f32'}>;
@group(0)@binding(6)var<uniform> delta:mat4x4f;

${warpProjection}
@compute @workgroup_size(8,8)fn predict(@builtin(global_invocation_id)id:vec3u){
 let plane=domains[params.index];let size=plane.dims.xy;
 if any(id.xy>=size){return;}
 let uv=(vec2f(id.xy)+.5)/vec2f(size);
 for(var i=0u;i<K;i++){
  let r=textureLoad(old,vec2i(id.xy+plane.origin.xy),i,0);
  ${packed ? 'if r.z==INVALID{break;}let depth=bitcast<f32>(r.x);' : 'if dot(r.xyz,r.xyz)==0.{break;}let depth=r.w;'}
  let mapped=warp(plane,uv,depth,false);let screen=mapped.xy;let z=mapped.z;
  if z<=0.||any(screen<vec2f(0))||any(screen>=vec2f(1)){continue;}
  let dst=vec2u(screen*vec2f(size))+plane.origin.xy;
  atomicMax(&prediction[(dst.y*params.size.x+dst.x)*K+i],bitcast<u32>(z));
 }
}

fn reset(j:u32,lo:u32,hi:u32){
 bins[j].lo=lo;bins[j].hi=hi;atomicStore(&bins[j].n,0u);
 atomicStore(&bins[j].low,INF);atomicStore(&bins[j].high,0u);
 ${compact ? '' : 'atomicStore(&bins[j].spillHead,0u);atomicStore(&bins[j].exhausted,0u);'}
}
// Pick one coherent stack from the reprojected grid. Never read initialized
// bins here: adjacent workgroups may still be building them. Reject atlas seams.
// Each 8x8 group reads its own predictions and a one-pixel halo once.
var<workgroup> hints:array<vec2f,100>;
fn cacheHint(xy:vec2u,plane:Projection,slot:u32){
 if any(xy>=plane.dims.xy){return;}
 let at=xy+plane.origin.xy;let px=at.y*params.size.x+at.x;
 let camera=plane.dims.w==0u;
 let low=select(0.,plane.bounds.z,camera);
 let high=select(select(plane.bounds.x,plane.bounds.y,plane.dims.w<3u),plane.bounds.w,camera);
 var count=0u;var nearest=high;
 for(var i=0u;i<K;i++){
  let d=bitcast<f32>(atomicLoad(&prediction[px*K+i]));
  if d>low && d<high{count++;nearest=min(nearest,d);}
 }
 hints[slot]=vec2f(f32(count),select(0.,nearest,count>0u));
}
fn donor(id:vec2u,plane:Projection,own:f32)->u32{
 let offsets=array<vec2i,8>(vec2i(-1,0),vec2i(1,0),vec2i(0,-1),vec2i(0,1),
   vec2i(-1,-1),vec2i(1,-1),vec2i(-1,1),vec2i(1,1));
 var best=INVALID;var cost=1e10;
 for(var j=0u;j<8u;j++){
  let q=vec2u(vec2i(id%8u)+vec2i(1)+offsets[j]);
  let hint=hints[q.y*10u+q.x];
  let count=u32(hint.x);let nearest=hint.y;
  if count<3u{continue;}
  let xy=vec2u(vec2i(id)+offsets[j]);
  let at=xy+plane.origin.xy;let px=at.y*params.size.x+at.x;
  // Prefer similar front depths, then fuller stacks and axial neighbors.
  let error=select(0.,abs(nearest-own)/max(nearest,own),own>0.);
  let score=error+0.001*f32(K-count)+select(0.,0.0005,j>=4u);
  if score<cost{best=px;cost=score;}
 }
 return best;
}
@compute @workgroup_size(8,8)fn initialize(@builtin(global_invocation_id)id:vec3u,@builtin(local_invocation_index)lane:u32){
 let plane=domains[params.index];
 ${
   backward
     ? ''
     : ` if params.phase!=0u && ${neighbors} && B>1u{
  for(var slot=lane;slot<100u;slot+=64u){
   cacheHint((id.xy/8u)*8u+vec2u(slot%10u,slot/10u)-vec2u(1),plane,slot);
  }
  workgroupBarrier();
 }
`
 }
 if any(id.xy>=plane.dims.xy){return;}
 let at=id.xy+plane.origin.xy;let px=at.y*params.size.x+at.x;
 status[px]=Pixel(0u,0u);
 let live=binCount(px);if live<2u && ${scaled}{return;}
 let camera=plane.dims.w==0u;
 let low=select(0.,log(plane.bounds.z),camera);
 let high=select(select(plane.bounds.x,plane.bounds.y,plane.dims.w<3u),log(plane.bounds.w),camera);
 var depths:array<f32,K>;var n=0u;
 if params.phase!=0u{
  ${
    backward
      ? `
  // One inverse warp seeded by the previous front depth. Read a single
  // coherent stack, then express each measured depth in the current view.
  // This only places cuts. All new fragments remain eligible.
  let seed=textureLoad(old,at,0,0);
  ${packed ? 'if seed.z==INVALID{return;}let guess=bitcast<f32>(seed.x);' : 'if dot(seed.xyz,seed.xyz)==0.{return;}let guess=seed.w;'}
  let size=vec2f(plane.dims.xy);
  let prev=warp(plane,(vec2f(id.xy)+.5)/size,guess,true);
  if prev.z>0. && all(prev.xy>=vec2f(0)) && all(prev.xy<vec2f(1)){
   let uv=vec2u(prev.xy*size);
   for(var i=0u;i<K;i++){
    let r=textureLoad(old,uv+plane.origin.xy,i,0);
    ${packed ? 'if r.z==INVALID{break;}let depth=bitcast<f32>(r.x);' : 'if dot(r.xyz,r.xyz)==0.{break;}let depth=r.w;'}
    let d=warp(plane,(vec2f(uv)+.5)/size,depth,false).z;if d<=0.{continue;}
  `
      : `  var src=px;
  if ${neighbors} && B>1u{
   let hint=hints[(id.y%8u+1u)*10u+id.x%8u+1u];
   if hint.x<3.{src=donor(id.xy,plane,hint.y);}
  }
  if src!=INVALID{
   for(var i=0u;i<K;i++){
    let d=bitcast<f32>(atomicLoad(&prediction[src*K+i]));if d<=0.{continue;}
`
  }
    let z=select(d,log(d),camera);if z<=low||z>=high{continue;}
    var j=n;while j>0u && z<depths[j-1u]{depths[j]=depths[j-1u];j--;}
    depths[j]=z;n++;
   }
  }
 }
 if ${implicitCold} && n<${focus ? '1u' : '3u'}{return;}
 var edge:array<f32,B+1u>;edge[0]=low;var used=1u;
 for(var i=2u;i<n && used<live;i+=2u){edge[used]=${upper ? 'depths[i]' : '(depths[i-1u]+depths[i])*.5'};used++;}
 ${
   focus
     ? `
 // Spend spare boundaries on guards around the predicted stack. Unknown
 // nearer and farther depths remain represented by the outer bins.
 let guard=(high-low)*0.005;
 if used<live && depths[n-1u]+guard<high{
  edge[used]=depths[n-1u]+guard;used++;
 }
 if used<live && depths[0]-guard>low{
  for(var i=used;i>1u;i--){edge[i]=edge[i-1u];}
  edge[1]=depths[0]-guard;used++;
 }`
     : ''
 }
 edge[used]=high;
 if used==1u{
  for(var i=1u;i<live;i++){edge[i]=mix(low,high,f32(i)/f32(live));}
  edge[live]=high;
 }else{
  while used<live{
   var best=0u;for(var i=1u;i<used;i++){if edge[i+1u]-edge[i]>edge[best+1u]-edge[best]{best=i;}}
   for(var i=used;i>best;i--){edge[i+1u]=edge[i];}
   edge[best+1u]=(edge[best]+edge[best+2u])*.5;used++;
  }
 }
 var start=0u;for(var i=0u;i<live;i++){
  let end=select(bitcast<u32>(select(edge[i+1u],exp(edge[i+1u]),camera)),INF,i+1u==live);
  // Move the cut one representable depth below the upper prediction.
  ${upper ? 'let cut=select(end,end-1u,n>=3u && i+1u<B && end>start+1u);' : 'let cut=end;'}
  ${implicitCold ? 'let j=binAt(px,i,params.size);bins[j].lo=start;bins[j].hi=cut;' : 'reset(px*B+i,start,cut);'}
  start=cut;
 }
}
`;

  const gather = /*wgsl*/ `
${common}
@group(0)@binding(0)var<uniform> params:Params;
@group(0)@binding(1)var<storage,read_write> bins:array<Bin>;
@group(0)@binding(2)var<storage,read_write> candidates:array<Hit>;
@group(0)@binding(3)var keys:texture_2d<u32>;
@group(0)@binding(4)var normals:texture_2d<f32>;
@group(0)@binding(5)var counts:texture_2d<u32>;
${visibility ? '@group(0)@binding(6)var models:texture_2d_array<f32>;' : ''}
@compute @workgroup_size(8,8)fn capture(@builtin(global_invocation_id)id:vec3u){
 if any(id.xy>=params.size){return;}
 let p=vec2i(id.xy+vec2u(0u,(params.index%${rows}u)*params.size.y));let j=(id.y*params.size.x+id.x)*B+params.index;
 let key=textureLoad(keys,p,0);
 if params.phase==0u{
  let n=min(3u,textureLoad(counts,p,0).x);
  atomicStore(&bins[j].n,n);atomicStore(&bins[j].low,key.x);
 }else{atomicStore(&bins[j].high,key.x);}
 candidates[j*2u+params.phase]=Hit(key,textureLoad(normals,p,0)${visibility ? ',array<vec4f,4>(textureLoad(models,p,0,0),textureLoad(models,p,1,0),textureLoad(models,p,2,0),textureLoad(models,p,3,0))' : ''});
}
`;

  const summary = /*wgsl*/ `
${common}
@group(0)@binding(0)var<uniform> params:Params;
@group(0)@binding(1)var<storage,read_write> bins:array<Bin>;
@group(0)@binding(2)var<storage,read> status:array<Pixel>;
@group(0)@binding(3)var dst:texture_storage_2d<rg32float,write>;
@group(0)@binding(4)var src:texture_2d<f32>;
var<workgroup> tile:array<vec2f,64>;
@compute @workgroup_size(8,8)fn summarize(@builtin(global_invocation_id)id:vec3u,@builtin(local_invocation_index)i:u32){
 var span=vec2f(3.402823e38);
 if all(id.xy<params.size){
  let px=id.y*params.size.x+id.x;
  if params.phase==3u{
   if status[px].uncertain!=0u{span=vec2f(0.,-3.402823e38);}
  }else{
   for(var a=0u;a<B;a++){
    if params.phase==1u && a!=params.index{continue;}
    let j=px*B+a;
    let lo=bins[j].lo;let hi=bins[j].hi;
    if lo<hi{span=min(span,vec2f(bitcast<f32>(lo),-bitcast<f32>(hi)));}
   }
  }
 }
 tile[i]=span;workgroupBarrier();
 for(var s=32u;s>0u;s>>=1u){
  if i<s{tile[i]=min(tile[i],tile[i+s]);}
  workgroupBarrier();
 }
 if i==0u{textureStore(dst,vec2i(id.xy/8u),vec4f(tile[0],0,0));}
}
// Fold the odd last row/column into the outer texel, as in rasterDepthBounds.
@compute @workgroup_size(8,8)fn reduce(@builtin(global_invocation_id)id:vec3u){
 let size=textureDimensions(dst);if any(id.xy>=size){return;}
 let begin=id.xy*2u;let end=select(begin+2u,textureDimensions(src),id.xy+1u==size);
 var v=vec2f(3.402823e38);
 for(var y=begin.y;y<end.y;y++){for(var x=begin.x;x<end.x;x++){v=min(v,textureLoad(src,vec2u(x,y),0).xy);}}
 textureStore(dst,vec2i(id.xy),vec4f(v,0,0));
}
`;

  function resolve(fragmentMode: boolean, metrics: boolean) {
    return /*wgsl*/ `
${common}
@group(0)@binding(0)var<uniform> params:Params;
@group(0)@binding(1)var<storage,read_write> bins:array<Bin>;
@group(0)@binding(2)var<storage,read> candidates:array<Hit>;
@group(0)@binding(3)var<storage,read_write> saved:array<Hit>;
@group(0)@binding(4)var<storage,read_write> status:array<Pixel>;
@group(0)@binding(5)var front:texture_2d<${packed ? 'u32' : 'f32'}>;
${packed ? '' : '@group(0)@binding(6)var identity:texture_2d<u32>;'}
${metrics ? '@group(0)@binding(7)var<storage,read_write> stats:array<atomic<u32>>;' : ''}
${
  fragmentMode
    ? `
@group(0)@binding(8)var<storage,read_write> spill:Spill;
${tileBindings}
// Select indices into immutable records. INVALID means absent, INVALID-1
// denotes a depth tie. The first record is inline to avoid contention.
fn endpoints(j:u32,lo:u32,hi:u32)->vec2u{
 var found=vec2u(INVALID);var cursor=atomicLoad(&bins[j].spillHead);
 var index=j;
 loop{
  let d=candidates[index].key.x;
  if d==lo{found.x=select(INVALID-1u,index,found.x==INVALID);}
  else if d==hi{found.y=select(INVALID-1u,index,found.y==INVALID);}
  if cursor==0u{break;}
  index=params.size.x*params.size.y*B+cursor-1u;
  cursor=spill.previous[cursor-1u];
 }
 return found;
}
`
    : ''
}
fn before(a:vec4u,b:vec4u)->bool{
 return a.x<b.x || (a.x==b.x && (a.z<b.z || (a.z==b.z && a.y<b.y)));
}
// Merge a newly discovered endpoint into the bounded sorted list. Keep
// payloads together, including their own threshold and local quad model.
fn insertHit(px:u32,n:u32,h:Hit)->u32{
 let offset=px*K;var i=n;
 while i>0u && before(h.key,saved[offset+i-1u].key){i--;}
 if i==K{if ${strict}{status[px].uncertain=1u;}return n;}
 if i>0u && saved[offset+i-1u].key.x==h.key.x{
  ${strict ? 'status[px].uncertain=1u;' : ''}
  return n;
 }
 if i<n && saved[offset+i].key.x==h.key.x{
  ${strict ? 'status[px].uncertain=1u;' : ''}
  saved[offset+i]=h;return n;
 }
 if n==K && ${strict}{status[px].uncertain=1u;}
 for(var j=min(n,K-1u);j>i;j--){saved[offset+j]=saved[offset+j-1u];}
 saved[offset+i]=h;return min(n+1u,K);
}
fn priority(v:vec2u)->f32{
 let a=bitcast<f32>(v.x);return (bitcast<f32>(v.y)-a)/(1.+a);
}
fn classify(id:vec3u){
 if any(id.xy>=params.size){return;}
 let px=id.y*params.size.x+id.x;let p=vec2i(id.xy);
 let head=textureLoad(front,p,0);
 ${packed ? 'let fid=head.yz;let fd=head.x;' : 'let fid=textureLoad(identity,p,0).xy;let fd=bitcast<u32>(max(0.,head.w));'}
 if fid.y==INVALID{
  for(var a=0u;a<B;a++){bins[px*B+a].hi=0u;}
  status[px]=Pixel(0u,0u);return;
 }
 if params.index>0u && bins[px*B].hi==0u{return;}
 var next:array<vec2u,B>;var open=0u;var n=status[px].count;
 ${metrics ? 'atomicAdd(&stats[params.index*4u],1u);' : ''}
 for(var i=0u;i<B;i++){
  let j=px*B+i;let count=min(3u,atomicLoad(&bins[j].n));
  let lo=${fragmentMode ? '~' : ''}atomicLoad(&bins[j].low);let hi=atomicLoad(&bins[j].high);
  bins[j].hi=0u;
  if count==0u{continue;}
  var gap=lo;
  ${
    fragmentMode
      ? `
  var winners=vec2u(j,INVALID);
  if count>1u{
   if atomicLoad(&bins[j].exhausted)!=0u{
    ${metrics ? 'atomicAdd(&stats[params.index*4u+3u],1u);' : ''}
    // Retry the entire measured span when scratch capacity runs out.
    // Exact mode falls back if still open after the last round.
    next[open]=vec2u(lo,hi+1u);open++;
    continue;
   }
   if count==2u{
    winners.y=params.size.x*params.size.y*B+atomicLoad(&bins[j].spillHead)-1u;
   }else{winners=endpoints(j,lo,hi);}
  }`
      : ''
  }
  for(var slot=0u;slot<min(count,2u);slot++){
   ${
     fragmentMode
       ? `
    let idx=winners[slot];
    if idx>=INVALID-1u{if ${strict}{status[px].uncertain=1u;}continue;}
    let h=candidates[idx];`
       : 'let h=candidates[j*2u+slot];'
   }
   if h.key.z==INVALID || h.key.x<fd{if ${strict}{status[px].uncertain=1u;}continue;}
   if h.key.x==lo{gap=h.key.w;}
   if h.key.x==fd && any(h.key.yz!=fid){if ${strict}{status[px].uncertain=1u;}continue;}
   n=insertHit(px,n,h);
  }
  if count>=3u{
   if ${!fragmentMode} || hi<lo || gap==lo{if ${strict}{status[px].uncertain=1u;}}
   // Previously selected extrema are excluded from the next draw. Only
   // suppress the near span when it belongs to the certified first hit.
   let start=select(lo,gap,lo==fd);
   if hi>start+1u{next[open]=vec2u(start+1u,hi);open++;}
  }
 }
 let base=px*K;
 if n==0u || any(saved[base].key.xyz!=vec3u(fd,fid)){
   if ${strict}{status[px].uncertain=1u;}
 }
 // Adjacent layers with near-equal hardware depth, skipped thresholds or
 // different helper-lane acceptance require conventional peeling for parity.
 var outCount=0u;var limit=fd;
 for(var i=0u;i<n;i++){
  let r=saved[base+i];
  if r.key.x==fd{limit=r.key.w;continue;}
  if r.key.x<=limit{if ${strict}{status[px].uncertain=1u;}continue;}
  if ${strict} && i>0u{
   let prev=saved[base+i-1u].normalAndZ.w;
   let z=r.normalAndZ.w;
   if abs(z-prev)<1e-7 || select(z>=prev,z<=prev,params.phase>=2u){status[px].uncertain=1u;}
  }
  outCount++;limit=r.key.w;
 }
 if outCount+1u>=K{
  var left=0u;
  for(var i=0u;i<open;i++){
   if next[i].x<=saved[base+K-1u].key.x{next[left]=next[i];left++;}
  }
  open=left;
 }
 status[px].count=n;
 ${metrics ? 'if open!=0u{atomicAdd(&stats[params.index*4u+1u],1u);}' : ''}
 if (params.phase&1u)!=0u || open==0u{
  if ${strict} && (open!=0u || (${visibility} && n>1u)){status[px].uncertain=1u;}
  ${metrics ? 'if status[px].uncertain!=0u{atomicAdd(&stats[params.index*4u+2u],1u);}' : ''}
  return;
 }
 // Spend spare bins on large, near intervals first.
 if open>0u{
  while open<B{
   var best=0u;
   for(var i=1u;i<open;i++){if priority(next[i])>priority(next[best]){best=i;}}
   let span=next[best];let mid=bitcast<u32>((bitcast<f32>(span.x)+bitcast<f32>(span.y))*.5);
   if mid<=span.x||mid>=span.y{break;}
   next[best].y=mid;next[open]=vec2u(mid,span.y);open++;
  }
 }
 for(var i=0u;i<B;i++){
  let j=px*B+i;bins[j].lo=next[i].x;bins[j].hi=next[i].y;
  ${fragmentMode ? 'if i<open{atomicMax(&nearBits,~next[i].x);atomicMax(&farBits,next[i].y);}' : ''}
  atomicStore(&bins[j].n,0u);atomicStore(&bins[j].low,${fragmentMode ? '0u' : 'INF'});atomicStore(&bins[j].high,0u);
  atomicStore(&bins[j].spillHead,0u);atomicStore(&bins[j].exhausted,0u);
 }
}
@compute @workgroup_size(8,8)fn refine(@builtin(workgroup_id)group:vec3u,@builtin(local_invocation_id)lane:vec3u){
 ${
   fragmentMode
     ? `
${classifyTiles}`
     : 'classify(group*8u+lane);'
 }
}
@group(0)@binding(8)var outputMap:texture_storage_2d_array<${packed ? 'rgba32uint' : 'rgba32float'},write>;
${packed ? '' : '@group(0)@binding(9)var outputIds:texture_storage_2d_array<rg32uint,write>;'}
${visibility ? '@group(0)@binding(10)var outputModels:texture_storage_2d_array<rgba32float,write>;' : ''}
@compute @workgroup_size(8,8)fn finish(@builtin(global_invocation_id)id:vec3u){
 if any(id.xy>=params.size){return;}
 let px=id.y*params.size.x+id.x;let p=vec2i(id.xy);
 let head=textureLoad(front,p,0);let fd=${packed ? 'head.x' : 'bitcast<u32>(max(0.,head.w))'};
 let n=select(status[px].count,0u,status[px].uncertain!=0u);
 var i=0u;var limit=fd;
 for(var layer=0u;layer<K-1u;layer++){
  var h:Hit;h.key=vec4u(0u,INVALID,INVALID,0u);
  while i<n{
   let v=saved[px*K+i];i++;
   if v.key.x==fd{limit=v.key.w;continue;}
   if v.key.x<=limit{continue;}
   h=v;limit=h.key.w;break;
  }
  ${
    packed
      ? `if layer==K-2u{h.key.w=0u;}textureStore(outputMap,p,layer,h.key);`
      : `
  textureStore(outputMap,p,layer,vec4f(h.normalAndZ.xyz,bitcast<f32>(h.key.x)));
  textureStore(outputIds,p,layer,vec4u(h.key.yz,0u,0u));`
  }
  ${visibility ? `for(var m=0u;m<4u;m++){textureStore(outputModels,p,layer*4u+m,h.model[m]);}` : ''}
 }
}
`;
  }
  return { common, setup, fragment, gather, resolve, summary };
}

export const warpProjection = /*wgsl*/ `fn warp(plane:Projection,uv:vec2f,depth:f32,back:bool)->vec3f{
 let kind=plane.dims.w;let ext=plane.bounds.xy;
 let xy=uv*2.-1.;let sign=select(-1.,1.,kind%2u==1u);
  var p=vec3f(xy*ext*depth,depth);
  if kind!=0u{
   let z=(plane.map.x+plane.bounds.z)*exp(uv.y*plane.map.y)-plane.map.x;
   p=select(vec3f(sign*depth,xy.x*ext.y,1),vec3f(xy.x*ext.x,sign*depth,1),kind<3u)*z;
  }
  let a=cacheFromView(p,plane.dims.z);let v=vec3f(a.xy,-a.z);
  var q=(delta*vec4f(v,1)).xyz;
  if back{q=transpose(mat3x3f(delta[0].xyz,delta[1].xyz,delta[2].xyz))*(v-delta[3].xyz);}
  let t=cacheViewPoint(vec3f(q.xy,-q.z),plane.dims.z);
  if t.z<plane.bounds.z||t.z>plane.bounds.w{return vec3f(0);}
  var screen=(t.xy/t.z/ext*.5+.5);var z=t.z;
  if kind!=0u{
   screen=vec2f(select(screen.y,screen.x,kind<3u),log((plane.map.x+t.z)/(plane.map.x+plane.bounds.z))/plane.map.y);
   z=sign*select(t.x,t.y,kind<3u)/t.z;
  }

  return vec3f(screen,z);
}
`;
