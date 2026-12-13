import { atlasWGSL } from './stack-atlas';
import { geometryMapShader } from '../../src/shaders/geometryMaps';
import { depthFinish } from '../../src/shaders/fragmentStack';

export const labTokens =
  /^lab(?:\+(?:spillonly|slack(?:25|50|100)|nearfirst|prior|confirm|warpbound|native|fit|floor16|tail|sparse|pack|thin|morton|area|longest|split|mixed|mask|reject(?:0|2|4|K)|guard|rank|slots|double|wide|plus|simple|tiles|cap(?:0|2|4|8)|short|block[248]|page[248]|tilepool|budget|pool(?:[1-9]|1[0-9]|2[0-9]|3[0-2])|r[123]|scale(?:50|75|875|100)|mid|upper|early))*$/;
export function labOptions(name: string, k: number) {
  if (!labTokens.test(name)) throw Error('Unknown stack experiment ' + name);
  const tokens = name.split('+'),
    has = (t: string) => tokens.includes(t);
  const find = (t: string) =>
    tokens.find((x) => x.startsWith(t))?.slice(t.length);
  const inline = has('floor16')
    ? Math.max(16, 2 * k)
    : has('wide') || has('double')
      ? 2 * k
      : has('plus')
        ? k + 4
        : k;
  const slots = has('slots') || has('double');
  if (has('floor16') && slots)
    throw Error('The inline floor uses unsorted slots');
  const reject = find('reject');
  const temporal = has('mid') || has('upper');
  const grouped = has('rank');
  if (has('tail') && (!temporal || slots || reject !== '0'))
    throw Error('Tail needs predicted K rejection without dedicated slots');
  const scaling = Number(
    find('r')?.match(/^[123]$/)?.[0] ??
      tokens.find((x) => /^r[123]$/.test(x))?.slice(1) ??
      0
  );
  const pack = scaling === 2 || has('pack');
  if (has('sparse') && scaling !== 3) throw Error('Sparse stacks require R3');
  if (pack && !scaling) throw Error('Packing requires a scaled grid');
  if (has('fit') && !has('sparse'))
    throw Error('Strip fitting needs compact hit indices');
  const history =
    has('spillonly') || has('prior') || has('confirm') || has('warpbound');
  if (history && (!has('thin') || temporal || slots))
    throw Error('History cutoff needs the scaled thin stack');
  if (has('nearfirst') && (has('split') || has('mixed')))
    throw Error('Depth sort cannot interleave material ranges');
  const masked =
    slots ||
    grouped ||
    !!reject ||
    has('mask') ||
    has('guard') ||
    (scaling === 3 && !has('thin')) ||
    temporal;
  if (has('thin') && (masked || scaling !== 3))
    throw Error('thin needs R3 and no mask');
  if (temporal && inline > k && slots)
    throw Error('Prediction provides K bins');
  const block = Number(find('block') || find('page') || 1);
  const tilePool = has('tilepool');
  const extra = Number(find('pool') || (inline >= 2 * k ? 5 : 7));
  const bytes = 4 + block * 8;
  const scale = Number(find('scale') ?? 75);
  const cluster =
    tokens.find((x) => ['morton', 'area', 'longest'].includes(x)) ?? '';
  const split = has('split') || has('mixed');
  return {
    nearFirst: has('nearfirst'),
    spillOnly: has('spillonly'),
    margin: 1 + Number(find('slack') ?? 8) * 0.01,
    history,
    confirm: has('confirm'),
    warpBound: has('warpbound'),
    native: has('native'),
    pack,
    cluster,
    split,
    mixed: has('mixed'),
    order: split || !!cluster,
    name,
    k,
    inline,
    extra,
    capacity: k + Number(find('cap') ?? 4),
    slots,
    masked,
    bins: slots ? inline : temporal ? k + Number(has('tail')) : 32,
    threshold:
      reject === 'K'
        ? 2 * k
        : reject
          ? k + Number(reject)
          : has('guard')
            ? k
            : 0,
    guard: has('guard'),
    grouped,
    simple: has('simple'),
    tiles: has('tiles'),
    short: has('short'),
    early: has('early'),
    block,
    bytes,
    tilePool,
    pages: !!find('page'),
    budget: has('budget'),
    header: masked || has('confirm') ? 12 : 8,
    sparse: has('sparse'),
    fit: has('fit'),
    scaling,
    temporal,
    upper: has('upper'),
    scale: scale === 875 ? 0.875 : scale / 100,
  };
}
export type Lab = ReturnType<typeof labOptions>;
// Each scissored draw reuses the same scratch. Unrequested pixels never
// access the inline stack, including when hardware selects a visible front.
export function stackOffsets(mask: Uint16Array, bandPixels: number) {
  const index = new Uint32Array(mask.length);
  let n = 0,
    capacity = 1;
  for (let i = 0; i < mask.length; i++) {
    if (i % bandPixels === 0) n = 0;
    if (mask[i]) {
      index[i] = n++;
      capacity = Math.max(capacity, n);
    }
  }
  return { index, capacity };
}

export function labSizes(o: Lab, pixels: number, local: boolean) {
  const pages = Math.max(
    1024,
    Math.floor(o.extra * pixels * (o.budget ? 12 / o.bytes : 1 / o.block))
  );
  return [
    o.header * pixels,
    8 * pixels * o.inline,
    1024 + pages * o.bytes,
    ...(local ? [64 * (pixels * o.inline + pages * o.block)] : []),
  ];
}
const pool = (o: Lab, write: boolean) => `
struct Pool{cursor:array<${write ? 'atomic<u32>' : 'u32'},256>,data:array<u32>}
struct Header{count:${write ? 'atomic<u32>' : 'u32'},head:${write ? 'atomic<u32>' : 'u32'},${o.masked || o.confirm ? 'mask:' + (write ? 'atomic<u32>' : 'u32') : ''}}
fn offset(page:u32,index:u32)->u32{
 return ${o.pages ? 'index*(arrayLength(&pool.data)/' + o.bytes / 4 + 'u)*2u+page*2u' : 'page*' + o.bytes / 4 + 'u+index*2u'};
}
fn linkAt(page:u32)->u32{
 return ${o.pages ? '(arrayLength(&pool.data)/' + o.bytes / 4 + 'u)*' + 2 * o.block + 'u+page' : 'page*' + o.bytes / 4 + 'u+' + 2 * o.block + 'u'};
}
`;
// Each packed head is (page * capacity + occupied). Only the CAS winner
// appends to an existing page. Contention opens a new page without spinning.
// Its link preserves the old page's exact length, including partial pages.
function allocate(o: Lab) {
  return `
 let stripe=(px^(px>>8u))&255u;
 var item=0xffffffffu;
 ${
   o.block > 1
     ? `
 let old=atomicLoad(&headers[px].head);
 if old%${o.block}u!=0u && atomicCompareExchangeWeak(&headers[px].head,old,old+1u).exchanged{item=old;}`
     : ''
 }
 if item==0xffffffffu{
  let capacity=arrayLength(&pool.data)/${o.bytes / 4}u;
  ${
    o.tilePool
      ? `
  let tile=px/64u;
  let localIndex=atomicAdd(&tiles[tile],1u);
  let perTile=capacity/2u/arrayLength(&tiles);
  var page=tile*perTile+localIndex;
  if localIndex>=perTile{page=perTile*arrayLength(&tiles)+atomicAdd(&pool.cursor[stripe],1u)*256u+stripe;}
  `
      : `let page=atomicAdd(&pool.cursor[stripe],1u)*256u+stripe;`
  }
  if page<capacity{
   item=page*${o.block}u;
   pool.data[linkAt(page)]=atomicExchange(&headers[px].head,item+1u);
  }
 }
 if item!=0xffffffffu{
  let ptr=offset(item/${o.block}u,item%${o.block}u);
  pool.data[ptr]=d;pool.data[ptr+1u]=v.token;
  ${''}
 }
`;
}
function binIndex(o: Lab, depth: string, idx: string) {
  if (o.temporal) return `predictedBin(${idx},${depth})`;
  return `min(${o.bins - 1}u,u32(${o.bins}.0*clamp(select(${depth}/select(config.bounds.y,config.bounds.x,raster.plane<2u),log(max(${depth},config.bounds.z)/config.bounds.z)/log(config.bounds.w/config.bounds.z),raster.plane==4u),0.,1.)))`;
}
function prediction(o: Lab, group: number, binding: number) {
  return o.history && group === 1
    ? '@group(1)@binding(8)var<storage,read> predictions:array<u32>;'
    : o.temporal
      ? `
 @group(${group})@binding(${binding})var<storage,read> predictions:array<u32>;
 fn predictedBin(px:u32,d:f32)->u32{
 var b=0u;
 for(var j=0u;j<${o.bins - 1}u;j++){b+=u32(bitcast<u32>(d)>=predictions[px*${o.bins - 1}u+j]);}
 return b;
 }`
      : '';
}
export function labFragment(
  o: Lab,
  textures: number,
  packed: boolean,
  local: boolean,
  direct: boolean,
  measure: boolean,
  materialClass?: number
) {
  const record = allocate(o)
    .replace(
      'let old=atomicLoad(&headers[px].head);',
      measure
        ? 'let old=atomicLoad(&headers[px].head);if old%' +
            o.block +
            'u!=0u{atomicAdd(&stats[1115],1u);}'
        : 'let old=atomicLoad(&headers[px].head);'
    )
    .replace(
      'exchanged{item=old;',
      measure
        ? 'exchanged{item=old;atomicAdd(&stats[1116],1u);'
        : 'exchanged{item=old;'
    )
    .replace(
      'if item==0xffffffffu{',
      measure
        ? 'if item==0xffffffffu{atomicAdd(&stats[47],1u);'
        : 'if item==0xffffffffu{'
    )
    .replace(
      'let ptr=offset(item',
      measure
        ? 'atomicAdd(&stats[12],1u);let ptr=offset(item'
        : 'let ptr=offset(item'
    )
    .replace(
      'pool.data[ptr+1u]=v.token;',
      `pool.data[ptr+1u]=v.token;${local ? 'modelsByHit[arrayLength(&hits)+item]=quad;' : ''}`
    );
  return geometryMapShader(textures, packed, local, true, {
    direct,
    chunkToken: true,
    order: o.order,
    materialClass,
    declarations: `
  ${pool(o, true)}
  ${o.order ? '@group(1)@binding(9)var<storage,read> faceOrder:array<u32>;' : ''}
  ${o.sparse ? '@group(1)@binding(10)var<storage,read> stackIndex:array<u32>;' : ''}
  @group(1)@binding(0)var<uniform> region:vec4u;
  @group(1)@binding(1)var<storage,read_write> headers:array<Header>;
  @group(1)@binding(2)var<storage,read_write> hits:array<vec2u>;
  @group(1)@binding(3)var<storage,read_write> pool:Pool;
  ${local ? '@group(1)@binding(4)var<storage,read_write> modelsByHit:array<VRModel>;' : ''}
  ${measure ? '@group(1)@binding(5)var<storage,read_write> stats:array<atomic<u32>>;' : ''}
  ${o.tilePool ? '@group(1)@binding(6)var<storage,read_write> tiles:array<atomic<u32>>;' : ''}
  ${o.scaling === 3 ? '@group(1)@binding(7)var<storage,read> requests:array<u32>;' : ''}
  ${prediction(o, 1, 8)}
 `,
    accepted: `
 if select((v.clip.z<1.),(v.clip.z>0.),${packed}||raster.plane==4u){
 let xy=vec2u(v.clip.xy)-vec2u(0,region.w);
 let px=xy.x+xy.y*region.x;
 let d=bitcast<u32>(max(0.,depth));
 ${measure ? 'atomicAdd(&stats[4],1u);' : ''}
 ${o.scaling === 3 ? `let needed=32u-countLeadingZeros(requests[(px+region.w*region.x)*${o.pack ? 2 : 1}u]); if needed>0u{` : ''}
 ${
   o.masked
     ? `
 let bin=${binIndex(o, 'depth', 'px')};let bit=1u<<bin;
 let prior=${o.slots && (o.threshold || o.scaling === 3) ? 'atomicLoad(&headers[px].mask)' : 'atomicOr(&headers[px].mask,bit)'};
 ${measure ? 'atomicAdd(&stats[48u+bin],1u);if (prior&bit)!=0u{atomicAdd(&stats[5],1u);}' : ''}
 ${
   o.threshold || o.scaling === 3
     ? `
 var near=prior&(bit-1u);
 ${
   o.guard
     ? `// Greedily count non-adjacent bins. Auxiliary slopes may
 // consume multiple bins, so keep all their fragments in guarded mode.
 var count=0u;
 while near!=0u{let first=near&(~near+1u); count++; near&=~(first|(first<<1u));}
 if raster.plane!=4u{count=0u;}`
     : 'let count=countOneBits(near);'
 }
 if count<${o.scaling === 3 ? 'needed+2u' : o.threshold + 'u'}{`
     : ''
 }
 `
     : ''
 }
 ${
   o.history
     ? `let within=d<=predictions[px];
 ${o.confirm ? 'if within {atomicAdd(&headers[px].mask,1u);} if within || atomicLoad(&headers[px].mask)<needed+2u{' : o.spillOnly ? `if within || atomicLoad(&headers[px].count)<${o.inline}u{` : 'if within{'}`
     : ''
 }
 let t=atomicAdd(&headers[px].count,1u);
 if ${o.slots ? (o.threshold || o.scaling === 3 ? '(atomicOr(&headers[px].mask,bit)&bit)==0u' : '(prior&bit)==0u') : 't<' + o.inline + 'u'}{
  let slot=${o.sparse ? 'stackIndex[px+region.w*region.x]' : 'px'}+${o.slots ? 'bin' : 't'}*${o.sparse ? '(arrayLength(&hits)/' + o.inline + 'u)' : 'region.x*region.y'};
  hits[slot]=vec2u(d,v.token);${local ? 'modelsByHit[slot]=quad;' : ''}
 }else{${record}}
 ${o.history || (o.masked && (o.threshold || o.scaling === 3)) ? '}' : ''}
 ${o.scaling === 3 ? '}' : ''}
 }
 `,
  });
}

const each = (n: number, fn: (i: number) => string) =>
  Array.from({ length: n }, (_, i) => fn(i)).join('\n');
function network(size: number) {
  // Odd-even merge sorting network, in ascending order.
  const ops: string[] = [];
  function merge(x: number, n: number, r: number) {
    const step = 2 * r;
    const swap = (a: number, b: number) =>
      ops.push(
        `{let a=sorted[${a}];let b=sorted[${b}];let flip=b.x<a.x||(a.x==b.x&&b.y<a.y);sorted[${a}]=select(a,b,flip);sorted[${b}]=select(b,a,flip);}`
      );
    if (step < n) {
      merge(x, n, step);
      merge(x + r, n, step);
      for (let i = x + r; i < x + n - r; i += step) swap(i, i + r);
    } else swap(x, x + r);
  }
  function build(x: number, n: number) {
    if (n > 1) {
      build(x, n / 2);
      build(x + n / 2, n / 2);
      merge(x, n, 1);
    }
  }
  build(0, size);
  return ops.join('\n');
}
export const statWords = 1128;
export function labFinish(
  o: Lab,
  packed: boolean,
  local: boolean,
  measure: boolean,
  rescan: boolean,
  kind = 'all'
) {
  const type = local ? 'vec3u' : 'vec2u',
    invalid = type + '(INVALID)',
    cap = o.capacity;
  const increment = (index: number, value: string | number = 1) =>
    measure
      ? `atomicAdd(&stats[${index}],${typeof value === 'number' ? value + 'u' : value});`
      : '';
  const inputs = `
 ${pool(o, false)}
  ${o.order ? '@group(0)@binding(19)var<storage,read> faceOrder:array<u32>;' : ''}
 ${o.sparse ? '@group(0)@binding(20)var<storage,read> stackIndex:array<u32>;' : ''}
 @group(0)@binding(1)var<storage,read> headers:array<Header>;
 @group(0)@binding(2)var<storage,read> hits:array<vec2u>;
 @group(0)@binding(3)var<storage,read> pool:Pool;
 ${prediction(o, 0, 16)}
 ${o.pack ? '@group(0)@binding(17)var<storage,read> requests:array<vec2u>;' + atlasWGSL : o.scaling ? '@group(0)@binding(17)var<storage,read> requests:array<u32>;' : ''}
 ${o.tiles ? '@group(0)@binding(18)var<storage,read> workTiles:array<u32>;' : ''}
 `;
  const init = `var cursor=headers[px].head;${o.slots ? 'var bits=headers[px].mask;' : ''}`;
  const fetch = `
 var pair:${type};
 if ${o.slots ? 'bits!=0u' : 't<' + o.inline + 'u'}{
  ${o.slots ? 'let bin=firstTrailingBit(bits); bits&=bits-1u;' : ''}
  let slot=${o.sparse ? 'stackIndex[absolute.x+params.size.x*absolute.y]' : 'px'}+${o.slots ? 'bin' : 't'}*${o.sparse ? '(arrayLength(&hits)/' + o.inline + 'u)' : 'params.size.x*params.size.y'};
  pair=${local ? 'vec3u(hits[slot],slot)' : 'hits[slot]'};
 }else{
  if cursor==0u{${increment(3)} break;}
  let item=cursor-1u;let page=item/${o.block}u;let lane=item%${o.block}u;
  let ptr=offset(page,lane);
  pair=${type}(pool.data[ptr],pool.data[ptr+1u]${local ? ',arrayLength(&hits)+item' : ''});
  if lane==0u{cursor=pool.data[linkAt(page)];${increment(6)}}else{cursor--;}
 }`;
  const tableSize = Math.max(cap, o.simple || o.tiles ? 8 : 0);
  const reset = each(tableSize, (i) => `sorted[${i}]=${invalid};`);
  const insert = each(
    cap,
    (i) => `{
 ${o.early ? 'if pair.x!=INVALID {' : ''}
 let old=sorted[${i}];let before=pair.x<old.x;
 sorted[${i}]=select(select(old,pair,before),${local ? 'select(old,pair,pair.y<old.y)' : 'min(old,pair)'},old.x==pair.x);
 pair=select(select(pair,old,before),${invalid},old.x==pair.x);
 ${o.early ? '}' : ''}
 }`
  );
  const general = `{
 ${init}
 for(var t=0u;t<n;t++){
 ${fetch}
 if pair.x<=limit||pair.x>sorted[${cap - 1}].x{continue;}
 ${increment(7, cap)}
 ${insert}
 }
 }`;
  // When the mask is complete, the rank of each set bit is the bucket
  // address. Keep lane membership in a bitset and sort only within a bucket.
  const grouped = `if n<=${cap}u && n>1u{
 ${init}
 var bucket:array<u32,${cap}>;
 var raw:array<${type},${cap}>;
 let mask=headers[px].mask;
 for(var t=0u;t<n;t++){
 ${fetch}
 if pair.x<=limit{continue;}
 let bit=1u<<${binIndex(o, 'bitcast<f32>(pair.x)', 'px')};
 let rank=countOneBits(mask&(bit-1u));
 if rank<${cap}u{bucket[rank]|=1u<<t; raw[t]=pair;}
 }
 var out=0u;
 for(var b=0u;b<min(${cap}u,countOneBits(mask));b++){
  let start=out;var members=bucket[b];
  while members!=0u{
   let pair=raw[firstTrailingBit(members)]; members&=members-1u;
   var j=out;
   while j>start{
    let prev=sorted[j-1u];${increment(7)}
    if prev.x<pair.x || (prev.x==pair.x&&prev.y<=pair.y){break;}
    sorted[j]=prev;j--;
   }
   sorted[j]=pair;out++;
  }
 }
 }else `;
  const simple = `{
 ${init}
 for(var t=0u;t<n;t++){${fetch}
 if pair.x>limit{sorted[t]=pair;}}
 if n<=2u{${network(2)} ${increment(7)}}
 else if n<=4u{${network(4)} ${increment(7, 5)}}
 else{${network(8)} ${increment(7, 19)}}
 }`;
  const fast =
    kind === 'small'
      ? simple
      : kind === 'large'
        ? general
        : (o.simple ? 'if n<=8u' + simple + 'else ' : '') +
          (o.grouped ? grouped : '') +
          general;
  const sort = `
 var sorted:array<${type},${tableSize}>;
 ${reset}
 if n>1u{${fast}}
 var more=n>${cap}u && sorted[${cap - 1}].x!=INVALID;
 n=min(n,${cap}u);
 `;
  const next = `
 var selected=${invalid};
 if i<n{selected=sorted[i];i++;}
 ${
   rescan
     ? `else{
 ${increment(8)}
 ${init}
 for(var t=0u;t<headers[px].count;t++){
 ${fetch}
 if pair.x>limit&&(pair.x<selected.x||(pair.x==selected.x&&pair.y<selected.y)){selected=pair;}
 }
 }`
     : ''
 }
 let d=selected.x;let token=selected.y;
 if d==INVALID{i=n;more=false;break;}
 if d<=limit{${increment(9)}continue;}`;
  const setup = `
 ${
   measure
     ? `
 let owned=${o.slots ? 'countOneBits(headers[px].mask)' : 'min(n,' + o.inline + 'u)'};
 atomicAdd(&stats[13],n);
 if n>0u{atomicAdd(&stats[0],1u);atomicAdd(&stats[80u+min(n,1023u)],1u);atomicMax(&stats[10],n);}
 atomicMax(&stats[1117],n-owned);atomicMax(&stats[1118],arrayLength(&pool.data)/${o.bytes / 4}u);
 if n>owned{atomicAdd(&stats[1],1u);atomicAdd(&stats[2],n-owned);}
 ${o.masked ? 'atomicAdd(&stats[14u+countOneBits(headers[px].mask)],1u);' : ''}
 `
     : ''
 }
 ${o.scaling ? `let wanted=requests[absolute.x+params.size.x*absolute.y]${o.pack ? '.x' : ''};let last=32u-countLeadingZeros(wanted);if last==0u{return;}` : ''}
 `;
  const entry = o.tiles
    ? `@builtin(workgroup_id)wg:vec3u,@builtin(local_invocation_id)lane:vec3u){
 let tile=workTiles[${kind === 'small' ? '0u' : 'arrayLength(&workTiles)/2u'}+wg.x];
 let id=vec3u(vec2u(tile&65535u,tile>>16u)*8u+lane.xy,0u);`
    : undefined;
  const code = depthFinish(
    `const K=${o.k}u;const INVALID=0xffffffffu;struct Params{size:vec2u,index:u32,phase:u32}`,
    packed,
    o,
    measure,
    rescan,
    local,
    {
      order: o.order,
      inputs,
      sort,
      next,
      entry,
      setup,
      count: 'headers[px].count',
      skip: o.scaling ? 'if layer+1u>=last{break;}' : '',
      inspect:
        increment(11, 'u32(h.y!=INVALID)') +
        (measure && o.temporal
          ? `
 if h.y!=INVALID{
 let rank=predictedBin(px,bitcast<f32>(h.x));
 let delta=max(rank,layer+1u)-min(rank,layer+1u);
 atomicAdd(&stats[1121u+min(delta,5u)],1u);
 }`
          : ''),

      output: o.scaling
        ? 'if (wanted&(2u<<layer))==0u{continue;}' +
          (o.pack
            ? 'let addr=packedLayer(absolute,layer+1u,textureDimensions(outputMap));'
            : '')
        : '',
    }
  );
  return o.pack
    ? code
        .replaceAll(',p,layer,', ',vec2i(addr.xy),addr.z-1u,')
        .replace(',p,layer*4u+j,', ',vec2i(addr.xy),(addr.z-1u)*4u+j,')
    : code;
}
