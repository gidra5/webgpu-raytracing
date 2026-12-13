import { atlasOffsets, atlasWGSL, compactMaps } from './stack-atlas';

// This separate validation pass never executes inside a timestamp interval.
// Keep one four-word reference per layer. Identity and depth are compared
// bit-for-bit. The fourth word fingerprints the normal and optional quad.
function shader(
  packed: boolean,
  local: boolean,
  sparse: boolean,
  compact: boolean,
  write: boolean,
  fingerprinted = false
) {
  return `
@group(0)@binding(0)var surface:texture_2d_array<${packed ? 'u32' : 'f32'}>;
${packed ? '' : '@group(0)@binding(1)var ids:texture_2d_array<u32>;'}
${local ? '@group(0)@binding(2)var models:texture_2d_array<' + (fingerprinted ? 'u32' : 'f32') + '>;' : ''}
${
  write
    ? '@group(0)@binding(3)var oracle:texture_storage_2d_array<rgba32uint,write>;'
    : `
@group(0)@binding(3)var oracle:texture_2d_array<u32>;
@group(0)@binding(4)var<storage,read_write> totals:array<atomic<u32>>;
@group(0)@binding(5)var<storage,read> requests:array<vec2u>;`
}
${compact ? atlasWGSL : ''}
fn checksum(h:u32,v:vec4u)->u32{
 var a=h;
 for(var i=0u;i<4u;i++){a=(a^v[i])*16777619u;}
 return a;
}
fn record(p:vec2u,l:u32)->vec4u{
 let at=${compact ? 'packedLayer(p,l,textureDimensions(surface))' : 'vec3u(p,l)'};
 let xy=vec2i(at.xy);let layer=i32(at.z);
 let g=textureLoad(surface,xy,layer,0);
 ${packed ? 'let key=g.xyz;var hash=2166136261u;' : 'let key=vec3u(bitcast<u32>(g.w),textureLoad(ids,xy,layer,0).xy);var hash=checksum(2166136261u,bitcast<vec4u>(g));'}
 ${
   fingerprinted
     ? 'hash=textureLoad(models,xy,layer,0).x;'
     : local
       ? `// Only the uncertainty code depends on rejected helper lanes from
 // an earlier peel. Check every other word separately.
 var uncertain=false;
 for(var w=0;w<4;w++){
 var v=textureLoad(models,xy,4*layer+w,0);
 if w==0&&v.w==3.{uncertain=true;v.w=1.;}
 hash=checksum(hash,bitcast<vec4u>(v));
 }
 hash=(hash&0x7fffffffu)|(u32(uncertain)<<31u);`
       : ''
 }
 return vec4u(key,hash);
}
@compute @workgroup_size(8,8)
fn compare(@builtin(global_invocation_id)id:vec3u){
 let p=id.xy;let dims=textureDimensions(oracle);
 if any(p>=dims){return;}
 let k=textureNumLayers(oracle);
 ${
   write
     ? 'for(var i=0u;i<k;i++){textureStore(oracle,vec2i(p),i,record(p,i));}'
     : `
 let wanted=requests[p.x+p.y*dims.x].x;
 let empty=0xffffffffu;
 var previous=record(p,0u);
 let first=textureLoad(oracle,vec2i(p),0,0);
 if any(first.xyz!=previous.xyz){
   atomicAdd(&totals[0],1u);
   if first.z==empty||previous.z==empty{atomicAdd(&totals[11],1u);}
   else if first.x==previous.x{atomicAdd(&totals[12],1u);}
   else{
     atomicAdd(&totals[13],1u);
     atomicMax(&totals[14],max(first.x,previous.x)-min(first.x,previous.x));
   }
 }
 else if first.z!=empty&&first.w!=previous.w{atomicAdd(&totals[8],1u);}
 var hits:array<vec4u,16>;
 var valid=0u;
 for(var i=1u;i<k;i++){
   let selected=${sparse ? '(wanted&(1u<<i))!=0u' : 'true'};
   var v=vec4u(0u,empty,empty,0u);
   if selected {
     v=record(p,i);
     if v.z!=empty{
       valid++;
       if previous.z==empty||v.x<=previous.x{atomicAdd(&totals[5],1u);}
     }
     previous=v;
   }
   hits[i]=v;
 }
 var used=0u;
 var total=0u;var needed=0u;var found=0u;var absent=0u;var changed=0u;
 for(var i=1u;i<k;i++){
   let targetCell=textureLoad(oracle,vec2i(p),i,0);
   changed+=u32(any(hits[i].xyz!=targetCell.xyz));
   if targetCell.z==empty{continue;}
   total++;
   let seek=(wanted>>i)&1u;
   needed+=seek;
   var matchedCell=false;
   for(var j=1u;j<k;j++){
     if (used&(1u<<j))==0u&&all(hits[j].xyz==targetCell.xyz){
       used|=1u<<j;found+=seek;
       if hits[j].w!=targetCell.w{
 if ${local}&&(hits[j].w^targetCell.w)==0x80000000u{atomicAdd(&totals[10],1u);}
 else{atomicAdd(&totals[9],1u);}
 }
       matchedCell=true;break;
     }
   }
   absent+=u32(!matchedCell);
 }
 if changed!=0u{atomicAdd(&totals[1],changed);}
 if total!=0u{atomicAdd(&totals[2],total);}
 if absent!=0u{atomicAdd(&totals[3],absent);}
 let duplicates=valid-countOneBits(used);
 if duplicates!=0u{atomicAdd(&totals[4],duplicates);}
 if needed!=0u{atomicAdd(&totals[6],needed);atomicAdd(&totals[7],found);}
 `
 }
}`;
}
// Large reference-only runs may recycle the four visibility attachments
// after each peel. Hash the same model and normal words before reuse.
// The full identity and depth maps are still available to later peels.
const checksums = new WeakMap<GPUTexture, GPUTexture>();
export function streamModels(
  device: GPUDevice,
  g: GPUTexture,
  ids: GPUTexture | undefined,
  local: GPUTexture,
  own: (t: GPUTexture) => void
) {
  const target = device.createTexture({
    label: 'Reference visibility checksums',
    size: [g.width, g.height, g.depthOrArrayLayers],
    format: 'r32uint',
    usage: GPUTextureUsage.STORAGE_BINDING | GPUTextureUsage.TEXTURE_BINDING,
  });
  own(target);
  checksums.set(local, target);
  const code = shader(!ids, true, false, false, true)
    .replace('rgba32uint,write', 'r32uint,write')
    .replace(
      'textureStore(oracle,vec2i(p),i,record(p,i));',
      'textureStore(oracle,vec2i(p),i,vec4u(record(p,i).w));'
    );
  const pipeline = device.createComputePipeline({
    layout: 'auto',
    compute: {
      module: device.createShaderModule({ code }),
      entryPoint: 'compare',
    },
  });
  return (layer: number) => {
    const bind = device.createBindGroup({
      layout: pipeline.getBindGroupLayout(0),
      entries: [g, ids, local, target].flatMap((t, binding) =>
        t
          ? [
              {
                binding,
                resource: t.createView({
                  dimension: '2d-array',
                  baseArrayLayer: t === local ? 0 : layer,
                  arrayLayerCount: t === local ? 4 : 1,
                }),
              },
            ]
          : []
      ),
    });
    return (e: GPUCommandEncoder) => {
      const pass = e.beginComputePass({
        label: 'Reference visibility validation',
      });
      pass.setPipeline(pipeline);
      pass.setBindGroup(0, bind);
      pass.dispatchWorkgroups(Math.ceil(g.width / 8), Math.ceil(g.height / 8));
      pass.end();
    };
  };
}
export class GeometryOracle {
  private references = new Map<string, GPUTexture[]>();
  private pipelines = new Map<string, GPUComputePipeline>();
  bytes = 0;
  constructor(private device: GPUDevice) {}
  dispose() {
    for (const group of this.references.values())
      for (const t of group) t.destroy();
    this.references.clear();
  }
  async compare(
    pose: string,
    textures: GPUTexture[],
    baseline: boolean,
    requests?: Uint16Array[],
    sparse = false
  ) {
    const device = this.device;
    const maps = textures.filter(
      (t) => !t.label.startsWith('Visibility') && t.format !== 'rg32uint'
    );
    const visibility = textures.filter((t) => t.label.startsWith('Visibility'));
    if (baseline && !this.references.has(pose)) {
      this.references.set(
        pose,
        maps.map((t) => {
          this.bytes += t.width * t.height * t.depthOrArrayLayers * 16;
          return device.createTexture({
            label: 'Validation reference',
            size: [t.width, t.height, t.depthOrArrayLayers],
            format: 'rgba32uint',
            usage:
              GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.STORAGE_BINDING,
          });
        })
      );
    }
    const saved = this.references.get(pose);
    if (!saved) throw Error('Missing sequential reference for ' + pose);
    const results = [];
    for (const [i, g] of maps.entries()) {
      const oracle = saved[i];
      const packed = g.format === 'rgba32uint';
      const fingerprint = checksums.get(visibility[i]);
      const models = fingerprint ?? visibility[i];
      const compact = compactMaps.has(g);
      const count = g.width * g.height;
      const create = (size: number, usage: number) =>
        device.createBuffer({ size, usage });
      const counters = create(
        60,
        GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC
      );
      const read = create(
        60,
        GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ
      );
      const masks = create(
        count * 8,
        GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST
      );
      try {
        const mask = requests?.[i];
        if (mask) device.queue.writeBuffer(masks, 0, atlasOffsets(mask).words);
        const e = device.createCommandEncoder();
        const encode = (write: boolean) => {
          const key = [
            packed,
            !!models,
            sparse,
            compact,
            write,
            !!fingerprint,
          ].join('/');
          let pipe = this.pipelines.get(key);
          if (!pipe) {
            pipe = device.createComputePipeline({
              layout: 'auto',
              compute: {
                module: device.createShaderModule({
                  label: 'Validate stack geometry',
                  code: shader(
                    packed,
                    !!models,
                    sparse,
                    compact,
                    write,
                    !!fingerprint
                  ),
                }),
                entryPoint: 'compare',
              },
            });
            this.pipelines.set(key, pipe);
          }
          const inputs = [
            g,
            packed ? undefined : textures[textures.indexOf(g) + 1],
            models,
            oracle,
            ...(write ? [] : [counters, masks]),
          ];
          const group = device.createBindGroup({
            layout: pipe.getBindGroupLayout(0),
            entries: inputs.flatMap((t, binding) =>
              t
                ? [
                    {
                      binding,
                      resource:
                        t instanceof GPUBuffer
                          ? { buffer: t }
                          : t.createView({ dimension: '2d-array' }),
                    },
                  ]
                : []
            ),
          });
          const pass = e.beginComputePass();
          pass.setPipeline(pipe);
          pass.setBindGroup(0, group);
          pass.dispatchWorkgroups(
            Math.ceil(g.width / 8),
            Math.ceil(g.height / 8)
          );
          pass.end();
        };
        if (baseline) encode(true);
        encode(false);
        e.copyBufferToBuffer(counters, 0, read, 0, 60);
        device.queue.submit([e.finish()]);
        await read.mapAsync(GPUMapMode.READ);
        const [
          front,
          different,
          deeper,
          missing,
          redundant,
          gaps,
          requested,
          requestedMatches,
          frontPayload,
          deeperPayload,
          confidenceOnly,
          frontCoverage,
          frontTies,
          frontDepth,
          maxDepthULP,
        ] = new Uint32Array(read.getMappedRange());
        results.push({
          front,
          different,
          deeper,
          missing,
          redundant,
          gaps,
          ...(mask ? { requested, requestedMatches } : {}),
          frontPayload,
          deeperPayload,
          confidenceOnly,
          frontCoverage,
          frontTies,
          frontDepth,
          maxDepthULP,
          recall: deeper ? 1 - missing / deeper : null,
        });
      } finally {
        counters.destroy();
        masks.destroy();
        read.destroy();
      }
    }
    return results;
  }
}
