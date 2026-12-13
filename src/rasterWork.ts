import type { GPUContext } from './gpu';
import type { GeometryMapScene } from './geometryMaps';
import { rasterCullCameraPlanes, type RasterCullPlane } from './rasterCulling';
import { createRasterDepthBounds, PEEL_DEPTH_TILE } from './rasterDepthBounds';
import structs from './shaders/structs';
import { viewBasisWGSL } from './cacheViews';
import { RASTER_CHUNK_TRIANGLES } from './rasterChunks';
import { copyPeelStencil } from './peelStencil';

export type RasterGeometryMode =
  | 'auto'
  | 'legacy'
  | 'chunks'
  | 'depth'
  | 'temporal';
let mode: RasterGeometryMode = 'auto';
export function setRasterGeometryMode(value: RasterGeometryMode) {
  if (import.meta.env.DEV) mode = value;
}
export type RasterProjection = RasterCullPlane & {
  width: number;
  height: number;
  x: number;
  y: number;
  source: number;
  linear: number;
  accuracy: number;
};

/** Stable chunk compaction keeps original object/triangle ordering. Each later
 * peel filters only the preceding candidate list. No CPU counts/readbacks. */
export function createRasterWork(
  gpu: GPUContext,
  scene: GeometryMapScene,
  inverse: GPUBuffer,
  projections: RasterProjection[],
  layers: number,
  packed: boolean,
  label: string,
  own: (r: GPUTexture | GPUBuffer) => void
) {
  if (
    (import.meta.env.DEV && mode === 'legacy') ||
    !scene.rasterChunks ||
    !gpu.device.features.has('indirect-first-instance')
  )
    return;
  const { device } = gpu,
    chunks = scene.rasterChunks,
    n = chunks.instanceCount,
    p = projections.length;
  if (!n || !p) return;
  // On small scenes the hierarchy costs more than the geometry it eliminates.
  // Chunk culling/batched draws still apply; reserve per-peel filtering for
  // sufficiently large geometry workloads (4096 chunks ~= 262k triangles).
  const selectedMode = import.meta.env.DEV ? mode : 'auto';
  const temporal = selectedMode === 'temporal';
  const depthAware =
    temporal ||
    selectedMode === 'depth' ||
    (selectedMode === 'auto' && n >= 4096);
  const block = 128,
    groups = Math.ceil(n / block),
    maxGroupsX = Math.min(
      groups,
      device.limits.maxComputeWorkgroupsPerDimension
    );
  const bytes = p * n * 4;
  if (
    bytes >
    Math.min(
      device.limits.maxBufferSize,
      device.limits.maxStorageBufferBindingSize
    )
  )
    return; // Keep the original draw path on devices with smaller buffer limits.
  const buffer = (size: number, name: string, extra = 0) => {
    const b = gpu.tagResource(
      device.createBuffer({
        size: Math.max(16, size),
        label: label + ' ' + name,
        usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | extra,
      }),
      'acceleration'
    );
    own(b);
    return b;
  };
  const lists = [
    buffer(bytes, 'chunk candidates A'),
    buffer(bytes, 'chunk candidates B'),
  ];
  // One extra word per group of 128 chunks stores a conservative rejection
  // across a neighborhood of camera poses. Only the first peel may use it.
  const counts = buffer(
    p * groups * 4 * (temporal ? 2 : 1),
    'chunk group counts'
  );
  const offsets = buffer(p * groups * 4, 'chunk group offsets');
  const args = buffer(
    p * 16,
    'chunk draw arguments',
    GPUBufferUsage.INDIRECT | GPUBufferUsage.COPY_DST
  );
  const argsData = new Uint32Array(p * 4);
  for (let i = 0; i < p; i++)
    argsData.set([RASTER_CHUNK_TRIANGLES * 3, 0, 0, i * n], i * 4);
  device.queue.writeBuffer(args, 0, argsData);
  const config = buffer(
    (layers + Number(temporal)) * 256,
    'chunk peel parameters',
    GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST
  );
  for (let layer = 0; layer < layers + Number(temporal); layer++)
    device.queue.writeBuffer(
      config,
      layer * 256,
      new Uint32Array([layer % layers, Number(layer === layers), 0, 0])
    );
  let anchor: number[] = [],
    anchorRevision = -1;
  const maxRotation = 0.04,
    maxTranslation = 0.25;
  function beginFrame(view: ArrayLike<number>, revision: number) {
    if (!temporal) return false;
    // For every world point x, |delta(R*x + t)| <= ||delta R||_F |x| + |delta t|.
    // Compare with the original anchor so many small moves cannot drift past it.
    if (anchor.length && revision === anchorRevision) {
      let rotation = 0,
        translation = 0;
      for (let i = 0; i < 12; i++) rotation += (view[i] - anchor[i]) ** 2;
      for (let i = 12; i < 15; i++) translation += (view[i] - anchor[i]) ** 2;
      if (rotation <= maxRotation ** 2 && translation <= maxTranslation ** 2)
        return true;
    }
    anchor = Array.from(view);
    anchorRevision = revision;
    return false;
  }
  const domains = buffer(p * 176, 'chunk projections', GPUBufferUsage.COPY_DST);
  const data = new ArrayBuffer(p * 176),
    f = new Float32Array(data),
    u = new Uint32Array(data);
  projections.forEach((v, i) => {
    const at = i * 44;
    f.set(v.bounds, at);
    f.set(
      [
        v.linear,
        Math.log1p((v.bounds[3] - v.bounds[2]) / (v.linear + v.bounds[2])),
        v.accuracy,
        0,
      ],
      at + 4
    );
    u.set([v.width, v.height, v.view, v.kind, v.x, v.y, v.source, 0], at + 8);
    f.set(rasterCullCameraPlanes(v.view, v.bounds, v.kind).flat(), at + 16);
  });
  device.queue.writeBuffer(domains, 0, data);
  const common = /*wgsl*/ `
    ${structs}
    ${viewBasisWGSL}
    struct Chunk{lo:vec3f,first:u32,hi:vec3f,count:u32}
    struct Projection{bounds:vec4f,map:vec4f,dims:vec4u,origin:vec4u,planes:array<vec4f,7>}
    struct Draw{vertices:u32,count:u32,first:u32,base:u32}
  `;
  let pyramids: ReturnType<typeof createRasterDepthBounds>[] = [];
  const rangeSources = new Map<number, GPUTexture>();
  const pipelines = new Map<number, ReturnType<typeof gpu.computePipeline>[]>();
  const prefix = gpu.computePipeline({
    entryPoint: 'prefixRasterChunks',
    shader: (x) => /*wgsl*/ `
    ${common}
    ${x.bindVarBuffer('read-only-storage', 'counts:array<u32>', counts)}
    ${x.bindVarBuffer('storage', 'offsets:array<u32>', offsets)}
    ${x.bindVarBuffer('storage', 'draws:array<Draw>', args)}
    var<workgroup> scan:array<u32,128>;
    @compute @workgroup_size(128)fn prefixRasterChunks(@builtin(local_invocation_index)i:u32,@builtin(workgroup_id)g:vec3u){
      let begin=i*${Math.ceil(groups / block)}u;let end=min(begin+${Math.ceil(groups / block)}u,${groups}u);var sum=0u;
      for(var j=begin;j<end;j++){sum+=counts[g.x*${groups}u+j];}scan[i]=sum;workgroupBarrier();
      for(var step=1u;step<128u;step*=2u){var v=0u;if i>=step{v=scan[i-step];}workgroupBarrier();scan[i]+=v;workgroupBarrier();}
      var start=scan[i]-sum;for(var j=begin;j<end;j++){offsets[g.x*${groups}u+j]=start;start+=counts[g.x*${groups}u+j];}
      if i==127u{draws[g.x].count=scan[i];}
    }`,
  });
  const levelSampler = (name: string) => /*wgsl*/ `
    fn ${name}Minimum(pixelLo:vec2u,pixelHi:vec2u)->f32{
      let lo=pixelLo/${PEEL_DEPTH_TILE}u;let hi=pixelHi/${PEEL_DEPTH_TILE}u;
      let span=max(hi.x-lo.x+1u,hi.y-lo.y+1u);let level=min(u32(ceil(log2(f32(max(1u,span))))),textureNumLevels(${name})-1u);
      let size=textureDimensions(${name},i32(level));let a=vec2i(min(lo>>vec2u(level),size-1u));let b=vec2i(min(hi>>vec2u(level),size-1u));
      return min(min(textureLoad(${name},a,i32(level)).x,textureLoad(${name},b,i32(level)).x),min(textureLoad(${name},vec2i(a.x,b.y),i32(level)).x,textureLoad(${name},vec2i(b.x,a.y),i32(level)).x));
    }
  `;
  function prepare(
    layer: number,
    sources: GPUTexture[],
    reuse: boolean,
    ranges?: GPUTexture,
    source = 0,
    tightRanges = false
  ) {
    const slot = reuse ? layers : layer;
    // Refinement intervals only shrink. Keep separate bindings for both
    // ping-pong directions and for fresh full-domain queries (layer zero).
    const key = ranges
      ? -1 -
        Number(tightRanges) * 128 -
        source * 3 -
        (layer ? 1 + (layer & 1) : 0)
      : tightRanges
        ? 1024 + slot
        : slot;
    if (ranges && rangeSources.get(key) !== ranges) {
      pipelines.delete(key);
      rangeSources.set(key, ranges);
    }
    if (pipelines.has(key)) return pipelines.get(key)!;
    if (!ranges && !pyramids.length) {
      if (depthAware && layers > 1)
        pyramids = sources.map((s) =>
          createRasterDepthBounds(gpu, s, packed, layers, own)
        );
      else {
        const texture = gpu.tagResource(
          device.createTexture({
            label: label + ' unused depth placeholder',
            size: [1, 1],
            format: 'r32float',
            usage: GPUTextureUsage.TEXTURE_BINDING,
          }),
          'acceleration'
        );
        own(texture);
        pyramids = [{ texture, build() {} }];
      }
    }
    const input = lists[layer & 1],
      output = lists[(layer + 1) & 1];
    const filter = gpu.computePipeline({
      entryPoint: 'filterRasterChunks',
      shader: (x) => /*wgsl*/ `
      ${common}
      ${x.bindVarBuffer('read-only-storage', 'chunks:array<Chunk>', chunks.chunks)}
      ${x.bindVarBuffer('read-only-storage', 'refs:array<vec2u>', chunks.instances)}
      ${x.bindVarBuffer('read-only-storage', 'models:array<Model>', scene.modelsBuffer)}
      ${x.bindVarBuffer('read-only-storage', 'projections:array<Projection>', domains)}
      ${x.bindVarBuffer('storage', 'input:array<u32>', input)}
      ${x.bindVarBuffer('storage', 'counts:array<u32>', counts)}
      ${x.bindVarBuffer('read-only-storage', 'draws:array<Draw>', args)}
      ${x.bindVarBuffer('uniform', 'camera:mat4x4f', inverse)}
      ${x.bindVarBuffer('uniform', 'config:vec4u', config, { offset: slot * 256, size: 16 })}
      ${x.bindTexture('pyramid0', 'unfilterable-float', ranges ?? pyramids[0].texture)}
      ${x.bindTexture('pyramid1', 'unfilterable-float', ranges ?? (pyramids[1] ?? pyramids[0]).texture)}
      ${levelSampler('pyramid0')}${levelSampler('pyramid1')}
      var<private> outsideGuard:bool;
      fn useful(id:u32,plane:u32)->bool{
        let pair=refs[id];let c=chunks[pair.x];let m=models[pair.y];let projection=projections[plane];
        let pad=vec3f(8e-6)*max(vec3f(1),max(abs(c.lo),abs(c.hi)));let lo=c.lo-pad;let hi=c.hi+pad;
        let center=(lo+hi)*.5;let extent=(hi-lo)*.5;let transform=transpose(camera*m.world);
        let worldCenter=(m.world*vec4f(center,1)).xyz;let worldExtent=abs(m.world[0].xyz)*extent.x+abs(m.world[1].xyz)*extent.y+abs(m.world[2].xyz)*extent.z;
        let magnitude=max(abs(worldCenter)+worldExtent,abs(camera[3].xyz));let tolerance=8e-6*max(1.,max(magnitude.x,max(magnitude.y,magnitude.z)));
        if config.x==0u{
          for(var side=0u;side<7u;side++){
            let q=transform*projection.planes[side];
            let support=dot(q.xyz,center)+q.w+dot(abs(q.xyz),extent);
            if support < -tolerance{
              if ${temporal} && config.y==0u{
                let guard=${maxTranslation}+${maxRotation}*length(abs(worldCenter)+worldExtent);
                outsideGuard=support < -guard-2.*tolerance;
              }
              return false;
            }
          }
        }
        ${ranges ? 'if projection.origin.z!=' + source + 'u{return false;}' : tightRanges ? '' : 'if config.x==0u||' + !depthAware + '{return true;}'}
        var low=vec2f(3.402823e38);var high=-low;var nearest=3.402823e38;var far=-3.402823e38;var nearZ=3.402823e38;var bounded=true;
        for(var k=0u;k<8u;k++){
          let corner=vec3f(select(lo.x,hi.x,(k&1u)!=0u),select(lo.y,hi.y,(k&2u)!=0u),select(lo.z,hi.z,(k&4u)!=0u));
          let world=(m.world*vec4f(corner,1)).xyz;let q=(camera*vec4f(world,1)).xyz;let point=cacheViewPoint(vec3f(q.xy,-q.z),projection.dims.z);
          if point.z<=projection.bounds.z{bounded=false;continue;}
          nearZ=min(nearZ,point.z);
          var xy=(point.xy/(point.z*projection.bounds.xy)*.5+.5)*vec2f(projection.dims.xy);var depth=point.z;
          let kind=projection.dims.w;
          if kind>0u{
            let horizontal=select(point.y/projection.bounds.y,point.x/projection.bounds.x,kind<3u);
            xy=vec2f((horizontal/point.z*.5+.5)*f32(projection.dims.x),log((projection.map.x+point.z)/(projection.map.x+projection.bounds.z))/projection.map.y*f32(projection.dims.y));
            depth=select(point.x,point.y,kind<3u)/point.z*select(-1.,1.,kind%2u==1u);
          }
          low=min(low,xy);high=max(high,xy);far=max(far,depth);nearest=min(nearest,depth);
        }
        // Each atlas is single-sampled. A thin projection between two pixel
        // centers cannot win even if its world-space bounds cross the plane.
        // Pad for subpixel rounding and transform error. Keep the whole
        // projection when the bound crosses the near plane.
        let size=vec2f(projection.dims.xy)-1.;
        if bounded{
          let scale=max(1.,max(1./min(projection.bounds.x,projection.bounds.y),1./projection.map.y));
          let padPixels=vec2f(.0625)+vec2f(projection.dims.xy)*(scale*tolerance/nearZ);
          low=max(vec2f(0),ceil(low-.5-padPixels));
          high=min(size,floor(high-.5+padPixels));
          if any(low>high){return false;}
        }else{low=vec2f(0);high=size;far=3.402823e38;}
        let a=vec2u(low)+projection.origin.xy;let b=vec2u(high)+projection.origin.xy;
        ${
          ranges
            ? `let loTile=a/8u;let hiTile=b/8u;let span=max(hiTile.x-loTile.x,hiTile.y-loTile.y)+1u;
        var mip=min(u32(ceil(log2(f32(span)))),textureNumLevels(pyramid0)-1u);
        // A finer level remains conservative if four corner reads still
        // cover the entire footprint, including odd-sized edge texels.
        ${
          tightRanges
            ? `if mip>0u{
          let shift=vec2u(mip-1u);
          if all((hiTile>>shift)-(loTile>>shift)<=vec2u(1u)){mip--;}
        }`
            : ''
        }
        let last=textureDimensions(pyramid0,i32(mip))-1u;let l=vec2i(min(last,loTile>>vec2u(mip)));let h=vec2i(min(last,hiTile>>vec2u(mip)));
        ${
          tightRanges
            ? `let eps=8e-6*max(1.,max(abs(far),abs(nearest)))+4.*tolerance*(1.+max(abs(far),abs(nearest)))/max(nearZ,1e-8);
        let test=select(vec2f(far+eps,-nearest+eps),vec2f(3.40282e38),!bounded);
        // Avoid combining near and far extremes from unrelated tiles.
        return all(textureLoad(pyramid0,l,i32(mip)).xy<=test) ||
          all(textureLoad(pyramid0,h,i32(mip)).xy<=test) ||
          all(textureLoad(pyramid0,vec2i(l.x,h.y),i32(mip)).xy<=test) ||
          all(textureLoad(pyramid0,vec2i(h.x,l.y),i32(mip)).xy<=test);`
            : `let interval=min(min(textureLoad(pyramid0,l,i32(mip)).xy,textureLoad(pyramid0,h,i32(mip)).xy),min(textureLoad(pyramid0,vec2i(l.x,h.y),i32(mip)).xy,textureLoad(pyramid0,vec2i(h.x,l.y),i32(mip)).xy));
        let eps=8e-6*max(1.,max(abs(far),abs(nearest)))+4.*tolerance*(1.+max(abs(far),abs(nearest)))/max(nearZ,1e-8);
        return interval.x<3.40282e38 && (!bounded || (far+eps>=interval.x && nearest-eps<=-interval.y));`
        }`
            : tightRanges
              ? 'return true;'
              : `var previous=pyramid0Minimum(a,b);if projection.origin.z!=0u{previous=pyramid1Minimum(a,b);}
        if previous>=3.40282e38{return false;}
        return !bounded||far+8e-6*max(1.,max(abs(far),abs(previous)))>=previous;`
        }
      }
      var<workgroup> scan:array<u32,128>;var<workgroup> ids:array<u32,128>;
      @compute @workgroup_size(128)fn filterRasterChunks(@builtin(local_invocation_index)i:u32,@builtin(workgroup_id)g:vec3u){
        let group=g.x+g.y*${maxGroupsX}u;if group>=${groups}u{return;}let plane=g.z;let start=group*128u;let slot=start+i;
        let count=select(draws[plane].count,${n}u,config.x==0u);
        let index=plane*${groups}u+group;
        if start>=count{if i==0u{counts[index]=0u;}return;}
        ${
          temporal
            ? `if config.y!=0u{
          if i==0u{scan[0]=counts[index+${p * groups}u];}
          if workgroupUniformLoad(&scan[0])!=0u{if i==0u{counts[index]=0u;}return;}
        }`
            : ''
        }
        var id=0u;var visible=false;if slot<count{id=slot;if config.x>0u{id=input[plane*${n}u+slot];}visible=useful(id,plane);}
        // High half counts lanes that might enter the frustum during reuse.
        ids[i]=id;scan[i]=u32(visible)${temporal ? '+(u32(slot<count && !outsideGuard)<<16u)' : ''};workgroupBarrier();
        for(var step=1u;step<128u;step*=2u){var v=0u;if i>=step{v=scan[i-step];}workgroupBarrier();scan[i]+=v;workgroupBarrier();}
        if i==0u{
          counts[index]=scan[127]&65535u;
          ${temporal ? `if config.x==0u && config.y==0u{counts[index+${p * groups}u]=u32(scan[127]==0u);}` : ''}
        }
        if visible{input[plane*${n}u+start+(scan[i]&65535u)-1u]=ids[i];}
      }`,
    });
    const scatter = gpu.computePipeline({
      entryPoint: 'scatterRasterChunks',
      shader: (x) => /*wgsl*/ `
      ${x.bindVarBuffer('read-only-storage', 'input:array<u32>', input)}
      ${x.bindVarBuffer('storage', 'output:array<u32>', output)}
      ${x.bindVarBuffer('read-only-storage', 'counts:array<u32>', counts)}
      ${x.bindVarBuffer('read-only-storage', 'offsets:array<u32>', offsets)}
      @compute @workgroup_size(128)fn scatterRasterChunks(@builtin(local_invocation_index)i:u32,@builtin(workgroup_id)g:vec3u){
        let group=g.x+g.y*${maxGroupsX}u;if group>=${groups}u{return;}let slot=g.z*${groups}u+group;if i>=counts[slot]{return;}
        output[g.z*${n}u+offsets[slot]+i]=input[g.z*${n}u+group*128u+i];
      }`,
    });
    const result = [filter, prefix, scatter];
    pipelines.set(key, result);
    return result;
  }
  return {
    chunks,
    inverse,
    projections,
    domains,
    beginFrame,
    arguments: args,
    offset: (plane: number) => plane * 16,
    candidates: (layer: number, refinement = false) =>
      lists[((depthAware || refinement ? layer : 0) + 1) & 1],
    encode(
      encoder: GPUCommandEncoder,
      layer: number,
      sources: GPUTexture[],
      depthTargets?: (GPUTexture | undefined)[],
      reuse = false,
      ranges?: GPUTexture,
      source = 0,
      tightRanges = false
    ) {
      const copy = copyPeelStencil();
      if (
        !ranges &&
        copy &&
        layer &&
        (!depthAware || sources.some((_, i) => !depthTargets?.[i]))
      )
        throw Error(
          'Stencil copy requires depth filtering and a destination for each atlas.'
        );
      if (layer && !depthAware && !ranges) return;
      const stages = prepare(
        layer,
        sources,
        temporal && !layer && reuse,
        ranges,
        source,
        tightRanges
      );
      if (layer && !ranges)
        pyramids.forEach((p, i) =>
          p.build(encoder, layer, copy ? depthTargets?.[i] : undefined)
        );
      stages.forEach((stage, index) =>
        gpu.computePass(
          encoder,
          {
            label:
              (ranges ? 'Adaptive' : label) +
              [' chunk filter', ' chunk prefix', ' chunk scatter'][index],
          },
          (pass) => {
            pass.setPipeline(stage.pipeline);
            stage.bindGroups.forEach((b, i) => pass.setBindGroup(i, b));
            if (index === 1) pass.dispatchWorkgroups(p);
            else
              pass.dispatchWorkgroups(
                maxGroupsX,
                Math.ceil(groups / maxGroupsX),
                p
              );
          }
        )
      );
    },
  };
}

/** Optional benchmark encoder. No experimental shaders are imported by the app. */
export type RasterExperiment = (context: {
  gpu: GPUContext;
  scene: GeometryMapScene;
  work: NonNullable<ReturnType<typeof createRasterWork>>;
  bindings: GPUBindGroupLayout;
  layers: number;
  group: (
    plane: number,
    layer: number,
    candidates?: GPUBuffer
  ) => [GPUBindGroup, number];
  targets: {
    geometry: GPUTexture;
    identities?: GPUTexture;
    local?: GPUTexture;
    depth: GPUTexture;
  }[];
  own: (resource: GPUBuffer | GPUTexture) => void;
}) =>
  | ((
      encoder: GPUCommandEncoder,
      pose: ArrayLike<number>,
      revision: number
    ) => void)
  | undefined;
