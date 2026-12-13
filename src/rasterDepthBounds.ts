import type { GPUContext } from './gpu';

export const PEEL_DEPTH_TILE = 4;

/** Minimum occupied depth (packed views store the next peel threshold). Empty texels are +MAX, so an empty footprint also rejects
 * geometry. Odd edge texels are included in the last reduction cell. */
export function createRasterDepthBounds(
  gpu: GPUContext,
  source: GPUTexture,
  packed: boolean,
  layers: number,
  own: (r: GPUTexture | GPUBuffer) => void
) {
  const { device } = gpu,
    width = Math.ceil(source.width / PEEL_DEPTH_TILE),
    height = Math.ceil(source.height / PEEL_DEPTH_TILE);
  const levels = Math.floor(Math.log2(Math.max(width, height))) + 1;
  const texture = gpu.tagResource(
    device.createTexture({
      label: 'Peel minimum occupied depth',
      size: [width, height],
      format: 'r32float',
      mipLevelCount: levels,
      usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.STORAGE_BINDING,
    }),
    'acceleration'
  );
  own(texture);
  const config = gpu.tagResource(
    device.createBuffer({
      size: layers * 256,
      usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
    }),
    'acceleration'
  );
  own(config);
  for (let layer = 0; layer < layers; layer++)
    device.queue.writeBuffer(
      config,
      layer * 256,
      new Uint32Array([layer ? layer - 1 : 0, 0, 0, 0])
    );

  // The benchmark can alternate kernels on the same maps. Ordinary rendering
  // creates only the original depth kernel and allocates no coverage storage.
  const bytesPerRow = Math.ceil(source.width / 256) * 256;
  function makeBase(copy: boolean) {
    const coverage = copy
      ? gpu.tagResource(
          device.createBuffer({
            label: 'Packed peel coverage',
            size: bytesPerRow * source.height,
            usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC,
          }),
          'acceleration'
        )
      : undefined;
    if (coverage) own(coverage);
    const initLayout = device.createBindGroupLayout({
      entries: [
        {
          binding: 0,
          visibility: GPUShaderStage.COMPUTE,
          texture: {
            sampleType: packed ? 'uint' : 'unfilterable-float',
            viewDimension: '2d-array',
          },
        },
        {
          binding: 1,
          visibility: GPUShaderStage.COMPUTE,
          storageTexture: { access: 'write-only', format: 'r32float' },
        },
        {
          binding: 2,
          visibility: GPUShaderStage.COMPUTE,
          buffer: { type: 'uniform' },
        },
        ...(coverage
          ? [
              {
                binding: 3,
                visibility: GPUShaderStage.COMPUTE,
                buffer: { type: 'storage' as const },
              },
            ]
          : []),
      ],
    });
    const initModule = device.createShaderModule({
      code: /*wgsl*/ `
    @group(0) @binding(0)var src:texture_2d_array<${packed ? 'u32' : 'f32'}>;
    @group(0) @binding(1)var dst:texture_storage_2d<r32float,write>;
    @group(0) @binding(2)var<uniform> config:vec4u;
    ${coverage ? '@group(0) @binding(3)var<storage,read_write> mask:array<u32>;' : ''}
    @compute @workgroup_size(8,8)fn init(@builtin(global_invocation_id)i:vec3u){
      if any(i.xy>=textureDimensions(dst)){return;}
      let start=i.xy*${PEEL_DEPTH_TILE}u;let end=min(start+${PEEL_DEPTH_TILE}u,textureDimensions(src));var depth=3.402823e38;
      for(var y=start.y;y<end.y;y++){
        var row=0u;
        for(var x=start.x;x<end.x;x++){
          let v=textureLoad(src,vec2i(vec2u(x,y)),i32(config.x),0);
          if ${packed ? 'v.z!=0xffffffffu' : 'dot(v.xyz,v.xyz)>0.'}{
            depth=min(depth,${packed ? 'bitcast<f32>(v.w)' : 'v.w'});
            ${coverage ? 'row |= 1u << ((x-start.x)*8u);' : ''}
          }
        }
        // Each 4-wide tile owns one complete word per row, including edge padding.
        ${coverage ? `mask[y*${bytesPerRow / 4}u+i.x]=row;` : ''}
      }
      textureStore(dst,vec2i(i.xy),vec4f(depth));
    }`,
    });
    const initPipeline = device.createComputePipeline({
      layout: device.createPipelineLayout({ bindGroupLayouts: [initLayout] }),
      compute: { module: initModule, entryPoint: 'init' },
    });
    const initGroups = Array.from({ length: layers }, (_, layer) =>
      device.createBindGroup({
        layout: initLayout,
        entries: [
          {
            binding: 0,
            resource: source.createView({ dimension: '2d-array' }),
          },
          {
            binding: 1,
            resource: texture.createView({
              dimension: '2d',
              baseMipLevel: 0,
              mipLevelCount: 1,
            }),
          },
          {
            binding: 2,
            resource: { buffer: config, offset: layer * 256, size: 16 },
          },
          ...(coverage ? [{ binding: 3, resource: { buffer: coverage } }] : []),
        ],
      })
    );

    return { pipeline: initPipeline, groups: initGroups, coverage };
  }
  const base = makeBase(false);
  let withCoverage: ReturnType<typeof makeBase> | undefined;
  const reduceLayout = device.createBindGroupLayout({
    entries: [
      {
        binding: 0,
        visibility: GPUShaderStage.COMPUTE,
        texture: { sampleType: 'unfilterable-float' },
      },
      {
        binding: 1,
        visibility: GPUShaderStage.COMPUTE,
        storageTexture: { access: 'write-only', format: 'r32float' },
      },
    ],
  });
  const reduceModule = device.createShaderModule({
    code: /*wgsl*/ `
    @group(0) @binding(0)var src:texture_2d<f32>;
    @group(0) @binding(1)var dst:texture_storage_2d<r32float,write>;
    @compute @workgroup_size(8,8)fn reduce(@builtin(global_invocation_id)i:vec3u){
      let outSize=textureDimensions(dst);if any(i.xy>=outSize){return;}let size=textureDimensions(src);let start=i.xy*2u;var end=min(start+2u,size);
      if i.x==outSize.x-1u{end.x=size.x;}if i.y==outSize.y-1u{end.y=size.y;}
      var value=3.402823e38;for(var y=start.y;y<end.y;y++){for(var x=start.x;x<end.x;x++){value=min(value,textureLoad(src,vec2i(vec2u(x,y)),0).x);}}
      textureStore(dst,vec2i(i.xy),vec4f(value));
    }`,
  });
  const reducePipeline = device.createComputePipeline({
    layout: device.createPipelineLayout({ bindGroupLayouts: [reduceLayout] }),
    compute: { module: reduceModule, entryPoint: 'reduce' },
  });
  const groups = Array.from({ length: levels - 1 }, (_, i) =>
    device.createBindGroup({
      layout: reduceLayout,
      entries: [
        {
          binding: 0,
          resource: texture.createView({
            dimension: '2d',
            baseMipLevel: i,
            mipLevelCount: 1,
          }),
        },
        {
          binding: 1,
          resource: texture.createView({
            dimension: '2d',
            baseMipLevel: i + 1,
            mipLevelCount: 1,
          }),
        },
      ],
    })
  );
  return {
    texture,
    build(encoder: GPUCommandEncoder, layer: number, stencil?: GPUTexture) {
      const init = stencil ? (withCoverage ??= makeBase(true)) : base;
      let pass = encoder.beginComputePass({
        label: 'Peel occupied-depth base',
      });
      pass.setPipeline(init.pipeline);
      pass.setBindGroup(0, init.groups[layer]);
      pass.dispatchWorkgroups(Math.ceil(width / 8), Math.ceil(height / 8));
      pass.end();
      if (stencil && init.coverage) {
        encoder.copyBufferToTexture(
          { buffer: init.coverage, bytesPerRow },
          { texture: stencil, aspect: 'stencil-only' },
          [source.width, source.height, 1]
        );
      }
      for (let level = 1; level < levels; level++) {
        pass = encoder.beginComputePass({
          label: 'Peel occupied-depth reduce',
        });
        pass.setPipeline(reducePipeline);
        pass.setBindGroup(0, groups[level - 1]);
        pass.dispatchWorkgroups(
          Math.ceil(Math.max(1, width >> level) / 8),
          Math.ceil(Math.max(1, height >> level) / 8)
        );
        pass.end();
      }
    },
  };
}
