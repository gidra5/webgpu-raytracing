import type { GPUContext } from './gpu';

let enabled: boolean | 'copy' = false;
/** Opt into a stencil attachment before creating the development benchmark
 * maps. Within that benchmark, false clears the attachment to all-active. */
export function setPeelStencilEnabled(value: boolean | 'copy') {
  if (import.meta.env.DEV) enabled = value;
}
export const peelStencilEnabled = () =>
  import.meta.env.DEV && enabled !== false;
// Select 'copy' before creating the benchmark maps to enable COPY_DST.
export const copyPeelStencil = () => import.meta.env.DEV && enabled === 'copy';

/** A cheap previous-peel coverage draw writes the stencil, then geometry only
 * reads it. Keeping stencil writes out of the discard/quad shader allows early
 * rejection of exhausted pixels without changing depth-winner selection. */
export function createPeelStencil(
  gpu: GPUContext,
  targets: GPUColorTargetState[]
) {
  if (!peelStencilEnabled()) {
    const format = 'depth32float' as const;
    return {
      format,
      usage: GPUTextureUsage.RENDER_ATTACHMENT,
      state: (depthCompare: GPUCompareFunction) => ({
        format,
        depthCompare,
        depthWriteEnabled: true,
      }),
      prepare() {},
      attachment: () => ({}),
    };
  }
  const { device } = gpu;
  const packed = targets[0].format.endsWith('uint');
  const format: GPUTextureFormat = device.features.has('depth32float-stencil8')
    ? 'depth32float-stencil8'
    : 'depth24plus-stencil8';
  const state = (compare: GPUCompareFunction): GPUDepthStencilState => ({
    format,
    depthWriteEnabled: true,
    depthCompare: compare,
    stencilFront: { compare: 'equal' },
    stencilBack: { compare: 'equal' },
    stencilReadMask: 1,
    stencilWriteMask: 0,
  });
  const outputs = targets.map((t, i) => {
    const type =
      t.format === 'rg32uint'
        ? 'vec2u'
        : t.format.endsWith('uint')
          ? 'vec4u'
          : 'vec4f';
    return { type, declaration: `@location(${i}) value${i}:${type}` };
  });
  const module = device.createShaderModule({
    label: 'Previous peel coverage mask',
    code: /*wgsl*/ `
    @group(0) @binding(0) var previous:texture_2d<${packed ? 'u32' : 'f32'}>;
    @vertex fn vertex(@builtin(vertex_index)i:u32)->@builtin(position)vec4f{
      let p=array<vec2f,3>(vec2f(-1,-1),vec2f(3,-1),vec2f(-1,3));return vec4f(p[i],0,1);
    }
    struct Output{${outputs.map((o) => o.declaration).join(',')}}
    @fragment fn fragment(@builtin(position)p:vec4f)->Output{
      let value=textureLoad(previous,vec2i(p.xy),0);
      if ${packed ? 'value.z==0xffffffffu' : 'dot(value.xyz,value.xyz)==0.'}{discard;}
      return Output(${outputs.map((o) => `${o.type}(0)`).join(',')});
    }
  `,
  });
  const layout = device.createBindGroupLayout({
    entries: [
      {
        binding: 0,
        visibility: GPUShaderStage.FRAGMENT,
        texture: {
          sampleType: packed ? 'uint' : 'unfilterable-float',
          viewDimension: '2d',
        },
      },
    ],
  });
  const pipeline = device.createRenderPipeline({
    label: 'Build peel stencil coverage',
    layout: device.createPipelineLayout({ bindGroupLayouts: [layout] }),
    vertex: { module, entryPoint: 'vertex' },
    fragment: {
      module,
      entryPoint: 'fragment',
      targets: targets.map((t) => ({ ...t, writeMask: 0 })),
    },
    depthStencil: {
      format,
      depthWriteEnabled: false,
      depthCompare: 'always',
      stencilFront: { compare: 'always', passOp: 'replace' },
      stencilBack: { compare: 'always', passOp: 'replace' },
      stencilWriteMask: 1,
    },
  });
  const groups = new WeakMap<GPUTexture, Map<number, GPUBindGroup>>();
  return {
    format,
    usage:
      GPUTextureUsage.RENDER_ATTACHMENT |
      (copyPeelStencil() ? GPUTextureUsage.COPY_DST : 0),
    state,
    prepare(
      pass: GPURenderPassEncoder,
      layer: number,
      width: number,
      height: number,
      previous: GPUTexture
    ) {
      pass.setStencilReference(1);
      if (layer > 0 && peelStencilEnabled() && !copyPeelStencil()) {
        let layers = groups.get(previous);
        if (!layers) {
          layers = new Map();
          groups.set(previous, layers);
        }
        let group = layers.get(layer);
        if (!group) {
          group = device.createBindGroup({
            layout,
            entries: [
              {
                binding: 0,
                resource: previous.createView({
                  dimension: '2d',
                  baseArrayLayer: layer - 1,
                  arrayLayerCount: 1,
                }),
              },
            ],
          });
          layers.set(layer, group);
        }
        pass.setPipeline(pipeline);
        pass.setBindGroup(0, group);
        pass.setViewport(0, 0, width, height, 0, 1);
        pass.setScissorRect(0, 0, width, height);
        pass.draw(3);
      }
    },
    attachment(
      firstTile: boolean,
      layer: number,
      preserve: boolean
    ): Pick<
      GPURenderPassDepthStencilAttachment,
      'stencilClearValue' | 'stencilLoadOp' | 'stencilStoreOp'
    > {
      return {
        stencilClearValue: layer === 0 || !peelStencilEnabled() ? 1 : 0,
        stencilLoadOp:
          firstTile && !(layer > 0 && copyPeelStencil()) ? 'clear' : 'load',
        stencilStoreOp: preserve ? 'store' : 'discard',
      };
    },
  };
}
