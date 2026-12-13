import type { GPUContext } from '../gpu';

/** Composition onto the canvas only; cached radiance remains unchanged. */
export function createVisibilityOverlay(gpu: GPUContext, direct = false) {
  const device = gpu.device;
  let uniform: GPUBuffer | undefined,
    pipeline: GPURenderPipeline | undefined,
    lines: GPURenderPipeline | undefined;
  function prepare(format: GPUTextureFormat) {
    if (pipeline) return;
    uniform = gpu.tagResource(
      device.createBuffer({
        label: 'Visibility overlay parameters',
        size: 96,
        usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
      }),
      'diagnostics'
    );
    const module = device.createShaderModule({
      label: 'Visibility diagnostic overlay',
      code: /*wgsl*/ `
   struct Config{matrix:mat4x4f,grid:vec4u,viewport:vec4u}
   @group(0) @binding(0)var<storage,read> cells:array<u32>;
   @group(0) @binding(1)var<uniform> config:Config;
   @group(0) @binding(2)var<storage,read> queries:array<vec4f>;
   @group(0) @binding(3)var<storage,read> results:array<vec4f>;
   ${direct ? '@group(0) @binding(4)var rasterModels:texture_2d_array<f32>;' : ''}
   struct Vertex{ @builtin(position) p:vec4f,@location(0) color:vec4f }
   @vertex fn quad(@builtin(vertex_index)i:u32)->Vertex{let p=array<vec2f,3>(vec2f(-1,-1),vec2f(3,-1),vec2f(-1,3));return Vertex(vec4f(p[i],0,1),vec4f(0));}
   @fragment fn shade(v:Vertex)->@location(0)vec4f{
    let xy=min(vec2u(v.p.xy*vec2f(config.grid.yz)/vec2f(config.viewport.xy)),config.grid.yz-1u);let state=${direct ? 'u32(abs(textureLoad(rasterModels,vec2i(min(vec2u(v.p.xy*vec2f(textureDimensions(rasterModels))/vec2f(config.viewport.xy)),textureDimensions(rasterModels)-vec2u(1))),i32(config.viewport.z*4u),0).w))' : 'cells[config.grid.x+xy.x+xy.y*config.grid.y]'};
    if ${direct ? 'state>=3u' : 'state==2u'}{return vec4f(1.,.28,0.,.65);}if ${direct ? 'state==2u' : 'state>=4u'}{return vec4f(0.,.9,1.,.7);}return vec4f(0);
   }
   @vertex fn line(@builtin(vertex_index)i:u32)->Vertex{
    let index=i/6u;let segment=(i%6u)/2u;let end=(i&1u)!=0u;let a=queries[index*4u];let b=queries[index*4u+1u];let base=index*8u;
    var p=select(a.xyz,b.xyz,end);var color=vec4f(1.,1.,0.,1.);
    if segment>0u{let gradient=results[base+segment].xyz;let origin=select(a.xyz,b.xyz,segment==2u);var displacement=vec3f(0);if dot(gradient,gradient)>1e-20&&(bitcast<u32>(results[base].w)&32u)==0u{displacement=normalize(gradient)*max(.05,a.w*2.);}
      p=origin+select(vec3f(0),displacement,end);color=select(vec4f(0,1,.4,1),vec4f(1,.3,1,1),segment==2u);
    }return Vertex(config.matrix*vec4f(p,1),color);
   }
   @fragment fn lineColor(v:Vertex)->@location(0)vec4f{return v.color;}
  `,
    });
    const entries: GPUBindGroupLayoutEntry[] = [
      {
        binding: 0,
        visibility: GPUShaderStage.FRAGMENT,
        buffer: { type: 'read-only-storage' },
      },
      {
        binding: 1,
        visibility: GPUShaderStage.VERTEX | GPUShaderStage.FRAGMENT,
        buffer: { type: 'uniform' },
      },
      {
        binding: 2,
        visibility: GPUShaderStage.VERTEX,
        buffer: { type: 'read-only-storage' },
      },
      {
        binding: 3,
        visibility: GPUShaderStage.VERTEX,
        buffer: { type: 'read-only-storage' },
      },
    ];
    if (direct)
      entries.push({
        binding: 4,
        visibility: GPUShaderStage.FRAGMENT,
        texture: {
          sampleType: 'unfilterable-float',
          viewDimension: '2d-array',
        },
      });
    const layout = device.createPipelineLayout({
      bindGroupLayouts: [device.createBindGroupLayout({ entries })],
    });
    const target = {
      format,
      blend: {
        color: {
          srcFactor: 'src-alpha',
          dstFactor: 'one-minus-src-alpha',
          operation: 'add',
        },
        alpha: {
          srcFactor: 'one',
          dstFactor: 'one-minus-src-alpha',
          operation: 'add',
        },
      },
    } as GPUColorTargetState;
    pipeline = device.createRenderPipeline({
      label: 'Visibility cell overlay',
      layout,
      vertex: { module, entryPoint: 'quad' },
      fragment: { module, entryPoint: 'shade', targets: [target] },
      primitive: { topology: 'triangle-list' },
    });
    lines = device.createRenderPipeline({
      label: 'Visibility query vectors',
      layout,
      vertex: { module, entryPoint: 'line' },
      fragment: { module, entryPoint: 'lineColor', targets: [target] },
      primitive: { topology: 'line-list' },
    });
  }
  return {
    draw(
      encoder: GPUCommandEncoder,
      texture: GPUTexture,
      cells: GPUBuffer,
      queries: GPUBuffer,
      results: GPUBuffer,
      grid: { first: number; width: number; height: number },
      queryCount: number,
      matrix: ArrayLike<number>,
      raster?: { texture: GPUTexture; layer: number }
    ) {
      prepare(texture.format);
      const bytes = new ArrayBuffer(96);
      new Float32Array(bytes, 0, 16).set(Array.from(matrix));
      new Uint32Array(bytes, 64).set([
        grid.first,
        grid.width,
        grid.height,
        queryCount,
        texture.width,
        texture.height,
        raster?.layer ?? 0,
        0,
      ]);
      device.queue.writeBuffer(uniform!, 0, bytes);
      const group = device.createBindGroup({
        layout: pipeline!.getBindGroupLayout(0),
        entries: [
          ...[cells, uniform!, queries, results].map((buffer, binding) => ({
            binding,
            resource: { buffer },
          })),
          ...(raster
            ? [
                {
                  binding: 4,
                  resource: raster.texture.createView({
                    dimension: '2d-array' as const,
                  }),
                },
              ]
            : []),
        ],
      });
      const pass = encoder.beginRenderPass({
        label: 'Visibility diagnostics',
        colorAttachments: [
          { view: texture.createView(), loadOp: 'load', storeOp: 'store' },
        ],
      });
      pass.setPipeline(pipeline!);
      pass.setBindGroup(0, group);
      pass.draw(3);
      if (queryCount) {
        pass.setPipeline(lines!);
        pass.draw(queryCount * 6);
      }
      pass.end();
    },
    dispose() {
      uniform?.destroy();
      uniform = undefined;
      pipeline = undefined;
      lines = undefined;
    },
  };
}
