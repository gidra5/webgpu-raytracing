import { streamModels } from './stack-compare';
import { createRasterDepthBounds } from './reference-bounds';
// Independent multilayer oracle for benchmark comparisons only.
import type { RasterExperiment } from '../../src/rasterWork';
import { geometryMapShader } from '../../src/shaders/geometryMaps';

export function referenceDepth(packed: boolean) {
  return {
    declarations: `@group(0) @binding(6) var previousLayer:texture_2d<${packed ? 'u32' : 'f32'}>;`,
    acceptDepth: `if raster.layer>0u{
 let prev=textureLoad(previousLayer,vec2i(v.clip.xy),0);
 if ${packed ? 'prev.z==0xffffffffu || depth<=bitcast<f32>(prev.w)' : 'dot(prev.xyz,prev.xyz)==0. || depth<=peelLimit(pixel,prev.w,prev.xyz)'}{discard;}
 }`,
  };
}

export const sequentialReference: RasterExperiment = (ctx) => {
  const {
    gpu: { device },
    work,
    layers,
    targets,
  } = ctx;
  const pyramids = work.depthAware
    ? targets.map((t) =>
        createRasterDepthBounds(
          ctx.gpu,
          t.geometry,
          !t.identities,
          layers,
          ctx.own
        )
      )
    : [];
  const builds = targets.map(
    ({ geometry, identities, depth, local }, source) => {
      const packed = !identities,
        reverse = packed || source === 0;
      const colors = [
        geometry,
        ...(identities ? [identities] : []),
        ...(local ? Array<GPUTexture>(4).fill(local) : []),
      ];
      const checksum =
        local && local.depthOrArrayLayers === 4 && layers > 1
          ? streamModels(device, geometry, identities, local, ctx.own)
          : undefined;
      const module = device.createShaderModule({
        code: geometryMapShader(
          ctx.scene.materialTextures.length,
          packed,
          !!local,
          true,
          { ...referenceDepth(packed), accepted: '' }
        ),
      });
      const pipeline = device.createRenderPipeline({
        layout: device.createPipelineLayout({
          bindGroupLayouts: [ctx.bindings],
        }),
        vertex: { module, entryPoint: 'vertex' },
        fragment: {
          module,
          entryPoint: 'fragment',
          targets: colors.map((t) => ({ format: t.format })),
        },
        depthStencil: {
          format: depth.format,
          depthWriteEnabled: true,
          depthCompare: reverse ? 'greater' : 'less',
        },
      });
      return Array.from({ length: layers }, (_, l) => {
        const capture = checksum?.(l);
        const planes = work.projections.flatMap((p, i) =>
          p.source === source
            ? [{ p, i, group: ctx.group(i, l, work.candidates(l)) }]
            : []
        );
        return (e: GPUCommandEncoder) => {
          const pass = e.beginRenderPass({
            label: 'Reference layer ' + l,
            colorAttachments: colors.map((t, i) => ({
              view: t.createView({
                dimension: '2d',
                baseArrayLayer:
                  t === local
                    ? (capture ? 0 : l) * 4 + i - (packed ? 1 : 2)
                    : l,
                arrayLayerCount: 1,
              }),
              loadOp: 'clear',
              storeOp: 'store',
              clearValue:
                t === identities
                  ? [0xffffffff, 0xffffffff, 0, 0]
                  : packed && t === geometry
                    ? [0, 0xffffffff, 0xffffffff, 0]
                    : [0, 0, 0, 0],
            })),
            depthStencilAttachment: {
              view: depth.createView(),
              depthClearValue: reverse ? 0 : 1,
              depthLoadOp: 'clear',
              depthStoreOp: 'discard',
            },
          });
          pass.setPipeline(pipeline);
          for (const {
            p,
            i,
            group: [bindings, offset],
          } of planes) {
            pass.setBindGroup(0, bindings, [offset]);
            pass.setViewport(p.x, p.y, p.width, p.height, 0, 1);
            pass.setScissorRect(p.x, p.y, p.width, p.height);
            pass.drawIndirect(work.arguments, work.offset(i));
          }
          pass.end();
          capture?.(e);
        };
      });
    }
  );
  return (e, pose, rev) => {
    const reuse = work.beginFrame(pose, rev);
    for (let l = 0; l < layers; l++) {
      if (l) pyramids.forEach((p) => p.build(e, l));
      work.encode(
        e,
        l,
        pyramids.map((t) => t.texture),
        reuse
      );
      for (const atlas of builds) atlas[l](e);
    }
  };
};
