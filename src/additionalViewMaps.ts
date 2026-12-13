import { createMemo, onCleanup } from 'solid-js';
import { createRasterCulling } from './rasterCulling';
import { createRasterWork, type RasterExperiment } from './rasterWork';
import { createPeelStencil } from './peelStencil';
import { packRasterAtlas, rasterBatchingEnabled } from './rasterAtlas';
import type { GPUContext, PipelineBuilder } from './gpu';
import type { AppState } from './store';
import { usesSixViewRescue } from './store';
import type { GeometryMapScene } from './geometryMaps';
import { rescueViewLayout, secondaryViewLayers } from './cacheViews';
import { geometryMapShader } from './shaders/geometryMaps';
import {
  rasterVisibilitySupported,
  type VisibilityRasterSource,
} from './visibility/rasterMaps';

/** All additional views share an atlas. Independent projections render into
 * isolated viewport/scissor regions in one render pass per depth peel. */
export function createAdditionalViewMaps(
  gpu: GPUContext,
  state: AppState,
  scene: GeometryMapScene,
  inverse: GPUBuffer,
  experiment?: RasterExperiment
) {
  const { device } = gpu;
  const localEnabled = createMemo(
    () =>
      state.store.debugVisibility &&
      state.store.debugVisibilityLocal &&
      rasterVisibilitySupported(gpu)
  );
  const data = createMemo(() => {
    if (!usesSixViewRescue(state.store)) return;
    const layout = rescueViewLayout(
      state.store,
      state.runtime.view[0],
      state.runtime.view[1]
    );
    const owned = new Set<GPUBuffer | GPUTexture>();
    const tag = <T extends GPUBuffer | GPUTexture>(
      r: T,
      category: 'frameImages' | 'diagnostics' = 'frameImages'
    ) => {
      owned.add(r);
      return gpu.tagResource(r, category);
    };
    try {
      const empty = tag(
        device.createTexture({
          label: 'Empty additional geometry layer',
          size: [1, 1],
          format: 'rgba32uint',
          usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST,
        })
      );
      device.queue.writeTexture(
        { texture: empty },
        new Uint32Array([0, 0xffffffff, 0xffffffff, 0]),
        { bytesPerRow: 16 },
        [1, 1]
      );
      const sampler = device.createSampler({
        minFilter: 'linear',
        magFilter: 'linear',
        mipmapFilter: 'linear',
      });
      const localModels = localEnabled();
      const localTargets = localModels
        ? Array.from({ length: 4 }, () => ({
            format: 'rgba32float' as GPUTextureFormat,
          }))
        : [];
      const activeViews = layout.cache.views.filter((v) => v.id > 0),
        kinds = state.store.reprojection.secondaryPlanes ? 5 : 1,
        layers = secondaryViewLayers(state.store);
      const atlas = packRasterAtlas(
        activeViews.map((v) => ({
          width: Math.max(v.axes.u, v.axes.v),
          height: v.axes.v + (kinds === 5 ? 4 * v.axes.w : 0),
        })),
        device.limits.maxTextureDimension2D
      );
      const work = createRasterWork(
        gpu,
        scene,
        inverse,
        activeViews.flatMap((v, viewIndex) =>
          Array.from({ length: kinds }, (_, kind) => ({
            view: v.id,
            kind,
            bounds: [
              v.halfU,
              v.halfV,
              state.store.camera.near * v.scale,
              state.store.camera.far * v.scale,
            ] as const,
            width: kind < 3 ? v.axes.u : v.axes.v,
            height: kind === 0 ? v.axes.v : v.axes.w,
            x: atlas.rects[viewIndex].x,
            y:
              atlas.rects[viewIndex].y +
              (kind === 0 ? 0 : v.axes.v + (kind - 1) * v.axes.w),
            source: 0,
            linear: state.store.multiview.linearRange * v.scale,
            accuracy: state.store.reprojection.pointAccuracy,
          }))
        ),
        layers,
        true,
        'Additional geometry',
        (r) => owned.add(r)
      );
      const culling = work
        ? undefined
        : createRasterCulling(
            gpu,
            scene,
            inverse,
            activeViews.flatMap((v) =>
              Array.from({ length: kinds }, (_, kind) => ({
                view: v.id,
                kind,
                bounds: [
                  v.halfU,
                  v.halfV,
                  state.store.camera.near * v.scale,
                  state.store.camera.far * v.scale,
                ] as const,
              }))
            ),
            'Additional geometry',
            (buffer) => owned.add(buffer)
          );
      const entries: GPUBindGroupLayoutEntry[] = Array.from(
        { length: 9 + scene.materialTextures.length + (work ? 3 : 0) },
        (_, binding) => ({
          binding,
          visibility: GPUShaderStage.VERTEX | GPUShaderStage.FRAGMENT,
          ...(binding < 4 || binding >= 9 + scene.materialTextures.length
            ? { buffer: { type: 'read-only-storage' as const } }
            : binding === 4 || binding === 5 || binding === 8
              ? {
                  buffer: {
                    type: 'uniform' as const,
                    ...(binding === 8
                      ? { hasDynamicOffset: true, minBindingSize: 16 }
                      : {}),
                  },
                }
              : binding === 7
                ? { sampler: { type: 'filtering' as const } }
                : {
                    texture: {
                      sampleType:
                        binding === 6 ? ('uint' as const) : ('float' as const),
                      viewDimension:
                        binding === 6 ? ('2d' as const) : ('2d-array' as const),
                    },
                  }),
        })
      );
      const bindings = device.createBindGroupLayout({ entries });
      const module = device.createShaderModule({
        label: 'Additional view geometry',
        code: geometryMapShader(
          scene.materialTextures.length,
          true,
          localModels,
          !!work
        ),
      });
      const stencil = createPeelStencil(gpu, [
        { format: 'rgba32uint' },
        ...localTargets,
      ]);
      const pipeline = device.createRenderPipeline({
        label: 'Additional view geometry batch',
        layout: device.createPipelineLayout({ bindGroupLayouts: [bindings] }),
        vertex: { module, entryPoint: 'vertex' },
        fragment: {
          module,
          entryPoint: 'fragment',
          targets: [{ format: 'rgba32uint' }, ...localTargets],
        },
        primitive: { topology: 'triangle-list', cullMode: 'none' },
        depthStencil: stencil.state('greater'),
      });
      const texture = tag(
        device.createTexture({
          label: 'Additional views raster atlas',
          size: [atlas.width, atlas.height, layers],
          format: 'rgba32uint',
          usage:
            GPUTextureUsage.RENDER_ATTACHMENT |
            GPUTextureUsage.TEXTURE_BINDING |
            GPUTextureUsage.COPY_SRC |
            (experiment && state.store.gBuffer.layers > 1
              ? GPUTextureUsage.STORAGE_BINDING
              : 0),
        })
      );
      const local = localModels
        ? tag(
            device.createTexture({
              label: 'Visibility additional views raster models',
              size: [atlas.width, atlas.height, layers * 4],
              format: 'rgba32float',
              usage:
                GPUTextureUsage.RENDER_ATTACHMENT |
                GPUTextureUsage.TEXTURE_BINDING |
                GPUTextureUsage.COPY_SRC |
                (experiment && state.store.gBuffer.layers > 1
                  ? GPUTextureUsage.STORAGE_BINDING
                  : 0),
            }),
            'diagnostics'
          )
        : undefined;
      const depth = tag(
        device.createTexture({
          label: 'Additional views raster depth test',
          size: [atlas.width, atlas.height],
          format: stencil.format,
          usage: stencil.usage,
        })
      );
      const views = activeViews.map((v, viewIndex) => {
        const { u: w, v: h, w: d } = v.axes,
          rect = atlas.rects[viewIndex];
        const config = tag(
          device.createBuffer({
            label: `View ${v.id} geometry parameters`,
            size: 144,
            usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
          })
        );
        const words = new Uint32Array(36),
          f = new Float32Array(words.buffer),
          scale = v.scale,
          near = state.store.camera.near * scale,
          far = state.store.camera.far * scale,
          b = state.store.multiview.linearRange * scale;
        f.set([
          v.halfU,
          v.halfV,
          near,
          far,
          b,
          Math.log1p((far - near) / (b + near)),
          state.store.reprojection.pointAccuracy,
          0,
        ]);
        words.set([w, h, d, layers], 8);
        words[12] = v.id;
        [w, w, h, h].forEach((width, i) =>
          words.set([width, 0, 0, 0], 16 + i * 4)
        );
        f.set([layout.cache.a, layout.cache.b, 0, 0], 32);
        device.queue.writeBuffer(config, 0, words);
        const passes = tag(
          device.createBuffer({
            label: `View ${v.id} geometry peels`,
            size: layers * kinds * 256,
            usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
          })
        );
        const passData = new Uint32Array(layers * kinds * 64);
        for (let l = 0; l < layers; l++)
          for (let k = 0; k < kinds; k++)
            passData.set(
              [
                k === 0 ? 4 : k - 1,
                l,
                rect.x,
                rect.y + (k === 0 ? 0 : h + (k - 1) * d),
              ],
              (l * kinds + k) * 64
            );
        device.queue.writeBuffer(passes, 0, passData);
        const makeGroup = (l: number, candidate = work?.candidates(l)) =>
          device.createBindGroup({
            layout: bindings,
            entries: [
              ...[
                scene.facesBuffer,
                scene.modelsBuffer,
                scene.uvsBuffer,
                scene.materialsBuffer,
                config,
                inverse,
              ].map((buffer, binding) => ({ binding, resource: { buffer } })),
              {
                binding: 6,
                resource: l
                  ? texture.createView({
                      dimension: '2d',
                      baseArrayLayer: l - 1,
                      arrayLayerCount: 1,
                    })
                  : empty.createView(),
              },
              { binding: 7, resource: sampler },
              { binding: 8, resource: { buffer: passes, size: 16 } },
              ...(work
                ? [work.chunks.chunks, work.chunks.instances, candidate!].map(
                    (buffer, j) => ({
                      binding: 9 + scene.materialTextures.length + j,
                      resource: { buffer },
                    })
                  )
                : []),
              ...scene.materialTextures.map((t, j) => ({
                binding: 9 + j,
                resource: t.createView({ dimension: '2d-array' }),
              })),
            ],
          });
        const bundles = Array.from({ length: layers * kinds }, (_, i) => {
          const l = Math.floor(i / kinds),
            kind = i % kinds;
          const group = makeGroup(l);
          const b = device.createRenderBundleEncoder({
            colorFormats: ['rgba32uint', ...localTargets.map((t) => t.format)],
            depthStencilFormat: stencil.format,
          });
          b.setPipeline(pipeline);
          b.setBindGroup(0, group, [i * 256]);
          if (work)
            b.drawIndirect(
              work.arguments,
              work.offset(viewIndex * kinds + kind)
            );
          else
            scene.rasterDraws.forEach((draw, drawIndex) => {
              if (culling)
                b.drawIndirect(
                  culling.arguments,
                  culling.offset(viewIndex * kinds + kind, drawIndex)
                );
              else b.draw(draw.triangles * 3, 1, 0, draw.object);
            });
          return b.finish();
        });
        return { id: v.id, w, h, d, rect, bundles, makeGroup };
      });
      const adaptive =
        state.store.gBuffer.layers > 1 &&
        work &&
        experiment?.({
          gpu,
          scene,
          work,
          bindings,
          layers,
          own: (r) => owned.add(r),
          targets: [{ geometry: texture, local, depth }],
          group: (plane, l, candidates = work.candidates(0)) => {
            const i = l * kinds + (plane % kinds);
            return [
              views[Math.floor(plane / kinds)].makeGroup(l, candidates),
              i * 256,
            ];
          },
        });
      let pose: number[] = [],
        revision = -1;
      return {
        views,
        texture,
        local,
        work,
        visibilitySources: (): VisibilityRasterSource[] =>
          local
            ? views.flatMap((v) =>
                Array.from({ length: kinds }, (_, kind) => ({
                  texture: local,
                  view: v.id,
                  kind,
                  width: kind < 3 ? v.w : v.h,
                  height: kind === 0 ? v.h : v.d,
                  originX: v.rect.x,
                  originY: v.rect.y + (kind === 0 ? 0 : v.h + (kind - 1) * v.d),
                  baseLayer: 0,
                }))
              )
            : [],
        encode(encoder: GPUCommandEncoder) {
          const next = state.viewInvMatrix();
          if (
            revision === state.runtime.historyRevision &&
            pose.length &&
            pose.every((v, i) => v === next[i])
          )
            return false;
          if (adaptive) {
            adaptive(encoder, next, state.runtime.historyRevision);
            pose = Array.from(next);
            revision = state.runtime.historyRevision;
            return true;
          }
          culling?.encode(encoder);
          const reuse = work?.beginFrame(next, state.runtime.historyRevision);
          const targets = views.flatMap((v) =>
            Array.from({ length: kinds }, (_, k) => ({ v, k }))
          );
          const batched = rasterBatchingEnabled(),
            groups = batched ? [targets] : targets.map((t) => [t]);
          for (let l = 0; l < layers; l++) {
            work?.encode(encoder, l, [texture], [depth], reuse);
            for (const [groupIndex, group] of groups.entries()) {
              const pass = encoder.beginRenderPass({
                label:
                  (batched
                    ? 'Additional geometry batch layer '
                    : 'Additional geometry serial layer ') + l,
                colorAttachments: [
                  {
                    view: texture.createView({
                      dimension: '2d',
                      baseArrayLayer: l,
                      arrayLayerCount: 1,
                    }),
                    loadOp: groupIndex === 0 ? 'clear' : 'load',
                    storeOp: 'store',
                    clearValue: [0, 0xffffffff, 0xffffffff, 0],
                  },
                  ...localTargets.map((_, word) => ({
                    view: local!.createView({
                      dimension: '2d' as const,
                      baseArrayLayer: l * 4 + word,
                      arrayLayerCount: 1,
                    }),
                    loadOp:
                      groupIndex === 0 ? ('clear' as const) : ('load' as const),
                    storeOp: 'store' as const,
                    clearValue: [0, 0, 0, 0] as GPUColor,
                  })),
                ],
                depthStencilAttachment: {
                  view: depth.createView(),
                  depthClearValue: 0,
                  depthLoadOp: groupIndex === 0 ? 'clear' : 'load',
                  depthStoreOp:
                    batched || groupIndex === targets.length - 1
                      ? 'discard'
                      : 'store',
                  ...stencil.attachment(
                    groupIndex === 0,
                    l,
                    groupIndex + 1 < groups.length
                  ),
                },
              });
              if (groupIndex === 0)
                stencil.prepare(pass, l, atlas.width, atlas.height, texture);
              else pass.setStencilReference(1);
              for (const { v, k } of group) {
                const x = v.rect.x,
                  y = v.rect.y + (k === 0 ? 0 : v.h + (k - 1) * v.d),
                  width = k < 3 ? v.w : v.h,
                  height = k === 0 ? v.h : v.d;
                pass.setViewport(x, y, width, height, 0, 1);
                pass.setScissorRect(x, y, width, height);
                pass.executeBundles([v.bundles[l * kinds + k]]);
              }
              pass.end();
            }
          }
          pose = Array.from(next);
          revision = state.runtime.historyRevision;
          return true;
        },
        dispose() {
          owned.forEach((r) => r.destroy());
        },
      };
    } catch (e) {
      owned.forEach((r) => r.destroy());
      throw e;
    }
  });
  let previous: ReturnType<typeof data>;
  const resources = createMemo(() => {
    const next = data();
    if (previous && previous !== next) previous.dispose();
    previous = next;
    return next;
  });
  onCleanup(() => previous?.dispose());
  return {
    bindingResources() {
      const r = resources();
      return r
        ? [
            r.texture,
            ...(r.local ? [r.local] : []),
            ...(r.work
              ? [
                  r.work.chunks.chunks,
                  r.work.chunks.instances,
                  r.work.candidates(0),
                  r.work.candidates(1),
                ]
              : []),
          ]
        : [];
    },
    visibilitySources: () => resources()?.visibilitySources() ?? [],
    encode: (e: GPUCommandEncoder) => resources()?.encode(e) ?? false,
    shader: (x: PipelineBuilder) => {
      const r = resources();
      if (!r)
        return 'fn vrView(view:u32,xy:vec2u,layer:u32,word:u32)->vec4f{return vec4f(0);}';
      return (
        x.bindTexture('cacheViewAtlas', 'uint', r.texture, true) +
        (r.local
          ? x.bindTexture(
              'visibilityViewAtlas',
              'unfilterable-float',
              r.local,
              true
            )
          : '') +
        `
        fn cacheViewAtlasXY(view:u32,xy:vec2i)->vec2i{switch view{${r.views.map((v) => `case ${v.id}u:{return xy+vec2i(${v.rect.x},${v.rect.y});}`).join('')}default:{return xy;}}}
        fn vrView(view:u32,xy:vec2u,layer:u32,word:u32)->vec4f{${r.local ? 'return textureLoad(visibilityViewAtlas,cacheViewAtlasXY(view,vec2i(xy)),i32(layer*4u+word),0);' : 'return vec4f(0);'}}
        fn cachePackedView(view:u32,xy:vec2i,layer:u32)->vec4u{return textureLoad(cacheViewAtlas,cacheViewAtlasXY(view,xy),i32(layer),0);}`
      );
    },
  };
}
