import { createMemo, onCleanup } from 'solid-js';
import { createRasterCulling } from './rasterCulling';
import type { GPUContext, PipelineBuilder } from './gpu';
import type { AppState } from './store';
import { usesSixViewRescue } from './store';
import type { GeometryMapScene } from './geometryMaps';
import { rescueViewLayout } from './cacheViews';
import { geometryMapShader } from './shaders/geometryMaps';

/** One packed raster atlas per additional view. Each layer contains XY above
 * XZ±/YZ±, so tall viewport grids do not pad every auxiliary peel. Normals are
 * derived exactly from triangle/instance IDs, rather than stored twice. */
export function createAdditionalViewMaps(
  gpu: GPUContext,
  state: AppState,
  scene: GeometryMapScene,
  inverse: GPUBuffer
) {
  const { device } = gpu;
  const data = createMemo(() => {
    if (!usesSixViewRescue(state.store)) return;
    const layout = rescueViewLayout(
        state.store,
        state.runtime.view[0],
        state.runtime.view[1]
      ),
      owned = new Set<GPUBuffer | GPUTexture>();
    const tag = <T extends GPUBuffer | GPUTexture>(r: T) => {
      owned.add(r);
      return gpu.tagResource(r, 'frameImages');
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
      const entries: GPUBindGroupLayoutEntry[] = Array.from(
        { length: 9 + scene.materialTextures.length },
        (_, binding) => ({
          binding,
          visibility: GPUShaderStage.VERTEX | GPUShaderStage.FRAGMENT,
          ...(binding < 4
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
      const bindings = device.createBindGroupLayout({ entries }),
        module = device.createShaderModule({
          label: 'Additional view geometry',
          code: geometryMapShader(scene.materialTextures.length, true),
        });
      const descriptor: GPURenderPipelineDescriptor = {
        layout: device.createPipelineLayout({ bindGroupLayouts: [bindings] }),
        vertex: { module, entryPoint: 'vertex' },
        fragment: {
          module,
          entryPoint: 'fragment',
          targets: [{ format: 'rgba32uint' }],
        },
        primitive: { topology: 'triangle-list', cullMode: 'none' },
        depthStencil: {
          format: 'depth32float',
          depthWriteEnabled: true,
          depthCompare: 'less',
        },
      };
      const auxiliary = device.createRenderPipeline(descriptor),
        xy = device.createRenderPipeline({
          ...descriptor,
          depthStencil: {
            ...descriptor.depthStencil!,
            depthCompare: 'greater',
          },
        });
      const activeViews = layout.cache.views.filter(
          (v) => v.id > 0 && state.store.multiview.views[v.id].enabled
        ),
        kinds = state.store.reprojection.secondaryPlanes ? 5 : 1,
        culling = createRasterCulling(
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
      const views = activeViews.map((v, viewIndex) => {
        const layers = state.store.multiview.views[v.id].layers,
          { u: w, v: h, w: d } = v.axes,
          atlasHeight =
            h + (state.store.reprojection.secondaryPlanes ? 4 * d : 0);
        if (
          Math.max(w, atlasHeight) > device.limits.maxTextureDimension2D ||
          layers > device.limits.maxTextureArrayLayers
        )
          throw Error(
            'Additional view geometry exceeds texture limits; reduce its resolution/depth.'
          );
        const texture = tag(
          device.createTexture({
            label: `View ${v.id} raster depth and identities`,
            size: [Math.max(w, h), atlasHeight, layers],
            format: 'rgba32uint',
            usage:
              GPUTextureUsage.RENDER_ATTACHMENT |
              GPUTextureUsage.TEXTURE_BINDING |
              GPUTextureUsage.COPY_SRC,
          })
        );
        const depth = tag(
          device.createTexture({
            label: `View ${v.id} raster depth test`,
            size: [Math.max(w, h), atlasHeight],
            format: 'depth32float',
            usage: GPUTextureUsage.RENDER_ATTACHMENT,
          })
        );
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
            size: layers * 5 * 256,
            usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
          })
        );
        const passData = new Uint32Array(layers * 5 * 64);
        for (let l = 0; l < layers; l++)
          for (let k = 0; k < 5; k++)
            passData.set([k === 0 ? 4 : k - 1, l, 0, 0], (l * 5 + k) * 64);
        device.queue.writeBuffer(passes, 0, passData);
        const bundles = Array.from({ length: layers * 5 }, (_, i) => {
          const l = Math.floor(i / 5),
            kind = i % 5,
            group = device.createBindGroup({
              layout: bindings,
              entries: [
                ...[
                  scene.facesBuffer,
                  scene.modelsBuffer,
                  scene.uvsBuffer,
                  scene.materialsBuffer,
                  config,
                  inverse,
                ].map((buffer, binding) => ({
                  binding,
                  resource: { buffer },
                })),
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
                ...scene.materialTextures.map((t, j) => ({
                  binding: 9 + j,
                  resource: t.createView({ dimension: '2d-array' }),
                })),
              ],
            });
          const b = device.createRenderBundleEncoder({
            colorFormats: ['rgba32uint'],
            depthStencilFormat: 'depth32float',
          });
          b.setPipeline(kind === 0 ? xy : auxiliary);
          b.setBindGroup(0, group, [i * 256]);
          scene.rasterDraws.forEach((draw, drawIndex) => {
            if (culling) {
              if (kind < kinds)
                b.drawIndirect(
                  culling.arguments,
                  culling.offset(viewIndex * kinds + kind, drawIndex)
                );
            } else b.draw(draw.triangles * 3, 1, 0, draw.object);
          });
          return b.finish();
        });
        return { id: v.id, texture, depth, w, h, d, layers, bundles };
      });
      let pose: number[] = [],
        revision = -1;
      return {
        views,
        encode(encoder: GPUCommandEncoder) {
          const next = state.viewInvMatrix();
          if (
            revision === state.runtime.historyRevision &&
            pose.every((v, i) => v === next[i]) &&
            pose.length
          )
            return false;
          culling?.encode(encoder);
          for (const v of views)
            for (let l = 0; l < v.layers; l++)
              for (
                let k = 0;
                k < (state.store.reprojection.secondaryPlanes ? 5 : 1);
                k++
              ) {
                const pass = encoder.beginRenderPass({
                  label: `View ${v.id} plane ${k} layer ${l}`,
                  colorAttachments: [
                    {
                      view: v.texture.createView({
                        dimension: '2d',
                        baseArrayLayer: l,
                        arrayLayerCount: 1,
                      }),
                      loadOp: k === 0 ? 'clear' : 'load',
                      storeOp: 'store',
                      clearValue: [0, 0xffffffff, 0xffffffff, 0],
                    },
                  ],
                  depthStencilAttachment: {
                    view: v.depth.createView(),
                    depthClearValue: k === 0 ? 0 : 1,
                    depthLoadOp: 'clear',
                    depthStoreOp: 'discard',
                  },
                });
                pass.setViewport(
                  0,
                  k === 0 ? 0 : v.h + (k - 1) * v.d,
                  k < 3 ? v.w : v.h,
                  k === 0 ? v.h : v.d,
                  0,
                  1
                );
                pass.executeBundles([v.bundles[l * 5 + k]]);
                pass.end();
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
    encode: (e: GPUCommandEncoder) => resources()?.encode(e) ?? false,
    shader: (x: PipelineBuilder) => {
      const r = resources();
      if (!r) return '';
      return (
        r.views
          .map((v) =>
            x.bindTexture(`cacheViewMap${v.id}`, 'uint', v.texture, true)
          )
          .join('\n') +
        `\nfn cachePackedView(view:u32,xy:vec2i,layer:u32)->vec4u{switch view{${r.views.map((v) => `case ${v.id}u:{return textureLoad(cacheViewMap${v.id},xy,i32(layer),0);}`).join('')}default:{return vec4u(0u,0xffffffffu,0xffffffffu,0u);}}}`
      );
    },
  };
}
