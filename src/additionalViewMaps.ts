import {
  geometryGrid,
  geometryReaders,
  readerTables,
  useScaledGrid,
} from './geometryGrid';
import {
  cacheLayerResolutionScale,
  rescueViewLayout,
  secondaryViewLayers,
} from './cacheViews';
import { createMemo, onCleanup } from 'solid-js';
import { geometryEncoder } from './geometryRaster';
import { createRasterWork, type RasterExperiment } from './rasterWork';
import { packRasterAtlas } from './rasterAtlas';
import type { GPUContext, PipelineBuilder } from './gpu';
import type { AppState } from './store';
import { usesSixViewRescue } from './store';
import type { GeometryMapScene } from './geometryMaps';
import {
  rasterVisibilitySupported,
  type VisibilityRasterSource,
} from './visibility/rasterMaps';

/** All additional views share an atlas. Independent projections render into
 * isolated viewport/scissor regions in one raster pass. */
export function createAdditionalViewMaps(
  gpu: GPUContext,
  state: AppState,
  scene: GeometryMapScene,
  inverse: GPUBuffer,
  experiment?: RasterExperiment,
  raster?: RasterExperiment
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
      const localModels = localEnabled();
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
        'Additional geometry',
        (r) => owned.add(r)
      );
      const scale =
        scene.scaledStack &&
        !experiment &&
        !state.store.debugVisibility &&
        useScaledGrid(layers, scene.rasterChunks?.instanceCount ?? 0)
          ? cacheLayerResolutionScale(state.store)
          : 1;
      const grid = geometryGrid(
        atlas.width,
        atlas.height,
        layers,
        work.projections,
        scale
      );
      const sliceCount = grid?.slices ?? layers;
      const texture = tag(
        device.createTexture({
          label: 'Additional views raster atlas',
          size: [atlas.width, atlas.height, sliceCount],
          format: 'rgba32uint',
          usage:
            GPUTextureUsage.RENDER_ATTACHMENT |
            GPUTextureUsage.TEXTURE_BINDING |
            GPUTextureUsage.COPY_SRC |
            (layers > 1 ? GPUTextureUsage.STORAGE_BINDING : 0),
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
                (layers > 1 ? GPUTextureUsage.STORAGE_BINDING : 0),
            }),
            'diagnostics'
          )
        : undefined;
      const depth = tag(
        device.createTexture({
          label: 'Additional views raster depth test',
          size: [atlas.width, atlas.height],
          format: 'depth32float',
          usage: GPUTextureUsage.RENDER_ATTACHMENT,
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
        return { id: v.id, w, h, d, rect, config };
      });
      const encodeMaps = geometryEncoder(
        {
          gpu,
          scene,
          work,
          layers,
          own: (r) => owned.add(r),
          targets: [{ geometry: texture, local, depth, grid }],
        },
        work.projections.map((_, i) => views[Math.floor(i / kinds)].config),
        experiment,
        raster
      );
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
          encodeMaps(encoder, next, state.runtime.historyRevision);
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
            ...(readerTables.has(r.texture)
              ? [readerTables.get(r.texture)!]
              : []),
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
        ${geometryReaders(x, r.texture, 'Secondary', !!r.local)}
        fn cacheViewAtlasXY(view:u32,xy:vec2i)->vec2i{switch view{${r.views.map((v) => `case ${v.id}u:{return xy+vec2i(${v.rect.x},${v.rect.y});}`).join('')}default:{return xy;}}}
        fn vrView(view:u32,xy:vec2u,layer:u32,word:u32)->vec4f{${r.local ? 'return readVisibilityViewAtlas(cacheViewAtlasXY(view,vec2i(xy)),layer*4u+word);' : 'return vec4f(0);'}}
        fn cachePackedView(view:u32,xy:vec2i,layer:u32)->vec4u{return readCacheViewAtlas(cacheViewAtlasXY(view,xy),layer);}`
      );
    },
  };
}
