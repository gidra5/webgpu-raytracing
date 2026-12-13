import {
  geometryGrid,
  geometryReaders,
  readerTables,
  useScaledGrid,
} from './geometryGrid';
import { cacheLayerResolutionScale } from './cacheViews';
import { createMemo, onCleanup } from 'solid-js';
import { geometryEncoder } from './geometryRaster';
import { createRasterWork, type RasterExperiment } from './rasterWork';
import { packRasterAtlas } from './rasterAtlas';
import {
  rasterVisibilitySupported,
  type VisibilityRasterSource,
} from './visibility/rasterMaps';
import type { GPUContext, PipelineBuilder } from './gpu';
import {
  ProjectionType,
  usesLegacyGI,
  usesTransportHistory,
  supportsSixViewRescue,
  usesSixViewRescue,
  type AppState,
} from './store';
import { primaryRasterSurfaceWGSL } from './shaders/geometryMaps';
export type GeometryMapScene = {
  facesBuffer: GPUBuffer;
  modelsBuffer: GPUBuffer;
  bvhBuffer: GPUBuffer;
  uvsBuffer: GPUBuffer;
  materialsBuffer: GPUBuffer;
  materialTextures: GPUTexture[];
  scaledStack?: boolean;
  rasterOrder?: { permutation: GPUBuffer; ends: number[] };
  rasterDraws: { object: number; triangles: number }[];
  rasterChunks?: import('./rasterChunks').RasterChunks;
};
/** Two-sided geometric peels; shading preserves single-sided outward normals. */
export function primaryGeometryActive(s: AppState['store']) {
  return (
    s.camera.projectionType === ProjectionType.Perspective &&
    s.camera.circleOfConfusion === 0 &&
    (!usesLegacyGI(s) ||
      (s.reprojection.enabled &&
        supportsSixViewRescue(s) &&
        (s.reprojection.secondaryPlanes || usesSixViewRescue(s)))) &&
    !usesTransportHistory(s)
  );
}
export function validateGeometryMaps(
  s: AppState['store'],
  width: number,
  height: number,
  limits: GPUSupportedLimits,
  auxiliary: boolean
) {
  if (!primaryGeometryActive(s)) return;
  const count = s.gBuffer.layers;
  if (
    Math.max(
      width,
      height,
      auxiliary ? s.reprojection.secondaryDepthResolution : 0
    ) > limits.maxTextureDimension2D ||
    count > limits.maxTextureArrayLayers
  )
    throw Error(
      'Layer geometry maps exceed this GPU’s texture limits. Reduce resolution or depth layers.'
    );
}
export function createGeometryMaps(
  gpu: GPUContext,
  state: AppState,
  scene: GeometryMapScene,
  inverse: GPUBuffer,
  auxiliaryEnabled: () => boolean,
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
    if (!primaryGeometryActive(state.store)) return;
    const width = state.runtime.view[0],
      height = state.runtime.view[1],
      depth = state.store.reprojection.secondaryDepthResolution,
      layers = state.store.gBuffer.layers,
      auxiliary = auxiliaryEnabled();
    validateGeometryMaps(state.store, width, height, device.limits, auxiliary);
    let a = Math.tan(state.store.camera.fov / 2),
      b = (a * height) / width;
    if (state.store.camera.fovOrientation === 1) {
      b = a;
      a *= width / height;
    }
    if (state.store.camera.fovOrientation === 2) {
      a *= width / Math.hypot(width, height);
      b = (a * height) / width;
    }
    const near = state.store.camera.near,
      far = state.store.camera.far,
      linear = state.store.multiview.linearRange,
      logRange = Math.log1p((far - near) / (linear + near));
    const planeWidths = [width, width, height, height],
      starts = [0, 0, 0, 0];
    const owned = new Set<GPUTexture | GPUBuffer>();
    const tag = <T extends GPUTexture | GPUBuffer>(
      r: T,
      category: 'frameImages' | 'diagnostics' = 'frameImages'
    ): T => {
      owned.add(r);
      return gpu.tagResource(r, category);
    };
    const buffer = (words: number, label: string, usage: number) =>
      tag(device.createBuffer({ size: Math.max(16, words * 4), label, usage }));
    try {
      const maxWidth = width > height ? width : height;
      const auxAtlas = auxiliary
        ? packRasterAtlas(
            planeWidths.map((width) => ({ width, height: depth })),
            device.limits.maxTextureDimension2D
          )
        : {
            width: 1,
            height: 1,
            rects: planeWidths.map(() => ({ x: 0, y: 0, width: 1, height: 1 })),
          };

      const scale =
        scene.scaledStack &&
        !experiment &&
        !state.store.debugVisibility &&
        useScaledGrid(layers, scene.rasterChunks?.instanceCount ?? 0)
          ? cacheLayerResolutionScale(state.store)
          : 1;
      const primaryGrid = geometryGrid(
        width,
        height,
        layers,
        [{ x: 0, y: 0, width, height }],
        scale
      );
      const auxGrid = auxiliary
        ? geometryGrid(
            auxAtlas.width,
            auxAtlas.height,
            layers,
            auxAtlas.rects,
            scale
          )
        : undefined;
      const mainCount = primaryGrid?.slices ?? layers;
      const auxCount = auxGrid?.slices ?? layers;
      const localModels =
        localEnabled() && layers * 4 <= device.limits.maxTextureArrayLayers;
      const localTexture = (w: number, h: number, n: number, label: string) =>
        tag(
          device.createTexture({
            label,
            size: [w, h, n * 4],
            format: 'rgba32float',
            usage:
              GPUTextureUsage.RENDER_ATTACHMENT |
              GPUTextureUsage.TEXTURE_BINDING |
              GPUTextureUsage.COPY_SRC |
              (layers > 1 ? GPUTextureUsage.STORAGE_BINDING : 0),
          }),
          'diagnostics'
        );
      const localPrimary = localModels
        ? localTexture(
            width,
            height,
            layers,
            'Visibility primary raster models'
          )
        : undefined;
      const localAux =
        localModels && auxiliary
          ? localTexture(
              auxAtlas.width,
              auxAtlas.height,
              layers,
              'Visibility auxiliary raster models'
            )
          : undefined;
      if (
        Math.max(maxWidth, depth) > device.limits.maxTextureDimension2D ||
        layers > device.limits.maxTextureArrayLayers
      )
        throw Error(
          'Secondary geometry maps exceed this GPU’s texture limits.'
        );
      const geometry = tag(
        device.createTexture({
          label: 'Layer geometry normals and depth',
          size: [width, height, mainCount],
          format: 'rgba32float',
          usage:
            GPUTextureUsage.RENDER_ATTACHMENT |
            GPUTextureUsage.TEXTURE_BINDING |
            GPUTextureUsage.COPY_SRC |
            (layers > 1 ? GPUTextureUsage.STORAGE_BINDING : 0),
        })
      );
      const identities = tag(
        device.createTexture({
          label: 'Layer geometry triangle and instance IDs',
          size: [width, height, mainCount],
          format: 'rg32uint',
          usage:
            GPUTextureUsage.RENDER_ATTACHMENT |
            GPUTextureUsage.TEXTURE_BINDING |
            GPUTextureUsage.COPY_SRC |
            (layers > 1 ? GPUTextureUsage.STORAGE_BINDING : 0),
        })
      );
      // Primary and auxiliary grids have different dimensions. Separate arrays
      // avoid padding every depth slice to the largest of viewport/depth axes.
      const auxGeometry = auxiliary
        ? tag(
            device.createTexture({
              label: 'Auxiliary geometry normals and depth',
              size: [auxAtlas.width, auxAtlas.height, auxCount],
              format: 'rgba32float',
              usage:
                GPUTextureUsage.RENDER_ATTACHMENT |
                GPUTextureUsage.TEXTURE_BINDING |
                GPUTextureUsage.COPY_SRC |
                (layers > 1 ? GPUTextureUsage.STORAGE_BINDING : 0),
            })
          )
        : undefined;
      const auxIdentities = auxiliary
        ? tag(
            device.createTexture({
              label: 'Auxiliary geometry triangle and instance IDs',
              size: [auxAtlas.width, auxAtlas.height, auxCount],
              format: 'rg32uint',
              usage:
                GPUTextureUsage.RENDER_ATTACHMENT |
                GPUTextureUsage.TEXTURE_BINDING |
                GPUTextureUsage.COPY_SRC |
                (layers > 1 ? GPUTextureUsage.STORAGE_BINDING : 0),
            })
          )
        : undefined;
      const auxiliaryDepth = auxiliary
        ? tag(
            device.createTexture({
              label: 'Auxiliary raster depth test',
              size: [auxAtlas.width, auxAtlas.height],
              format: 'depth32float',
              usage: GPUTextureUsage.RENDER_ATTACHMENT,
            })
          )
        : undefined;
      const depthTest = tag(
        device.createTexture({
          label: 'Primary raster depth test',
          size: [width, height],
          format: 'depth32float',
          usage: GPUTextureUsage.RENDER_ATTACHMENT,
        })
      );
      const parameters = buffer(
        32,
        'Layer geometry descriptors',
        GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST
      );
      const parametersData = new Uint32Array(32),
        floats = new Float32Array(parametersData.buffer);
      floats.set([
        a,
        b,
        near,
        far,
        linear,
        logRange,
        state.store.reprojection.pointAccuracy,
        0,
      ]);
      parametersData.set([width, height, depth, layers], 8);
      planeWidths.forEach((w, i) =>
        parametersData.set([w, starts[i], 0, 0], 16 + i * 4)
      );
      device.queue.writeBuffer(parameters, 0, parametersData);
      const work = createRasterWork(
        gpu,
        scene,
        inverse,
        Array.from({ length: auxiliary ? 5 : 1 }, (_, kind) => {
          const primary = kind === 0,
            rect = primary
              ? { x: 0, y: 0, width, height }
              : auxAtlas.rects[kind - 1];
          return {
            view: 0,
            kind,
            bounds: [a, b, near, far] as const,
            width: rect.width,
            height: rect.height,
            x: rect.x,
            y: rect.y,
            source: primary ? 0 : 1,
            linear,
            accuracy: state.store.reprojection.pointAccuracy,
          };
        }),
        layers,
        'Forward geometry',
        (r) => owned.add(r)
      );
      const encodeMaps = geometryEncoder(
        {
          gpu,
          scene,
          work,
          layers,
          own: (r) => owned.add(r),
          targets: [
            {
              geometry,
              identities,
              local: localPrimary,
              depth: depthTest,
              grid: primaryGrid,
            },
            ...(auxGeometry
              ? [
                  {
                    geometry: auxGeometry,
                    grid: auxGrid,
                    identities: auxIdentities!,
                    local: localAux,
                    depth: auxiliaryDepth!,
                  },
                ]
              : []),
          ],
        },
        work.projections.map(() => parameters),
        experiment,
        raster
      );
      let pose: number[] = [],
        lastRevision = -1;
      return {
        geometry,
        identities,
        auxGeometry,
        auxIdentities,
        parameters,
        width,
        height,
        layers,
        localPrimary,
        localAux,
        auxAtlas,
        work,
        visibilitySources: (): VisibilityRasterSource[] =>
          localPrimary
            ? [
                {
                  texture: localPrimary,
                  view: 0,
                  kind: 0,
                  width,
                  height,
                  originY: 0,
                  baseLayer: 0,
                },
                ...(localAux
                  ? planeWidths.map((w, i) => ({
                      texture: localAux,
                      view: 0,
                      kind: i + 1,
                      width: w,
                      height: depth,
                      originX: auxAtlas.rects[i].x,
                      originY: auxAtlas.rects[i].y,
                      baseLayer: 0,
                    }))
                  : []),
              ]
            : [],
        encode(encoder: GPUCommandEncoder) {
          const next = state.viewInvMatrix(),
            revision = state.runtime.historyRevision;
          if (
            revision === lastRevision &&
            pose.length &&
            pose.every((v, i) => v === next[i])
          )
            return false;
          encodeMaps(encoder, next, revision);
          pose = Array.from(next);
          lastRevision = revision;
          return true;
        },
        dispose() {
          for (const r of owned) r.destroy();
          owned.clear();
        },
      };
    } catch (error) {
      for (const r of owned) r.destroy();
      throw error;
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
            r.geometry,
            r.identities,
            ...[
              readerTables.get(r.geometry),
              r.auxGeometry && readerTables.get(r.auxGeometry),
            ].filter((t): t is GPUTexture => !!t),
            ...(r.auxGeometry ? [r.auxGeometry, r.auxIdentities!] : []),
            ...(r.localPrimary ? [r.localPrimary] : []),
            ...(r.localAux ? [r.localAux] : []),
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
    active: () => !!resources(),
    encode: (encoder: GPUCommandEncoder) =>
      resources()?.encode(encoder) ?? false,
    shader(x: PipelineBuilder) {
      const r = resources();
      if (!r) return '';
      return /*wgsl*/ `
  ${x.bindTexture('primaryGeometryMaps', 'unfilterable-float', r.geometry, true)}
  ${r.auxGeometry ? x.bindTexture('layerGeometryMaps', 'unfilterable-float', r.auxGeometry, true) : ''}
  ${x.bindTexture('primaryIdentityMaps', 'uint', r.identities, true)}
  ${r.auxIdentities ? x.bindTexture('layerIdentityMaps', 'uint', r.auxIdentities, true) : ''}
  ${r.localPrimary ? x.bindTexture('primaryVisibilityMaps', 'unfilterable-float', r.localPrimary, true) : ''}
  ${r.localAux ? x.bindTexture('layerVisibilityMaps', 'unfilterable-float', r.localAux, true) : ''}
  ${geometryReaders(x, r.geometry, 'Main', !!r.localPrimary)}
  ${geometryReaders(x, r.auxGeometry, 'Aux', !!r.localAux)}
  fn forwardAuxPixel(kind:u32,xy:vec2i)->vec2i{switch kind{${r.auxAtlas.rects.map((p, i) => `case ${i}u:{return xy+vec2i(${p.x},${p.y});}`).join('')}default:{return xy;}}}
  fn forwardAuxGeometry(kind:u32,xy:vec2i,layer:u32)->vec4f{${r.auxGeometry ? 'return readLayerGeometryMaps(forwardAuxPixel(kind,xy),layer);' : 'return vec4f(0);'}}
  fn forwardAuxIdentity(kind:u32,xy:vec2i,layer:u32)->vec2u{${r.auxIdentities ? 'return readLayerIdentityMaps(forwardAuxPixel(kind,xy),layer).xy;' : 'return vec2u(0xffffffffu);'}}
  fn vrForward(kind:u32,xy:vec2u,layer:u32,word:u32)->vec4f{
    ${r.localPrimary ? 'if kind==0u{return readPrimaryVisibilityMaps(vec2i(xy),layer*4u+word);}' : ''}
    ${r.localAux ? 'return readLayerVisibilityMaps(forwardAuxPixel(kind-1u,vec2i(xy)),layer*4u+word);' : 'return vec4f(0);'}
  }
  ${x.bindVarBuffer('uniform', 'layerMapConfig:LayerMapConfig', r.parameters)}
  ${primaryRasterSurfaceWGSL}
`;
    },
  };
}
