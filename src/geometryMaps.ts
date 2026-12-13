import { createMemo, onCleanup } from 'solid-js';
import { createRasterCulling } from './rasterCulling';
import { createRasterWork, type RasterExperiment } from './rasterWork';
import { createPeelStencil } from './peelStencil';
import { packRasterAtlas, rasterBatchingEnabled } from './rasterAtlas';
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
import {
  geometryMapShader,
  primaryRasterSurfaceWGSL,
} from './shaders/geometryMaps';
export type GeometryMapScene = {
  facesBuffer: GPUBuffer;
  modelsBuffer: GPUBuffer;
  bvhBuffer: GPUBuffer;
  uvsBuffer: GPUBuffer;
  materialsBuffer: GPUBuffer;
  materialTextures: GPUTexture[];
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
      const primaryBase = auxiliary ? layers * 4 : 0;
      const passCount = layers * (auxiliary ? 5 : 1);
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
              (experiment && layers > 1 ? GPUTextureUsage.STORAGE_BINDING : 0),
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
      const localTargets = localModels
        ? Array.from({ length: 4 }, () => ({
            format: 'rgba32float' as GPUTextureFormat,
          }))
        : [];
      const stencil = createPeelStencil(gpu, [
        { format: 'rgba32float' },
        { format: 'rg32uint' },
        ...localTargets,
      ]);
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
          size: [width, height, layers],
          format: 'rgba32float',
          usage:
            GPUTextureUsage.RENDER_ATTACHMENT |
            GPUTextureUsage.TEXTURE_BINDING |
            GPUTextureUsage.COPY_SRC |
            (experiment && layers > 1 ? GPUTextureUsage.STORAGE_BINDING : 0),
        })
      );
      const identities = tag(
        device.createTexture({
          label: 'Layer geometry triangle and instance IDs',
          size: [width, height, layers],
          format: 'rg32uint',
          usage:
            GPUTextureUsage.RENDER_ATTACHMENT |
            GPUTextureUsage.TEXTURE_BINDING |
            GPUTextureUsage.COPY_SRC |
            (experiment && layers > 1 ? GPUTextureUsage.STORAGE_BINDING : 0),
        })
      );
      // Primary and auxiliary grids have different dimensions. Separate arrays
      // avoid padding every depth slice to the largest of viewport/depth axes.
      const auxGeometry = auxiliary
        ? tag(
            device.createTexture({
              label: 'Auxiliary geometry normals and depth',
              size: [auxAtlas.width, auxAtlas.height, layers],
              format: 'rgba32float',
              usage:
                GPUTextureUsage.RENDER_ATTACHMENT |
                GPUTextureUsage.TEXTURE_BINDING |
                GPUTextureUsage.COPY_SRC |
                (experiment && layers > 1
                  ? GPUTextureUsage.STORAGE_BINDING
                  : 0),
            })
          )
        : undefined;
      const auxIdentities = auxiliary
        ? tag(
            device.createTexture({
              label: 'Auxiliary geometry triangle and instance IDs',
              size: [auxAtlas.width, auxAtlas.height, layers],
              format: 'rg32uint',
              usage:
                GPUTextureUsage.RENDER_ATTACHMENT |
                GPUTextureUsage.TEXTURE_BINDING |
                GPUTextureUsage.COPY_SRC |
                (experiment && layers > 1
                  ? GPUTextureUsage.STORAGE_BINDING
                  : 0),
            })
          )
        : undefined;
      const auxiliaryDepth = auxiliary
        ? tag(
            device.createTexture({
              label: 'Auxiliary raster depth test',
              size: [auxAtlas.width, auxAtlas.height],
              format: stencil.format,
              usage: stencil.usage,
            })
          )
        : undefined;
      const depthTest = tag(
        device.createTexture({
          label: 'Primary raster depth test',
          size: [width, height],
          format: stencil.format,
          usage: stencil.usage,
        })
      );
      const empty = tag(
        device.createTexture({
          label: 'Empty preceding geometry layer',
          size: [1, 1],
          format: 'rgba32float',
          usage: GPUTextureUsage.TEXTURE_BINDING,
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
      const passParameters = buffer(
        passCount * 64,
        'Layer geometry passes',
        GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST
      );
      const passData = new Uint32Array(passCount * 64);
      for (let i = 0; i < passCount; i++)
        passData.set(
          [
            i < primaryBase ? Math.floor(i / layers) : 4,
            i % layers,
            i < primaryBase ? auxAtlas.rects[Math.floor(i / layers)].x : 0,
            i < primaryBase ? auxAtlas.rects[Math.floor(i / layers)].y : 0,
          ],
          i * 64
        );
      device.queue.writeBuffer(passParameters, 0, passData);
      const sampler = device.createSampler({
        minFilter: 'linear',
        magFilter: 'linear',
        mipmapFilter: 'linear',
      });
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
        false,
        'Forward geometry',
        (r) => owned.add(r)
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
                        binding === 6
                          ? ('unfilterable-float' as const)
                          : ('float' as const),
                      viewDimension:
                        binding === 6 ? ('2d' as const) : ('2d-array' as const),
                    },
                  }),
        })
      );
      const bindings = device.createBindGroupLayout({ entries });
      const module = device.createShaderModule({
        label: 'Layer geometry rasterization',
        code: geometryMapShader(
          scene.materialTextures.length,
          false,
          localModels,
          !!work
        ),
      });
      const pipelineDescriptor: GPURenderPipelineDescriptor = {
        label: 'Auxiliary geometry rasterization',
        layout: device.createPipelineLayout({ bindGroupLayouts: [bindings] }),
        vertex: { module, entryPoint: 'vertex' },
        fragment: {
          module,
          entryPoint: 'fragment',
          targets: [
            { format: 'rgba32float' },
            { format: 'rg32uint' },
            ...localTargets,
          ],
        },
        primitive: { topology: 'triangle-list', cullMode: 'none' },
        depthStencil: {
          format: stencil.format,
          depthWriteEnabled: true,
          depthCompare: 'less',
        },
      };
      const pipeline = device.createRenderPipeline({
        ...pipelineDescriptor,
        depthStencil: stencil.state('less'),
      });
      const primaryPipeline = device.createRenderPipeline({
        ...pipelineDescriptor,
        label: 'Primary geometry rasterization',
        depthStencil: stencil.state('greater'),
      });
      const makeGroup = (
        index: number,
        candidate = work?.candidates(index % layers)
      ) =>
        device.createBindGroup({
          layout: bindings,
          entries: [
            ...[
              scene.facesBuffer,
              scene.modelsBuffer,
              scene.uvsBuffer,
              scene.materialsBuffer,
              parameters,
              inverse,
            ].map((buffer, binding) => ({ binding, resource: { buffer } })),
            {
              binding: 6,
              resource:
                index % layers
                  ? (index >= primaryBase ? geometry : auxGeometry!).createView(
                      {
                        dimension: '2d',
                        baseArrayLayer:
                          index >= primaryBase
                            ? index - primaryBase - 1
                            : (index % layers) - 1,
                        arrayLayerCount: 1,
                      }
                    )
                  : empty.createView(),
            },
            { binding: 7, resource: sampler },
            { binding: 8, resource: { buffer: passParameters, size: 16 } },
            ...(work
              ? [work.chunks.chunks, work.chunks.instances, candidate!].map(
                  (buffer, i) => ({
                    binding: 9 + scene.materialTextures.length + i,
                    resource: { buffer },
                  })
                )
              : []),
            ...scene.materialTextures.map((t, i) => ({
              binding: 9 + i,
              resource: t.createView({ dimension: '2d-array' }),
            })),
          ],
        });
      const groups = Array.from({ length: passCount }, (_, i) => makeGroup(i));

      const culling = work
        ? undefined
        : createRasterCulling(
            gpu,
            scene,
            inverse,
            Array.from({ length: auxiliary ? 5 : 1 }, (_, kind) => ({
              view: 0,
              kind,
              bounds: [a, b, near, far] as const,
            })),
            'Forward geometry',
            (buffer) => owned.add(buffer)
          );
      const bundles = groups.map((group, index) => {
        const bundle = device.createRenderBundleEncoder({
          colorFormats: [
            'rgba32float',
            'rg32uint',
            ...localTargets.map((t) => t.format),
          ],
          depthStencilFormat: stencil.format,
        });
        bundle.setPipeline(index >= primaryBase ? primaryPipeline : pipeline);
        bundle.setBindGroup(0, group, [index * 256]);
        if (work)
          bundle.drawIndirect(
            work.arguments,
            work.offset(
              index >= primaryBase ? 0 : Math.floor(index / layers) + 1
            )
          );
        else
          scene.rasterDraws.forEach((draw, i) => {
            if (culling)
              bundle.drawIndirect(
                culling.arguments,
                culling.offset(
                  index >= primaryBase ? 0 : Math.floor(index / layers) + 1,
                  i
                )
              );
            else bundle.draw(draw.triangles * 3, 1, 0, draw.object);
          });
        return bundle.finish({ label: 'Geometry layer ' + index });
      });
      const adaptive =
        layers > 1 &&
        work &&
        experiment?.({
          gpu,
          scene,
          work,
          bindings,
          layers,
          own: (r) => owned.add(r),
          targets: [
            { geometry, identities, local: localPrimary, depth: depthTest },
            ...(auxiliary
              ? [
                  {
                    geometry: auxGeometry!,
                    identities: auxIdentities!,
                    local: localAux,
                    depth: auxiliaryDepth!,
                  },
                ]
              : []),
          ],
          group: (plane, l, candidates = work.candidates(0)) => {
            const i = (plane ? (plane - 1) * layers : primaryBase) + l;
            return [makeGroup(i, candidates), i * 256];
          },
        });
      let pose: number[] = [],
        lastRevision = -1;
      return {
        geometry,
        identities,
        auxGeometry,
        auxIdentities,
        parameters,
        primaryBase,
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
          if (adaptive) {
            adaptive(encoder, next, revision);
            pose = Array.from(next);
            lastRevision = revision;
            return true;
          }
          culling?.encode(encoder);
          const reuse = work?.beginFrame(next, revision);
          const batched = rasterBatchingEnabled();
          for (let layer = 0; layer < layers; layer++) {
            work?.encode(
              encoder,
              layer,
              [geometry, ...(auxGeometry ? [auxGeometry] : [])],
              [depthTest, auxiliaryDepth],
              reuse
            );
            const groups = auxiliary
              ? batched
                ? [[0, 1, 2, 3], [4]]
                : [[0], [1], [2], [3], [4]]
              : [[4]];
            for (const kinds of groups) {
              const primary = kinds[0] === 4,
                firstAux = kinds[0] === 0;
              const pass = encoder.beginRenderPass({
                label: primary
                  ? 'Primary layer ' + layer
                  : (batched
                      ? 'Secondary planes batch layer '
                      : 'Secondary planes serial layer ') + layer,
                colorAttachments: [
                  {
                    view: (primary ? geometry : auxGeometry!).createView({
                      dimension: '2d',
                      baseArrayLayer: layer,
                      arrayLayerCount: 1,
                    }),
                    loadOp: primary || firstAux ? 'clear' : 'load',
                    storeOp: 'store',
                    clearValue: [0, 0, 0, 0],
                  },
                  {
                    view: (primary ? identities : auxIdentities!).createView({
                      dimension: '2d',
                      baseArrayLayer: layer,
                      arrayLayerCount: 1,
                    }),
                    loadOp: primary || firstAux ? 'clear' : 'load',
                    storeOp: 'store',
                    clearValue: [0xffffffff, 0xffffffff, 0, 0],
                  },
                  ...localTargets.map((_, word) => ({
                    view: (primary ? localPrimary! : localAux!).createView({
                      dimension: '2d' as const,
                      baseArrayLayer: layer * 4 + word,
                      arrayLayerCount: 1,
                    }),
                    loadOp:
                      primary || firstAux
                        ? ('clear' as const)
                        : ('load' as const),
                    storeOp: 'store' as const,
                    clearValue: [0, 0, 0, 0] as GPUColor,
                  })),
                ],
                depthStencilAttachment: {
                  view: (primary ? depthTest : auxiliaryDepth!).createView(),
                  depthClearValue: primary ? 0 : 1,
                  depthLoadOp: primary || firstAux ? 'clear' : 'load',
                  depthStoreOp:
                    primary || batched || kinds[0] === 3 ? 'discard' : 'store',
                  ...stencil.attachment(
                    primary || firstAux,
                    layer,
                    !primary && !batched && kinds[0] !== 3
                  ),
                },
              });
              if (primary || firstAux)
                stencil.prepare(
                  pass,
                  layer,
                  primary ? width : auxAtlas.width,
                  primary ? height : auxAtlas.height,
                  primary ? geometry : auxGeometry!
                );
              else pass.setStencilReference(1);
              for (const kind of kinds) {
                const rect = primary
                  ? { x: 0, y: 0, width, height }
                  : auxAtlas.rects[kind];
                pass.setViewport(rect.x, rect.y, rect.width, rect.height, 0, 1);
                pass.setScissorRect(rect.x, rect.y, rect.width, rect.height);
                pass.executeBundles([
                  bundles[(primary ? primaryBase : kind * layers) + layer],
                ]);
              }
              pass.end();
            }
          }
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
  fn forwardAuxPixel(kind:u32,xy:vec2i)->vec2i{switch kind{${r.auxAtlas.rects.map((p, i) => `case ${i}u:{return xy+vec2i(${p.x},${p.y});}`).join('')}default:{return xy;}}}
  fn forwardAuxGeometry(kind:u32,xy:vec2i,layer:u32)->vec4f{${r.auxGeometry ? 'return textureLoad(layerGeometryMaps,forwardAuxPixel(kind,xy),i32(layer),0);' : 'return vec4f(0);'}}
  fn forwardAuxIdentity(kind:u32,xy:vec2i,layer:u32)->vec2u{${r.auxIdentities ? 'return textureLoad(layerIdentityMaps,forwardAuxPixel(kind,xy),i32(layer),0).xy;' : 'return vec2u(0xffffffffu);'}}
  fn vrForward(kind:u32,xy:vec2u,layer:u32,word:u32)->vec4f{
    ${r.localPrimary ? 'if kind==0u{return textureLoad(primaryVisibilityMaps,vec2i(xy),i32(layer*4u+word),0);}' : ''}
    ${r.localAux ? 'return textureLoad(layerVisibilityMaps,forwardAuxPixel(kind-1u,vec2i(xy)),i32(layer*4u+word),0);' : 'return vec4f(0);'}
  }
  ${x.bindVarBuffer('uniform', 'layerMapConfig:LayerMapConfig', r.parameters)}
  ${primaryRasterSurfaceWGSL}
`;
    },
  };
}
