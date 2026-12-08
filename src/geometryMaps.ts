import { createMemo, onCleanup } from 'solid-js';
import { createRasterCulling } from './rasterCulling';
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
  const count = s.gBuffer.layers * (auxiliary ? 4 : 1);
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
  auxiliaryEnabled: () => boolean
) {
  const { device } = gpu;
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
    const tag = <T extends GPUTexture | GPUBuffer>(r: T): T => {
      owned.add(r);
      return gpu.tagResource(r, 'frameImages');
    };
    const buffer = (words: number, label: string, usage: number) =>
      tag(device.createBuffer({ size: Math.max(16, words * 4), label, usage }));
    try {
      const maxWidth = width > height ? width : height;
      const primaryBase = auxiliary ? layers * 4 : 0;
      const passCount = layers * (auxiliary ? 5 : 1);
      if (
        Math.max(maxWidth, depth) > device.limits.maxTextureDimension2D ||
        passCount > device.limits.maxTextureArrayLayers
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
            GPUTextureUsage.COPY_SRC,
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
            GPUTextureUsage.COPY_SRC,
        })
      );
      // Primary and auxiliary grids have different dimensions. Separate arrays
      // avoid padding every depth slice to the largest of viewport/depth axes.
      const auxGeometry = auxiliary
        ? tag(
            device.createTexture({
              label: 'Auxiliary geometry normals and depth',
              size: [maxWidth, depth, layers * 4],
              format: 'rgba32float',
              usage:
                GPUTextureUsage.RENDER_ATTACHMENT |
                GPUTextureUsage.TEXTURE_BINDING |
                GPUTextureUsage.COPY_SRC,
            })
          )
        : undefined;
      const auxIdentities = auxiliary
        ? tag(
            device.createTexture({
              label: 'Auxiliary geometry triangle and instance IDs',
              size: [maxWidth, depth, layers * 4],
              format: 'rg32uint',
              usage:
                GPUTextureUsage.RENDER_ATTACHMENT |
                GPUTextureUsage.TEXTURE_BINDING |
                GPUTextureUsage.COPY_SRC,
            })
          )
        : undefined;
      const auxiliaryDepth = auxiliary
        ? tag(
            device.createTexture({
              label: 'Auxiliary raster depth test',
              size: [maxWidth, depth],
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
          [i < primaryBase ? Math.floor(i / layers) : 4, i % layers, 0, 0],
          i * 64
        );
      device.queue.writeBuffer(passParameters, 0, passData);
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
        code: geometryMapShader(scene.materialTextures.length),
      });
      const pipelineDescriptor: GPURenderPipelineDescriptor = {
        label: 'Auxiliary geometry rasterization',
        layout: device.createPipelineLayout({ bindGroupLayouts: [bindings] }),
        vertex: { module, entryPoint: 'vertex' },
        fragment: {
          module,
          entryPoint: 'fragment',
          targets: [{ format: 'rgba32float' }, { format: 'rg32uint' }],
        },
        primitive: { topology: 'triangle-list', cullMode: 'none' },
        depthStencil: {
          format: 'depth32float',
          depthWriteEnabled: true,
          depthCompare: 'less',
        },
      };
      const pipeline = device.createRenderPipeline(pipelineDescriptor);
      const primaryPipeline = device.createRenderPipeline({
        ...pipelineDescriptor,
        label: 'Primary geometry rasterization',
        depthStencil: {
          ...pipelineDescriptor.depthStencil!,
          depthCompare: 'greater',
        },
      });
      const groups = Array.from({ length: passCount }, (_, index) =>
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
                            : index - 1,
                        arrayLayerCount: 1,
                      }
                    )
                  : empty.createView(),
            },
            { binding: 7, resource: sampler },
            { binding: 8, resource: { buffer: passParameters, size: 16 } },
            ...scene.materialTextures.map((t, i) => ({
              binding: 9 + i,
              resource: t.createView({ dimension: '2d-array' }),
            })),
          ],
        })
      );

      const culling = createRasterCulling(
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
          colorFormats: ['rgba32float', 'rg32uint'],
          depthStencilFormat: 'depth32float',
        });
        bundle.setPipeline(index >= primaryBase ? primaryPipeline : pipeline);
        bundle.setBindGroup(0, group, [index * 256]);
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
        encode(encoder: GPUCommandEncoder) {
          const next = state.viewInvMatrix(),
            revision = state.runtime.historyRevision;
          if (
            revision === lastRevision &&
            pose.length &&
            pose.every((v, i) => v === next[i])
          )
            return false;
          culling?.encode(encoder);
          for (let index = 0; index < passCount; index++) {
            const pass = encoder.beginRenderPass({
              label:
                index >= primaryBase
                  ? `Primary layer ${index % layers}`
                  : `Secondary plane ${Math.floor(index / layers)} layer ${index % layers}`,
              colorAttachments: [
                {
                  view: (index >= primaryBase
                    ? geometry
                    : auxGeometry!
                  ).createView({
                    dimension: '2d',
                    baseArrayLayer:
                      index >= primaryBase ? index - primaryBase : index,
                    arrayLayerCount: 1,
                  }),
                  loadOp: 'clear',
                  storeOp: 'store',
                  clearValue: [0, 0, 0, 0],
                },
                {
                  view: (index >= primaryBase
                    ? identities
                    : auxIdentities!
                  ).createView({
                    dimension: '2d',
                    baseArrayLayer:
                      index >= primaryBase ? index - primaryBase : index,
                    arrayLayerCount: 1,
                  }),
                  loadOp: 'clear',
                  storeOp: 'store',
                  clearValue: [0xffffffff, 0xffffffff, 0, 0],
                },
              ],
              depthStencilAttachment: {
                view: (index >= primaryBase
                  ? depthTest
                  : auxiliaryDepth!
                ).createView(),
                depthClearValue: index >= primaryBase ? 0 : 1,
                depthLoadOp: 'clear',
                depthStoreOp: 'discard',
              },
            });
            pass.setViewport(
              0,
              0,
              index >= primaryBase
                ? width
                : planeWidths[Math.floor(index / layers)],
              index >= primaryBase ? height : depth,
              0,
              1
            );
            pass.executeBundles([bundles[index]]);
            pass.end();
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
  ${x.bindVarBuffer('uniform', 'layerMapConfig:LayerMapConfig', r.parameters)}
  ${primaryRasterSurfaceWGSL}
`;
    },
  };
}
