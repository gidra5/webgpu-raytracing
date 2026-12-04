import { createMemo, createSignal, onCleanup } from 'solid-js';
import type { GPUContext, PipelineBuilder } from './gpu';
import {
  ProjectionType,
  ShadingModel,
  usesLegacyGI,
  usesTransportHistory,
  viewportSampleCapacity,
  type AppState,
} from './store';
import { createGpuBucketWorklist } from './multiview/gpuWorklist';
import structs from './shaders/structs';
import { textureSamplingModule } from './shaders/materials';
import secondaryShader from './shaders/secondaryCache';

export function secondaryCacheActive(s: AppState['store']) {
  return (
    s.reprojection.secondaryPlanes &&
    s.reprojection.enabled &&
    !s.multiview.enabled &&
    s.shadingModel === ShadingModel.Diffuse &&
    !usesLegacyGI(s) &&
    !usesTransportHistory(s) &&
    s.camera.projectionType === ProjectionType.Perspective &&
    s.camera.circleOfConfusion === 0
  );
}
/** Reject impossible layouts before settings replace the usable allocation. */
export function validateSecondaryAllocation(
  s: AppState['store'],
  width: number,
  height: number,
  limits: GPUSupportedLimits
) {
  if (!secondaryCacheActive(s)) return;
  if (limits.maxStorageBuffersPerShaderStage < 16)
    throw Error('Secondary rescue planes require 16 storage-buffer bindings.');
  const depth = s.reprojection.secondaryDepthResolution,
    layers = s.gBuffer.layers,
    n = s.gBuffer.samples,
    retainedCapacity = n * s.multiview.reprojectionCapacityScale;
  if (
    Math.max(width, height, depth) > limits.maxTextureDimension2D ||
    layers * 4 > limits.maxTextureArrayLayers
  )
    throw Error('Secondary geometry maps exceed this GPU’s texture limits.');
  const cells = 2 * (width + height) * depth * layers,
    slots = cells * retainedCapacity,
    primary = width * height * layers * viewportSampleCapacity(s),
    pixels = width * height;
  const limit = Math.min(
    limits.maxBufferSize,
    limits.maxStorageBufferBindingSize
  );
  if (
    ![cells, slots, primary].every(Number.isSafeInteger) ||
    slots >= 0xffffffff ||
    primary + slots >= 0xffffffff ||
    Math.max(
      slots * 40 + Math.ceil(slots / 32) * 4,
      (4 + 2 * (primary + slots)) * 4
    ) > limit ||
    Math.max(
      9 + 3 * cells + primary + slots * 2 + 2 * Math.ceil(cells / 256),
      9 + 3 * pixels + slots + 2 * Math.ceil(pixels / 256)
    ) *
      4 >
      limit * 2
  )
    throw Error(
      'Secondary rescue storage exceeds this GPU’s buffer limits. Reduce secondary depth resolution, peels, or samples.'
    );
}
type Dispatch = (
  entry: string,
  encoder: GPUCommandEncoder,
  groups: number
) => void;
type Scene = {
  facesBuffer: GPUBuffer;
  modelsBuffer: GPUBuffer;
  uvsBuffer: GPUBuffer;
  materialsBuffer: GPUBuffer;
  materialTextures: GPUTexture[];
  rasterDraws: { object: number; triangles: number }[];
};

/** Four auxiliary stores supplement ordinary viewport history. Only geometry is
 * rasterized here; lighting still comes exclusively from the existing tracer.
 * Payloads are immutable during gather, then compact worklists select the next
 * population. No cache payload or counters are read back in ordinary frames.
 */
export function createSecondaryCache(
  gpu: GPUContext,
  state: AppState,
  scene: Scene,
  inverse: GPUBuffer
) {
  const { device } = gpu;
  const owned = new Set<GPUBuffer | GPUTexture>();
  const tag = <T extends GPUBuffer | GPUTexture>(r: T): T => {
    owned.add(r);
    return gpu.tagResource(r, 'multiview');
  };
  const buffer = (words: number, label: string, usage: number) => {
    if (
      words * 4 >
      Math.min(
        device.limits.maxBufferSize,
        device.limits.maxStorageBufferBindingSize
      )
    )
      throw Error(
        `${label} exceeds this GPU's buffer limit. Reduce secondary depth resolution, peels, or samples.`
      );
    return tag(
      device.createBuffer({ size: Math.max(16, words * 4), label, usage })
    );
  };
  const [bank, setBank] = createSignal(0);
  let committed = false;
  let retainedHistories: GPUBuffer[] | undefined;
  let retainedSlots = 0;
  const data = createMemo(() => {
    if (!secondaryCacheActive(state.store)) return;
    if (device.limits.maxStorageBuffersPerShaderStage < 16)
      throw Error(
        'Secondary rescue planes require 16 storage-buffer bindings.'
      );
    const width = state.runtime.view[0],
      height = state.runtime.view[1],
      depth = state.store.reprojection.secondaryDepthResolution;
    const layers = state.store.gBuffer.layers,
      capacity =
        state.store.gBuffer.samples *
        state.store.multiview.reprojectionCapacityScale;
    let a = Math.tan(state.store.camera.fov / 2),
      b = (a * height) / width;
    if (state.store.camera.fovOrientation === 1) {
      b = a;
      a *= width / height;
    }
    if (state.store.camera.fovOrientation === 2) {
      const length = Math.hypot(width, height);
      a *= width / length;
      b = (a * height) / width;
    }
    const near = state.store.camera.near,
      far = state.store.camera.far;
    const linear = state.store.multiview.linearRange,
      logRange = Math.log1p((far - near) / (linear + near));
    const planeWidths = [width, width, height, height];
    const starts: number[] = [];
    let cells = 0;
    planeWidths.forEach((w) => {
      starts.push(cells);
      cells += w * depth * layers;
    });
    const slots = cells * capacity,
      primarySlots =
        width * height * layers * viewportSampleCapacity(state.store);
    const allocation = new Set<GPUBuffer | GPUTexture>();
    const before = new Set(owned);
    let migration: ReturnType<typeof createGpuBucketWorklist> | undefined,
      projection: ReturnType<typeof createGpuBucketWorklist> | undefined;
    try {
      const histories = [0, 1].map((i) =>
        buffer(
          slots * 10 + Math.ceil(slots / 32),
          `Secondary samples ${i}`,
          GPUBufferUsage.STORAGE |
            GPUBufferUsage.COPY_SRC |
            GPUBufferUsage.COPY_DST
        )
      );
      const input = buffer(
        4 + (primarySlots + slots) * 2,
        'Secondary candidate destinations and visibility',
        GPUBufferUsage.STORAGE |
          GPUBufferUsage.COPY_DST |
          GPUBufferUsage.COPY_SRC
      );
      const commands = buffer(
        12,
        'Secondary work counts',
        GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST
      );
      device.queue.writeBuffer(
        commands,
        0,
        new Uint32Array([
          slots,
          0,
          0,
          0,
          primarySlots + slots,
          0,
          0,
          0,
          primarySlots + slots * 2,
          0,
          0,
          0,
        ])
      );
      migration = createGpuBucketWorklist(
        device,
        cells,
        primarySlots + slots * 2,
        {
          tag: (r) => gpu.tagResource(r, 'multiview'),
        }
      );
      projection = createGpuBucketWorklist(device, width * height, slots, {
        tag: (r) => gpu.tagResource(r, 'multiview'),
      });
      const maxWidth = Math.max(width, height);
      if (
        Math.max(maxWidth, depth) > device.limits.maxTextureDimension2D ||
        layers * 4 > device.limits.maxTextureArrayLayers
      )
        throw Error(
          'Secondary geometry maps exceed this GPU’s texture limits.'
        );
      const geometry = tag(
        device.createTexture({
          label: 'Secondary normals and depth',
          size: [maxWidth, depth, layers * 4],
          format: 'rgba32float',
          usage:
            GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.TEXTURE_BINDING,
        })
      );
      const identities = tag(
        device.createTexture({
          label: 'Secondary triangle and instance IDs',
          size: [maxWidth, depth, layers * 4],
          format: 'rg32uint',
          usage:
            GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.TEXTURE_BINDING,
        })
      );
      const depthTest = tag(
        device.createTexture({
          label: 'Secondary raster depth test',
          size: [maxWidth, depth],
          format: 'depth32float',
          usage: GPUTextureUsage.RENDER_ATTACHMENT,
        })
      );
      const empty = tag(
        device.createTexture({
          label: 'Empty preceding secondary layer',
          size: [maxWidth, depth],
          format: 'rgba32float',
          usage: GPUTextureUsage.TEXTURE_BINDING,
        })
      );
      const parameters = buffer(
        32,
        'Secondary plane descriptors',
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
        layers * 4 * 64,
        'Secondary raster passes',
        GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST
      );
      const passData = new Uint32Array(layers * 4 * 64);
      for (let plane = 0; plane < 4; plane++)
        for (let layer = 0; layer < layers; layer++)
          passData.set([plane, layer, 0, 0], (plane * layers + layer) * 64);
      device.queue.writeBuffer(passParameters, 0, passData);
      const sampler = device.createSampler({
        minFilter: 'linear',
        magFilter: 'linear',
        mipmapFilter: 'linear',
      });
      const rasterCode = /*wgsl*/ `
        ${structs}
        struct Config{bounds:vec4f,map:vec4f,dims:vec4u,pad:vec4u,planes:array<vec4u,4>}
        struct PassConfig{plane:u32,layer:u32,pad:vec2u}
        @group(0) @binding(0) var<storage,read> faces:array<Face>;
        @group(0) @binding(1) var<storage,read> models:array<Model>;
        @group(0) @binding(2) var<storage,read> uvs:array<vec2f>;
        @group(0) @binding(3) var<storage,read> materials:array<Material>;
        @group(0) @binding(4) var<uniform> config:Config;
        @group(0) @binding(5) var<uniform> cameraInverse:mat4x4f;
        @group(0) @binding(6) var previousLayer:texture_2d<f32>;
        @group(0) @binding(7) var materialSampler:sampler;
        @group(0) @binding(8) var<uniform> raster:PassConfig;
        ${scene.materialTextures.map((_, i) => `@group(0) @binding(${9 + i}) var materialTextures${i || ''}:texture_2d_array<f32>;`).join('\n')}
        ${textureSamplingModule(scene.materialTextures.length)}
        struct Vertex { @builtin(position) clip:vec4f,@location(0) world:vec3f,@location(1) uv:vec2f,@location(2) @interpolate(flat) face:u32,@location(3) @interpolate(flat) object:u32 }
        fn local(p:vec3f)->vec3f{let q=(cameraInverse*vec4f(p,1)).xyz;return vec3f(q.xy,-q.z);}
        fn logDepth(z:f32)->f32{return log((config.map.x+z)/(config.map.x+config.bounds.z))/config.map.y;}
        fn span(p:vec3f,n:vec3f)->f32{
          let z=max(p.z,config.bounds.z);let m=vec3f(z*n.xy,dot(n,vec3f(p.xy/z,1))*(config.map.x+z)*config.map.y);
          if raster.plane<2u{return (abs(m.x)*2.0*config.bounds.x/f32(config.dims.x)+abs(m.z)/f32(config.dims.z))/(2.0*max(abs(m.y),1e-12));}
          return (abs(m.y)*2.0*config.bounds.y/f32(config.dims.y)+abs(m.z)/f32(config.dims.z))/(2.0*max(abs(m.x),1e-12));
        }
        @vertex fn vertex(@builtin(vertex_index) i:u32,@builtin(instance_index) object:u32)->Vertex {
          let face=models[object].faces.offset+i/3u;let f=faces[face];let k=i%3u;
          let point=f.p0+select(vec3f(0),select(f.e1,f.e2,k==2u),k!=0u);
          let world=(models[object].world*vec4f(point,1)).xyz;let p=local(world);let z=max(p.z,config.bounds.z);
          let sign=select(-1.0,1.0,raster.plane%2u==0u);let horizontal=select(p.y/config.bounds.y,p.x/config.bounds.x,raster.plane<2u);
          let depth=sign*select(p.x/config.bounds.x,p.y/config.bounds.y,raster.plane<2u);
          return Vertex(vec4f(horizontal,(1.0-2.0*logDepth(z))*z,depth,z),world,uvs[f.points[k].texture],face,object);
        }
        struct Fragment{@location(0) geometry:vec4f,@location(1) identity:vec2u}
        @fragment fn fragment(v:Vertex)->Fragment {
          let p=local(v.world);if p.z<config.bounds.z||p.z>config.bounds.w||any(abs(p.xy/p.z)>config.bounds.xy){discard;}
          let sign=select(-1.0,1.0,raster.plane%2u==0u);let depth=sign*select(p.x,p.y,raster.plane<2u)/p.z;
          if depth<0.0{discard;}
          let face=faces[v.face];let material=materials[face.materialIdx];
          if material.alphaCutoff>=0.0&&material.opacity*materialTexture(material,0u,v.uv).a<material.alphaCutoff{discard;}
          let m=models[v.object].inverseWorld;let normal=normalize(transpose(mat3x3f(m[0].xyz,m[1].xyz,m[2].xyz))*face.plane.xyz);
          if raster.layer>0u{let previous=textureLoad(previousLayer,vec2i(v.clip.xy),0);if dot(previous.xyz,previous.xyz)>0.0{
            let localNormal=(cameraInverse*vec4f(previous.xyz,0)).xyz;let n=vec3f(localNormal.xy,-localNormal.z);
            let uv=vec2f((2.0*v.clip.x/f32(config.planes[raster.plane].x)-1.0)*select(config.bounds.y,config.bounds.x,raster.plane<2u),v.clip.y/f32(config.dims.z));
            let z=(config.map.x+config.bounds.z)*exp(uv.y*config.map.y)-config.map.x;
            let anchor=select(vec3f(sign*previous.w*z,uv.x*z,z),vec3f(uv.x*z,sign*previous.w*z,z),raster.plane<2u);
            if depth<=previous.w+max(2.0*span(anchor,n),config.map.z/z){discard;}
          }}
          return Fragment(vec4f(normal,depth),vec2u(v.face,v.object));
        }
      `;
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
        label: 'Secondary geometry rasterization',
        code: rasterCode,
      });
      const pipeline = device.createRenderPipeline({
        label: 'Secondary geometry rasterization',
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
      });
      const groups = Array.from({ length: layers * 4 }, (_, index) =>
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
                  ? geometry.createView({
                      dimension: '2d',
                      baseArrayLayer: index - 1,
                      arrayLayerCount: 1,
                    })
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
      // A larger grace reservation keeps the previous immutable populations.
      // Linear copies are sufficient: the next GPU migration reassigns each
      // exact position to its new bucket/stride before publishing the bank.
      if (retainedHistories && retainedHistories[0].size <= histories[0].size) {
        const encoder = device.createCommandEncoder();
        retainedHistories.forEach((source, i) => {
          encoder.copyBufferToBuffer(
            source,
            0,
            histories[i],
            0,
            retainedSlots * 40
          );
          encoder.copyBufferToBuffer(
            source,
            retainedSlots * 40,
            histories[i],
            slots * 40,
            Math.ceil(retainedSlots / 32) * 4
          );
        });
        device.queue.submit([encoder.finish()]);
      }
      for (const r of owned) if (!before.has(r)) allocation.add(r);
      let pose: number[] = [];
      let lastRevision = -1;
      return {
        histories,
        input,
        commands,
        parameters,
        geometry,
        identities,
        migration,
        projection,
        width,
        height,
        depth,
        layers,
        capacity,
        starts,
        planeWidths,
        cells,
        slots,
        primarySlots,
        flags: 4 + primarySlots + slots,
        visibility: 4 + primarySlots * 2 + slots,
        renderGeometry(encoder: GPUCommandEncoder) {
          const next = state.viewInvMatrix(),
            revision = state.runtime.historyRevision;
          if (
            revision === lastRevision &&
            pose.length &&
            pose.every((v, i) => v === next[i])
          )
            return;
          for (let index = 0; index < layers * 4; index++) {
            const pass = encoder.beginRenderPass({
              label: `Secondary plane ${Math.floor(index / layers)} layer ${index % layers}`,
              colorAttachments: [
                {
                  view: geometry.createView({
                    dimension: '2d',
                    baseArrayLayer: index,
                    arrayLayerCount: 1,
                  }),
                  loadOp: 'clear',
                  storeOp: 'store',
                  clearValue: [0, 0, 0, 0],
                },
                {
                  view: identities.createView({
                    dimension: '2d',
                    baseArrayLayer: index,
                    arrayLayerCount: 1,
                  }),
                  loadOp: 'clear',
                  storeOp: 'store',
                  clearValue: [0xffffffff, 0xffffffff, 0, 0],
                },
              ],
              depthStencilAttachment: {
                view: depthTest.createView(),
                depthClearValue: 1,
                depthLoadOp: 'clear',
                depthStoreOp: 'discard',
              },
            });
            pass.setPipeline(pipeline);
            pass.setBindGroup(0, groups[index], [index * 256]);
            pass.setViewport(
              0,
              0,
              planeWidths[Math.floor(index / layers)],
              depth,
              0,
              1
            );
            for (const draw of scene.rasterDraws)
              pass.draw(draw.triangles * 3, 1, 0, draw.object);
            pass.end();
          }
          pose = Array.from(next);
          lastRevision = revision;
        },
        dispose() {
          migration!.dispose();
          projection!.dispose();
          for (const r of allocation) {
            r.destroy();
            owned.delete(r);
          }
        },
      };
    } catch (error) {
      migration?.dispose();
      projection?.dispose();
      for (const r of owned)
        if (!before.has(r)) {
          r.destroy();
          owned.delete(r);
        }
      throw error;
    }
  });
  // Solid owns each allocation epoch. Camera movement never changes this layout.
  let previous: ReturnType<typeof data>;
  const resources = createMemo(() => {
    const next = data();
    if (previous !== next) committed = false;
    if (previous && previous !== next) previous.dispose();
    previous = next;
    retainedHistories = next?.histories;
    retainedSlots = next?.slots ?? 0;
    return next;
  });
  onCleanup(() => {
    previous?.dispose();
    owned.forEach((r) => r.destroy());
    owned.clear();
  });
  return {
    active: () => !!resources(),
    shader(x: PipelineBuilder) {
      const r = resources();
      if (!r) return '';
      return /*wgsl*/ `
        struct RescueWords{values:array<u32>}
        struct RescueAtomicWords{values:array<atomic<u32>>}
        struct RescueConfig{bounds:vec4f,map:vec4f,dims:vec4u,pad:vec4u,planes:array<vec4u,4>}
        ${x.bindVarBuffer('read-only-storage', 'rescuePrevious:RescueWords', r.histories[bank()])}
        ${x.bindVarBuffer('storage', 'rescueCurrent:RescueAtomicWords', r.histories[1 - bank()])}
        ${x.bindVarBuffer('storage', 'rescueInput:RescueWords', r.input)}
        ${r.migration.pages.buffers.map((b, i) => x.bindVarBuffer('read-only-storage', `rescueMigration${i || ''}:RescueWords`, b)).join('\n')}
        ${r.projection.pages.buffers.map((b, i) => x.bindVarBuffer('read-only-storage', `rescueProjection${i || ''}:RescueWords`, b)).join('\n')}
        ${x.bindVarBuffer('uniform', 'rescueConfig:RescueConfig', r.parameters)}
        ${x.bindTexture('rescueGeometry', 'unfilterable-float', r.geometry, true)}
        ${x.bindTexture('rescueIdentities', 'uint', r.identities, true)}
        ${secondaryShader(state.store, r, device.limits.maxComputeWorkgroupsPerDimension)}
      `;
    },
    begin(encoder: GPUCommandEncoder, dispatch: Dispatch) {
      const r = resources();
      if (!r) return;
      if (state.runtime.counter <= 1)
        r.histories.forEach((b) => encoder.clearBuffer(b));
      r.renderGeometry(encoder);
      dispatch(
        'rescueClassifyPrimary',
        encoder,
        Math.ceil(r.primarySlots / 64)
      );
      encoder.copyBufferToBuffer(r.commands, 0, r.input, 0, 4);
      dispatch('rescueProjectPrevious', encoder, Math.ceil(r.slots / 64));
      r.projection.encode(encoder, r.input);
    },
    end(encoder: GPUCommandEncoder, dispatch: Dispatch) {
      const r = resources();
      if (!r) return;
      encoder.copyBufferToBuffer(r.commands, 16, r.input, 0, 4);
      dispatch(
        'rescueAssign',
        encoder,
        Math.ceil((r.primarySlots + r.slots) / 64)
      );
      r.migration.encode(encoder, r.input);
      dispatch('rescueRetain', encoder, Math.ceil(r.cells / 64));
      dispatch(
        'rescueRetry',
        encoder,
        Math.ceil((r.primarySlots + r.slots) / 64)
      );
      r.migration.encode(encoder, r.input);
      dispatch('rescueRetainAlternatives', encoder, Math.ceil(r.cells / 64));
      // Cell assignment is an index, not permission to destroy an observation.
      // Reuse remaining slots for points temporarily outside/missing that index.
      // Accepted-source flags are read before their space becomes free-slot keys.
      dispatch(
        'rescueOverflowCandidates',
        encoder,
        Math.ceil((r.primarySlots + r.slots) / 64)
      );
      dispatch('rescueOverflowSlots', encoder, Math.ceil(r.slots / 64));
      encoder.copyBufferToBuffer(r.commands, 32, r.input, 0, 4);
      r.migration.encode(encoder, r.input);
      dispatch('rescuePreserveUnassigned', encoder, Math.ceil(r.slots / 64));
      encoder.copyBufferToBuffer(r.commands, 0, r.input, 0, 4);
      dispatch('rescueProjectCurrent', encoder, Math.ceil(r.slots / 64));
      r.projection.encode(encoder, r.input);
      dispatch(
        'rescueCompose',
        encoder,
        Math.ceil((r.width * r.height * r.layers) / 64)
      );
    },
    finish() {
      if (resources()) {
        setBank(1 - bank());
        committed = true;
      }
    },
    async metrics() {
      const r = resources();
      if (!r || !committed) return null;
      const read = device.createBuffer({
        size: 16,
        usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
      });
      try {
        const encoder = device.createCommandEncoder();
        encoder.copyBufferToBuffer(r.input, 0, read, 0, 16);
        device.queue.submit([encoder.finish()]);
        await read.mapAsync(GPUMapMode.READ);
        const u = new Uint32Array(read.getMappedRange()),
          pending = u[1],
          free = u[2],
          dropped = u[3];
        const result = {
          capacity: r.slots,
          retained: r.slots - Math.max(0, free - pending),
          unassigned: pending - dropped,
          dropped,
        };
        read.unmap();
        return result;
      } finally {
        read.destroy();
      }
    },
    async inspect() {
      const r = resources();
      if (!r) return [];
      const read = device.createBuffer({
        size: r.histories[bank()].size,
        usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
      });
      try {
        const encoder = device.createCommandEncoder();
        encoder.copyBufferToBuffer(r.histories[bank()], 0, read, 0, read.size);
        device.queue.submit([encoder.finish()]);
        await read.mapAsync(GPUMapMode.READ);
        const u = new Uint32Array(read.getMappedRange()),
          f = new Float32Array(u.buffer);
        const result: {
          position: number[];
          radiance: number[];
          face: number;
          object: number;
          side: number;
          birth: number;
          plane: number;
          layer: number;
          x: number;
          y: number;
          unassigned: boolean;
        }[] = [];
        for (let slot = 0; slot < r.slots; slot++) {
          const at = slot * 10;
          if (!u[at + 8]) continue;
          const cell = Math.floor(slot / r.capacity);
          let plane = 3;
          while (cell < r.starts[plane]) plane--;
          const local = cell - r.starts[plane],
            width = r.planeWidths[plane];
          result.push({
            position: Array.from(f.subarray(at, at + 3)),
            radiance: Array.from(f.subarray(at + 4, at + 7)),
            face: u[at + 3],
            object:
              u[at + 7] === 0xffffffff ? 0xffffffff : u[at + 7] & 0x7fffffff,
            side: u[at + 7] === 0xffffffff ? 0 : u[at + 7] >>> 31,
            birth: u[at + 8],
            plane: plane + 1,
            layer: Math.floor(local / (width * r.depth)),
            x: local % width,
            y: Math.floor(local / width) % r.depth,
            unassigned:
              (u[r.slots * 10 + Math.floor(slot / 32)] & (1 << slot % 32)) !==
              0,
          });
        }
        read.unmap();
        return result;
      } finally {
        read.destroy();
      }
    },
  };
}
