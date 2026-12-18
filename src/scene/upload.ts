import { mat4 } from 'gl-matrix';
import type { GPUContext } from '../gpu';
import type { SurfaceLookup, SurfaceTriangle } from '../multiview/surfaces';
import type { Model, Material, PunctualLight } from './geometry';
import { makeStructuredView } from 'webgpu-utils';
import { defs } from '../shaders/structs';
import {
  buildInstanceBVH,
  instanceTransform,
  refitInstances,
} from './acceleration';
import { hierarchyDepth } from '../bv';
import type { MemoryCategory } from '../gpuMemory';
import { recordLayout } from '../memoryLayout';
import { preflightBuffers } from './preflight';
import { createRasterChunks, RASTER_CHUNK_TRIANGLES } from '../rasterChunks';
import { buildRasterOrder, orderLongestAxis } from '../rasterOrder';
import { denseChunkThreshold } from '../geometryGrid';

/** Each upload owns its layout. Shared meshes are stored once, instances carry transforms. */
export function createSceneUploader(gpu: GPUContext, check = () => {}) {
  const yieldLoading = async () => {
    await new Promise((resolve) => setTimeout(resolve, 0));
    check();
  };
  async function buffer(
    data: ArrayBuffer,
    label: string,
    usage = 0,
    category: MemoryCategory = 'geometry'
  ) {
    check();
    preflightBuffers([{ label, bytes: data.byteLength }], gpu.device.limits);
    const result = gpu.createStorageBuffer(
      Math.max(16, data.byteLength),
      label,
      GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC | usage,
      true
    );
    const type = {
      'Triangle data': defs.structs.Face,
      'Mesh and instance BVHs': defs.structs.BoundingVolume,
      Instances: defs.structs.Model,
      'PBR materials and lights': defs.structs.Material,
    }[label];
    const layout = type
      ? recordLayout(label, type, data.byteLength / type.size)
      : label === 'Mesh normals'
        ? [
            {
              name: 'Normals',
              offset: 0,
              bytes: data.byteLength,
              count: data.byteLength / 16,
              stride: 16,
              fields: [
                { name: 'xyz · vec3f', offset: 0, bytes: 12 },
                { name: 'Alignment padding', offset: 12, bytes: 4 },
              ],
            },
          ]
        : label === 'Mesh UVs'
          ? [
              {
                name: 'UV · vec2f',
                offset: 0,
                bytes: data.byteLength,
                count: data.byteLength / 8,
                stride: 8,
              },
            ]
          : undefined;
    gpu.tagResource(result, category, layout);
    try {
      const target = new Uint8Array(result.getMappedRange()),
        source = new Uint8Array(data);
      const chunk = 16 * 1048576;
      for (let offset = 0; offset < source.length; offset += chunk) {
        if (offset) await yieldLoading();
        target.set(source.subarray(offset, offset + chunk), offset);
      }
    } catch (error) {
      result.destroy();
      throw error;
    } finally {
      if (result.mapState === 'mapped') result.unmap();
    }
    return result;
  }
  async function loadModelsToBuffers(
    instances: Model[],
    materials: Material[] = [],
    spatialRaster = false
  ) {
    if (!instances.length)
      throw new Error('The scene contains no triangle meshes.');
    if (instances.length >= 0x7fffffff)
      throw new Error(
        'The scene exceeds the packed history instance-ID range.'
      );
    const meshes = [...new Set(instances.map((m) => m.source ?? m))];
    let faceCount = 0,
      normalCount = 0,
      uvCount = 0,
      bvhCount = 0;
    const layouts = new Map(
      meshes.map((mesh) => {
        const layout = {
          faces: { offset: faceCount, count: mesh.faces.length },
          bvh: { offset: bvhCount, count: mesh.bvh.length },
          normal: normalCount,
          uv: uvCount,
        };
        faceCount += mesh.faces.length;
        normalCount += mesh.normals.length;
        uvCount += mesh.uvs.length;
        bvhCount += mesh.bvh.length;
        return [mesh, layout] as const;
      })
    );
    const tlas = buildInstanceBVH(instances);
    const tlasOffset = bvhCount;
    bvhCount += tlas.length;
    // Keep the original proposal support and positive probabilities when
    // a listed emitter changes color or is temporarily switched off. This
    // also keeps paired old/new estimates on the same sampled triangle.
    const emitterWeights = materials.map(
      ({ emission: e }) => 0.2126 * e[0] + 0.7152 * e[1] + 0.0722 * e[2]
    );
    let emitterFaces = 0;
    for (const instance of instances)
      for (const face of (instance.source ?? instance).faces)
        if (emitterWeights[face.materialIdx] > 0) emitterFaces++;
    const primitiveCount = [...meshes.map((m) => m.bvh), tlas].reduce(
      (sum, bvh) => sum + bvh.reduce((n, node) => n + node.faces.length, 0),
      0
    );
    preflightBuffers(
      [
        {
          label: 'Triangle data',
          bytes: Math.max(1, faceCount) * defs.structs.Face.size,
        },
        { label: 'Mesh normals', bytes: Math.max(1, normalCount) * 16 },
        { label: 'Mesh UVs', bytes: Math.max(1, uvCount) * 8 },
        {
          label: 'Mesh and instance BVHs',
          bytes: bvhCount * defs.structs.BoundingVolume.size,
        },
        {
          label: 'Instances',
          bytes: instances.length * defs.structs.Model.size,
        },
        {
          label: 'BVH primitive indices and emitters',
          bytes: primitiveCount * 4 + emitterFaces * 16,
        },
      ],
      gpu.device.limits,
      gpu.memoryReport.totalBytes
    );
    const faceData = new ArrayBuffer(
      Math.max(1, faceCount) * defs.structs.Face.size
    );
    const normalData = new Float32Array(Math.max(1, normalCount) * 4),
      uvData = new Float32Array(Math.max(1, uvCount) * 2);
    const bvhData = new ArrayBuffer(
        bvhCount * defs.structs.BoundingVolume.size
      ),
      modelData = new ArrayBuffer(instances.length * defs.structs.Model.size);
    const primitiveIndices: number[] = [];
    const boundsF32 = new Float32Array(bvhData),
      boundsI32 = new Int32Array(bvhData),
      boundsU32 = new Uint32Array(bvhData);
    const faceF32 = new Float32Array(faceData),
      faceU32 = new Uint32Array(faceData);
    const instanceViews = instances.map((_, i) =>
      makeStructuredView(
        defs.structs.Model,
        modelData,
        i * defs.structs.Model.size
      )
    );
    function* meshBatches() {
      for (const mesh of meshes) {
        const layout = layouts.get(mesh)!;
        for (let i = 0; i < mesh.normals.length; i++) {
          normalData.set(mesh.normals[i], (layout.normal + i) * 4);
          if ((i + 1) % 65536 === 0) yield;
        }
        for (let i = 0; i < mesh.uvs.length; i++) {
          uvData.set([mesh.uvs[i][0], mesh.uvs[i][1]], (layout.uv + i) * 2);
          if ((i + 1) % 65536 === 0) yield;
        }
        const offsets = defs.structs.Face.fields;
        for (let i = 0; i < mesh.faces.length; i++) {
          const face = mesh.faces[i];
          const base = ((layout.faces.offset + i) * defs.structs.Face.size) / 4;
          faceF32.set(
            mesh.vertices[face.points[0].position],
            base + offsets.p0.offset / 4
          );
          faceF32.set(face.plane.slice(0, 3), base + offsets.plane.offset / 4);
          faceF32.set(face.e1, base + offsets.e1.offset / 4);
          faceF32.set(face.e2, base + offsets.e2.offset / 4);
          faceU32[base + offsets.materialIdx.offset / 4] = face.materialIdx;
          faceF32[base + offsets.area.offset / 4] = face.area;
          face.points.forEach((point, j) => {
            const offset = base + offsets.points.offset / 4 + j * 2;
            faceU32[offset] = point.normal + layout.normal;
            faceU32[offset + 1] = point.texture + layout.uv;
          });
          if ((i + 1) % 16384 === 0) yield;
        }
      }
    }
    function packBounds(initial = false) {
      const fields = defs.structs.BoundingVolume.fields;
      const pack = (node: Model['bvh'][number], index: number) => {
        const offset = (index * defs.structs.BoundingVolume.size) / 4;
        boundsF32.set(node.min, offset + fields.min.offset / 4);
        boundsF32.set(node.max, offset + fields.max.offset / 4);
        if (initial) {
          boundsI32[offset + fields.rightIdx.offset / 4] =
            node.rightIdx < 0 ? ~primitiveIndices.length : node.rightIdx;
          boundsU32[offset + fields.facesCount.offset / 4] = node.faces.length;
          for (const face of node.faces) primitiveIndices.push(face);
        }
        // Refitting changes only bounds; preserve packed leaf offsets/topology.
      };
      for (const [mesh, layout] of layouts)
        mesh.bvh.forEach((node, i) => pack(node, layout.bvh.offset + i));
      tlas.forEach((node, i) => pack(node, tlasOffset + i));
      instances.forEach((instance, i) => {
        const layout = layouts.get(instance.source ?? instance)!;
        instanceViews[i].set({
          ...instanceTransform(instance, layout.faces),
          bvh: layout.bvh,
        });
      });
    }
    for (const _ of meshBatches()) await yieldLoading();
    packBounds(true);
    const emitterOffset = primitiveIndices.length;
    let emitterCount = 0,
      emitterWeight = 0;
    function packEmitters() {
      primitiveIndices.length = emitterOffset;
      emitterWeight = 0;
      const emitterRecords: {
        object: number;
        face: number;
        area: number;
        weight: number;
      }[] = [];
      instances.forEach((instance, object) => {
        const mesh = instance.source ?? instance,
          layout = layouts.get(mesh)!;
        for (const face of mesh.faces) {
          const luminance = emitterWeights[face.materialIdx];
          if (!(luminance > 0)) continue;
          const world = instance.matrix ?? mat4.create();
          const points = face.points.map((p) => {
            const value = mesh.vertices[p.position];
            return [
              world[0] * value[0] +
                world[4] * value[1] +
                world[8] * value[2] +
                world[12],
              world[1] * value[0] +
                world[5] * value[1] +
                world[9] * value[2] +
                world[13],
              world[2] * value[0] +
                world[6] * value[1] +
                world[10] * value[2] +
                world[14],
            ];
          });
          const a = points[1].map((v, i) => v - points[0][i]),
            b = points[2].map((v, i) => v - points[0][i]);
          const area =
            Math.hypot(
              a[1] * b[2] - a[2] * b[1],
              a[2] * b[0] - a[0] * b[2],
              a[0] * b[1] - a[1] * b[0]
            ) / 2;
          const weight = area * luminance;
          if (weight >= 0) {
            emitterRecords.push({
              object,
              face: layout.faces.offset + face.idx,
              area,
              weight,
            });
          }
        }
      });
      const bits = (value: number) =>
        new Uint32Array(new Float32Array([value]).buffer)[0];
      // Lighting evaluates emitter PDFs at traced endpoints with binary search.
      emitterRecords.sort((a, b) => a.object - b.object || a.face - b.face);
      emitterWeight = emitterRecords.reduce(
        (sum, record) => sum + record.weight,
        0
      );
      let cumulativeWeight = 0;
      for (const record of emitterRecords) {
        cumulativeWeight += record.weight;
        primitiveIndices.push(
          record.object,
          record.face,
          bits(cumulativeWeight / Math.max(emitterWeight, 1e-30)),
          bits(record.area)
        );
      }
      emitterCount = emitterRecords.length;
    }
    packEmitters();
    const facesBuffer = await buffer(faceData, 'Triangle data'),
      normalsBuffer = await buffer(normalData.buffer, 'Mesh normals'),
      uvsBuffer = await buffer(uvData.buffer, 'Mesh UVs');
    const bvhBuffer = await buffer(
        bvhData,
        'Mesh and instance BVHs',
        0,
        'acceleration'
      ),
      bvhFacesBuffer = await buffer(
        new Uint32Array(primitiveIndices).buffer,
        'BVH primitive indices',
        0,
        'acceleration'
      ),
      modelsBuffer = await buffer(modelData, 'Instances');
    gpu.tagResource(bvhFacesBuffer, 'acceleration', [
      {
        name: 'BVH primitive indices · u32',
        offset: 0,
        bytes: emitterOffset * 4,
        count: emitterOffset,
        stride: 4,
      },
      {
        name: 'Emissive triangles',
        offset: emitterOffset * 4,
        bytes: emitterCount * 16,
        count: emitterCount,
        stride: 16,
        fields: [
          { name: 'Instance index · u32', offset: 0, bytes: 4 },
          { name: 'Face index · u32', offset: 4, bytes: 4 },
          { name: 'Cumulative probability · f32', offset: 8, bytes: 4 },
          { name: 'Area · f32', offset: 12, bytes: 4 },
        ],
      },
    ]);
    const surfaceCache = new Map<string, SurfaceTriangle>();
    const surfaceTriangle: SurfaceLookup = (object, face) => {
      const instance = instances[object];
      if (!instance || face < 0 || face >= faceCount) return undefined;
      const key = object + ':' + face,
        cached = surfaceCache.get(key);
      if (cached) return cached;
      const mesh = instance.source ?? instance,
        layout = layouts.get(mesh)!;
      if (
        face < layout.faces.offset ||
        face >= layout.faces.offset + layout.faces.count
      )
        return undefined;
      const base = (face * defs.structs.Face.size) / 4,
        fields = defs.structs.Face.fields;
      const p = Array.from(
        faceF32.subarray(
          base + fields.p0.offset / 4,
          base + fields.p0.offset / 4 + 3
        )
      );
      const a = Array.from(
        faceF32.subarray(
          base + fields.e1.offset / 4,
          base + fields.e1.offset / 4 + 3
        )
      );
      const b = Array.from(
        faceF32.subarray(
          base + fields.e2.offset / 4,
          base + fields.e2.offset / 4 + 3
        )
      );
      const m = instance.matrix ?? mat4.create();
      const transform = (v: number[]) =>
        [
          m[0] * v[0] + m[4] * v[1] + m[8] * v[2] + m[12],
          m[1] * v[0] + m[5] * v[1] + m[9] * v[2] + m[13],
          m[2] * v[0] + m[6] * v[1] + m[10] * v[2] + m[14],
        ] as const;
      const triangle: SurfaceTriangle = [
        transform(p),
        transform(p.map((v, i) => v + a[i])),
        transform(p.map((v, i) => v + b[i])),
      ];
      surfaceCache.set(key, triangle);
      return triangle;
    };
    // Small meshes and devices without indirect draws keep the original
    // order. Only the rasterizer uses the permutation. Ray hits and cache
    // keys continue to use global face indices.
    const dense =
      spatialRaster &&
      gpu.device.features.has('indirect-first-instance') &&
      gpu.device.limits.maxStorageBuffersPerShaderStage >= 11 &&
      instances.reduce(
        (n, m) =>
          n + Math.ceil((m.source ?? m).faces.length / RASTER_CHUNK_TRIANGLES),
        0
      ) >= denseChunkThreshold;
    const ordered = dense
      ? buildRasterOrder(instances, materials, true, orderLongestAxis)
      : undefined;
    const permutation = ordered
      ? await buffer(
          ordered.ids.buffer,
          'Raster face permutation',
          0,
          'acceleration'
        )
      : undefined;
    const rasterChunks = createRasterChunks(
      gpu,
      facesBuffer,
      ordered?.draws ??
        instances.map((instance, object) => ({
          object,
          first: layouts.get(instance.source ?? instance)!.faces.offset,
          triangles: (instance.source ?? instance).faces.length,
        })),
      permutation
    );
    let deformation = 0;
    return {
      // A(t) * p(t) has a quadratic cross term under simultaneous object
      // motion and mesh deformation. Bound its deviation from the chord
      // by |delta A| * max |delta p| / 4 for every instance.
      shutterBounds() {
        const before = deformation;
        const prior = new Float32Array(modelData.slice(0));
        const oldRoots = new Map<number, Float32Array>();
        for (const layout of layouts.values()) {
          const at = layout.bvh.offset * 8;
          oldRoots.set(at, boundsF32.slice(at, at + 8));
        }
        return () => {
          if (before === deformation) return 0;
          const end = new Float32Array(modelData);
          let padding = 0;
          instances.forEach((instance, i) => {
            const at = layouts.get(instance.source ?? instance)!.bvh.offset * 8;
            const root = oldRoots.get(at)!;
            for (let row = 0; row < 3; row++) {
              let span = 0;
              for (let axis = 0; axis < 3; axis++) {
                const k =
                  (i * defs.structs.Model.size +
                    defs.structs.Model.fields.world.offset) /
                    4 +
                  axis * 4 +
                  row;
                const range = Math.max(
                  Math.abs(root[axis + 4] - boundsF32[at + axis]),
                  Math.abs(boundsF32[at + axis + 4] - root[axis])
                );
                span += Math.abs(end[k] - prior[k]) * range;
              }
              padding = Math.max(padding, span * 0.25);
            }
          });
          return padding;
        };
      },
      rasterChunks,
      rasterOrder:
        permutation && ordered
          ? { permutation, ends: ordered.ends }
          : undefined,
      surfaceTriangle,
      rasterDraws: instances.map((instance, object) => ({
        object,
        triangles: (instance.source ?? instance).faces.length,
      })),
      facesBuffer,
      normalsBuffer,
      uvsBuffer,
      bvhBuffer,
      bvhFacesBuffer,
      modelsBuffer,
      triangleCount: instances.reduce(
        (count, instance) => count + (instance.source ?? instance).faces.length,
        0
      ),
      instanceCount: instances.length,
      bvhCount,
      tlasOffset,
      meshStackDepth: meshes.reduce(
        (maximum, mesh) => Math.max(maximum, hierarchyDepth(mesh.bvh)),
        1
      ),
      instanceStackDepth: hierarchyDepth(tlas),
      emitterOffset,
      emitterCount,
      emitterWeights,
      updateGeometry(deformed = true) {
        surfaceCache.clear();
        if (deformed) {
          deformation++;
          for (const _ of meshBatches()) {
            /* Animation updates finish before any GPU consumer runs. */
          }
          gpu.writeBuffer(facesBuffer, 0, faceData);
          gpu.writeBuffer(normalsBuffer, 0, normalData);
          rasterChunks.update();
        }
        refitInstances(tlas, instances);
        packBounds();
        gpu.writeBuffer(bvhBuffer, 0, bvhData);
        gpu.writeBuffer(modelsBuffer, 0, modelData);
        if (emitterCount) {
          packEmitters();
          gpu.writeBuffer(bvhFacesBuffer, 0, new Uint32Array(primitiveIndices));
        }
      },
    };
  }
  async function loadMaterialsToBuffers(
    materials: Material[],
    lights: PunctualLight[] = [],
    textureAddresses?: number[]
  ) {
    const data = new ArrayBuffer(
      Math.max(1, materials.length + lights.length) * defs.structs.Material.size
    );
    function packMaterials() {
      materials.forEach((m, i) => {
        const refs = [
          m.baseColorTexture,
          m.normalTexture,
          m.metallicRoughnessTexture,
          m.emissiveTexture,
        ];
        makeStructuredView(
          defs.structs.Material,
          data,
          i * defs.structs.Material.size
        ).set({
          color: m.color,
          emission: m.emission,
          metallic: m.metallic ?? -1,
          roughness: m.roughness ?? 1,
          opacity: m.opacity ?? 1,
          alphaCutoff: m.alphaCutoff ?? -1,
          doubleSided: m.doubleSided ? 1 : 0,
          normalScale: m.normalScale ?? 1,
          transmission: Math.min(1, Math.max(0, m.transmission ?? 0)),
          ior: Math.max(1.0001, m.ior ?? 1.5),
          textureLayers: refs.map((r) =>
            r ? (textureAddresses?.[r.index] ?? r.index) : -1
          ),
          textureTransforms: refs.map((r) => [
            ...(r?.offset ?? [0, 0]),
            ...(r?.scale ?? [1, 1]),
          ]),
          textureRotation: refs.map((r) => r?.rotation ?? 0),
          textureWrapping: refs.map((r) => [
            r?.wrapS ?? 10497,
            r?.wrapT ?? 10497,
          ]),
        });
      });
    }
    packMaterials();
    const materialsBuffer = await buffer(
      data,
      'PBR materials and lights',
      0,
      'materials'
    );
    function updateLights(materialsChanged = false) {
      if (materialsChanged) packMaterials();
      lights.forEach((light, i) =>
        makeStructuredView(
          defs.structs.Material,
          data,
          (materials.length + i) * defs.structs.Material.size
        ).set({
          color: light.color,
          emission: light.position,
          metallic:
            light.type === 'directional' ? 0 : light.type === 'point' ? 1 : 2,
          roughness: light.intensity,
          opacity: light.range ?? 0,
          alphaCutoff: Math.cos(light.innerCone ?? 0),
          normalScale: Math.cos(light.outerCone ?? Math.PI / 4),
          textureTransforms: [
            [...light.direction, 0],
            [0, 0, 0, 0],
            [0, 0, 0, 0],
            [0, 0, 0, 0],
          ],
        })
      );
      gpu.writeBuffer(materialsBuffer, 0, data);
    }
    updateLights();
    return {
      materialsBuffer,
      updateLights,
      materialCount: materials.length,
      lightCount: lights.length,
    };
  }
  return { loadModelsToBuffers, loadMaterialsToBuffers };
}
