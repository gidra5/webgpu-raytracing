import { mat4 } from 'gl-matrix';
import type { GPUContext } from '../gpu';
import type { Model, Material, PunctualLight } from './geometry';
import { makeStructuredView } from 'webgpu-utils';
import { defs } from '../shaders/structs';
import { buildInstanceBVH, refitInstances } from './acceleration';
import { hierarchyDepth } from '../bv';
import type { MemoryCategory } from '../gpuMemory';
import { recordLayout } from '../memoryLayout';

/** Each upload owns its layout. Shared meshes are stored once, instances carry transforms. */
export function createSceneUploader(gpu: GPUContext) {
  function buffer(
    data: ArrayBuffer,
    label: string,
    usage = 0,
    category: MemoryCategory = 'geometry'
  ) {
    if (data.byteLength > gpu.device.limits.maxStorageBufferBindingSize)
      throw new Error(
        `${label} needs ${(data.byteLength / 1048576).toFixed(0)} MiB; select a prepared preview or a GPU with a larger storage-buffer limit.`
      );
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
    new Uint8Array(result.getMappedRange()).set(new Uint8Array(data));
    result.unmap();
    return result;
  }
  async function loadModelsToBuffers(
    instances: Model[],
    materials: Material[] = []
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
    function packMeshes() {
      for (const mesh of meshes) {
        const layout = layouts.get(mesh)!;
        mesh.normals.forEach((v, i) =>
          normalData.set(v, (layout.normal + i) * 4)
        );
        mesh.uvs.forEach((v, i) =>
          uvData.set([v[0], v[1]], (layout.uv + i) * 2)
        );
        const offsets = defs.structs.Face.fields;
        mesh.faces.forEach((face, i) => {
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
        });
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
        const world = instance.matrix ?? mat4.create();
        const inverseWorld = mat4.invert(mat4.create(), world);
        if (!inverseWorld)
          throw new Error(
            `Instance ${instance.name} has a singular transform.`
          );
        instanceViews[i].set({
          faces: layout.faces,
          bvh: layout.bvh,
          world,
          inverseWorld,
        });
      });
    }
    packMeshes();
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
          const material = materials[face.materialIdx];
          if (!material || !material.emission.some((v) => v > 0)) continue;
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
          const weight =
            area *
            (0.2126 * material.emission[0] +
              0.7152 * material.emission[1] +
              0.0722 * material.emission[2]);
          if (weight >= 0) {
            emitterWeight += weight;
            emitterRecords.push({
              object,
              face: layout.faces.offset + face.idx,
              area,
              weight: emitterWeight,
            });
          }
        }
      });
      const bits = (value: number) =>
        new Uint32Array(new Float32Array([value]).buffer)[0];
      for (const record of emitterRecords)
        primitiveIndices.push(
          record.object,
          record.face,
          bits(record.weight / Math.max(emitterWeight, 1e-30)),
          bits(record.area)
        );
      emitterCount = emitterRecords.length;
    }
    packEmitters();
    const facesBuffer = buffer(faceData, 'Triangle data'),
      normalsBuffer = buffer(normalData.buffer, 'Mesh normals'),
      uvsBuffer = buffer(uvData.buffer, 'Mesh UVs');
    const bvhBuffer = buffer(
        bvhData,
        'Mesh and instance BVHs',
        0,
        'acceleration'
      ),
      bvhFacesBuffer = buffer(
        new Uint32Array(primitiveIndices).buffer,
        'BVH primitive indices',
        0,
        'acceleration'
      ),
      modelsBuffer = buffer(modelData, 'Instances');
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
    return {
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
      updateGeometry(deformed = true) {
        if (deformed) {
          packMeshes();
          gpu.writeBuffer(facesBuffer, 0, faceData);
          gpu.writeBuffer(normalsBuffer, 0, normalData);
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
    const materialsBuffer = buffer(
      data,
      'PBR materials and lights',
      0,
      'materials'
    );
    function updateLights() {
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
