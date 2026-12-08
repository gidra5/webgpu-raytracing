import { expect, it } from 'vitest';
import { mat4, quat, vec3 } from 'gl-matrix';
import { makeStructuredView } from 'webgpu-utils';
import { createGPU } from '../src/gpu';
import { defs } from '../src/shaders/structs';
import {
  cacheFrustumIntersectsBounds,
  createRasterCulling,
  setRasterCullingEnabled,
  type RasterCullPlane,
} from '../src/rasterCulling';
import { toView } from './support/cacheCoordinates';

type Instance = { min: number[]; max: number[]; world: mat4 };
function model(
  position: number[],
  scale = [1, 1, 1],
  angle = 0,
  extent = 0.2
): Instance {
  return {
    min: [-extent, -extent, -extent],
    max: [extent, extent, extent],
    world: mat4.fromRotationTranslationScale(
      mat4.create(),
      quat.setAxisAngle(quat.create(), [0.3, 0.8, 0.5], angle),
      vec3.fromValues(position[0], position[1], position[2]),
      vec3.fromValues(scale[0], scale[1], scale[2])
    ),
  };
}

/** Convert the conventional raster camera transform into its positive-forward
 * cache view. The test uses the independent CPU view basis, not cull covectors. */
function modelToCacheView(world: mat4, inverse: mat4, view: number) {
  const camera = mat4.multiply(mat4.create(), inverse, world),
    result = mat4.clone(camera);
  for (let column = 0; column < 4; column++) {
    const p = toView(
      [camera[column * 4], camera[column * 4 + 1], -camera[column * 4 + 2]],
      view
    );
    result[column * 4] = p[0];
    result[column * 4 + 1] = p[1];
    result[column * 4 + 2] = p[2];
  }
  return result;
}

it('updates real indirect arguments conservatively across cache views, planes and transformed mesh bounds', async () => {
  setRasterCullingEnabled(true);
  const gpu = await createGPU(new OffscreenCanvas(1, 1).getContext('webgpu')!),
    owned = new Set<GPUBuffer>(),
    errors: string[] = [];
  gpu.device.addEventListener('uncapturederror', (event) =>
    errors.push(event.error.message)
  );
  const instances = [
    model([0, 0, -2]),
    model([3, 0, -2]), // Forward/right seam.
    model([-3, 0, -2]),
    model([0, 1.5, -2]), // Forward/up seam.
    model([0, -1.5, -2]),
    model([0, 0, 2]),
    model([0, 0, -0.2], [1, 1, 1], 0, 0.1), // Near straddle.
    model([0, 0, -8], [1, 1, 1], 0, 0.3), // Far straddle.
    model([0, 0, 0], [1, 1, 1], 0, 2), // Encloses the camera.
    model([0, 0, -50]),
    model([0.8, 0.1, -2], [-0.4, 1.7, 0.8], 0.6),
    model([-0.6, -0.2, -2], [1.6, 0.2, 0.7], -0.9),
  ];
  // Exercise several workgroups and a partial final group with deterministic
  // varied bounds. No normal or material property is part of culling.
  for (let i = instances.length; i < 131; i++)
    instances.push(
      model(
        [((i * 13) % 43) - 21, ((i * 7) % 23) - 11, ((i * 17) % 41) - 20],
        [0.3 + (i % 3) * 0.4, i % 2 ? -0.7 : 1.2, 0.5],
        i * 0.17
      )
    );
  const draws = instances.map((_, i) => ({
      object: instances.length - i - 1,
      triangles: i + 1,
    })),
    planes: RasterCullPlane[] = [];
  for (let view = 0; view < 6; view++) {
    const a = 1.5,
      b = 0.75,
      scale = view < 2 ? 1 : view < 4 ? a : b;
    for (let kind = 0; kind < 5; kind++)
      planes.push({
        view,
        kind,
        bounds: [
          view < 2 ? a : view < 4 ? 1 / a : a / b,
          view < 2 ? b : view < 4 ? b / a : 1 / b,
          0.2 * scale,
          8 * scale,
        ],
      });
  }
  const modelData = new ArrayBuffer(instances.length * defs.structs.Model.size),
    boundsData = new ArrayBuffer(
      instances.length * defs.structs.BoundingVolume.size
    );
  instances.forEach((instance, i) => {
    makeStructuredView(
      defs.structs.Model,
      modelData,
      i * defs.structs.Model.size
    ).set({
      faces: { offset: 0, count: 1 },
      bvh: { offset: i, count: 1 },
      world: instance.world,
      inverseWorld: mat4.invert(mat4.create(), instance.world),
    });
    makeStructuredView(
      defs.structs.BoundingVolume,
      boundsData,
      i * defs.structs.BoundingVolume.size
    ).set({
      min: instance.min,
      max: instance.max,
      rightIdx: -1,
      facesCount: 1,
    });
  });
  const storage = (data: ArrayBuffer, label: string) => {
    const result = gpu.device.createBuffer({
      label,
      size: data.byteLength,
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
    });
    owned.add(result);
    gpu.device.queue.writeBuffer(result, 0, data);
    return result;
  };
  const modelsBuffer = storage(modelData, 'Raster cull fixture models'),
    bvhBuffer = storage(boundsData, 'Raster cull fixture bounds'),
    inverseBuffer = gpu.createUniformBuffer(64, 'Raster cull fixture camera');
  owned.add(inverseBuffer);
  let scopeOpen = false;
  try {
    gpu.device.pushErrorScope('validation');
    scopeOpen = true;
    const culling = createRasterCulling(
      gpu,
      { modelsBuffer, bvhBuffer, rasterDraws: draws },
      inverseBuffer,
      planes,
      'GPU fixture raster',
      (buffer) => owned.add(buffer)
    );
    if (!gpu.device.features.has('indirect-first-instance')) {
      expect(culling).toBeUndefined();
      return;
    }
    expect(culling).toBeDefined();
    const bytes = culling!.arguments.size,
      words = bytes / 4,
      output = gpu.device.createBuffer({
        size: bytes,
        usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC,
      }),
      staging = gpu.device.createBuffer({
        size: bytes,
        usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
      });
    owned.add(output);
    owned.add(staging);
    // Production arguments need no readback usage. Copy them in a test-only
    // compute pass to inspect the exact data consumed by bundled drawIndirect.
    const copy = gpu.computePipeline({
      shader: (x) => `
      ${x.bindVarBuffer('read-only-storage', 'source:array<u32>', culling!.arguments)}
      ${x.bindVarBuffer('storage', 'result:array<u32>', output)}
      @compute @workgroup_size(64)fn main(@builtin(global_invocation_id) id:vec3u){if id.x<${words}u{result[id.x]=source[id.x];}}`,
    });
    const movedCamera = mat4.fromRotationTranslation(
        mat4.create(),
        quat.setAxisAngle(quat.create(), [0, 1, 0], 0.37),
        [0.3, 0.1, 0.4]
      ),
      cameras = [mat4.create(), mat4.invert(mat4.create(), movedCamera)!];
    const masks: number[][] = [];
    for (const inverse of cameras) {
      gpu.device.queue.writeBuffer(inverseBuffer, 0, inverse as Float32Array);
      const encoder = gpu.device.createCommandEncoder();
      culling!.encode(encoder);
      gpu.computePass(encoder, {}, (pass) => {
        pass.setPipeline(copy.pipeline);
        copy.bindGroups.forEach((group, i) => pass.setBindGroup(i, group));
        pass.dispatchWorkgroups(Math.ceil(words / 64));
      });
      encoder.copyBufferToBuffer(output, staging);
      gpu.device.queue.submit([encoder.finish()]);
      await staging.mapAsync(GPUMapMode.READ);
      const argumentsData = new Uint32Array(staging.getMappedRange().slice(0));
      staging.unmap();
      const mask: number[] = [];
      let rejected = 0;
      planes.forEach((plane, p) =>
        draws.forEach((draw, i) => {
          const at = culling!.offset(p, i) / 4,
            instance = instances[draw.object],
            expected = cacheFrustumIntersectsBounds(
              instance.min,
              instance.max,
              modelToCacheView(instance.world, inverse, plane.view),
              plane.bounds,
              plane.kind
            );
          expect(argumentsData[at]).toBe(draw.triangles * 3);
          expect(argumentsData[at + 2]).toBe(0);
          expect(argumentsData[at + 3]).toBe(draw.object);
          expect(
            argumentsData[at + 1],
            `view ${plane.view}, kind ${plane.kind}, instance ${draw.object}`
          ).toBe(Number(expected));
          mask.push(argumentsData[at + 1]);
          rejected += Number(argumentsData[at + 1] === 0);
        })
      );
      expect(
        rejected,
        'the fixture must exercise actual draw rejection'
      ).toBeGreaterThan((planes.length * draws.length) / 2);
      masks.push(mask);
    }
    expect(
      masks[1],
      'camera movement must update persistent arguments'
    ).not.toEqual(masks[0]);
    const validation = await gpu.device.popErrorScope();
    scopeOpen = false;
    expect(validation?.message ?? '').toBe('');
    expect(errors).toEqual([]);
  } finally {
    if (scopeOpen) await gpu.device.popErrorScope();
    owned.forEach((buffer) => buffer.destroy());
    gpu.dispose();
    setRasterCullingEnabled(true);
  }
}, 120000);
