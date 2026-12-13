import {
  buildRasterOrder,
  splitDraws as ranges,
  orderLongestAxis,
} from '../../src/rasterOrder';
import type { Material, Model } from '../../src/scene/geometry';
import type { GeometryMapScene } from '../../src/geometryMaps';
import {
  createRasterChunks,
  RASTER_CHUNK_TRIANGLES as width,
} from '../../src/rasterChunks';
import type { GPUContext } from '../../src/gpu';
import type { RasterExperiment } from '../../src/rasterWork';
import type { Lab } from './stack-lab';

export type LabScene = GeometryMapScene & {
  faceOrder?: GPUBuffer;
  ends?: number[];
};
function spread(x: number) {
  x = (x | (x << 16)) & 0x030000ff;
  x = (x | (x << 8)) & 0x0300f00f;
  x = (x | (x << 4)) & 0x030c30c3;
  return (x | (x << 2)) & 0x09249249;
}
function area(bounds: number[]) {
  const x = bounds[3] - bounds[0],
    y = bounds[4] - bounds[1],
    z = bounds[5] - bounds[2];
  return x * y + y * z + x * z;
}
function empty() {
  return [Infinity, Infinity, Infinity, -Infinity, -Infinity, -Infinity];
}
// Build ordering once in mesh space. Deformations refit the reordered
// bounds without changing primitive identifiers in the shading buffers.
function cluster(mesh: Model, ids: number[], mode: string) {
  if (ids.length <= width || !mode) return;
  if (mode === 'longest') return orderLongestAxis(mesh, ids);
  const xyz = new Float32Array(mesh.faces.length * 3),
    box = empty();
  for (const i of ids) {
    const f = mesh.faces[i],
      a = mesh.vertices[f.points[0].position];
    for (let j = 0; j < 3; j++) {
      const x = (xyz[i * 3 + j] = a[j] + (f.e1[j] + f.e2[j]) / 3);
      box[j] = Math.min(box[j], x);
      box[j + 3] = Math.max(box[j + 3], x);
    }
  }
  const keys = new Uint32Array(mesh.faces.length);
  for (const i of ids)
    for (let j = 0; j < 3; j++)
      keys[i] |=
        spread(
          Math.min(
            1023,
            Math.max(
              0,
              Math.floor(
                (1023 * (xyz[3 * i + j] - box[j])) / (box[j + 3] - box[j] || 1)
              )
            )
          )
        ) << j;
  ids.sort((a, b) => keys[a] - keys[b] || a - b);
  if (mode !== 'area') return;
  // Choose the least increase in surface area from the next eight candidates
  // of the Morton stream. Bound the search even on very large meshes.
  let b = empty();
  const trial = empty();
  for (let t = 0; t < ids.length; t++) {
    if (t % width === 0) b = empty();
    let best = t,
      cost = Infinity;
    for (let c = t; c < Math.min(t + (t % width ? 8 : 1), ids.length); c++) {
      const f = mesh.faces[ids[c]],
        v = mesh.vertices[f.points[0].position];
      for (let j = 0; j < 3; j++) {
        trial[j] = Math.min(b[j], v[j], v[j] + f.e1[j], v[j] + f.e2[j]);
        trial[j + 3] = Math.max(b[j + 3], v[j], v[j] + f.e1[j], v[j] + f.e2[j]);
      }
      const score = area(trial);
      if (score < cost) {
        cost = score;
        best = c;
      }
    }
    const tmp = ids[t];
    ids[t] = ids[best];
    ids[best] = tmp;
    const f = mesh.faces[ids[t]],
      v = mesh.vertices[f.points[0].position];
    for (let j = 0; j < 3; j++) {
      b[j] = Math.min(b[j], v[j], v[j] + f.e1[j], v[j] + f.e2[j]);
      b[j + 3] = Math.max(b[j + 3], v[j], v[j] + f.e1[j], v[j] + f.e2[j]);
    }
  }
}

export function chunkOrder(models: Model[], materials: Material[], o: Lab) {
  return buildRasterOrder(
    models,
    materials,
    o.split,
    (mesh, list) => cluster(mesh, list, o.cluster),
    o.mixed
  );
}

export async function clusterScene(...args: Parameters<typeof prepareCluster>) {
  const t = performance.now();
  const group = prepareCluster(...args);
  await args[0].device.queue.onSubmittedWorkDone();
  group.info.buildMs = performance.now() - t - group.info.cpuMs;
  const refit = performance.now();
  group.scene.rasterChunks.update();
  await args[0].device.queue.onSubmittedWorkDone();
  group.info.refitMs = performance.now() - refit;
  return group;
}
export function prepareCluster(
  gpu: GPUContext,
  scene: GeometryMapScene,
  models: Model[],
  materials: Material[],
  o: Lab
) {
  const t = performance.now();
  const { ids, draws, ends, degenerate } = chunkOrder(models, materials, o);
  const cpuMs = performance.now() - t;
  const before = gpu.memoryBytes;
  const faceOrder = gpu.tagResource(
    gpu.createStorageBuffer(
      Math.max(ids.byteLength, 16),
      'Raster face permutation',
      GPUBufferUsage.COPY_DST
    ),
    'acceleration'
  );
  gpu.device.queue.writeBuffer(faceOrder, 0, ids);
  const rasterChunks = createRasterChunks(
    gpu,
    scene.facesBuffer,
    draws,
    faceOrder
  );

  return {
    scene: {
      ...scene,
      faceOrder,
      rasterChunks,
      ends,
      rasterOrder:
        o.native && o.split ? { permutation: faceOrder, ends } : undefined,
    },
    info: {
      cpuMs,
      buildMs: 0,
      refitMs: 0,
      bytes: gpu.memoryBytes - before,
      ends,
      degenerate,
      unique: ids.length,
      instances: rasterChunks.instanceCount,
    },
    dispose() {
      faceOrder.destroy();
      rasterChunks.chunks.destroy();
      rasterChunks.instances.destroy();
    },
  };
}

export function splitDraws(ctx: Parameters<RasterExperiment>[0]) {
  return ranges(ctx, (ctx.scene as LabScene).ends!);
}
