import { mat4, vec3 } from 'gl-matrix';
import type { Model } from './geometry';
import { instancePartition } from './instancePartition';
import {
  facesBV,
  type BoundingVolume,
  type BoundingVolumeHierarchy,
  type BVHOptions,
} from '../bv';

/** Animated glTF objects may collapse to a point between appearances. Keep
 * their instance IDs stable, but exclude them from ray traversal at that pose. */
export function instanceTransform(
  model: Model,
  faces: { offset: number; count: number }
) {
  const world = model.matrix ?? mat4.create();
  const inverseWorld = mat4.invert(mat4.create(), world);
  if (inverseWorld) return { world, inverseWorld, faces };
  if (
    world[0] === 0 &&
    world[1] === 0 &&
    world[2] === 0 &&
    world[4] === 0 &&
    world[5] === 0 &&
    world[6] === 0 &&
    world[8] === 0 &&
    world[9] === 0 &&
    world[10] === 0
  )
    return {
      world,
      inverseWorld: mat4.create(),
      faces: { offset: faces.offset, count: 0 },
    };
  throw new Error(`Instance ${model.name} has a singular transform.`);
}

export function instanceBounds(model: Model): BoundingVolume {
  const mesh = model.source ?? model;
  const bounds = mesh.bvh[0] ?? facesBV(mesh.faces, mesh.vertices);
  const min = vec3.fromValues(Infinity, Infinity, Infinity),
    max = vec3.fromValues(-Infinity, -Infinity, -Infinity);
  for (let i = 0; i < 8; i++) {
    const p = vec3.fromValues(
      i & 1 ? bounds.max[0] : bounds.min[0],
      i & 2 ? bounds.max[1] : bounds.min[1],
      i & 4 ? bounds.max[2] : bounds.min[2]
    );
    vec3.transformMat4(p, p, model.matrix ?? mat4.create());
    vec3.min(min, min, p);
    vec3.max(max, max, p);
  }
  return { min, max, rightIdx: -1, faces: [] };
}
export function buildInstanceBVH(
  models: Model[],
  options: BVHOptions = { maxDepth: 32, leafSoftMaxSize: 1 }
) {
  const bounds = models.map(instanceBounds),
    nodes: BoundingVolumeHierarchy = [];
  function build(indices: number[], depth: number) {
    const min = vec3.fromValues(Infinity, Infinity, Infinity),
      max = vec3.fromValues(-Infinity, -Infinity, -Infinity);
    for (const index of indices) {
      vec3.min(min, min, bounds[index].min);
      vec3.max(max, max, bounds[index].max);
    }
    const node: BoundingVolume = { min, max, rightIdx: -1, faces: [] };
    nodes.push(node);
    if (
      indices.length <= options.leafSoftMaxSize ||
      depth >= Math.min(options.maxDepth, 32)
    ) {
      node.faces = indices;
      return;
    }
    const split = instancePartition(bounds, indices);
    if (split) {
      build(split[0], depth + 1);
      node.rightIdx = nodes.length;
      build(split[1], depth + 1);
      return;
    }
    // Coincident centroids cannot produce a useful binned split. Preserve the
    // balanced median fallback and the caller's maximum traversal depth.
    const size = vec3.sub(vec3.create(), max, min);
    const axis = size.indexOf(Math.max(...size));
    indices.sort(
      (a, b) =>
        bounds[a].min[axis] +
        bounds[a].max[axis] -
        (bounds[b].min[axis] + bounds[b].max[axis])
    );
    const middle = indices.length >> 1;
    build(indices.slice(0, middle), depth + 1);
    node.rightIdx = nodes.length;
    build(indices.slice(middle), depth + 1);
  }
  if (models.length)
    build(
      models.map((_, i) => i),
      0
    );
  return nodes;
}
/** Refit retains node topology and primitive IDs, so animation never invalidates buffer offsets. */
export function refitMesh(model: Model) {
  const nodes = model.bvh;
  for (let i = nodes.length - 1; i >= 0; i--) {
    const node = nodes[i];
    if (node.rightIdx < 0) {
      const bounds = facesBV(
        node.faces.map((index) => model.faces[index]),
        model.vertices
      );
      vec3.copy(node.min, bounds.min);
      vec3.copy(node.max, bounds.max);
    } else {
      vec3.min(node.min, nodes[i + 1].min, nodes[node.rightIdx].min);
      vec3.max(node.max, nodes[i + 1].max, nodes[node.rightIdx].max);
    }
  }
}
export function refitInstances(
  nodes: BoundingVolumeHierarchy,
  models: Model[]
) {
  const bounds = models.map(instanceBounds);
  for (let i = nodes.length - 1; i >= 0; i--) {
    const node = nodes[i];
    if (node.rightIdx < 0) {
      vec3.set(node.min, Infinity, Infinity, Infinity);
      vec3.set(node.max, -Infinity, -Infinity, -Infinity);
      for (const index of node.faces) {
        vec3.min(node.min, node.min, bounds[index].min);
        vec3.max(node.max, node.max, bounds[index].max);
      }
    } else {
      vec3.min(node.min, nodes[i + 1].min, nodes[node.rightIdx].min);
      vec3.max(node.max, nodes[i + 1].max, nodes[node.rightIdx].max);
    }
  }
}
