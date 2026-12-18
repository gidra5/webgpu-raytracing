import { vec3 } from 'gl-matrix';
import { expect, it } from 'vitest';
import { loadCatalogScene, sceneCatalog } from '../src/scene/catalog';
import type { SceneAsset } from '../src/scene/gltf';
import { opticalStressScene, stressIds } from '../src/scene/opticalStress';

it('preserves standalone cameras and material assignments inside the Reference room', async () => {
  const room = await loadCatalogScene('reference');
  let index = room.models.length;
  for (const id of [...stressIds].reverse()) {
    const scene = await loadCatalogScene(id, 'preview');
    expect(sceneCatalog.find((s) => s.id === id)?.name).toBe(scene.name);
    expect(room.cameras).toContainEqual(scene.cameras![0]);
    index -= scene.models.length;
    scene.models.forEach((model, i) => {
      const embedded = room.models[index + i];
      expect(embedded.name).toBe(model.name);
      expect(embedded.faces.length).toBe(model.faces.length);
      expect(
        model.faces.every(
          (face, j) =>
            face.area > 0 &&
            Number.isFinite(face.area) &&
            room.materials[embedded.faces[j].materialIdx]?.name ===
              scene.materials[face.materialIdx].name
        )
      ).toBe(true);
    });
  }
});

it('closes each glass solid with consistently oriented faces', () => {
  for (const id of ['caustics-glass', 'kaleidoscope'] as const) {
    const scene = opticalStressScene(id);
    const solids = scene.models.filter((mesh) =>
      mesh.faces.some((f) => scene.materials[f.materialIdx].transmission)
    );
    expect(solids).toHaveLength(id === 'kaleidoscope' ? 3 : 1);
    for (const mesh of solids) {
      const edges = new Set<string>();
      for (const { points } of mesh.faces) {
        points.forEach(({ position: a }, i) => {
          const b = points[(i + 1) % 3].position;
          edges.add(a + '/' + b);
        });
      }
      expect(edges.size).toBe(3 * mesh.faces.length);
      expect(
        [...edges].every((key) => edges.has(key.split('/').reverse().join('/')))
      ).toBe(true);
    }
  }
});

function lampCenter(scene: SceneAsset) {
  const center = vec3.create();
  let area = 0;
  for (const mesh of scene.models)
    for (const face of mesh.faces) {
      if (!vec3.length(scene.materials[face.materialIdx].emission)) continue;
      area += face.area;
      for (const p of face.points)
        vec3.scaleAndAdd(
          center,
          center,
          mesh.vertices[p.position],
          face.area / 3
        );
    }
  expect(area).toBeGreaterThan(0);
  return vec3.scale(center, center, 1 / area);
}

// Probe deterministic paths through the authored triangles, independently of
// stochastic Fresnel choices and the renderer's cache and bounce settings.
function hit(scene: SceneAsset, origin: vec3, direction: vec3) {
  let distance = Infinity;
  let result:
    | {
        point: vec3;
        normal: vec3;
        name: string;
        material: SceneAsset['materials'][number];
      }
    | undefined;
  for (const mesh of scene.models)
    for (const { plane, points, e1, e2, materialIdx } of mesh.faces) {
      const n = vec3.fromValues(plane[0], plane[1], plane[2]);
      const t = (plane[3] - vec3.dot(n, origin)) / vec3.dot(n, direction);
      if (!(t > 1e-5 && t < distance)) continue;
      const point = vec3.scaleAndAdd(vec3.create(), origin, direction, t);
      const p = vec3.sub(
        vec3.create(),
        point,
        mesh.vertices[points[0].position]
      );
      const a = vec3.dot(e1, e1),
        b = vec3.dot(e1, e2),
        c = vec3.dot(e2, e2);
      const d = vec3.dot(p, e1),
        e = vec3.dot(p, e2);
      const u = (c * d - b * e) / (a * c - b * b),
        v = (a * e - b * d) / (a * c - b * b);
      if (Math.min(u, v, 1 - u - v) < -1e-4) continue;
      distance = t;
      const normal = vec3.create();
      points.forEach(({ normal: i }, k) =>
        vec3.scaleAndAdd(normal, normal, mesh.normals[i], [1 - u - v, u, v][k])
      );
      vec3.normalize(normal, normal);
      result = {
        point,
        normal,
        name: mesh.name,
        material: scene.materials[materialIdx],
      };
    }
  if (!result) throw Error('Ray escaped the chamber');
  return result;
}

function probe(scene: SceneAsset, origin: vec3, direction: vec3) {
  const ray = vec3.normalize(vec3.create(), direction);
  let reflections = 0,
    transmissions = 0;
  for (let i = 0; i < 64; i++) {
    const surface = hit(scene, origin, ray);
    const { normal, material } = surface;
    const dot = vec3.dot(normal, ray);
    if (material.transmission) {
      const eta = dot < 0 ? 1 / material.ior! : material.ior!;
      const k = 1 - eta * eta * (1 - dot * dot);
      if (k < 0) throw Error('Unexpected total internal reflection');
      vec3.scale(ray, ray, eta);
      vec3.scaleAndAdd(
        ray,
        ray,
        normal,
        Math.sign(dot) * Math.sqrt(k) - eta * dot
      );
      transmissions++;
    } else if (material.metallic === 1 && material.roughness === 0) {
      vec3.scaleAndAdd(ray, ray, normal, -2 * dot);
      reflections++;
    } else return { ...surface, reflections, transmissions };
    origin = surface.point;
  }
  throw Error('Probe did not reach its target');
}

it('focuses rays through two glass interfaces onto the receiver', () => {
  const scene = opticalStressScene('caustics-glass');
  const lamp = lampCenter(scene);
  const through = (offset: number) =>
    probe(scene, lamp, [0.52 + offset, -0.606, 0.406]);
  const a = through(-0.04),
    b = through(0.04);
  for (const path of [a, b])
    expect(path).toMatchObject({ name: 'Caustic receiver', transmissions: 2 });
  expect(vec3.distance(a.point, b.point)).toBeLessThan(0.08);
});

it('lights the shadow of the baffle via the curved mirror', () => {
  const scene = opticalStressScene('caustics-mirror');
  const lamp = lampCenter(scene);
  const path = probe(scene, lamp, [0, -2, -6]);
  expect(path).toMatchObject({ name: 'Caustic receiver', reflections: 1 });
  const direct = hit(scene, lamp, vec3.sub(vec3.create(), path.point, lamp));
  expect(direct.name).toBe('Hooded strip light');
  expect(vec3.length(direct.material.emission)).toBe(0);
});

it('reaches the single kaleidoscope light target through a mixed chain', () => {
  const scene = opticalStressScene('kaleidoscope');
  const path = probe(
    scene,
    scene.cameras![0].position as vec3,
    [0.72, 0.18, -1]
  );
  expect(path.name).toBe('Faceted light target');
  expect(vec3.length(path.material.emission)).toBeGreaterThan(0);
  expect(path.transmissions).toBe(6);
  expect(path.reflections).toBeGreaterThanOrEqual(4);
});
