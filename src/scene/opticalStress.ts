import { vec3 } from 'gl-matrix';
import { facesBVH } from '../bv';
import { createFace, type Material, type Model } from './geometry';
import type { SceneAsset } from './gltf';
import views from './referenceViews.json';

export const stressIds = [
  'caustics-glass',
  'caustics-mirror',
  'kaleidoscope',
] as const;
type StressId = (typeof stressIds)[number];
type V = [number, number, number];
type Triangle = [V, V, V];
const black: V = [0, 0, 0];
const chamberX: Record<StressId, number> = {
  'caustics-glass': 0,
  'caustics-mirror': 3,
  kaleidoscope: 6,
};

// Sealed chambers beneath the original floor. Model, light and camera positions
// are identical in the standalone scenes and in the combined reference room.
export function opticalStressScene(
  id: StressId,
  materialOffset = 0
): SceneAsset {
  const camera = views[id];
  const models: Model[] = [],
    materials: Material[] = [];
  const world = ([x, y, z]: V) =>
    vec3.fromValues(chamberX[id] + x * 0.2, -6 + y * 0.2, -4 + z * 0.2);
  function material(name: string, color: V, extra: Partial<Material> = {}) {
    const index = materialOffset + materials.length;
    materials.push({
      name,
      color: vec3.fromValues(...color),
      emission: vec3.create(),
      metallic: -1,
      roughness: 1,
      doubleSided: true,
      ...extra,
    });
    return index;
  }
  const light = (name: string, rgb: V) =>
    material(name, black, { emission: vec3.fromValues(...rgb) });
  const glass = () =>
    material('Clear crown glass', [0.985, 0.995, 1], {
      transmission: 1,
      ior: 1.5,
      metallic: 0,
      roughness: 0,
    });
  const mirror = () =>
    material('Polished silver', [0.974, 0.983, 0.99], {
      metallic: 1,
      roughness: 0,
    });
  const dark = material('Charcoal lining', [0.035, 0.05, 0.08]);
  // Vertices are shared even across hard edges. Normals and UVs have their own indices.
  function mesh(
    name: string,
    build: (
      tri: (m: number, ...v: Triangle) => void,
      quad: (m: number, a: V, b: V, c: V, d: V) => void
    ) => void,
    smooth?: (v: V) => V
  ) {
    const vertices: vec3[] = [],
      normals: vec3[] = [],
      faces: Model['faces'] = [];
    const indices = new Map<string, number>();
    const tri = (m: number, ...positions: Triangle) => {
      const points = positions.map((p, texture) => {
        const key = p.join(',');
        let position = indices.get(key);
        if (position === undefined) {
          position = vertices.push(world(p)) - 1;
          indices.set(key, position);
          if (smooth) normals.push(vec3.normalize(vec3.create(), smooth(p)));
        }
        return {
          position,
          texture,
          normal: smooth ? position : normals.length,
        };
      }) as Model['faces'][number]['points'];
      const [p0, p1, p2] = points.map((p) => vertices[p.position]);
      const face = createFace({
        idx: faces.length,
        materialIdx: m,
        points,
        p0,
        p1,
        p2,
      });
      if (!smooth)
        normals.push(
          vec3.fromValues(face.plane[0], face.plane[1], face.plane[2])
        );
      faces.push(face);
    };
    build(tri, (m, a, b, c, d) => {
      tri(m, a, b, c);
      tri(m, a, c, d);
    });
    models.push({
      name,
      vertices,
      normals,
      faces,
      uvs: [vec3.create(), vec3.fromValues(1, 0, 0), vec3.fromValues(0, 1, 0)],
      bvh: facesBVH(faces, vertices),
    });
  }

  if (id === 'kaleidoscope') {
    const silver = mirror(),
      crystal = glass();
    const corners: Triangle = [
      [0, 2, 0],
      [-Math.sqrt(3), -1, 0],
      [Math.sqrt(3), -1, 0],
    ];
    const section = (z: number, scale = 1): Triangle =>
      corners.map(([x, y]) => [x * scale, y * scale, z]) as Triangle;
    const end = section(-14);
    mesh('Triangular mirror tunnel', (tri, quad) => {
      const front = section(0.4);
      for (let i = 0; i < 3; i++) {
        const j = (i + 1) % 3;
        quad(silver, front[i], front[j], end[j], end[i]);
      }
      tri(dark, ...front);
    });
    // Independent closed wedges have air gaps on all sides, including at
    // the mirrors. Each exit plane slopes towards a different corner.
    for (let k = 0; k < 3; k++) {
      mesh('Glass wedge ' + (k + 1), (tri, quad) => {
        const near = section(-1.1 - 2.3 * k, 0.967);
        const far = near.map(([x, y, z], i) => [
          x,
          y,
          z - (i === k ? 0.41 : 0.095),
        ]) as Triangle;
        tri(crystal, ...near);
        tri(crystal, far[2], far[1], far[0]);
        for (let i = 0; i < 3; i++) {
          const j = (i + 1) % 3;
          quad(crystal, near[j], near[i], far[i], far[j]);
        }
      });
    }
    // One tessellated light target. Every repeated motif comes from tracing.
    const ink = light('Midnight', [0.007, 0.012, 0.04]);
    const gold = light('Amber', [2.8, 0.78, 0.045]);
    const cyan = light('Turquoise', [0.012, 1.45, 1.8]);
    const rose = light('Vermilion', [1.9, 0.055, 0.085]);
    const white = light('Ivory', [3.2, 2.7, 1.7]);
    mesh('Faceted light target', (tri, quad) => {
      const center: V = [0, 0, -14];
      function radial(index: number, s: number): V {
        const side = Math.floor(index / 8) % 3,
          t = (index % 8) / 8;
        const a = end[side],
          b = end[(side + 1) % 3];
        return [
          s * ((1 - t) * a[0] + t * b[0]),
          s * ((1 - t) * a[1] + t * b[1]),
          -14,
        ];
      }
      for (let i = 0; i < 24; i++) {
        const petal = (n: number) => radial(n, n % 2 ? 0.28 : 0.6);
        const j = i + 1;
        tri(white, center, radial(i, 0.12), radial(j, 0.12));
        quad(
          i % 2 ? gold : rose,
          radial(i, 0.12),
          petal(i),
          petal(j),
          radial(j, 0.12)
        );
        quad(ink, petal(i), radial(i, 0.74), radial(j, 0.74), petal(j));
        quad(
          i % 4 < 2 ? cyan : ink,
          radial(i, 0.74),
          radial(i, 0.9),
          radial(j, 0.9),
          radial(j, 0.74)
        );
        quad(
          i < 8 ? gold : ink,
          radial(i, 0.9),
          radial(i, 1),
          radial(j, 1),
          radial(j, 0.9)
        );
      }
    });
  } else {
    const tiles = [
      material('Porcelain', [0.72, 0.74, 0.76]),
      material('Slate', [0.48, 0.54, 0.59]),
    ];
    mesh('Caustic receiver', (_, quad) => {
      for (let x = -10; x < 10; x++)
        for (let z = -10; z < 10; z++) {
          const a = x / 2,
            b = z / 2;
          quad(
            tiles[(x + z) & 1],
            [a, 0, b],
            [a, 0, b + 0.5],
            [a + 0.5, 0, b + 0.5],
            [a + 0.5, 0, b]
          );
        }
    });
    mesh('Darkroom', (_, quad) => {
      quad(dark, [-5, 5, -5], [5, 5, -5], [5, 5, 5], [-5, 5, 5]);
      for (const s of [-5, 5]) {
        quad(dark, [s, 0, -5], [s, 0, 5], [s, 5, 5], [s, 5, -5]);
        quad(dark, [-5, 0, s], [5, 0, s], [5, 5, s], [-5, 5, s]);
      }
    });
    if (id === 'caustics-glass') {
      const crystal = glass(),
        lamp = light('Warm softbox', [44, 36, 26]);
      mesh('Offset softbox', (_, quad) =>
        quad(
          lamp,
          [-3.9, 4.45, -2.9],
          [-2.6, 4.45, -2.9],
          [-2.6, 4.45, -1.6],
          [-3.9, 4.45, -1.6]
        )
      );
      const center: V = [-0.65, 1.42, -0.22],
        radius = 0.85;
      const slices = 72,
        rings = 36;
      function ball(i: number, j: number): V {
        const a = (2 * Math.PI * (i % slices)) / slices,
          t = (j * Math.PI) / rings;
        const r = j === 0 || j === rings ? 0 : radius * Math.sin(t);
        return [
          center[0] + r * Math.cos(a),
          center[1] + radius * Math.cos(t),
          center[2] + r * Math.sin(a),
        ];
      }
      mesh(
        'Glass focusing sphere',
        (tri) => {
          for (let i = 0; i < slices; i++)
            for (let j = 0; j < rings; j++) {
              const a = ball(i, j),
                b = ball(i + 1, j),
                c = ball(i + 1, j + 1),
                d = ball(i, j + 1);
              if (j > 0) tri(crystal, a, b, c);
              if (j + 1 < rings) tri(crystal, a, c, d);
            }
        },
        ([x, y, z]) => [x - center[0], y - center[1], z - center[2]]
      );
    } else {
      const silver = mirror(),
        lamp = light('Strip light', [145, 106, 60]);
      mesh('Hooded strip light', (_, quad) => {
        quad(
          lamp,
          [-0.48, 2.36, 3.65],
          [-0.48, 2.64, 3.65],
          [0.48, 2.64, 3.65],
          [0.48, 2.36, 3.65]
        );
        // Shadow the focus while leaving the upper mirror illuminated.
        quad(
          dark,
          [-2, 0, 2.65],
          [2, 0, 2.65],
          [2, 2.08, 2.65],
          [-2, 2.08, 2.65]
        );
      });
      const arc = (i: number, y: number): V => {
        const t = (i / 128 - 0.5) * Math.PI;
        return [2.35 * Math.sin(t), y, -2.35 * Math.cos(t)];
      };
      mesh(
        'Cylindrical reflector',
        (_, quad) => {
          for (let i = 0; i < 128; i++)
            quad(
              silver,
              arc(i, 0.005),
              arc(i + 1, 0.005),
              arc(i + 1, 1.65),
              arc(i, 1.65)
            );
        },
        ([x, , z]) => [-x, 0, -z]
      );
    }
  }
  return {
    name: camera.name,
    cameras: [structuredClone(camera)],
    models,
    materials,
  };
}
