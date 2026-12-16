import { vec3 } from 'gl-matrix';
import type { SceneAsset } from './gltf';
import type { Material } from './geometry';

export type LightingEdit = {
  materials?: {
    index: number;
    color?: readonly number[];
    emission?: readonly number[];
    metallic?: number;
    roughness?: number;
  }[];
  lights?: { index: number; color?: readonly number[]; intensity?: number }[];
};

function rgb(value: readonly number[]) {
  if (
    value.length !== 3 ||
    !Array.from(value).every((v) => Number.isFinite(v) && v >= 0 && v <= 1e16)
  )
    throw Error('Expected nonnegative finite RGB');
  return vec3.fromValues(value[0], value[1], value[2]);
}
function lobe(m: Material) {
  if (m.metallic === undefined || m.metallic < 0) return 'diffuse';
  return m.metallic >= 1 && (m.roughness ?? 1) <= 0.001 ? 'mirror' : 'smooth';
}
// Validate the complete batch before touching live scene objects. Retain
// object references used by animation callbacks for in-place edits.
export function applyLightingEdit(
  input: SceneAsset,
  change: LightingEdit,
  emitterWeights?: readonly number[]
) {
  const materials = input.materials.slice(),
    lights = input.lights?.slice() ?? [];
  for (const {
    index,
    color,
    emission,
    roughness,
    metallic,
  } of change.materials ?? []) {
    if (!Number.isInteger(index) || !materials[index])
      throw Error('Invalid material index');
    const m = { ...materials[index] };
    if (color !== undefined) m.color = rgb(color);
    if (emission !== undefined) m.emission = rgb(emission);
    for (const v of [metallic, roughness])
      if (v !== undefined && (!Number.isFinite(v) || v < 0 || v > 1))
        throw Error('Expected material factor in [0,1]');
    if (metallic !== undefined) m.metallic = metallic;
    if (roughness !== undefined) m.roughness = roughness;
    materials[index] = m;
  }
  for (const { index, color, intensity } of change.lights ?? []) {
    if (!Number.isInteger(index) || !lights[index])
      throw Error('Invalid light index');
    const l = { ...lights[index] };
    if (color !== undefined) l.color = Array.from(rgb(color));
    if (intensity !== undefined) {
      if (!Number.isFinite(intensity) || intensity < 0 || intensity > 1e16)
        throw Error('Invalid intensity');
      l.intensity = intensity;
    }
    lights[index] = l;
  }
  let changed = false,
    reload = false;
  materials.forEach((m, i) => {
    const old = input.materials[i];
    if (m === old) return;
    const listed = emitterWeights
      ? emitterWeights[i] > 0
      : old.emission.some((x) => x > 0);
    if (lobe(old) !== lobe(m) || (!listed && m.emission.some((x) => x > 0)))
      reload = true;
    if (
      !vec3.exactEquals(m.color, old.color) ||
      !vec3.exactEquals(m.emission, old.emission) ||
      m.roughness !== old.roughness ||
      m.metallic !== old.metallic
    )
      changed = true;
  });
  lights.forEach((l, i) => {
    const old = input.lights![i];
    if (
      l.intensity !== old.intensity ||
      l.color.some((v, j) => v !== old.color[j])
    )
      changed = true;
  });
  return {
    changed,
    reload,
    scene: { ...input, materials, lights },
    commit() {
      materials.forEach((m, i) => {
        if (m !== input.materials[i]) Object.assign(input.materials[i], m);
      });
      lights.forEach((l, i) => {
        if (l !== input.lights![i]) Object.assign(input.lights![i], l);
      });
    },
  };
}
