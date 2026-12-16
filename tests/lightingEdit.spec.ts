import { expect, it } from 'vitest';
import { vec3 } from 'gl-matrix';
import { applyLightingEdit } from '../src/scene/lightingEdit';

function scene() {
  return {
    name: 'Edit test',
    models: [],
    materials: [
      {
        name: 'Surface',
        color: vec3.fromValues(1, 1, 1),
        emission: vec3.create(),
        metallic: 0.5,
        roughness: 0.5,
      },
    ],
    lights: [
      {
        type: 'point' as const,
        intensity: 1,
        color: [1, 1, 1],
        position: [0, 0, 1],
        direction: [0, 0, -1],
      },
    ],
  };
}
it('validates the full lighting batch and preserves scene object identity', () => {
  const s = scene(),
    receiver = s.materials[0],
    light = s.lights[0];
  expect(() =>
    applyLightingEdit(s, {
      materials: [{ index: 0, color: [0, 0, 1] }],
      lights: [{ index: 1, intensity: 2 }],
    })
  ).toThrow('index');
  expect(() =>
    applyLightingEdit(s, { materials: [{ index: 0, emission: [NaN, 0, 1] }] })
  ).toThrow('RGB');
  expect(() =>
    applyLightingEdit(s, { lights: [{ index: 0, intensity: -1 }] })
  ).toThrow('intensity');
  expect(receiver.color[0]).toBe(1);
  const change = {
    materials: [
      { index: 0, color: [0.25, 0, 1] },
      { index: 0, roughness: 0.2 },
    ],
    lights: [{ index: 0, intensity: 0 }],
  };
  const edit = applyLightingEdit(s, change);
  expect(edit.reload).toBe(false);
  expect(light.intensity).toBe(1);
  edit.commit();
  expect(receiver.color[0]).toBe(0.25);
  expect(receiver.roughness).toBe(0.2);
  expect(light.intensity).toBe(0);
  expect(applyLightingEdit(s, change).changed).toBe(false);
});
it('can switch an existing mesh light off and back on with the same proposal table', () => {
  const s = scene();
  s.materials[0].emission[0] = 2;
  for (const emission of [
    [0, 0, 0],
    [0, 2, 1],
  ]) {
    const edit = applyLightingEdit(s, { materials: [{ index: 0, emission }] }, [
      0.4252,
    ]);
    expect(edit.reload).toBe(false);
    expect(edit.changed).toBe(true);
    edit.commit();
  }
});
it('rebuilds the scene when emitter membership or specular support changes', () => {
  const s = scene();
  expect(
    applyLightingEdit(s, {
      materials: [{ index: 0, metallic: 1, roughness: 0 }],
    }).reload
  ).toBe(true);
  expect(
    applyLightingEdit(s, { materials: [{ index: 0, emission: [1, 0, 0] }] })
      .reload
  ).toBe(true);
});
