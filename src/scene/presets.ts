import { loadModels } from './reference';
import { vec3 } from 'gl-matrix';
import { defaultSettings, type AppState } from '../store';

export const referenceObjects = [
  'Light',
  'Suzanne',
  'Floor',
  'TallBox',
  'left_wall',
  'back_wall',
  'ceiling',
  'Dodecahedron',
];
export const referenceCameras = [
  { name: 'Overview', position: [0, 0, 2] },
  { name: 'Original close view', position: [0, 0, 0] },
  {
    name: 'Left view',
    position: [-0.7, 0, 1],
    orientation: [0, -0.12, 0, 0.99277],
  },
];
export const referencePreset = {
  id: 'reference',
  name: 'August 2025 reference',
  objects: referenceObjects,
  camera: referenceCameras[0],
  settings: structuredClone(defaultSettings),
  ceilingEmission: 3,
  suzanneColor: [0.90196, 0.494117, 0.05] as [number, number, number],
};
export async function loadReferenceScene() {
  const scene = await loadModels();
  const suzanne = scene.materials.find((m) => m.name === 'Suzanne');
  if (suzanne) vec3.copy(suzanne.color, referencePreset.suzanneColor);
  const light = scene.materials.find((m) => m.name === 'Light');
  if (light) {
    light.color.fill(0);
    light.emission.fill(referencePreset.ceilingEmission);
  }
  return {
    ...scene,
    name: 'Reference room',
    cameras: referenceCameras.map((c) => ({
      ...c,
      orientation: ('orientation' in c ? c.orientation : undefined) ?? [
        0, 0, 0, 1,
      ],
    })),
    models: referenceObjects.map((name) => {
      const model = scene.models.find((m) => m.name === name);
      if (!model) throw new Error('Missing reference object: ' + name);
      return model;
    }),
  };
}
export function resetReference(state: AppState) {
  state.setSettings(structuredClone(referencePreset.settings));
  state.setCamera(referencePreset.camera.position);
}
