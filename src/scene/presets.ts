import { loadModels } from './reference';
import { createReflectiveRoom, reflectiveRoomObjects } from './reflectiveRoom';
import {
  createTorusProp,
  torusPropObjects,
  torusPropCamera,
} from './torusProp';
import {
  defaultSettings,
  ShadingModel,
  SampleRetention,
  TransportMethod,
  type AppState,
} from '../store';

export const referenceObjects = [
  'Light',
  'Suzanne',
  'Floor',
  'TallBox',
  'left_wall',
  'back_wall',
  'ceiling',
  'Dodecahedron',
  'Teapot',
  ...reflectiveRoomObjects,
  ...torusPropObjects,
];
export const referenceCameras: {
  name: string;
  position: number[];
  orientation?: number[];
}[] = [
  { name: 'Overview', position: [0, 0, 3] },
  { name: 'Original close view', position: [0, 0, 0] },
  {
    name: 'Left view',
    position: [-0.7, 0, 1],
    orientation: [0, -0.12, 0, 0.99277],
  },
  { name: 'Reflective room', position: [8.408539, 0, -0.9] },
  torusPropCamera,
];
export const referencePreset = {
  id: 'reference',
  name: 'Glass and metal reference',
  objects: referenceObjects,
  camera: referenceCameras[0],
  settings: {
    ...structuredClone(defaultSettings),
    shadingModel: ShadingModel.MetallicRoughness,
    directionalSamples: true,
    rayBudget: { ...defaultSettings.rayBudget, enabled: true },
    gi: { ...defaultSettings.gi, enabled: false, bouncesDepth: 8 },
    gBuffer: {
      ...defaultSettings.gBuffer,
      layers: 1,
      policy: SampleRetention.ReplaceOldest,
    },
    transport: { ...defaultSettings.transport, method: TransportMethod.Off },
  },
  ceilingEmission: 3,
};
export async function loadReferenceScene() {
  const scene = await loadModels();
  const room = createReflectiveRoom(scene.materials.length);
  scene.materials.push(...room.materials);
  scene.models.push(...room.models);
  const torus = createTorusProp(scene.materials.length);
  scene.materials.push(...torus.materials);
  scene.models.push(...torus.models);
  const suzanne = scene.materials.find((m) => m.name === 'Suzanne');
  if (suzanne) {
    suzanne.color.fill(1);
    Object.assign(suzanne, {
      metallic: 0,
      roughness: 0,
      transmission: 1,
      ior: 1.5,
      doubleSided: true,
    });
  }
  const teapot = scene.materials.find((m) => m.name === 'Teapot');
  if (teapot) {
    teapot.color.fill(0.93);
    Object.assign(teapot, { metallic: 1, roughness: 0.18 });
  }
  const mirror = scene.materials.find((m) => m.name === 'Dodecahedron');
  if (mirror) {
    mirror.color.fill(1);
    Object.assign(mirror, { metallic: 1, roughness: 0 });
  }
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
