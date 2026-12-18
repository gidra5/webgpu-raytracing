import { loadModels } from './reference';
import referenceViews from './referenceViews.json';
import { opticalStressScene, stressIds } from './opticalStress';
import { createReflectiveRoom, reflectiveRoomObjects } from './reflectiveRoom';
import {
  createTorusProp,
  torusPropObjects,
  torusPropCamera,
} from './torusProp';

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
  referenceViews.overview,
  { name: 'Original close view', position: [0, 0, 0] },
  {
    name: 'Left view',
    position: [-0.7, 0, 1],
    orientation: [0, -0.12, 0, 0.99277],
  },
  referenceViews.reflective,
  torusPropCamera,
  referenceViews['mirror-room'],
  ...stressIds.map((id) => referenceViews[id]),
];

export const referencePreset = {
  id: 'reference',
  name: 'Glass and metal reference',
  objects: referenceObjects,
  camera: referenceCameras[0],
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
  const models = referenceObjects.map((name) => {
    const model = scene.models.find((m) => m.name === name);
    if (!model) throw new Error('Missing reference object: ' + name);
    return model;
  });
  for (const id of stressIds) {
    const test = opticalStressScene(id, scene.materials.length);
    scene.materials.push(...test.materials);
    models.push(...test.models);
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
    models,
  };
}
