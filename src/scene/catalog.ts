import catalog from '../../assets/catalog.json';
import type { SceneAsset } from './gltf';
import { loadReferenceScene, referenceCameras } from './presets';
import { opticalStressScene, stressIds } from './opticalStress';
import { instanceBounds } from './acceleration';
import { mat4, quat, vec3 } from 'gl-matrix';
import {
  defaultSettings,
  FovOrientation,
  SkyboxType,
  type AppState,
} from '../store';
export const sceneCatalog = catalog;
export const builtInScenes = ['reference', ...stressIds];
export const assetBase =
  import.meta.env.VITE_SCENE_ASSET_BASE ??
  `${import.meta.env.BASE_URL}assets/scenes/`;
export async function availableScenes(profile: 'full' | 'preview' = 'full') {
  try {
    const response = await fetch(assetBase + 'available.json');
    if (response.ok) {
      const ids: string[] = await response.json();
      const ready = await Promise.all(
        ids.map(async (id) => {
          if (builtInScenes.includes(id)) return id;
          try {
            const r = await fetch(
              assetBase +
                id +
                (profile === 'preview' ? '/preview' : '') +
                '/provenance.json'
            );
            if (!r.ok) return null;
            const p = await r.json();
            return p.profile === profile ? id : null;
          } catch {
            return null;
          }
        })
      );
      return new Set([
        ...builtInScenes,
        ...ready.filter((id): id is string => !!id),
      ]);
    }
  } catch {}
  return new Set(builtInScenes);
}
export async function loadCatalogScene(
  id: string,
  profile: 'full' | 'preview' = 'full',
  progress?: (message: string) => void,
  signal?: AbortSignal,
  blockTextures = false
): Promise<SceneAsset> {
  signal?.throwIfAborted();
  if (id === 'reference') {
    const scene = await loadReferenceScene();
    signal?.throwIfAborted();
    return scene;
  }
  const stress = stressIds.find((key) => key === id);
  if (stress) return opticalStressScene(stress);
  const entry = catalog.find((s) => s.id === id);
  if (!entry) throw new Error('Unknown scene: ' + id);
  try {
    const directory =
      assetBase + id + (profile === 'preview' ? '/preview' : '');
    const metadata = await fetch(directory + '/provenance.json', { signal });
    if (!metadata.ok) throw new Error('This asset profile is not prepared.');
    const provenance = await metadata.json();
    if (provenance.profile !== profile)
      throw new Error(
        'Only reduced preview assets are prepared. Select Preview or prepare source detail.'
      );
    const { loadGLTF } = await import('./gltf');
    const scene = await loadGLTF(
      directory +
        '/' +
        (blockTextures && provenance.native
          ? provenance.native.uri
          : 'scene.glb'),
      entry.name,
      progress,
      blockTextures && provenance.native
        ? provenance.native.sha256
        : provenance.preparedSha256,
      signal
    );
    scene.profile = profile;
    if ('environment' in entry) {
      scene.environmentURL =
        directory +
        (entry.environment.endsWith('.exr')
          ? '/environment.exr'
          : '/environment.hdr');
      if (blockTextures && provenance.native?.environment)
        scene.environmentURL =
          directory + '/' + provenance.native.environment.uri;
      scene.environmentIntensity =
        'environmentIntensity' in entry ? entry.environmentIntensity : 1;
    }
    if ('emissiveMultiplier' in entry)
      for (const material of scene.materials)
        vec3.scale(
          material.emission,
          material.emission,
          entry.emissiveMultiplier
        );
    if ('camera' in entry) {
      const c = entry.camera,
        world = mat4.invert(
          mat4.create(),
          mat4.lookAt(
            mat4.create(),
            c.position as vec3,
            c.target as vec3,
            [0, 1, 0]
          )
        );
      scene.cameras = [
        {
          name: c.name,
          position: c.position,
          orientation: Array.from(mat4.getRotation(quat.create(), world)),
          yfov: Math.PI / 3,
        },
        ...(scene.cameras ?? []),
      ];
    }
    if (!scene.cameras?.length)
      scene.cameras = [
        sceneCamera(
          scene,
          'viewDirection' in entry
            ? (entry.viewDirection as number[])
            : undefined
        ),
      ];
    return scene;
  } catch (error) {
    signal?.throwIfAborted();
    throw new Error(
      `Cannot load ${entry.name}. Prepare it with "npm run assets:fetch -- ${id}" and "npm run assets:prepare -- ${id} --profile ${profile}". ${error instanceof Error ? error.message : String(error)}`
    );
  }
}
export function sceneCamera(scene: SceneAsset, direction = [0.5, 0.25, 2.2]) {
  if (scene.cameras?.length) return scene.cameras[0];
  const min = vec3.fromValues(Infinity, Infinity, Infinity),
    max = vec3.fromValues(-Infinity, -Infinity, -Infinity);
  for (const model of scene.models) {
    const b = instanceBounds(model);
    vec3.min(min, min, b.min);
    vec3.max(max, max, b.max);
  }
  const center = vec3.scale(
      vec3.create(),
      vec3.add(vec3.create(), min, max),
      0.5
    ),
    radius = Math.max(0.01, vec3.distance(min, max) / 2);
  const position = vec3.add(vec3.create(), center, [
    radius * direction[0],
    radius * direction[1],
    radius * direction[2],
  ]);
  const world = mat4.invert(
    mat4.create(),
    mat4.lookAt(mat4.create(), position, center, [0, 1, 0])
  );
  return {
    name: 'Overview',
    movementSpeed: Math.min(100, Math.max(0.01, radius * 0.5)),
    focusDistance: vec3.distance(position, center),
    position: Array.from(position),
    orientation: Array.from(mat4.getRotation(quat.create(), world)),
    yfov: Math.PI / 3,
  };
}

// Only scene-authored fields belong here. A scene load must leave all renderer
// controls intact, including camera effects such as jitter and aperture.
function sceneSettings(scene: SceneAsset, id: string) {
  const camera = builtInScenes.includes(id) ? undefined : sceneCamera(scene);
  const entry = sceneCatalog.find((s) => s.id === id);
  const defaults = defaultSettings;
  return {
    camera: {
      fov: camera ? (camera.yfov ?? Math.PI / 3) : defaults.camera.fov,
      fovOrientation: camera
        ? FovOrientation.Vertical
        : defaults.camera.fovOrientation,
      speed: camera?.movementSpeed ?? defaults.camera.speed,
      focusDistance: camera?.focusDistance ?? defaults.camera.focusDistance,
    },
    skybox: scene.environmentURL ? SkyboxType.Exr : SkyboxType.Plain,
    environmentIntensity:
      scene.environmentIntensity ?? defaults.environmentIntensity,
    exposure: entry?.exposure ?? defaults.exposure,
    sunDirection: [...(entry?.sunDirection ?? defaults.sunDirection)],
    sunIntensity: defaults.sunIntensity,
  };
}

export function settingsForScene(scene: SceneAsset, id: string) {
  const defaults = structuredClone(defaultSettings);
  const local = sceneSettings(scene, id);
  return {
    ...defaults,
    ...local,
    camera: { ...defaults.camera, ...local.camera },
  };
}

export function applyScene(state: AppState, scene: SceneAsset, id: string) {
  state.setSettings(sceneSettings(scene, id));
  resetSceneCamera(state, scene, id);
}

export function resetSceneCamera(
  state: AppState,
  scene: SceneAsset,
  id: string
) {
  const camera = id === 'reference' ? referenceCameras[0] : sceneCamera(scene);
  state.setCamera(camera.position, camera.orientation);
}

export function resetScene(state: AppState, scene: SceneAsset, id: string) {
  state.setSettings(settingsForScene(scene, id));
  resetSceneCamera(state, scene, id);
}
