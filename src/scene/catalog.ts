import catalog from '../../assets/catalog.json';
import type { SceneAsset } from './gltf';
import {
  loadReferenceScene,
  referenceCameras,
  referencePreset,
} from './presets';
import { instanceBounds } from './acceleration';
import { mat4, quat, vec3 } from 'gl-matrix';
import { defaultSettings, type AppState } from '../store';
export const sceneCatalog = catalog;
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
          if (id === 'reference') return id;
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
      return new Set(ready.filter((id): id is string => !!id));
    }
  } catch {}
  return new Set(['reference']);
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
export function resourcePreferences(settings: AppState['store']) {
  return {
    gi: { ...settings.gi },
    transport: { ...settings.transport },
    sampling: { ...settings.sampling },
    rayBudget: { ...settings.rayBudget },
    meshLightSampling: settings.meshLightSampling,
    multiview: JSON.parse(JSON.stringify(settings.multiview)),
    resolutionScale: settings.resolutionScale,
  };
}
export function resetScene(
  state: AppState,
  scene: SceneAsset,
  id: string,
  preserveResources = false
) {
  state.setSettings(
    settingsForScene(
      scene,
      id,
      preserveResources ? resourcePreferences(state.store) : undefined
    )
  );
  const camera = id === 'reference' ? referenceCameras[0] : sceneCamera(scene);
  state.setCamera(
    camera.position,
    'orientation' in camera ? camera.orientation : undefined
  );
}
export function settingsForScene(
  scene: SceneAsset,
  id: string,
  resources?: ReturnType<typeof resourcePreferences>
) {
  const gi = {
    ...defaultSettings.gi,
    ...resources?.gi,
    // Coherence is a scene preference; the other GI controls stay global.
    coherentSampling:
      id !== 'reference' &&
      scene.models.reduce(
        (count, model) => count + (model.source ?? model).faces.length,
        0
      ) > 100000,
  };
  if (id === 'reference')
    return {
      ...structuredClone(referencePreset.settings),
      ...resources,
      directionalSamples: true,
      rayBudget: {
        ...defaultSettings.rayBudget,
        ...resources?.rayBudget,
        enabled: true,
      },
      gBuffer: {
        ...referencePreset.settings.gBuffer,
        policy: referencePreset.settings.gBuffer.policy,
      },
      gi: { ...gi, enabled: false, bouncesDepth: Math.max(8, gi.bouncesDepth) },
      transport: { ...referencePreset.settings.transport },
    };
  const camera = sceneCamera(scene);
  const preset = sceneCatalog.find((s) => s.id === id) as
    | {
        exposure?: number;
        sunDirection?: number[];
      }
    | undefined;
  return {
    ...structuredClone(defaultSettings),
    camera: {
      ...defaultSettings.camera,
      fov: camera.yfov ?? Math.PI / 3,
      speed: camera.movementSpeed ?? defaultSettings.camera.speed,
      focusDistance:
        camera.focusDistance ?? defaultSettings.camera.focusDistance,
      jitterStrength: 1,
      fovOrientation: 1,
    },
    gBuffer: { ...defaultSettings.gBuffer, layers: 1 },
    skybox: scene.environmentURL ? 2 : 1,
    environmentIntensity: scene.environmentIntensity ?? 1,
    exposure: preset?.exposure ?? 1,
    sunDirection: preset?.sunDirection ?? defaultSettings.sunDirection,
    ...resources,
    gi,
  };
}
