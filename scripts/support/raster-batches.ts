import { createGPU } from '../../src/gpu';
import { createSceneUploader } from '../../src/scene/upload';
import { loadReferenceScene, referencePreset } from '../../src/scene/presets';
import {
  loadCatalogScene,
  sceneCamera,
  settingsForScene,
} from '../../src/scene/catalog';
import { uploadTextures } from '../../src/scene/textures';
import type { SceneAsset } from '../../src/scene/gltf';
export async function benchmarkRasterBatches(
  progress: (v: unknown) => Promise<void>,
  profilerFactory: (device: GPUDevice) => any,
  peelLayers: number[] = [],
  sceneId = 'reference',
  options: {
    adaptive?: import('./adaptive-benchmark').Options;
    widths?: number[];
    local?: boolean[];
  } = {}
) {
  const gpu = await createGPU(new OffscreenCanvas(2, 2).getContext('webgpu')!);
  const errors: string[] = [];
  gpu.device.addEventListener('uncapturederror', (e) =>
    errors.push(e.error.message)
  );
  const profiler = profilerFactory(gpu.device);
  try {
    const loadStart = performance.now();
    const source: SceneAsset =
      sceneId === 'reference'
        ? await loadReferenceScene()
        : await loadCatalogScene(
            sceneId,
            'full',
            (message) => void progress({ phase: 'load', sceneId, message }),
            undefined,
            gpu.device.features.has('texture-compression-bc')
          );
    const sceneLoadWallMs = performance.now() - loadStart;
    const unique = [...new Set(source.models.map((m) => m.source ?? m))];
    const sceneComplexity = {
      sceneId,
      name: source.name,
      instances: source.models.length,
      uniqueMeshes: unique.length,
      uniqueTriangles: unique.reduce((n, m) => n + m.faces.length, 0),
      instancedTriangles: source.models.reduce(
        (n, m) => n + (m.source ?? m).faces.length,
        0
      ),
    };
    const uploader = createSceneUploader(gpu),
      uploadStart = performance.now();
    const geometry = await uploader.loadModelsToBuffers(
      source.models,
      source.materials
    );
    const textureData = await uploadTextures(
      gpu,
      source.textures,
      (message) => void progress({ phase: 'textures', sceneId, message }),
      undefined,
      source.materials
    );
    const scene = {
      ...geometry,
      ...(await uploader.loadMaterialsToBuffers(
        source.materials,
        source.lights,
        textureData.addresses
      )),
      materialTextures: textureData.rasterTextures,
    };
    await gpu.device.queue.onSubmittedWorkDone();
    const sceneUploadWallMs = performance.now() - uploadStart,
      sceneGpuBytes = gpu.memoryBytes;
    const settings =
      sceneId === 'reference'
        ? structuredClone(referencePreset.settings)
        : settingsForScene(source, sceneId);
    const camera =
      sceneId === 'reference'
        ? { position: [8.408539, 0, -0.9], orientation: undefined }
        : sceneCamera(source);
    await progress({
      phase: 'ready',
      ...sceneComplexity,
      sceneLoadWallMs,
      sceneUploadWallMs,
      sceneGpuBytes,
    });
    const inverse = gpu.device.createBuffer({
      size: 64,
      usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
    });
    {
      const { compareBins } = await import('./adaptive-benchmark');
      const results = await compareBins(
        {
          gpu,
          settings,
          camera,
          scene,
          source,
          inverse,
          errors,
          profiler,
          progress,
          sceneId,
        },
        peelLayers,
        options.widths,
        options.local,
        options.adaptive ?? {
          rows: 1,
          modes: ['baseline', 'A1'],
          variants: ['compactStack1'],
          metrics: true,
          repeat: 3,
          maxMiB: 4900,
        }
      );
      return {
        results,
        errors,
        sceneComplexity,
        sceneGpuBytes,
        sceneLoadWallMs,
        sceneUploadWallMs,
      };
    }
  } finally {
    profiler.dispose();
    gpu.dispose();
  }
}
