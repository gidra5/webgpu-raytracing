import { createRoot } from 'solid-js';
import { vec3 } from 'gl-matrix';
import { createGPU } from '../../src/gpu';
import { createAppState, ShadingModel } from '../../src/store';
import { createSceneUploader } from '../../src/scene/upload';
import { loadReferenceScene, referencePreset } from '../../src/scene/presets';
import {
  loadCatalogScene,
  sceneCamera,
  settingsForScene,
} from '../../src/scene/catalog';
import { uploadTextures } from '../../src/scene/textures';
import type { SceneAsset } from '../../src/scene/gltf';
import { inspectRasterBuild } from './raster-inspection';
import { createGeometryMaps } from '../../src/geometryMaps';
import { createAdditionalViewMaps } from '../../src/additionalViewMaps';
import { setRasterBatchingEnabled } from '../../src/rasterAtlas';
import { setPeelStencilEnabled } from '../../src/peelStencil';
import {
  setRasterGeometryMode,
  type RasterGeometryMode,
} from '../../src/rasterWork';

export async function benchmarkRasterBatches(
  progress: (v: unknown) => Promise<void>,
  profilerFactory: (device: GPUDevice) => any,
  peelLayers: number[] = [],
  sceneId = 'reference',
  geometryModes: RasterGeometryMode[] = [],
  options: {
    adaptive?: import('./adaptive-benchmark').Options;
    widths?: number[];
    local?: boolean[];
    inspect?: boolean;
    motion?: boolean;
    compareStencilCopy?: boolean;
  } = {}
) {
  const compareCopy = options.compareStencilCopy;
  if (
    compareCopy &&
    (!peelLayers.length ||
      peelLayers.some((n) => n < 2) ||
      geometryModes.length)
  )
    throw Error(
      'RASTER_STENCIL_COPY requires PEEL_LAYERS >= 2 and uses depth geometry mode.'
    );
  const gpu = await createGPU(new OffscreenCanvas(2, 2).getContext('webgpu')!);
  const errors: string[] = [];
  gpu.device.addEventListener('uncapturederror', (e) =>
    errors.push(e.error.message)
  );
  const profiler = profilerFactory(gpu.device);
  const coarseQueries = gpu.device.createQuerySet({
    type: 'timestamp',
    count: 2,
  });
  const coarseResolve = gpu.device.createBuffer({
    size: 16,
    usage: GPUBufferUsage.QUERY_RESOLVE | GPUBufferUsage.COPY_SRC,
  });
  const coarseRead = gpu.device.createBuffer({
    size: 16,
    usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
  });
  let dispose = () => {};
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
      (message) => void progress({ phase: 'textures', sceneId, message })
    );
    const scene = {
      ...geometry,
      ...(await uploader.loadMaterialsToBuffers(
        source.materials,
        source.lights,
        textureData.addresses
      )),
      materialTextures: textureData.textures,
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
    if (options.adaptive) {
      const { compareBins } = await import('./adaptive-benchmark');
      const results = await compareBins(
        {
          gpu,
          settings,
          camera,
          scene,
          inverse,
          errors,
          profiler,
          progress,
          sceneId,
        },
        peelLayers,
        options.widths,
        options.local,
        options.adaptive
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
    const results = [];
    const baselineHashes = new Map<string, string>();
    const stats = (a: number[]) => {
      const sorted = [...a].sort((a, b) => a - b);
      return {
        median: sorted[Math.floor(sorted.length / 2)],
        min: sorted[0],
        p95: sorted[Math.floor(sorted.length * 0.95)],
        samples: a,
      };
    };
    for (const [width, height, depth] of [
      [128, 96, 16],
      [512, 384, 64],
      // Optional eight-peel comparison below the 1440p model memory footprint.
      ...(options.widths?.includes(1920) ? [[1920, 1080, 128]] : []),
      [2560, 1440, 128],
    ]) {
      if (options.widths?.length && !options.widths.includes(width)) continue;
      for (const layers of peelLayers.length
        ? peelLayers
        : [referencePreset.settings.gBuffer.layers])
        for (const local of options.local ?? [false, true])
          for (const geometryMode of geometryModes.length
            ? geometryModes
            : (['depth'] as const)) {
            const compareStencil = !!peelLayers.length && !geometryModes.length;
            setPeelStencilEnabled(compareStencil);
            if (compareCopy) {
              if (!gpu.device.features.has('indirect-first-instance'))
                throw Error('Depth culling unavailable');
              setPeelStencilEnabled('copy');
            }
            setRasterGeometryMode(geometryMode);
            const state = createAppState();
            state.setRuntime('view', [width, height]);
            state.setSettings({
              ...structuredClone(settings),
              shadingModel: ShadingModel.Diffuse,
              gi: { enabled: false },
              gBuffer: { layers },
              debugVisibility: local,
              debugVisibilityLocal: local,
              reprojection: {
                secondaryPlanes: true,
                secondaryViews: true,
                secondaryDepthResolution: depth,
              },
            });
            state.setCamera(camera.position, camera.orientation);
            gpu.device.queue.writeBuffer(
              inverse,
              0,
              new Float32Array(state.viewInvMatrix())
            );
            const maps = createRoot((d) => {
              dispose = d;
              return {
                forward: createGeometryMaps(
                  gpu,
                  state,
                  scene,
                  inverse,
                  () => true
                ),
                other: createAdditionalViewMaps(gpu, state, scene, inverse),
              };
            });
            maps.forward.bindingResources();
            maps.other.bindingResources();
            let step = 0;
            const encodeBuild = (encoder: GPUCommandEncoder) => {
              if (options.motion) {
                const x = (step++ % 16) * 0.025;
                state.setRuntime(
                  'position',
                  vec3.fromValues(
                    camera.position[0] + x,
                    camera.position[1],
                    camera.position[2]
                  )
                );
                gpu.device.queue.writeBuffer(
                  inverse,
                  0,
                  new Float32Array(state.viewInvMatrix())
                );
              } else state.setRuntime('historyRevision', (v) => v + 1);
              maps.forward.encode(encoder);
              maps.other.encode(encoder);
            };
            // Sustained work lets the GPU leave its idle clocks before comparing
            // tiny passes. No timing sample includes this warm-up.
            const warmStart = performance.now();
            while (performance.now() - warmStart < 2000) {
              const encoder = gpu.device.createCommandEncoder();
              setRasterBatchingEnabled(true);
              setPeelStencilEnabled(compareCopy ? 'copy' : compareStencil);
              for (
                let build = 0;
                build < (sceneId === 'reference' && !options.motion ? 16 : 1);
                build++
              )
                encodeBuild(encoder);
              gpu.device.queue.submit([encoder.finish()]);
              await gpu.device.queue.onSubmittedWorkDone();
              if (gpu.lostReason || errors.length)
                throw Error(gpu.lostReason ?? errors[0]);
            }
            const buildsPerSample =
              sceneId === 'reference' && !options.motion ? 8 : 1;
            const frameSamples = compareCopy
              ? 8 + 3 * (sceneId === 'reference' ? 24 : 12)
              : sceneId === 'reference'
                ? 48
                : 24;
            const control = compareStencil ? 'unmasked' : 'serial',
              experimental = compareStencil ? 'stencil' : 'batched';
            const samples: Record<string, any[]> = {
              [control]: [],
              [experimental]: [],
              ...(compareCopy ? { copy: [] } : {}),
            };
            // Mirror each triplet so each variant occupies the same average
            // position in the measured sequence after the eight warm-up builds.
            const maskSequence = [
              'unmasked',
              'stencil',
              'copy',
              'copy',
              'stencil',
              'unmasked',
            ];
            const selectMode = (i: number) => {
              if (compareCopy) {
                const mode = maskSequence[(i + 4) % maskSequence.length];
                setRasterBatchingEnabled(true);
                setPeelStencilEnabled(
                  mode === 'copy' ? 'copy' : mode === 'stencil'
                );
                return mode;
              }
              const batched =
                !!geometryModes.length || i % 4 === 1 || i % 4 === 2;
              setRasterBatchingEnabled(!!peelLayers.length || batched);
              setPeelStencilEnabled(compareStencil && batched);
              return batched ? experimental : control;
            };
            step = 0;
            for (let i = 0; i < frameSamples; i++) {
              const mode = selectMode(i);
              profiler.begin();
              const encoder = gpu.device.createCommandEncoder();
              for (let build = 0; build < buildsPerSample; build++)
                encodeBuild(encoder);
              gpu.device.queue.submit([encoder.finish()]);
              const stages = await profiler.end();
              if (gpu.lostReason || errors.length)
                throw Error(gpu.lostReason ?? errors.join('\n'));
              if (i < 8) continue;
              const raster = Object.entries(stages)
                .filter(([name]) => name.startsWith('render:'))
                .map(([, s]) => s as { gpuMs: number; passes: number });
              const cull = Object.entries(stages)
                .filter(([name]) => name.startsWith('compute:'))
                .map(([, s]) => s as { gpuMs: number });
              samples[mode].push({
                rasterMs:
                  raster.reduce((n, s) => n + s.gpuMs, 0) / buildsPerSample,
                cullingMs:
                  cull.reduce((n, s) => n + s.gpuMs, 0) / buildsPerSample,
                spanMs: profiler.spanGpuMs / buildsPerSample,
                passes:
                  raster.reduce((n, s) => n + s.passes, 0) / buildsPerSample,
              });
            }
            const coarse: Record<string, number[]> = {
              [control]: [],
              [experimental]: [],
              ...(compareCopy ? { copy: [] } : {}),
            };
            step = 0;
            for (let i = 0; i < frameSamples; i++) {
              const mode = selectMode(i);
              const encoder = gpu.device.createCommandEncoder();
              encoder
                .beginComputePass({
                  timestampWrites: {
                    querySet: coarseQueries,
                    beginningOfPassWriteIndex: 0,
                  },
                })
                .end();
              for (let build = 0; build < buildsPerSample; build++)
                encodeBuild(encoder);
              encoder
                .beginComputePass({
                  timestampWrites: {
                    querySet: coarseQueries,
                    endOfPassWriteIndex: 1,
                  },
                })
                .end();
              encoder.resolveQuerySet(coarseQueries, 0, 2, coarseResolve, 0);
              encoder.copyBufferToBuffer(coarseResolve, 0, coarseRead, 0, 16);
              gpu.device.queue.submit([encoder.finish()]);
              await coarseRead.mapAsync(GPUMapMode.READ);
              const times = new BigUint64Array(coarseRead.getMappedRange());
              const ms = Number(times[1] - times[0]) / 1e6 / buildsPerSample;
              coarseRead.unmap();
              if (gpu.lostReason || errors.length)
                throw Error(gpu.lostReason ?? errors.join('\n'));
              if (i >= 8) coarse[mode].push(ms);
            }
            const inspect = async () => {
              step = 0;
              if (options.motion) {
                state.setRuntime('historyRevision', (v) => v + 1);
                const e = gpu.device.createCommandEncoder();
                encodeBuild(e);
                gpu.device.queue.submit([e.finish()]);
                step = 5;
              }
              return inspectRasterBuild(
                gpu,
                encodeBuild,
                [
                  ...new Set([
                    ...maps.forward.bindingResources(),
                    ...maps.other.bindingResources(),
                  ]),
                ].filter(
                  (r): r is GPUTexture =>
                    r instanceof GPUTexture && !r.label.startsWith('Visibility')
                ),
                layers
              );
            };
            if (compareCopy) setPeelStencilEnabled(false);
            const inspection =
              options.inspect && !local ? await inspect() : undefined;
            let masksMatch: boolean | undefined;
            if (compareCopy && inspection) {
              // Compare both masks against the unmasked build outside timing.
              for (const mask of [true, 'copy'] as const) {
                setPeelStencilEnabled(mask);
                const other = await inspect();
                if (
                  JSON.stringify(other.hashes) !==
                  JSON.stringify(inspection.hashes)
                )
                  throw Error(`Stencil ${mask} changed the geometry maps`);
              }
              masksMatch = true;
            }
            if (gpu.lostReason || errors.length)
              throw Error(gpu.lostReason ?? errors.join('\n'));
            const hashKey = `${width}:${height}:${layers}`;
            const hashes = inspection && JSON.stringify(inspection.hashes);
            if (hashes && geometryMode === 'legacy')
              baselineHashes.set(hashKey, hashes);
            const matchesLegacy =
              hashes && baselineHashes.has(hashKey)
                ? hashes === baselineHashes.get(hashKey)
                : undefined;
            if (matchesLegacy === false)
              throw Error(
                `Geometry output differs from legacy: ${sceneId} ${width} ${geometryMode}`
              );
            const result = {
              width,
              height,
              depth,
              layers,
              local,
              geometryMode,
              inspection,
              masksMatch,
              coverageBytes: compareCopy
                ? [...gpu.resources].reduce(
                    (sum, r) =>
                      sum +
                      (r instanceof GPUBuffer &&
                      r.label === 'Packed peel coverage'
                        ? r.size
                        : 0),
                    0
                  )
                : undefined,
              matchesLegacy,
              rasterGpuBytes: gpu.memoryBytes - sceneGpuBytes,
              atlasBytes: [
                ...new Set([
                  ...maps.forward.bindingResources(),
                  ...maps.other.bindingResources(),
                ]),
              ]
                .filter((r): r is GPUTexture => 'width' in r)
                .reduce(
                  (n, t) =>
                    n +
                    t.width *
                      t.height *
                      t.depthOrArrayLayers *
                      (t.format === 'rg32uint' ? 8 : 16),
                  0
                ),
              modes: Object.fromEntries(
                Object.entries(samples)
                  .filter(([, s]) => s.length)
                  .map(([mode, s]) => [
                    mode,
                    {
                      rasterMs: stats(s.map((s) => s.rasterMs)),
                      cullingMs: stats(s.map((s) => s.cullingMs)),
                      spanMs: stats(s.map((s) => s.spanMs)),
                      coarseSpanMs: stats(coarse[mode]),
                      passes: s[0].passes,
                    },
                  ])
              ),
            };
            results.push(result);
            await progress(result);
            dispose();
            state.disposeState();
            dispose = () => {};
            await gpu.device.queue.onSubmittedWorkDone();
          }
    }
    return {
      results,
      errors,
      sceneComplexity,
      sceneLoadWallMs,
      sceneUploadWallMs,
      sceneGpuBytes,
      protocol: {
        warmupMs: 2000,
        samplesPerMode: compareCopy
          ? sceneId === 'reference'
            ? 24
            : 12
          : (sceneId === 'reference' ? 20 : 8) * (geometryModes.length ? 2 : 1),
        buildsPerSample: sceneId === 'reference' && !options.motion ? 8 : 1,
        motion: !!options.motion,
      },
      experiment: compareCopy
        ? 'Interleaved unmasked, fullscreen stencil, and packed depth-reduction stencil copy'
        : geometryModes.length
          ? 'Geometry candidate culling and submission across all view peels'
          : peelLayers.length
            ? 'Batched raster, stencil coverage on/off across all view peels'
            : 'Serial/batched raster',
      note: `Two-second sustained warm-up. ${compareCopy ? 'Depth filtering is enabled in all three modes. The copy variant adds a coverage output to the depth reduction kernel. All share the same atlases and depth/stencil targets.' : geometryModes.length ? 'Each geometry variant uses identical atlases with depth-only attachments.' : 'Control and experimental modes alternate with identical atlas storage and shaders.'} The protocol records builds per sample and measured sample counts. Eight initial samples are discarded. Geometry builds exclude cache and lighting jobs. coarseSpanMs covers the full build including any copies with only two boundary timestamps. Optional inspection is untimed.`,
    };
  } finally {
    dispose();
    setRasterBatchingEnabled(true);
    setPeelStencilEnabled(false);
    setRasterGeometryMode('auto');
    profiler.dispose();
    coarseQueries.destroy();
    coarseResolve.destroy();
    coarseRead.destroy();
    gpu.dispose();
  }
}
