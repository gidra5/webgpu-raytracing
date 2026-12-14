import { createRoot } from 'solid-js';
import { vec3, quat } from 'gl-matrix';
import { createGPU } from '../../src/gpu';
import { createSceneUploader } from '../../src/scene/upload';
import { uploadTextures } from '../../src/scene/textures';
import {
  loadCatalogScene,
  settingsForScene,
  sceneCamera,
} from '../../src/scene/catalog';
import { createAppState, ShadingModel } from '../../src/store';
import { createStackRaster } from '../../src/geometryRaster';
import { createGeometryMaps } from '../../src/geometryMaps';
import { createAdditionalViewMaps } from '../../src/additionalViewMaps';
import {
  rescueViewLayout,
  cacheLayerResolutionScale,
} from '../../src/cacheViews';
import { createGpuPassProfiler } from './gpu-pass-profiler.mjs';

async function exportPositions(models) {
  const data = new Float32Array(9 * 131072),
    point = vec3.create();
  let cursor = 0,
    triangles = 0;
  async function flush() {
    const res = await fetch('/dirt-mesh', {
      method: 'POST',
      body: data.subarray(0, cursor),
    });
    if (!res.ok) throw Error('Mesh export failed');
    cursor = 0;
  }
  for (const model of models) {
    const mesh = model.source ?? model;
    for (const face of mesh.faces) {
      for (const vertex of face.points) {
        const p = mesh.vertices[vertex.position];
        data.set(
          model.matrix ? vec3.transformMat4(point, p, model.matrix) : p,
          cursor
        );
        cursor += 3;
      }
      triangles++;
      if (cursor === data.length) await flush();
    }
  }
  if (cursor) await flush();
  return triangles;
}

export async function run(sceneId, textured, exportMesh) {
  const gpu = await createGPU(new OffscreenCanvas(2, 2).getContext('webgpu'));
  const { device } = gpu,
    profiler = createGpuPassProfiler(device),
    errors = [];
  device.addEventListener('uncapturederror', (e) => {
    errors.push(e.error.message);
    console.error(e.error.message);
  });
  try {
    const source = await loadCatalogScene(
      sceneId,
      'full',
      console.log,
      undefined,
      device.features.has('texture-compression-bc')
    );
    const camera = sceneCamera(source);
    // The matched runs keep every triangle. Check the normal cutout path separately.
    const materials = textured
      ? source.materials
      : source.materials.map((m) => ({ ...m, alphaCutoff: -1 }));
    const triangles = exportMesh
      ? await exportPositions(source.models)
      : source.models.reduce((n, m) => n + (m.source ?? m).faces.length, 0);
    console.log('Triangles', triangles);
    const uploader = createSceneUploader(gpu);
    const geometry = await uploader.loadModelsToBuffers(
      source.models,
      materials,
      true
    );
    const textures = textured
      ? await uploadTextures(
          gpu,
          source.textures,
          console.log,
          undefined,
          materials
        )
      : undefined;
    const scene = {
      ...geometry,
      ...(await uploader.loadMaterialsToBuffers(
        materials,
        source.lights,
        textures?.addresses
      )),
      materialTextures: textures?.rasterTextures ?? [],
      scaledStack: true,
    };
    const inverse = device.createBuffer({
      size: 64,
      usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
    });
    const width = 2560,
      height = 1440,
      poses = [],
      runs = [];
    let views;
    for (const planes of [false, true]) {
      let dispose;
      const inspection = { counters: [], inspections: new WeakSet() };
      const { state, maps } = createRoot((d) => {
        dispose = d;
        const state = createAppState();
        state.setRuntime('view', [width, height]);
        state.setSettings({
          ...settingsForScene(source, sceneId),
          shadingModel: ShadingModel.Diffuse,
          gi: { enabled: false },
          rayBudget: { enabled: true },
          debugVisibility: false,
          gBuffer: { layers: 8 },
          reprojection: {
            enabled: true,
            secondaryViews: true,
            secondaryPlanes: planes,
            secondaryDepthResolution: 128,
            layerResolutionScale: 0.75,
          },
        });
        state.setCamera(camera.position, camera.orientation);
        const raster = createStackRaster('Stack', inspection);
        const maps = [
          createGeometryMaps(
            gpu,
            state,
            scene,
            inverse,
            () => planes,
            undefined,
            raster
          ),
          createAdditionalViewMaps(
            gpu,
            state,
            scene,
            inverse,
            undefined,
            raster
          ),
        ];
        return { state, maps };
      });
      const s = state.store;
      if (cacheLayerResolutionScale(s) !== 0.75)
        throw Error('Unexpected Stack scale');
      const layout = rescueViewLayout(s, width, height);
      views = layout.cache.views.map((v) => ({
        width: v.axes.u,
        height: v.axes.v,
        u: v.halfU,
        v: v.halfV,
        near: s.camera.near * v.scale,
        far: s.camera.far * v.scale,
      }));
      const samples = [],
        validation = [];
      for (let sweep = 0; sweep < 7; sweep++) {
        for (let step = 0; step <= 8; step++) {
          const t = step / 8,
            rotation = quat.clone(camera.orientation ?? [0, 0, 0, 1]);
          if (!step) state.setRuntime('historyRevision', (v) => v + 1);
          state.setRuntime(
            'orientation',
            quat.rotateY(rotation, rotation, 0.04 * t)
          );
          state.setRuntime(
            'position',
            vec3.add(vec3.create(), camera.position, [0.2 * t, 0, 0])
          );
          const view = state.viewInvMatrix();
          if (!planes && !sweep) poses.push(Array.from(view));
          device.queue.writeBuffer(inverse, 0, view);
          const inspect = sweep === 6,
            e = device.createCommandEncoder();
          if (inspect) inspection.inspections.add(e);
          else profiler.begin();
          for (const map of maps)
            if (!map.encode(e)) throw Error('Skipped geometry pass');
          const read =
            inspect &&
            device.createBuffer({
              size: inspection.counters.length * 16,
              usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST,
            });
          if (inspect)
            inspection.counters.forEach((c, i) =>
              e.copyBufferToBuffer(c, 0, read, i * 16, 16)
            );
          device.queue.submit([e.finish()]);
          if (inspect) {
            await read.mapAsync(GPUMapMode.READ);
            const data = new Uint32Array(read.getMappedRange());
            if (!data.length || !data[0]) throw Error('Empty stack: ' + data);
            const truncated = data
              .filter((_, i) => i % 4 === 3)
              .reduce((a, b) => a + b, 0);
            if (truncated) console.warn('Truncated stacks', step, truncated);
            validation.push({ step, truncated, counters: Array.from(data) });
            read.unmap();
            read.destroy();
          } else {
            const passes = await profiler.end();
            if (sweep >= 3 && step)
              samples.push({ step, ms: profiler.spanGpuMs, passes });
          }
          if (errors.length) throw Error(errors.join('\n'));
        }
      }
      const projections = layout.planes.length + 1;
      const times = samples.map((x) => x.ms).sort((a, b) => a - b);
      const mid = times.length / 2;
      console.log(
        projections,
        'projections',
        (times[mid - 1] + times[mid]) / 2,
        'ms'
      );
      runs.push({ projections, samples, validation });
      dispose();
      state.disposeState();
    }
    return {
      sceneId,
      triangles,
      views,
      poses,
      runs,
      textured,
      ordered: !!scene.rasterOrder,
    };
  } finally {
    profiler.dispose();
    gpu.dispose();
  }
}
