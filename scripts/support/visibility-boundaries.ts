import { createAppState, ShadingModel } from '../../src/store';
import { createRenderer } from '../../src/render';
import { loadReferenceScene, referencePreset } from '../../src/scene/presets';
import type { VisibilityQuery } from '../../src/visibility/types';
import { visibilityScene } from './visibility-scenes';
import type { SceneAsset } from '../../src/scene/gltf';
import { facesBVH } from '../../src/bv';
import { buildInstanceBVH } from '../../src/scene/acceleration';
import { createSceneUploader } from '../../src/scene/upload';

const sub = (a: ArrayLike<number>, b: ArrayLike<number>) => [
  a[0] - b[0],
  a[1] - b[1],
  a[2] - b[2],
];
const dot = (a: number[], b: number[]) =>
  a.reduce((v, x, i) => v + x * b[i], 0);
const cross = (a: number[], b: number[]) => [
  a[1] * b[2] - a[2] * b[1],
  a[2] * b[0] - a[0] * b[2],
  a[0] * b[1] - a[1] * b[0],
];
const unit = (a: number[]) =>
  a.map((v) => v / Math.max(Math.hypot(...a), 1e-30));
function distance(
  a: ArrayLike<number>,
  b: ArrayLike<number>,
  p: ArrayLike<number>,
  q: ArrayLike<number>
) {
  const d = sub(b, a),
    e = sub(q, p),
    w = sub(a, p),
    aa = dot(d, d),
    ee = dot(e, e),
    bb = dot(d, e),
    c = dot(d, w),
    f = dot(e, w);
  let s = 0,
    t = 0;
  const clamp = (x: number) => Math.max(0, Math.min(1, x));
  if (aa < 1e-20 && ee < 1e-20) return Math.hypot(...w);
  if (aa < 1e-20) t = clamp(f / ee);
  else if (ee < 1e-20) s = clamp(-c / aa);
  else {
    const det = aa * ee - bb * bb;
    if (det > 1e-12 * aa * ee) s = clamp((bb * f - c * ee) / det);
    t = (bb * s + f) / ee;
    if (t < 0) {
      t = 0;
      s = clamp(-c / aa);
    } else if (t > 1) {
      t = 1;
      s = clamp((bb - c) / aa);
    }
  }
  return Math.hypot(...w.map((v, i) => v + s * d[i] - t * e[i]));
}
const stats = (a: number[]) => {
  const v = [...a].sort((a, b) => a - b);
  return {
    count: v.length,
    mean: v.reduce((a, b) => a + b, 0) / Math.max(1, v.length),
    median: v.length
      ? (v[Math.floor((v.length - 1) / 2)] + v[Math.floor(v.length / 2)]) / 2
      : null,
    p95: v[Math.min(v.length - 1, Math.floor(v.length * 0.95))] ?? null,
    max: v.at(-1) ?? null,
  };
};

export async function benchmarkVisibilityBoundaries(
  width: number,
  height: number,
  progress: (value: unknown) => Promise<void>,
  profilerFactory?: (device: GPUDevice) => {
    begin(): void;
    end(): Promise<Record<string, { passes: number; gpuMs: number }>>;
    dispose(): void;
  },
  synthetic?: { instances: number; subdivisions: number },
  detailedReferences = true
) {
  const canvas = document.createElement('canvas');
  canvas.style.cssText = `width:${width}px;height:${height}px`;
  document.body.append(canvas);
  const state = createAppState();
  state.setSettings({
    ...structuredClone(referencePreset.settings),
    resolutionScale: 1,
    shadingModel: ShadingModel.Diffuse,
    directionalSamples: false,
    debugVisibility: false,
    debugVisibilityLocal: false,
    rayBudget: { enabled: true, scaling: 'fixed', fixed: 128 },
    gi: { enabled: false, bouncesDepth: 1 },
    reprojection: {
      secondaryViews: true,
      secondaryPlanes: true,
      secondaryDepthResolution: 16,
      pathReprojection: false,
    },
    reconstructionOptions: {
      storeJacobian: false,
      storeHessian: false,
      cacheFill: false,
      uvGradientFill: false,
      emaEnabled: false,
    },
  });
  const renderer = await createRenderer(canvas, state);
  const profiler = profilerFactory?.(renderer.debugGPU!.device);
  const errors: string[] = [];
  renderer.debugGPU!.device.addEventListener('uncapturederror', (e) =>
    errors.push(e.error.message)
  );
  const start = performance.now();
  try {
    const scene: SceneAsset = synthetic
      ? visibilityScene(synthetic.instances, synthetic.subdivisions)
      : await loadReferenceScene();
    const scenePreparationWallMs = performance.now() - start;
    const meshes = [...new Set(scene.models.map((m) => m.source ?? m))];
    const sceneComplexity = {
      name: scene.name,
      instances: scene.models.length,
      uniqueMeshes: meshes.length,
      uniqueTriangles: meshes.reduce((n, m) => n + m.faces.length, 0),
      instancedTriangles: scene.models.reduce((n, m) => n + m.faces.length, 0),
    };
    // Rebuild with the renderer's CPU builders, independently of any baked or
    // loader-created acceleration. Do not substitute scene loading for BVH time.
    const rebuildBvh = () => {
      const started = performance.now();
      let blasNodes = 0;
      for (const mesh of meshes)
        blasNodes += facesBVH([...mesh.faces], mesh.vertices).length;
      const blasMs = performance.now() - started;
      const tlasStart = performance.now();
      const tlasNodes = buildInstanceBVH(scene.models).length;
      return {
        blasMs,
        tlasMs: performance.now() - tlasStart,
        totalMs: performance.now() - started,
        blasNodes,
        tlasNodes,
      };
    };
    const bvhFirst = rebuildBvh();
    const bvhWarm = Array.from({ length: 5 }, rebuildBvh);
    const gpu = renderer.debugGPU!;
    await gpu.device.queue.onSubmittedWorkDone();
    const previousResources = new Set(gpu.resources);
    const uploadStart = performance.now();
    let geometryBvhPackAndUploadWallMs = 0;
    try {
      await createSceneUploader(gpu).loadModelsToBuffers(
        scene.models,
        scene.materials
      );
      await gpu.device.queue.onSubmittedWorkDone();
      geometryBvhPackAndUploadWallMs = performance.now() - uploadStart;
    } finally {
      for (const resource of gpu.resources)
        if (!previousResources.has(resource)) resource.destroy();
    }
    const rendererLoadStart = performance.now();
    await renderer.loadScene(scene);
    const rendererLoadAndPipelinesWallMs =
      performance.now() - rendererLoadStart;
    const camera: [number, number, number] = synthetic
      ? [3, 0, 6]
      : [8.408539, 0, -0.9];
    state.setCamera(camera);
    profiler?.begin();
    await renderer.renderFrame(0);
    const initialFrameStages = profiler ? await profiler.end() : {};
    const initialRasterStages = Object.fromEntries(
      Object.entries(initialFrameStages).filter(([name]) =>
        /^render:(Primary layer |Secondary plane|View \d+ plane |Additional geometry (?:batch|serial) layer )/.test(
          name
        )
      )
    );
    const initialGeometryRaster = {
      gpuMs: profiler
        ? Object.values(initialRasterStages).reduce((ms, s) => ms + s.gpuMs, 0)
        : null,
      stages: initialRasterStages,
    };
    await progress({ phase: 'loaded', ms: performance.now() - start });
    const before = renderer.memoryBytes;
    const profileBuildFrame = async (frame: number) => {
      const renderStart = performance.now();
      profiler?.begin();
      await renderer.renderFrame(frame);
      const renderFrameWallMs = performance.now() - renderStart;
      const stages = profiler ? await profiler.end() : {};
      const select = (predicate: (name: string) => boolean) =>
        Object.fromEntries(
          Object.entries(stages).filter(([name]) => predicate(name))
        );
      const fieldStages = select((name) =>
        /^compute:(vd(Classify|Scatter|BuildBase|Reduce)|vl(Build|Gather))$/.test(
          name
        )
      );
      const rasterStages = select((name) =>
        /^render:(Primary layer |Secondary plane|View \d+ plane |Additional geometry (?:batch|serial) layer )/.test(
          name
        )
      );
      const cullingStages = select((name) =>
        /^compute:.* instance culling$/.test(name)
      );
      const sum = (values: typeof stages) =>
        profiler
          ? Object.values(values).reduce((ms, s) => ms + s.gpuMs, 0)
          : null;
      return {
        renderFrameWallMs,
        fieldWallMs: state.runtime.visibility.buildMs,
        fieldGpuMs: sum(fieldStages),
        fieldStages,
        geometryRasterGpuMs: sum(rasterStages),
        geometryRasterStages: rasterStages,
        geometryCullingGpuMs: sum(cullingStages),
        geometryCullingStages: cullingStages,
      };
    };
    state.setSettings({ debugVisibility: true });
    const coldConstruction = await profileBuildFrame(1);
    const first = { ...state.runtime.visibility };
    if (!first.available) throw Error(first.reason);
    await progress({ phase: 'built', ...first });
    const warmConstruction = [];
    // Rebuild at nearby distinct poses, then return to the original benchmark
    // pose +0.01 so query inputs/layouts remain comparable to previous runs.
    for (const [i, delta] of [0.02, 0.03, 0.04, 0.05, 0.01].entries()) {
      state.setRuntime('position', [camera[0] + delta, camera[1], camera[2]]);
      state.cameraMoved();
      warmConstruction.push(await profileBuildFrame(i + 2));
    }
    const warm = { ...state.runtime.visibility };
    const construction = {
      scenePreparationWallMs,
      rendererLoadAndPipelinesWallMs,
      geometryBvhPackAndUploadWallMs,
      initialGeometryRaster,
      bvh: {
        firstCpu: bvhFirst,
        warmCpu: {
          blasMs: stats(bvhWarm.map((s) => s.blasMs)),
          tlasMs: stats(bvhWarm.map((s) => s.tlasMs)),
          totalMs: stats(bvhWarm.map((s) => s.totalMs)),
        },
        cameraMotion:
          'Reused unchanged; no BVH rebuild/refit for camera-only motion.',
      },
      field: {
        cold: coldConstruction,
        warm: {
          wallMs: stats(warmConstruction.map((s) => s.fieldWallMs)),
          gpuMs: profiler
            ? stats(warmConstruction.map((s) => s.fieldGpuMs!))
            : null,
          geometryRasterGpuMs: profiler
            ? stats(warmConstruction.map((s) => s.geometryRasterGpuMs!))
            : null,
          geometryCullingGpuMs: profiler
            ? stats(warmConstruction.map((s) => s.geometryCullingGpuMs!))
            : null,
          samples: warmConstruction,
        },
      },
    };
    await progress({
      phase: 'construction',
      width,
      height,
      sceneComplexity,
      ...construction,
    });
    const snapshot = await renderer.visibilitySnapshot(),
      edges = snapshot.boundaries;
    const queries: VisibilityQuery[] = [];
    for (let y = 0; y < 12; y++)
      for (let x = 0; x < 20; x++) {
        const u = -5 + (x + 0.5) * 0.85,
          v = -2.2 + ((y + 0.5) * 4.4) / 12;
        queries.push({ a: [u, v, 3], b: [u, v, -5], radius: 0.1 });
      }
    const count = edges.length / 16;
    for (let j = 0; j < Math.min(128, count); j++) {
      const at = Math.floor((j * count) / Math.min(128, count)) * 16,
        a = Array.from(edges.slice(at, at + 3)),
        b = Array.from(edges.slice(at + 4, at + 7)),
        inside = Array.from(edges.slice(at + 8, at + 11));
      const normal = unit(cross(sub(b, a), inside)),
        mid = a.map((v, i) => (v + b[i]) * 0.5 - inside[i] * 0.02);
      queries.push({
        a: mid.map((v, i) => v + normal[i] * 0.5) as [number, number, number],
        b: mid.map((v, i) => v - normal[i] * 0.5) as [number, number, number],
        radius: 0.1,
      });
    }
    // Warm both the field and oracle pipelines before measuring field submission+completion.
    await renderer.queryVisibility(queries, true);
    const queryTimes: number[] = [];
    const fieldGpuTimes: number[] = [],
      referenceGpuTimes: number[] = [];
    let values = await renderer.queryVisibility(queries, true);
    for (let i = 0; i < 5; i++) {
      profiler?.begin();
      values = await renderer.queryVisibility(queries, true);
      queryTimes.push(state.runtime.visibility.queryMs);
      if (profiler) {
        const stages = await profiler.end();
        fieldGpuTimes.push(stages['compute:vdQuery'].gpuMs);
        referenceGpuTimes.push(stages['compute:vdReference'].gpuMs);
      }
    }
    const queryScaling = [];
    if (profiler && !detailedReferences) {
      // Fixed world-space grid across field resolutions. Small deterministic
      // jitter avoids repeatedly dispatching exactly identical rays.
      for (const count of synthetic ? [4096] : [256, 4096, 16384]) {
        const batch = Array.from({ length: count }, (_, i) => {
          const q = queries[i % 240],
            jitter =
              (((Math.imul(i + 1, 1664525) >>> 0) % 1001) / 1000 - 0.5) * 0.01;
          return {
            ...q,
            a: q.a.map((v, k) => v + (k === 0 ? jitter : 0)) as [
              number,
              number,
              number,
            ],
            b: q.b.map((v, k) => v + (k === 0 ? jitter : 0)) as [
              number,
              number,
              number,
            ],
          };
        });
        await renderer.queryVisibility(batch, true);
        const field: number[] = [],
          bvh: number[] = [],
          wall: number[] = [];
        for (let repeat = 0; repeat < 5; repeat++) {
          profiler.begin();
          await renderer.queryVisibility(batch, true);
          const stages = await profiler.end();
          field.push(stages['compute:vdQuery'].gpuMs);
          bvh.push(stages['compute:vdReference'].gpuMs);
          wall.push(state.runtime.visibility.queryMs);
        }
        const item = {
          count,
          fieldGpuMs: stats(field),
          bvhGpuMs: stats(bvh),
          fieldSubmissionMs: stats(wall),
        };
        queryScaling.push(item);
        await progress({
          phase: 'query-scaling',
          width,
          height,
          sceneComplexity,
          ...item,
        });
      }
    }
    const distances: number[] = [];
    for (let i = 0; i < Math.min(32, queries.length); i++) {
      let minimum = Infinity;
      for (let at = 0; at < edges.length; at += 16)
        minimum = Math.min(
          minimum,
          distance(
            queries[i].a,
            queries[i].b,
            edges.subarray(at, at + 3),
            edges.subarray(at + 4, at + 7)
          )
        );
      if (Number.isFinite(minimum) && values[i].boundaryDistance !== null)
        distances.push(Math.abs(minimum - values[i].boundaryDistance!));
    }
    const filteredErrors: number[] = [];
    const gradientErrors: number[] = [];
    const candidates = values
      .map((v, i) =>
        v.gradientA &&
        v.filteredVisibility! > 0.001 &&
        v.filteredVisibility! < 0.999 &&
        Math.hypot(...v.gradientA) > 1e-8
          ? i
          : -1
      )
      .filter((i) => i >= 0)
      .slice(0, 4);
    for (const index of detailedReferences ? candidates : []) {
      const q = queries[index],
        axis = unit(sub(q.b, q.a)),
        t = unit(cross(axis, Math.abs(axis[1]) > 0.9 ? [1, 0, 0] : [0, 1, 0])),
        bitangent = cross(axis, t),
        h = 0.01;
      const samples: VisibilityQuery[] = [];
      // Correlated disk samples for values and all six endpoint finite differences.
      for (let variant = 0; variant < 13; variant++)
        for (let r = 0; r < 32; r++)
          for (let angle = 0; angle < 32; angle++) {
            const rho = q.radius * Math.sqrt((r + 0.5) / 32),
              phi = ((angle + 0.5) * 2 * Math.PI) / 32,
              offset = t.map(
                (v, k) =>
                  rho * (v * Math.cos(phi) + bitangent[k] * Math.sin(phi))
              );
            const a = q.a.map((v, k) => v + offset[k]),
              b = q.b.map((v, k) => v + offset[k]);
            if (variant) {
              const coordinate = Math.floor((variant - 1) / 2),
                sign = variant & 1 ? 1 : -1;
              (coordinate < 3 ? a : b)[coordinate % 3] += h * sign;
            }
            samples.push({
              a: a as [number, number, number],
              b: b as [number, number, number],
              radius: 0,
            });
          }
      const reference = await renderer.queryVisibility(samples, true);
      const means = Array.from(
        { length: 13 },
        (_, v) =>
          reference
            .slice(v * 1024, (v + 1) * 1024)
            .reduce((s, q) => s + q.referenceVisibility!, 0) / 1024
      );
      filteredErrors.push(
        Math.abs(means[0] - values[index].filteredVisibility!)
      );
      for (let k = 0; k < 6; k++) {
        const derivative = (means[k * 2 + 1] - means[k * 2 + 2]) / (2 * h),
          actual = (
            k < 3 ? values[index].gradientA! : values[index].gradientB!
          )[k % 3];
        gradientErrors.push(Math.abs(derivative - actual));
      }
    }
    await renderer.queryVisibility(queries);
    const hierarchyIncrementalBytes = renderer.memoryBytes - before;
    state.setSettings({ debugVisibilityLocal: true });
    const localCold = await profileBuildFrame(8);
    if (!state.runtime.visibility.available)
      throw Error(state.runtime.visibility.reason);
    const localWarm = [];
    for (const [i, delta] of [0.02, 0.03, 0.04, 0.05, 0.01].entries()) {
      state.setRuntime('position', [camera[0] + delta, camera[1], camera[2]]);
      state.cameraMoved();
      localWarm.push(await profileBuildFrame(9 + i));
    }
    const localStructureBytes = state.runtime.visibility.bytes;
    const snapshotStart = performance.now();
    const localSnapshot = await renderer.visibilitySnapshot();
    const localSnapshotReadbackMs = performance.now() - snapshotStart;
    if (!localSnapshot.models) throw Error('Missing direct cell records');
    const modelData = localSnapshot.models,
      modelWords = new Uint32Array(modelData.buffer);
    const pools = {
      mixed: [] as number[],
      surface: [] as number[],
      boundary: [] as number[],
    };
    for (let cell = 0; cell < modelData.length / 32; cell++) {
      const state = modelWords[cell * 32 + 15];
      pools.mixed.push(cell);
      if (state === 1 || state === 2) pools.surface.push(cell);
      if (state === 2) pools.boundary.push(cell);
    }
    const preparationStart = performance.now();
    const batches: {
      kind: string;
      count: number;
      queries: VisibilityQuery[];
      localValues: Awaited<ReturnType<typeof renderer.queryVisibility>>;
      localGpu: number[];
      bvhGpu: number[];
      hierarchyGpu: number[];
      hierarchyErrors: number;
    }[] = [];
    for (const [kind, pool] of Object.entries(pools)) {
      if (!pool.length) continue;
      for (const count of synthetic ? [4096] : [256, 4096, 16384]) {
        const batch = Array.from({ length: count }, (_, i) => {
          const cell = pool[(Math.imul(i + 1, 2654435761) >>> 0) % pool.length],
            at = cell * 32,
            state = modelWords[at + 15];
          const grid = localSnapshot.grids.find(
            (g) => cell >= g.first && cell < g.first + g.width * g.height
          )!;
          const address = {
            plane: grid.plane,
            layer: grid.layer,
            x: (cell - grid.first) % grid.width,
            y: Math.floor((cell - grid.first) / grid.width),
          };
          if (state !== 1 && state !== 2)
            return { ...queries[i % 240], cell: address };
          const normal = Array.from(modelData.subarray(at + 16, at + 19));
          const radius = Math.max(1e-5, modelData[at + 23] * 0.3);
          let center = Array.from(modelData.subarray(at + 20, at + 23));
          if (state === 2) {
            const a = Array.from(modelData.subarray(at, at + 3)),
              edge = Array.from(
                modelData.subarray(at + 4, at + 7),
                (v, k) => v - a[k]
              );
            const length2 = dot(edge, edge);
            const t = Math.max(
              0.05,
              Math.min(
                0.95,
                dot(sub(center, a), edge) / Math.max(length2, 1e-20)
              )
            );
            center = center.map(
              (_, k) =>
                a[k] +
                edge[k] * t +
                modelData[at + 8 + k] * radius * (i % 2 ? -0.25 : 0.25)
            );
          }
          return {
            a: center.map((v, k) => v + normal[k] * 0.5) as [
              number,
              number,
              number,
            ],
            b: center.map((v, k) => v - normal[k] * 0.5) as [
              number,
              number,
              number,
            ],
            radius,
            cell: address,
          };
        });
        batches.push({
          kind,
          count,
          queries: batch,
          localValues: [],
          localGpu: [],
          bvhGpu: [],
          hierarchyGpu: [],
          hierarchyErrors: 0,
        });
      }
    }
    const addressPreparationWallMs = performance.now() - preparationStart;
    for (const batch of batches) {
      await renderer.queryVisibility(batch.queries, true);
      for (let i = 0; i < 5; i++) {
        profiler?.begin();
        batch.localValues = await renderer.queryVisibility(batch.queries, true);
        if (profiler) {
          const stages = await profiler.end();
          batch.localGpu.push(stages['compute:vlQuery'].gpuMs);
          batch.bvhGpu.push(stages['compute:vdReference'].gpuMs);
        }
      }
    }
    state.setSettings({ debugVisibilityLocal: false });
    await renderer.renderFrame(14);
    for (const batch of batches) {
      await renderer.queryVisibility(batch.queries);
      for (let i = 0; i < 5; i++) {
        profiler?.begin();
        const legacy = await renderer.queryVisibility(batch.queries);
        if (profiler) {
          const stages = await profiler.end();
          batch.hierarchyGpu.push(stages['compute:vdQuery'].gpuMs);
        }
        batch.hierarchyErrors = legacy.filter(
          (v, j) => v.visibility !== batch.localValues[j].referenceVisibility
        ).length;
      }
    }
    const localComparison = {
      addressSource:
        'Addresses sampled from direct records; candidate discovery is not included in local query time. Same A/B rays are used for all three kernels.',
      constructionSource:
        'G-buffer rasterization with primitive-local quad exchange',
      rasterTimingNote:
        'Local model build is included in G-buffer raster passes. Post-raster field GPU time is zero; compare fused raster time with baseline raster time.',
      recordBytes: 64,
      scratchRecordBytes: 0,
      structureBytes: localStructureBytes,
      localSnapshotReadbackMs,
      addressPreparationWallMs,
      cellPopulation: Object.fromEntries(
        Object.entries(pools).map(([k, v]) => [k, v.length])
      ),
      construction: {
        cold: localCold,
        warm: {
          fusedGeometryRasterGpuMs: stats(
            localWarm.map((s) => s.geometryRasterGpuMs!)
          ),
          fusedRasterAndCullingGpuMs: stats(
            localWarm.map(
              (s) => s.geometryRasterGpuMs! + s.geometryCullingGpuMs!
            )
          ),
          renderFrameWallMs: stats(localWarm.map((s) => s.renderFrameWallMs)),
          wallMs: stats(localWarm.map((s) => s.fieldWallMs)),
          gpuMs: stats(localWarm.map((s) => s.fieldGpuMs!)),
          samples: localWarm,
        },
      },
      batches: batches.map((b) => ({
        kind: b.kind,
        count: b.count,
        localGpuMs: stats(b.localGpu),
        hierarchyGpuMs: stats(b.hierarchyGpu),
        bvhGpuMs: stats(b.bvhGpu),
        unknown: b.localValues.filter((v) => (v.flags & 128) !== 0).length,
        filteredAvailable: b.localValues.filter(
          (v) => v.filteredVisibility !== null
        ).length,
        falseVisible: b.localValues.filter(
          (v) => v.visibility === 1 && v.referenceVisibility === 0
        ).length,
        falseOccluded: b.localValues.filter(
          (v) => v.visibility === 0 && v.referenceVisibility === 1
        ).length,
        hierarchyDisagreements: b.hierarchyErrors,
      })),
    };
    await progress({
      phase: 'local-comparison',
      width,
      height,
      sceneComplexity,
      ...localComparison,
    });
    await renderer.queryVisibility(queries);
    await renderer.renderFrame(15, true);
    if (errors.length) throw Error(errors.join('\n'));
    const result = {
      width,
      height,
      sceneComplexity,
      adapter: gpu.info,
      geometryOnlyPreview: true,
      configuration: {
        secondaryDepth: 16,
        lightingJobs: 128,
        lightingBounces: 1,
      },
      construction,
      localComparison,
      firstBuild: first,
      warmBuild: warm,
      incrementalBytes: hierarchyIncrementalBytes,
      queries: queries.length,
      fieldSubmissionAndCompletionMs: stats(queryTimes),
      fieldGpuMs: profiler ? stats(fieldGpuTimes) : null,
      referenceGpuMs: profiler ? stats(referenceGpuTimes) : null,
      binaryDisagreements: values.filter(
        (v) => v.visibility !== v.referenceVisibility
      ).length,
      falseVisible: values.filter(
        (v) => v.visibility === 1 && v.referenceVisibility === 0
      ).length,
      falseOccluded: values.filter(
        (v) => v.visibility === 0 && v.referenceVisibility === 1
      ).length,
      queryScaling,
      filteredValid: values.filter((v) => v.filteredVisibility !== null).length,
      ambiguous: values.filter((v) => (v.flags & 16) !== 0).length,
      incomplete: values.filter((v) => (v.flags & 1) !== 0).length,
      nearestStoredBoundaryError: stats(distances),
      filteredVisibilityAbsoluteError: stats(filteredErrors),
      endpointGradientAbsoluteError: stats(gradientErrors),
      queryResults: queries.map((query, i) => ({ query, result: values[i] })),
      note: 'Field timing excludes pipeline compilation, result readback, and separately dispatched BVH oracle. Gradient references use common 1024-ray disk samples and a 0.01 world-unit finite difference. Incomplete coverage is explicit for every query; these measurements do not certify visibility.',
      errors,
    };
    return result;
  } finally {
    profiler?.dispose();
    await renderer.dispose();
    state.disposeState();
    canvas.remove();
  }
}
