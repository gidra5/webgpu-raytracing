import { mat4, vec3 } from 'gl-matrix';
import { createGPU, type GPUContext } from '../src/gpu';
import { createSceneUploader } from '../src/scene/upload';
import { uploadTextures } from '../src/scene/textures';
import { loadReferenceScene, referenceCameras } from '../src/scene/presets';
import { defaultSettings, MeshLightSampling } from '../src/store';
import type { SceneAsset } from '../src/scene/gltf';
import { wall } from '../tests/support/secondaryScene';
import structs from '../src/shaders/structs';
import rng from '../src/shaders/rng';
import intervals from '../src/shaders/intervals';
import face from '../src/shaders/face';
import rayIntersect from '../src/shaders/rayIntersect';
import bvh from '../src/shaders/bvh';
import { materialModule } from '../src/shaders/materials';
import lighting from '../src/shaders/lighting';
import raygen from '../src/shaders/raygen';
import tonemapping from '../src/shaders/tonemapping';
import utils from '../src/shaders/utils';

export const visibilityCases = [
  'near-clear',
  'near-half-shadow',
  'near-shadow',
  'distant-clear',
  'foliage',
  'reference-room',
];

async function fixture(name: string): Promise<SceneAsset> {
  if (name === 'reference-room') return loadReferenceScene();
  const distance = name === 'distant-clear' ? 4 : 1,
    extent = name === 'distant-clear' ? 0.5 : 4;
  const emitter = wall([
    [-extent, -extent, distance],
    [-extent, extent, distance],
    [extent, extent, distance],
    [extent, -extent, distance],
  ]);
  const models = [emitter];
  if (name === 'near-shadow' || name === 'near-half-shadow') {
    const x = name === 'near-shadow' ? -4 : 0;
    const blocker = wall([
      [x, -4, 0.5],
      [4, -4, 0.5],
      [4, 4, 0.5],
      [x, 4, 0.5],
    ]);
    blocker.faces.forEach((f) => (f.materialIdx = 0));
    models.push(blocker);
  }
  if (name === 'foliage') {
    // Geometric leaves rather than alpha textures: isolate traversal cost.
    for (let y = -16; y < 16; y++)
      for (let x = -16; x < 16; x++) {
        const u = x * 0.125,
          v = y * 0.125,
          r = 0.022;
        const leaf = wall([
          [u - r, v - r, 0.5],
          [u + r, v - r, 0.5],
          [u + r, v + r, 0.5],
          [u - r, v + r, 0.5],
        ]);
        leaf.faces.forEach((f) => (f.materialIdx = 0));
        models.push(leaf);
      }
  }
  return {
    name,
    models,
    materials: [
      {
        name: 'Opaque',
        color: vec3.create(),
        emission: vec3.create(),
        doubleSided: true,
      },
      {
        name: 'Emitter',
        color: vec3.create(),
        emission: vec3.fromValues(6, 6, 6),
      },
    ],
  };
}

function statistics(values: Float32Array, points: number) {
  const sums = new Float64Array(points),
    squares = new Float64Array(points);
  let queries = 0,
    checks = 0,
    blocked = 0,
    closest = 0,
    negative = 0,
    clipped = 0;
  const count = values.length / 8,
    n = count / points;
  for (let i = 0; i < count; i++) {
    const at = i * 8,
      value = values[at],
      p = i % points;
    if (!Number.isFinite(value)) throw Error('Non-finite visibility estimate');
    sums[p] += value / n;
    squares[p] += (value * value) / n;
    queries += values[at + 2];
    checks += values[at + 3];
    blocked += values[at + 4];
    closest += values[at + 5];
    negative += Number(value < 0);
    clipped += Math.max(0, value) / count;
  }
  const mean = sums.reduce((a, b) => a + b, 0) / points;
  const variance =
    squares.reduce((a, b, p) => a + Math.max(0, b - sums[p] ** 2), 0) / points;
  return {
    mean,
    variance,
    meanStandardError: Math.sqrt(variance / count),
    clippedMean: clipped,
    negativeFraction: negative / count,
    shadowQueriesPerSample: queries / count,
    shadowChecksPerSample: checks / count,
    blockedCheckFraction: blocked / Math.max(1, checks),
    closestPerSample: closest / count,
  };
}

/** Isolated direct-light workbench: actual uploader, materials, samplers and BVH.
 * The visibility wrapper returns the unoccluded estimate and applies its signed
 * correction after that single mesh-light estimate. This is NOT an app mode. */
export async function benchmarkVisibility(options: {
  samples: number;
  repetitions: number;
  rounds?: number;
  cases: string[];
  progress?: (value: unknown) => void;
}) {
  if (
    !Number.isInteger(options.samples) ||
    options.samples < 256 ||
    options.samples % 256
  )
    throw Error('Samples must be a positive multiple of 256.');
  if (
    !Number.isInteger(options.repetitions) ||
    options.repetitions < 1 ||
    options.repetitions > 128
  )
    throw Error('Repetitions must be an integer in [1,128].');
  if (
    !Number.isInteger(options.rounds ?? 1) ||
    (options.rounds ?? 1) < 1 ||
    (options.rounds ?? 1) > 10
  )
    throw Error('Rounds must be an integer in [1,10].');
  if (options.cases.some((name) => !visibilityCases.includes(name)))
    throw Error('Unknown visibility case.');
  const gpu = await createGPU(
    document.createElement('canvas').getContext('webgpu')!
  );
  const device = gpu.device;
  const errors: string[] = [];
  const onError = (event: GPUUncapturedErrorEvent) =>
    errors.push(event.error.message);
  device.addEventListener('uncapturederror', onError);
  if (!device.features.has('timestamp-query')) {
    gpu.dispose();
    throw Error('GPU timestamp queries are required for this experiment.');
  }
  const results: unknown[] = [];
  try {
    for (const name of options.cases) {
      const scene = await fixture(name),
        uploader = createSceneUploader(gpu);
      const geometry = await uploader.loadModelsToBuffers(
        scene.models,
        scene.materials
      );
      const materials = await uploader.loadMaterialsToBuffers(scene.materials),
        textures = await uploadTextures(gpu);
      const sampler = device.createSampler();
      const samples = options.samples,
        points = 256,
        bytes = samples * 32;
      if (samples % points || samples % 64)
        throw Error('Samples must be a multiple of 256');
      const output = gpu.createStorageBuffer(
        bytes,
        'Visibility observations',
        GPUBufferUsage.COPY_SRC
      );
      const params = device.createBuffer({
        size: 16,
        usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
      });
      const readback = device.createBuffer({
        size: bytes,
        usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
      });
      const repetitions = options.repetitions;
      const queries = device.createQuerySet({
        type: 'timestamp',
        count: 2 * repetitions,
      });
      const resolved = device.createBuffer({
        size: 16 * repetitions,
        usage: GPUBufferUsage.QUERY_RESOLVE | GPUBufferUsage.COPY_SRC,
      });
      const times = device.createBuffer({
        size: 16 * repetitions,
        usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
      });
      const settings = { ...defaultSettings };
      const camera = mat4.fromTranslation(
        mat4.create(),
        referenceCameras[0].position as vec3
      );
      const pipelines = new Map<
        string,
        Awaited<ReturnType<GPUContext['computePipelineAsync']>>
      >();
      const compile = async (method: MeshLightSampling, roulette: boolean) => {
        const key = `${method}:${roulette}`;
        if (pipelines.has(key)) return pipelines.get(key)!;
        const result = await gpu.computePipelineAsync({
          shader: (x) => `
          ${structs}
          ${x.bindVarBuffer('read-only-storage', 'faces:array<Face>', geometry.facesBuffer)}
          ${x.bindVarBuffer('read-only-storage', 'normals:array<vec3f>', geometry.normalsBuffer)}
          ${x.bindVarBuffer('read-only-storage', 'uvs:array<vec2f>', geometry.uvsBuffer)}
          ${x.bindVarBuffer('read-only-storage', 'materials:array<Material>', materials.materialsBuffer)}
          ${x.bindVarBuffer('read-only-storage', 'models:array<Model>', geometry.modelsBuffer)}
          ${x.bindVarBuffer('read-only-storage', 'bvh:array<BoundingVolume>', geometry.bvhBuffer)}
          ${x.bindVarBuffer('read-only-storage', 'bvhFaces:array<u32>', geometry.bvhFacesBuffer)}
          ${x.bindVarBuffer('storage', 'observations:array<vec4f>', output)}
          ${x.bindVarBuffer('uniform', 'parameters:vec4u', params)}
          ${x.bindTexture('materialTextures', 'float', textures.textures[0], true)}
          ${x.bindSampler('materialSampler', 'filtering', sampler)}
          const viewport=vec2u(16);const viewportf=vec2f(viewport);const jitter=vec2f(0);
          ${rng}
          ${utils}
          ${intervals}
          ${face(settings)}
          ${rayIntersect}
          ${bvh(geometry.tlasOffset, geometry.meshStackDepth, geometry.instanceStackDepth).replace('return traceScene(ray,interval,false,2u);', 'closestChecks++;return traceScene(ray,interval,false,2u);')}
          ${tonemapping}
          ${materialModule(1, false)}
          ${raygen(settings)}
          var<private> correction:f32;var<private> shadowQueries:u32;var<private> shadowChecks:u32;
          var<private> blockedChecks:u32;var<private> closestChecks:u32;var<private> rouletteState:u32;
          fn rouletteRandom()->f32 {
            rouletteState=rouletteState*747796405u+2891336453u;
            var word=((rouletteState>>((rouletteState>>28u)+4u))^rouletteState)*277803737u;
            word=(word>>22u)^word;return f32(word>>8u)/16777216.;
          }
          fn sceneAnyHit(ray:Ray,distance:f32)->bool {
            shadowQueries++;
            ${roulette ? `let p=bitcast<f32>(parameters.y);if rouletteRandom()>=p{return false;}` : ''}
            shadowChecks++;let blocked=rayIntersectBVHAnyHit(ray,distance);blockedChecks+=u32(blocked);
            ${roulette ? 'correction=1.-f32(blocked)/p;return false;' : 'return blocked;'}
          }
          ${lighting(scene.materials.length, 0, geometry.emitterOffset, geometry.emitterCount, false, method)}
          @compute @workgroup_size(64) fn main(@builtin(global_invocation_id) id:vec3u) {
            let i=id.x;if i>=parameters.z{return;}
            rng_state=parameters.x^(i*0x9e3779b9u);rouletteState=parameters.x^(i*0x85ebca6bu)^0x7f4a7c15u;
            correction=1.;shadowQueries=0u;shadowChecks=0u;blockedChecks=0u;closestChecks=0u;
            let pixel=vec2u(i%16u,(i/16u)%16u);
            var s=Surface(vec3f(1),vec3f(0),vec3f(0,0,1),-1.,1.);
            var point=vec3f((vec2f(pixel)+.5)/16.-.5,0.00001);var view=vec3f(0,0,1);var valid=true;
            ${
              name === 'reference-room'
                ? `
              let ray=cameraRay(vec2f(pixel)+.5,mat4x4f(${Array.from(camera).join(',')}));
              let hit=rayIntersectBVH(ray,Interval(.00001,f32max));valid=hit.hit;
              if valid{s=surfaceAt(hit,ray);s.metallic=-1.;point=offsetRay(ray.pos+ray.dir*hit.barycentric.x,worldNormalForGeometry(Geometry(vec3f(0),0.,hit.faceIdx,hit.objectIdx)));view=-ray.dir;}
            `
                : ''
            }
            var value=vec3f(0);if valid{value=directRadiance(s,point,view);}
            let luminance=dot(value,vec3f(.2126,.7152,.0722));
            observations[2u*i]=vec4f(luminance*correction,luminance,f32(shadowQueries),f32(shadowChecks));
            observations[2u*i+1u]=vec4f(f32(blockedChecks),f32(closestChecks),0,0);
          }`,
        });
        pipelines.set(key, result);
        return result;
      };
      const run = async (
        method: MeshLightSampling,
        p: number,
        round: number
      ) => {
        const pipeline = await compile(method, p < 1);
        device.queue.writeBuffer(
          params,
          0,
          new Uint32Array([
            12345,
            new Uint32Array(new Float32Array([p]).buffer)[0],
            samples,
            0,
          ])
        );
        const encode = (encoder: GPUCommandEncoder, timestamp?: number) => {
          const pass = encoder.beginComputePass(
            timestamp === undefined
              ? {}
              : {
                  timestampWrites: {
                    querySet: queries,
                    beginningOfPassWriteIndex: 2 * timestamp,
                    endOfPassWriteIndex: 2 * timestamp + 1,
                  },
                }
          );
          pass.setPipeline(pipeline.pipeline);
          pipeline.bindGroups.forEach((group, i) =>
            pass.setBindGroup(i, group)
          );
          pass.dispatchWorkgroups(samples / 64);
          pass.end();
        };
        // These small kernels otherwise measure idle/boost clock transitions.
        // Sustain work before each variant, including after shader compilation.
        const warmStart = performance.now();
        do {
          const warm = device.createCommandEncoder();
          for (let j = 0; j < 32; j++) encode(warm);
          device.queue.submit([warm.finish()]);
          await device.queue.onSubmittedWorkDone();
        } while (performance.now() - warmStart < 120);
        const start = performance.now(),
          e = device.createCommandEncoder();
        for (let j = 0; j < repetitions; j++) encode(e, j);
        e.resolveQuerySet(queries, 0, 2 * repetitions, resolved, 0);
        e.copyBufferToBuffer(resolved, 0, times, 0, 16 * repetitions);
        e.copyBufferToBuffer(output, 0, readback, 0, bytes);
        device.queue.submit([e.finish()]);
        await times.mapAsync(GPUMapMode.READ);
        const wallMs = (performance.now() - start) / repetitions;
        const ticks = new BigUint64Array(times.getMappedRange()),
          durations = Array.from(
            { length: repetitions },
            (_, j) => Number(ticks[2 * j + 1] - ticks[2 * j]) / 1e6
          );
        times.unmap();
        await readback.mapAsync(GPUMapMode.READ);
        const stats = statistics(
          new Float32Array(readback.getMappedRange()),
          points
        );
        readback.unmap();
        if (errors.length) throw Error(errors.join('\n'));
        durations.sort((a, b) => a - b);
        const gpuMs = durations[Math.floor(durations.length / 2)];
        const result = {
          name,
          round,
          method: method === MeshLightSampling.Area ? 'area' : 'mixture',
          p,
          samples,
          gpuMs,
          gpuRangeMs: [durations[0], durations.at(-1)],
          wallMs,
          ...stats,
        };
        options.progress?.(result);
        return result;
      };
      // Reverse order on alternate rounds to expose warm-clock/ordering effects.
      for (let round = 0; round < (options.rounds ?? 1); round++) {
        const probabilities = [1, 0.5, 0.25, 0.125],
          methods = [MeshLightSampling.Area, MeshLightSampling.AreaBRDFMixture];
        if (round % 2) {
          probabilities.reverse();
          methods.reverse();
        }
        for (const p of probabilities)
          for (const method of methods)
            results.push(await run(method, p, round));
      }
      for (const buffer of [params, readback, output, resolved, times])
        buffer.destroy();
      queries.destroy();
      for (const buffer of [
        geometry.facesBuffer,
        geometry.normalsBuffer,
        geometry.uvsBuffer,
        geometry.modelsBuffer,
        geometry.bvhBuffer,
        geometry.bvhFacesBuffer,
        materials.materialsBuffer,
      ])
        buffer.destroy();
      textures.textures.forEach((texture) => texture.destroy());
    }
    return { gpu: gpu.info, results };
  } finally {
    device.removeEventListener('uncapturederror', onError);
    gpu.dispose();
  }
}
