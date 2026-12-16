import { it, expect } from 'vitest';
import { vec3 } from 'gl-matrix';
import { createRenderer } from '../src/render';
import { createTestState } from './support/appState';
import { wall } from './support/secondaryScene';
import { createGPU } from '../src/gpu';
import {
  defaultReconstructionOptions as defaults,
  ReconstructionFilter,
} from '../src/store';
import {
  reconstructionOutputIndex,
  reconstructionSteps,
} from '../src/shaders/reconstruction';
import { domainEdgeShader, poissonShader } from '../src/shaders/gradientDomain';
import { PATCH_WORDS, patchLayout } from '../src/gaussian';

it('toggles gradient reconstruction on a live Gaussian cache without resetting samples', async () => {
  const canvas = document.createElement('canvas');
  canvas.style.cssText = 'width:16px;height:12px';
  document.body.append(canvas);
  const state = createTestState();
  state.setSettings({
    randomSeed: 42,
    gi: { enabled: false, bouncesDepth: 1 },
    camera: { jitterStrength: 0, far: 20 },
    gBuffer: { layers: 2, samples: 1 },
    reprojection: {
      secondaryPlanes: true,
      secondaryViews: false,
      secondaryDepthResolution: 4,
    },
    rayBudget: { enabled: true, scaling: 'per-pixel', perPixel: 1 },
  });
  const renderer = await createRenderer(canvas, state);
  const gpu = renderer.debugGPU!;
  const errors: string[] = [];
  gpu.device.addEventListener('uncapturederror', (e) =>
    errors.push(e.error.message)
  );
  try {
    const model = wall([
      [-4, -4, -2],
      [4, -4, -2],
      [4, 4, -2],
      [-4, 4, -2],
    ]);
    model.normals = [vec3.fromValues(0, 0, 1)];
    for (const f of model.faces) f.materialIdx = 0;
    await renderer.loadScene({
      name: 'Patch field',
      models: [model],
      materials: [
        {
          name: 'Emitter',
          color: vec3.create(),
          emission: vec3.fromValues(0.2, 0.3, 0.4),
        },
      ],
    });
    await renderer.renderFrame(0);
    await gpu.device.queue.onSubmittedWorkDone();
    const resource = (name: string) =>
      [...gpu.resources].find((r) => r.label === name);
    const history = state.runtime.historyRevision;
    const original = resource('Stable cache point pool');
    expect(original).toBeDefined();
    state.setSettings({ reconstruction: ReconstructionFilter.GradientDomain });
    await renderer.renderFrame(1);
    await gpu.device.queue.onSubmittedWorkDone();
    expect(errors).toEqual([]);
    expect(state.runtime.historyRevision).toBe(history);
    expect(resource('Stable cache point pool')).toBe(original);
    const edges = new Uint32Array(
      await renderer.readBuffer('Reconstruction gradient field')
    );
    expect(edges.some((v) => v !== 0)).toBe(true);
    expect(resource('Reconstruction history 0')).toBeUndefined();
    state.setSettings({
      reconstructionOptions: {
        emaEnabled: true,
        fillHoles: true,
        poissonIterations: 3,
      },
    });
    await renderer.renderFrame(2);
    await gpu.device.queue.onSubmittedWorkDone();
    expect(errors).toEqual([]);
    expect(resource('Reconstruction history 0')).toBeDefined();
    state.setSettings({
      reconstructionOptions: { emaEnabled: false, fillHoles: false },
    });
    state.setSettings({ reconstruction: ReconstructionFilter.None });
    expect(resource('Reconstruction gradient field')).toBeUndefined();
    expect(state.runtime.error).toBe('');
  } finally {
    await renderer.dispose();
    state.disposeState();
    canvas.remove();
  }
}, 180000);

it('routes odd and even Poisson iterations through EMA and hole filling', () => {
  const filter = ReconstructionFilter.GradientDomain;
  const opts = { ...defaults, poissonIterations: 3 };
  expect(reconstructionSteps(filter, opts)).toEqual([1, 1, 1]);
  expect(reconstructionOutputIndex(filter, opts)).toBe(1);
  expect(reconstructionOutputIndex(filter, { ...opts, emaEnabled: true })).toBe(
    0
  );
  expect(
    reconstructionOutputIndex(filter, {
      ...opts,
      poissonIterations: 4,
      fillHoles: true,
      holeIterations: 3,
    })
  ).toBe(1);
});

it('integrates signed Gaussian differences, suppresses noise and isolates silhouettes and holes', async () => {
  const gpu = await createGPU(new OffscreenCanvas(1, 1).getContext('webgpu')!);
  const { device } = gpu;
  const pixels = [1.1, 0.9, 2, 2, 1, 1, 0, 3];
  const width = pixels.length;
  const image = new Float32Array(
    pixels.flatMap((v, i) => [v, v, v, i === 6 ? 0 : 1])
  );
  const textures = [0, 1, 2].map(() =>
    gpu.createTexture(
      { width, height: 1, data: image },
      { usage: GPUTextureUsage.STORAGE_BINDING | GPUTextureUsage.COPY_SRC }
    )
  );
  const field = gpu.createStorageBuffer(
    width * 16,
    'Test edges',
    GPUBufferUsage.COPY_SRC
  );
  const read = device.createBuffer({
    size: 512,
    usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
  });
  const f = patchLayout(PATCH_WORDS);
  try {
    const fit = gpu.computePipeline({
      shader: (x) => `
 ${x.bindStorageTexture('rawImage', 'read-only', textures[0], true)}
 ${x.bindVarBuffer('storage', 'domainField:array<vec4u>', field)}
 struct HistorySample{position:vec3f,birth:u32,objectIdx:u32,faceIdx:u32,frontFace:u32}
 struct Face{e1:vec3f,e2:vec3f}
 struct Model{inverseWorld:mat4x4f}
 struct Pool{capacity:u32}
 const viewport=vec2u(8,1);const MISS_OBJECT=0xffffffffu;
 const viewMatrix=mat4x4f(vec4f(1,0,0,0),vec4f(0,1,0,0),vec4f(0,0,1,0),vec4f(0,0,0,1));
 const models=array<Model,4>(Model(viewMatrix),Model(viewMatrix),Model(viewMatrix),Model(viewMatrix));
 const faces=array<Face,1>(Face(vec3f(1,0,0),vec3f(0,1,0)));
 const pointPool=Pool(2u);
 const presentedCacheWords=array<u32,8>(2u,2u,0u,0u,1u,1u,2u,2u);
 fn pointPoolRecordWord(p:u32,k:u32)->u32{
   if p==1u&&k==${f.temporal + 9}u{return bitcast<u32>(10800.);}
   if k==${f.mass}u||k==${f.mass2}u{return bitcast<u32>(16.);}
   if k>=${f.gain}u&&k<${f.gain + 3}u{return bitcast<u32>(1.);}
   if k==${f.covariance}u||k==${f.covariance + 7}u{return bitcast<u32>(.01);}
   if k==${f.covariance + 8}u{return bitcast<u32>(-.01);}
   return 0u;
 }
 fn index(xy:vec2u,z:u32)->u32{return xy.x;}
 fn representative(i:u32)->HistorySample{return HistorySample(vec3f(.1*f32(i),0,-100),1u,i/2u,0u,1u);}
 fn normalAt(s:HistorySample)->vec3f{return vec3f(0,0,1);}
 ${domainEdgeShader({ ...defaults, poissonContrast: 1 }, PATCH_WORDS, 0)}
 @compute @workgroup_size(8) fn main(@builtin(global_invocation_id) id:vec3u){
   let v=textureLoad(rawImage,id.xy,0);
   domainEdges(id,id.x,representative(id.x),v);
 }`,
    });
    const solve = [0, 1].map((i) =>
      gpu.computePipeline({
        shader: (x) => `
 ${x.bindStorageTexture('inputImage', 'read-only', textures[i], true)}
 ${x.bindStorageTexture('outputImage', 'write-only', textures[1 - i], true)}
 ${x.bindVarBuffer('read-only-storage', 'domainField:array<vec4u>', field)}
 ${x.bindStorageTexture('rawImage', 'read-only', textures[2], true)}
 ${poissonShader(0.5)}`,
      })
    );
    const cmd = device.createCommandEncoder();
    for (const p of [
      fit,
      ...Array.from({ length: 12 }, (_, i) => solve[i % 2]),
    ]) {
      const pass = cmd.beginComputePass();
      pass.setPipeline(p.pipeline);
      pass.setBindGroup(0, p.bindGroups[0]);
      pass.dispatchWorkgroups(1);
      pass.end();
    }
    cmd.copyTextureToBuffer(
      { texture: textures[0] },
      { buffer: read, bytesPerRow: 256 },
      [width, 1]
    );
    cmd.copyBufferToBuffer(field, 0, read, 256, width * 16);
    device.queue.submit([cmd.finish()]);
    await read.mapAsync(GPUMapMode.READ);
    const data = new Float32Array(read.getMappedRange());
    expect(data[0]).toBeCloseTo(1.02, 3);
    expect(data[4]).toBeCloseTo(0.98, 3);
    expect(data[12] - data[8]).toBeCloseTo(((0.1 * (15 / 17)) / 1.1) * 0.8, 3);
    expect(data[13] - data[9]).toBeCloseTo(-(data[12] - data[8]), 4);
    expect(data[10]).toBe(2);
    // Same slope, but one nominal timestep of rate uncertainty equals
    // the local RGB magnitude. The patch should have half the influence.
    expect(data[20] - data[16]).toBeCloseTo((data[12] - data[8]) * 0.5, 3);
    expect(data[18]).toBe(1);
    expect(data[27]).toBe(-1);
    expect(data[28]).toBe(3);
    const edges = new Uint32Array(data.buffer, 256, width * 4);
    for (const i of [1, 3, 5, 6, 7]) expect(edges[i * 4 + 1]).toBe(0);
  } finally {
    read.destroy();
    field.destroy();
    textures.forEach((t) => t.destroy());
    gpu.dispose();
  }
});
