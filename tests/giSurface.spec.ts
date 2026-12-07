import { expect, it } from 'vitest';
import { createGPU } from '../src/gpu';
import {
  defaultSettings,
  SampleRetention,
  SkyboxType,
  NormalsType,
} from '../src/store';
import { createRenderer } from '../src/render';
import { createTestState } from './support/appState';
import { cube } from './support/secondaryScene';
import { vec3 } from 'gl-matrix';
import { giSurfaceModule } from '../src/shaders/giSurface';

it('uses outward GI offsets for single-sided peels and oriented offsets for double-sided surfaces', async () => {
  const gpu = await createGPU(
    document.createElement('canvas').getContext('webgpu')!
  );
  const out = gpu.createStorageBuffer(
    4 * 32,
    'GI normal fixture',
    GPUBufferUsage.COPY_SRC
  );
  const read = gpu.device.createBuffer({
    size: out.size,
    usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST,
  });
  try {
    const job = gpu.computePipeline({
      shader: (x) => `
 struct Ray{pos:vec3f,dir:vec3f} struct BVHIntersectionResult{hit:bool,barycentric:vec3f,faceIdx:u32,objectIdx:u32}
 struct Surface{normal:vec3f,emission:vec3f,metallic:f32}
 struct Face{p0:vec3f,e1:vec3f,e2:vec3f,plane:vec4f,materialIdx:u32}
 struct Model{inverseWorld:mat4x4f}
 struct Material{doubleSided:u32,emission:vec3f,textureLayers:vec4i}
 struct GIState{flags:u32} struct HistorySample{position:vec3f,faceIdx:u32,objectIdx:u32,frontFace:u32,gi:GIState}
 var<private> faces:array<Face,1>;var<private> models:array<Model,1>;var<private> materials:array<Material,1>;
 const viewMatrix=mat4x4f(vec4f(1,0,0,0),vec4f(0,1,0,0),vec4f(0,0,1,0),vec4f(0,0,0,1));var<private> surfaceLod:f32;
 fn faceVertex(face:Face,i:u32)->vec3f{return face.p0;}
 fn textureLOD(hit:BVHIntersectionResult,ray:Ray)->f32{return 0.;}
 fn surfaceAt(hit:BVHIntersectionResult,ray:Ray)->Surface{var n=vec3f(0,0,1);if materials[0].doubleSided!=0u&&dot(n,ray.dir)>0.{n=-n;}return Surface(n,vec3f(0),-1.);}
 ${giSurfaceModule(defaultSettings)}
 ${x.bindVarBuffer('storage', 'result:array<vec4f>', out)}
 @compute @workgroup_size(1) fn main(@builtin(global_invocation_id) id:vec3u){
  faces[0]=Face(vec3f(0),vec3f(1,0,0),vec3f(0,1,0),vec4f(0,0,1,0),0u);models[0].inverseWorld=mat4x4f(vec4f(1,0,0,0),vec4f(0,1,0,0),vec4f(0,0,1,0),vec4f(0,0,0,1));materials[0].doubleSided=id.x/2u;
  var s:HistorySample;s.position=vec3f(.25,.25,0);s.frontFace=id.x%2u;
  let info=giSurface(s);result[id.x*2u]=vec4f(info.geometric,0);result[id.x*2u+1u]=vec4f(info.surface.normal,0);
 }`,
    });
    const encoder = gpu.device.createCommandEncoder();
    gpu.computePass(encoder, {}, (p) => {
      p.setPipeline(job.pipeline);
      job.bindGroups.forEach((g, i) => p.setBindGroup(i, g));
      p.dispatchWorkgroups(4);
    });
    encoder.copyBufferToBuffer(out, read);
    gpu.device.queue.submit([encoder.finish()]);
    await read.mapAsync(GPUMapMode.READ);
    const data = new Float32Array(read.getMappedRange());
    for (let i = 0; i < 4; i++) {
      const expected = i === 2 ? -1 : 1;
      expect(data[i * 8 + 2], `geometric offset case ${i}`).toBe(expected);
      expect(data[i * 8 + 6], `shading normal case ${i}`).toBe(expected);
    }
  } finally {
    read.destroy();
    gpu.dispose();
  }
});

it('keeps a lit exit peel from self-shadowing during progressive GI updates at probability one', async () => {
  const canvas = document.createElement('canvas');
  canvas.style.cssText = 'width:8px;height:8px';
  document.body.append(canvas);
  const state = createTestState();
  state.setSettings({
    skybox: SkyboxType.None,
    normalsType: NormalsType.Flat,
    pixelRenderProbability: 1,
    camera: { jitterStrength: 0, far: 20 },
    gBuffer: {
      layers: 3,
      samples: 1,
      neighborSamples: 1,
      graceSamples: 1,
      policy: SampleRetention.KeepFirst,
    },
    reprojection: { secondaryPlanes: true, secondaryDepthResolution: 8 },
    gi: {
      enabled: true,
      progressive: true,
      bouncesDepth: 1,
      walkDepth: 1,
      cacheSize: 0,
      referencesPerPath: 1,
      paused: true,
    },
  });
  const renderer = await createRenderer(canvas, state);
  try {
    await renderer.loadScene({
      name: 'Lit outward exit peel',
      models: [cube()],
      materials: [
        {
          name: 'Diffuse',
          color: vec3.fromValues(0.5, 0.5, 0.5),
          emission: vec3.create(),
        },
      ],
      lights: [
        {
          type: 'point',
          color: [1, 1, 1],
          intensity: 4 * Math.PI,
          position: [0, 0, -3],
          direction: [0, 0, 1],
        },
      ],
    });
    state.setCamera([0, 0, 5]);
    await renderer.renderFrame(0);
    const initial = await renderer.inspectSamples(4, 4, 1);
    expect(initial.samples.length).toBeGreaterThan(0);
    expect(initial.samples[0].frontFace).toBe(0);
    expect(initial.mean[0]).toBeGreaterThan(0.01);
    state.setSettings({ gi: { paused: false } });
    for (let i = 0; i < 16; i++) {
      await renderer.renderFrame(i + 1);
      expect(state.runtime.error).toBe('');
      const next = await renderer.inspectSamples(4, 4, 1);
      expect(next.samples[0].birth).toBe(initial.samples[0].birth);
      expect(next.mean[0]).toBeCloseTo(initial.mean[0], 4);
    }
    expect(
      (await renderer.inspectSamples(4, 4, 1)).samples[0].gi!.updates
    ).toBeGreaterThan(0);
  } finally {
    await renderer.dispose();
    state.disposeState();
    canvas.remove();
  }
}, 120000);
