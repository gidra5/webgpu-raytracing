import { expect, it } from 'vitest';
import { createGPU } from '../src/gpu';
import {
  diffusePrepareShader,
  diffuseComposeShader,
} from '../src/shaders/reconstructionDiffuse';
import { defaultSettings, SkyboxType } from '../src/store';

it('demodulates diffuse signals, preserves signed residuals and emission, and reuses direct estimates', async () => {
  const gpu = await createGPU(
    document.createElement('canvas').getContext('webgpu')!
  );
  const { device } = gpu;
  try {
    const input = gpu.createStorageBuffer(
      64,
      'Diffuse source',
      GPUBufferUsage.COPY_DST
    );
    const old = gpu.createStorageBuffer(
      256,
      'Old diffuse guides',
      GPUBufferUsage.COPY_DST
    );
    const current = gpu.createStorageBuffer(
      256,
      'Current diffuse guides',
      GPUBufferUsage.COPY_SRC
    );
    const queries = gpu.createStorageBuffer(
      4,
      'Direct queries',
      GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST
    );
    const frame = gpu.createUniformBuffer(16);
    const textures = [0, 1, 2].map(() =>
      gpu.createTexture(
        { width: 4, height: 1, depthOrArrayLayers: 1 },
        { usage: GPUTextureUsage.STORAGE_BINDING | GPUTextureUsage.COPY_SRC }
      )
    );
    const source = new Float32Array([
      2.7, 1.75, 1.2, 1, 0.25, 0.5, 0.75, 1, 0.2, 0.4, 0.6, 1, 3, 4, 5, 1,
    ]);
    gpu.writeBuffer(input, 0, source);
    const prepare = gpu.computePipeline({
      shader: (x) => `
      ${x.bindVarBuffer('read-only-storage', 'values:array<vec4f>', input)}
      ${x.bindVarBuffer('read-only-storage', 'previousDiffuseGuides:array<DiffuseGuide>', old)}
      ${x.bindVarBuffer('storage', 'currentDiffuseGuides:array<DiffuseGuide>', current)}
      ${x.bindVarBuffer('storage', 'queries:atomic<u32>', queries)}
      ${x.bindVarBuffer('uniform', 'frame:Frame', frame)}
      ${x.bindStorageTexture('directSignal', 'write-only', textures[0], true)}
      ${x.bindStorageTexture('indirectSignal', 'write-only', textures[1], true)}
      struct Frame{counter:u32,motion:u32,offset:vec2u}
      struct GIState{updates:u32,flags:u32}
      const GI_SECONDARY=1u;
      struct HistorySample{gi:GIState,birth:u32,position:vec3f,objectIdx:u32,faceIdx:u32,frontFace:u32,contribution:vec3f,weight:f32}
      const viewport=vec2u(4,1);const SAMPLE_CAPACITY=1u;const MISS_OBJECT=0xffffffffu;
      const viewMatrix=mat4x4f(vec4f(1,0,0,0),vec4f(0,1,0,0),vec4f(0,0,1,0),vec4f(0,0,0,1));
      struct Model{inverseWorld:mat4x4f} const models=array<Model,3>(Model(viewMatrix),Model(viewMatrix),Model(viewMatrix));
      struct Face{p0:vec3f,e1:vec3f,e2:vec3f,plane:vec3f,materialIdx:u32} const faces=array<Face,1>(Face(vec3f(0),vec3f(1,0,0),vec3f(0,1,0),vec3f(0,0,1),0u));
      struct Material{doubleSided:u32} const materials=array<Material,1>(Material(0u));
      struct Ray{pos:vec3f,dir:vec3f} struct BVHIntersectionResult{hit:bool,barycentric:vec3f,faceIdx:u32,objectIdx:u32}
      struct Geometry{position:vec3f,depth:f32,faceIdx:u32,objectIdx:u32}
      struct Surface{base:vec3f,emission:vec3f,normal:vec3f,metallic:f32}
      var<private> surfaceLod:f32;var<private> layer:u32;var<private> counter:u32;var<private> rng_state:u32;
      fn loadCurrentSample(slot:u32)->HistorySample{return HistorySample(GIState(frame.offset.x,0u),1u,vec3f(f32(slot)+0.5,0,-2),select(slot,MISS_OBJECT,slot==3u),0u,1u,values[slot].rgb,1.0);}
      fn surfaceAt(hit:BVHIntersectionResult,ray:Ray)->Surface{return Surface(select(vec3f(0.5,0.25,0.1),vec3f(0),hit.objectIdx==2u),select(vec3f(0.2,0,0.3),vec3f(0.2,0.4,0.6),hit.objectIdx==2u),vec3f(0,0,1),-1);}
      fn textureLOD(hit:BVHIntersectionResult,ray:Ray)->f32{return 0;}
      fn worldNormalForGeometry(g:Geometry)->vec3f{return vec3f(0,0,1);}
      fn offsetRay(p:vec3f,n:vec3f)->vec3f{return p;}
      fn directRadiance(s:Surface,p:vec3f,v:vec3f)->vec3f{atomicAdd(&queries,1u);return s.base*vec3f(1,2,3);}
      ${diffusePrepareShader({ ...structuredClone(defaultSettings), skybox: SkyboxType.None, gi: { ...defaultSettings.gi, enabled: true } }, false)}
    `,
      entryPoint: 'prepareDiffuse',
    });
    const compose = gpu.computePipeline({
      shader: (x) => `
      ${x.bindStorageTexture('directImage', 'read-only', textures[0], true)}
      ${x.bindStorageTexture('indirectImage', 'read-only', textures[1], true)}
      ${x.bindStorageTexture('outputImage', 'write-only', textures[2], true)}
      ${x.bindVarBuffer('read-only-storage', 'guides:array<DiffuseGuide>', current)}
      ${diffuseComposeShader}
    `,
    });
    for (let iteration = 0; iteration < 3; iteration++) {
      device.pushErrorScope('validation');
      gpu.writeBuffer(
        frame,
        0,
        new Uint32Array([iteration, 0, iteration === 2 ? 1 : 0, 0])
      );
      if (iteration) {
        source[0] += 0.5;
        gpu.writeBuffer(input, 0, source);
      }
      const encoder = device.createCommandEncoder();
      encoder.clearBuffer(queries);
      if (iteration) encoder.copyBufferToBuffer(current, old);
      for (const p of [prepare, compose])
        gpu.computePass(encoder, {}, (pass) => {
          pass.setPipeline(p.pipeline);
          pass.setBindGroup(0, p.bindGroups[0]);
          pass.dispatchWorkgroups(1, 1, 1);
        });
      const readback = device.createBuffer({
        size: 1032,
        usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST,
      });
      encoder.copyTextureToBuffer(
        { texture: textures[2] },
        { buffer: readback, bytesPerRow: 256 },
        [4, 1, 1]
      );
      encoder.copyTextureToBuffer(
        { texture: textures[1] },
        { buffer: readback, offset: 256, bytesPerRow: 256 },
        [4, 1, 1]
      );
      encoder.copyBufferToBuffer(queries, 0, readback, 1024, 4);
      encoder.copyBufferToBuffer(current, 60, readback, 1028, 4);
      device.queue.submit([encoder.finish()]);
      await readback.mapAsync(GPUMapMode.READ);
      const data = readback.getMappedRange(),
        result = new Float32Array(data),
        counts = new Uint32Array(data);
      for (let i = 0; i < 4; i++)
        for (let channel = 0; channel < 3; channel++)
          expect(result[i * 4 + channel]).toBeCloseTo(
            source[i * 4 + channel],
            5
          );
      expect(result[64 + 4]).toBeLessThan(0);
      expect(counts[256]).toBe(iteration === 1 ? 0 : 3);
      expect(result[257]).toBe(iteration === 2 ? 2 : 1);
      readback.unmap();
      readback.destroy();
      expect(await device.popErrorScope()).toBeNull();
    }
  } finally {
    gpu.dispose();
  }
}, 60000);
