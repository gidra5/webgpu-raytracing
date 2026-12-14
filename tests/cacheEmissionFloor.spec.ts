import { expect, it } from 'vitest';
import { createGPU } from '../src/gpu';
import { rayCacheWGSL } from '../src/rays/cache';
import { testSettings } from './support/appState';

function declaration(source: string, name: string) {
  const start = source.indexOf(`fn ${name}(`);
  if (start < 0) throw Error('Missing production cached radiance function');
  let end = source.indexOf('{', start) + 1;
  let depth = 1;
  while (depth && end < source.length) {
    if (source[end] === '{') depth++;
    if (source[end] === '}') depth--;
    end++;
  }
  return source.slice(start, end);
}

it('combines incident radiance, BRDF weight and direct light once, excluding NEE emission', async () => {
  const settings = {
    ...testSettings,
    rayBudget: { ...testSettings.rayBudget, enabled: true },
    reprojection: { ...testSettings.reprojection, secondaryPlanes: true },
    gi: { ...testSettings.gi, enabled: true },
  };
  const source = declaration(
    rayCacheWGSL(settings, 1, 2, true, 1),
    'rayCachedRadiance'
  );
  const gpu = await createGPU(new OffscreenCanvas(1, 1).getContext('webgpu')!);
  const errors: string[] = [];
  gpu.device.addEventListener('uncapturederror', (event) =>
    errors.push(event.error.message)
  );
  const cases = [
    {
      taylor: [2, 4, 6],
      source: [3, 4, 5],
      expected: [3, 5, 7],
      loads: 1,
      emissions: 1,
      miss: false,
    },
    {
      taylor: [-2, 0, 4],
      source: [2, 1, 1],
      expected: [0, 0, 2],
      loads: 1,
      emissions: 1,
      miss: false,
    },
    {
      taylor: [1, 2, 3],
      source: [2, 2, 2],
      expected: [0, 0, 0],
      loads: 0,
      emissions: 0,
      miss: true,
    },
  ];
  const input = new Float32Array(cases.length * 8);
  cases.forEach((fixture, index) => {
    input.set([...fixture.taylor, Number(fixture.miss ?? false)], index * 8);
    input.set(fixture.source, index * 8 + 4);
  });
  const fixture = gpu.createStorageBuffer(
    input.byteLength,
    'Cached emission floor fixture',
    GPUBufferUsage.COPY_DST
  );
  gpu.device.queue.writeBuffer(fixture, 0, input);
  const output = gpu.createStorageBuffer(
    cases.length * 8 * 4,
    'Cached emission floor results',
    GPUBufferUsage.COPY_SRC
  );
  const readback = gpu.device.createBuffer({
    size: output.size,
    usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
  });
  try {
    const pipeline = gpu.computePipeline({
      shader: (x) => `
        const CACHE_NONE=0xffffffffu;const f32max=3.402823466e+38;
        struct HistorySample{directionDirect:vec3f,direction:vec3f,directionPDF:f32}
        struct Ray{pos:vec3f,dir:vec3f}
        struct BVHIntersectionResult{hit:bool,barycentric:vec3f,faceIdx:u32,objectIdx:u32}
        struct GILookup{slot:u32,radiance:vec3f,frontFace:u32}
        struct RayCachedRadiance{found:bool,radiance:vec3f}
        struct Fixture{taylor:vec4f,source:vec4f}
        struct Result{value:vec4f,metadata:vec4u}
        var<private> selected:u32;
        var<private> sourceLoads:u32;var<private> emissionCalls:u32;
        ${x.bindVarBuffer('read-only-storage', 'fixtures:array<Fixture>', fixture)}
        ${x.bindVarBuffer('storage', 'output:array<Result>', output)}
        fn giLookupResult(hit:BVHIntersectionResult,ray:Ray)->GILookup{
          return GILookup(select(selected,CACHE_NONE,fixtures[selected].taylor.w!=0.),fixtures[selected].taylor.xyz,1u);
        }
        fn giLoad(slot:u32)->HistorySample{
          sourceLoads++;
          return HistorySample(fixtures[slot].source.xyz,vec3f(0,0,1),.5); } struct Surface{normal:vec3f,metallic:f32,emission:vec3f} var<private> surfaceLod:f32; fn textureLOD(h:BVHIntersectionResult,r:Ray)->f32{return 0.;} fn surfaceAt(h:BVHIntersectionResult,r:Ray)->Surface{emissionCalls++;return Surface(vec3f(0,0,1),0.,vec3f(1));} fn brdf(s:Surface,v:vec3f,d:vec3f)->vec3f{return vec3f(.25);}
        ${source}
        @compute @workgroup_size(1)fn main(@builtin(global_invocation_id) id:vec3u){
          selected=id.x;
          let hit=BVHIntersectionResult(true,vec3f(2,0,0),5u,7u);
          let ray=Ray(vec3f(4,6,8),vec3f(1,2,3));
          let result=rayCachedRadiance(hit,ray);
          output[id.x]=Result(vec4f(result.radiance,0),vec4u(u32(result.found),sourceLoads,emissionCalls,0u));
        }
      `,
    });
    const encoder = gpu.device.createCommandEncoder();
    gpu.computePass(encoder, {}, (pass) => {
      pass.setPipeline(pipeline.pipeline);
      pipeline.bindGroups.forEach((group, index) =>
        pass.setBindGroup(index, group)
      );
      pass.dispatchWorkgroups(cases.length);
    });
    encoder.copyBufferToBuffer(output, readback);
    gpu.device.queue.submit([encoder.finish()]);
    await readback.mapAsync(GPUMapMode.READ);
    const mapped = readback.getMappedRange();
    const values = new Float32Array(mapped);
    const integers = new Uint32Array(mapped);
    expect(errors).toEqual([]);
    cases.forEach((fixture, index) => {
      const at = index * 8;
      expect(
        Array.from(values.slice(at, at + 3)),
        `radiance case ${index}`
      ).toEqual(fixture.expected);
      expect(
        Array.from(integers.slice(at + 4, at + 8)),
        `lookup work case ${index}`
      ).toEqual([Number(!fixture.miss), fixture.loads, fixture.emissions, 0]);
    });
    readback.unmap();
  } finally {
    readback.destroy();
    output.destroy();
    fixture.destroy();
    gpu.dispose();
  }
}, 60000);
