import { it, expect } from 'vitest';
import { createGPU } from '../src/gpu';
import { materialModule } from '../src/shaders/materials';
import { defs } from '../src/shaders/structs';
import { loadReferenceScene } from '../src/scene/presets';

function declaration(source: string, name: string) {
  const start = source.indexOf(`fn ${name}(`);
  let end = source.indexOf('{', start) + 1,
    depth = 1;
  while (depth && end < source.length) {
    if (source[end] === '{') depth++;
    if (source[end] === '}') depth--;
    end++;
  }
  if (start < 0 || depth) throw Error(name);
  return source.slice(start, end);
}

it('assigns clear glass, polished metal and a perfect mirror without changing the material buffer stride', async () => {
  expect(defs.structs.Material.size).toBe(192);
  const scene = await loadReferenceScene();
  expect(scene.models.map((m) => m.name)).toContain('Teapot');
  expect(scene.materials.find((m) => m.name === 'Suzanne')).toMatchObject({
    transmission: 1,
    ior: 1.5,
    doubleSided: true,
    metallic: 0,
  });
  expect(scene.materials.find((m) => m.name === 'Teapot')).toMatchObject({
    metallic: 1,
    roughness: 0.18,
  });
  expect(scene.materials.find((m) => m.name === 'Dodecahedron')).toMatchObject({
    metallic: 1,
    roughness: 0,
  });
});

it('evaluates glass Fresnel, Snell refraction, total internal reflection and mirror delta transport', async () => {
  const source = materialModule(1, false, false);
  const code = [
    'fresnel',
    'ggxD',
    'smithG',
    'brdf',
    'bsdfPDF',
    'dielectricFresnel',
    'sampleBSDFCore',
  ]
    .map((name) => declaration(source, name))
    .join('\n');
  const gpu = await createGPU(new OffscreenCanvas(1, 1).getContext('webgpu')!);
  const result = gpu.createStorageBuffer(
      6 * 48,
      'Dielectric transport',
      GPUBufferUsage.COPY_SRC
    ),
    read = gpu.device.createBuffer({
      size: result.size,
      usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
    });
  try {
    const p = gpu.computePipeline({
      shader: (x) => `
      const PI=3.141592653589793;const INV_PI=1./PI;
      struct Surface{base:vec3f,emission:vec3f,normal:vec3f,metallic:f32,roughness:f32,transmission:f32,eta:f32}
      struct BSDFSample{direction:vec3f,weight:vec3f,pdf:f32,delta:bool}
      var<private> choice:f32;fn random_1()->f32{return choice;}fn random_2()->vec2f{return vec2f(.2,.3);}
      fn sample_cosine_weighted_hemisphere(u:vec2f,p:f32,n:vec3f)->vec3f{return n;}
      ${code}${x.bindVarBuffer('storage', 'result:array<vec4f>', result)}
      @compute @workgroup_size(1)fn main(@builtin(global_invocation_id)id:vec3u){
        var s=Surface(vec3f(1),vec3f(0),vec3f(0,0,1),0.,.045,1.,1./1.5);var v=vec3f(0,0,1);choice=.5;
        if id.x==0u{choice=.01;}
        if id.x==2u{s.eta=1.5;}
        if id.x==3u{s.eta=1.5;v=normalize(vec3f(.9,0,.4));choice=.99;}
        if id.x>=4u{s.transmission=0.;s.metallic=1.;s.roughness=select(0.,.18,id.x==5u);s.base=vec3f(.9,.8,.7);}
        let sample=sampleBSDFCore(s,v,vec2f(.2,.3),false);let at=id.x*3u;
        result[at]=vec4f(sample.direction,sample.pdf);result[at+1u]=vec4f(sample.weight,f32(sample.delta));
        result[at+2u]=vec4f(brdf(s,v,vec3f(0,0,1)),bsdfPDF(s,v,vec3f(0,0,1)));
      }`,
    });
    const encoder = gpu.device.createCommandEncoder();
    gpu.computePass(encoder, {}, (pass) => {
      pass.setPipeline(p.pipeline);
      p.bindGroups.forEach((g, i) => pass.setBindGroup(i, g));
      pass.dispatchWorkgroups(6);
    });
    encoder.copyBufferToBuffer(result, read);
    gpu.device.queue.submit([encoder.finish()]);
    await read.mapAsync(GPUMapMode.READ);
    const data = new Float32Array(read.getMappedRange());
    const row = (i: number) => Array.from(data.slice(i * 12, i * 12 + 12));
    expect(row(0)[2]).toBeCloseTo(1);
    expect(row(0)[3]).toBeCloseTo(0.04);
    expect(row(0).slice(4, 8)).toEqual([1, 1, 1, 1]);
    expect(row(1)[2]).toBeCloseTo(-1);
    expect(row(1)[3]).toBeCloseTo(0.96);
    expect(row(1)[4]).toBeCloseTo(1 / 2.25);
    expect(row(2)[4]).toBeCloseTo(2.25);
    expect(row(1)[4] * row(2)[4]).toBeCloseTo(1);
    expect(row(3)[2]).toBeGreaterThan(0);
    expect(row(3)[3]).toBe(1);
    expect(row(3)[7]).toBe(1);
    expect(row(4)[2]).toBe(1);
    expect(row(4)[7]).toBe(1);
    expect(row(4).slice(8)).toEqual([0, 0, 0, 0]);
    expect(row(5)[7]).toBe(0);
    expect(row(5)[3]).toBeGreaterThan(0);
    expect(row(5).every(Number.isFinite)).toBe(true);
  } finally {
    read.unmap();
    read.destroy();
    result.destroy();
    gpu.dispose();
  }
});
