import { it, expect } from 'vitest';
import { createGPU } from '../src/gpu';
import { referenceLights } from '../src/shaders/referenceLights';

it('balances reservoir proposals with continuation hits and restores texture LOD', async () => {
  const gpu = await createGPU(new OffscreenCanvas(1, 1).getContext('webgpu')!);
  const d = gpu.device;
  const result = gpu.createStorageBuffer(
    16,
    'Mesh lighting',
    GPUBufferUsage.COPY_SRC
  );
  const read = d.createBuffer({
    size: 16,
    usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
  });
  try {
    const shader = d.createShaderModule({
      code: `
 struct Surface{normal:vec3f}
 struct BVHIntersectionResult{faceIdx:u32,objectIdx:u32,barycentric:vec3f}
 struct Model{world:mat4x4f,inverseWorld:mat4x4f}
 struct Face{materialIdx:u32,plane:vec4f}
 struct Material{emission:vec3f,doubleSided:u32}
 struct Ray{pos:vec3f,dir:vec3f}
 var<private> bvhFaces:array<u32,4>;var<private> models:array<Model,1>;
 var<private> faces:array<Face,1>;var<private> materials:array<Material,1>;
 var<private> surfaceLod:f32;var<private> blocked:bool;
 const min_dist=.0001;
 fn random_1()->f32{return .5;}
 fn sample1D(dim:u32)->f32{return .5;}
 fn sample2D(dim:u32)->vec2f{return vec2f(.5);}
 fn sample_intriangle(uv:vec2f)->vec2f{return uv;}
 fn facePoint(f:Face,uv:vec2f)->vec3f{return vec3f(0,0,1);}
 fn faceTexture(f:Face,uv:vec2f)->vec2f{return uv;}
 fn visibleMaterial(f:Face,uv:vec2f,a:bool)->bool{return true;}
 fn emitterIdentity(x:f32)->u32{return 1u;}
 fn emitterForHit(x:u32,y:u32)->u32{return 0u;}
 fn emitterSolidAnglePDF(k:u32,d:f32,c:f32)->f32{return 1.;}
 fn bsdfPDF(s:Surface,v:vec3f,l:vec3f)->f32{return 4.;}
 fn brdf(s:Surface,v:vec3f,l:vec3f)->vec3f{return vec3f(1);}
 fn materialTexture(m:Material,k:u32,uv:vec2f)->vec4f{return vec4f(surfaceLod);}
 fn srgb_to_linear(rgb:vec3f)->vec3f{return rgb;}
 fn sceneAnyHit(ray:Ray,t:f32)->bool{return blocked;}
 ${referenceLights(0, 1, 16)}
 @group(0) @binding(0) var<storage,read_write> result:vec4f;
 @compute @workgroup_size(1) fn main(){
   let v=vec3f(0,0,1);let s=Surface(v);
   let id=mat4x4f(vec4f(1,0,0,0),vec4f(0,1,0,0),vec4f(0,0,1,0),vec4f(0,0,0,1));
   models[0]=Model(id,id);faces[0].plane=vec4f(-v,0);
   materials[0].emission=vec3f(1);
   surfaceLod=1.;
   result.x=referenceMesh(s,vec3f(0),v,0u,true).x;
   result.y=referenceMesh(s,vec3f(0),v,1u,false).x;
   blocked=true;
   result.z=referenceMesh(s,vec3f(0),v,0u,true).x;
   surfaceLod=8.;
   result.w=referenceEmitterHit(BVHIntersectionResult(0u,0u,vec3f(1)),v,Ray(vec3f(0),v),1u,4.,1.).x;
   if surfaceLod!=8.{result.w=-1.;}
 }`,
    });
    const pipe = await d.createComputePipelineAsync({
      layout: 'auto',
      compute: { module: shader, entryPoint: 'main' },
    });
    const encoder = d.createCommandEncoder();
    const pass = encoder.beginComputePass();
    pass.setPipeline(pipe);
    pass.setBindGroup(
      0,
      d.createBindGroup({
        layout: pipe.getBindGroupLayout(0),
        entries: [{ binding: 0, resource: { buffer: result } }],
      })
    );
    pass.dispatchWorkgroups(1);
    pass.end();
    encoder.copyBufferToBuffer(result, 0, read, 0, 16);
    d.queue.submit([encoder.finish()]);
    await read.mapAsync(GPUMapMode.READ);
    const data = new Float32Array(read.getMappedRange());
    expect(data[0]).toBeCloseTo(0.8, 5);
    expect(data[1]).toBeCloseTo(1, 5);
    expect(data[2]).toBe(0);
    expect(data[0] + data[3]).toBeCloseTo(1, 5);
  } finally {
    read.destroy();
    result.destroy();
    gpu.dispose();
  }
});
