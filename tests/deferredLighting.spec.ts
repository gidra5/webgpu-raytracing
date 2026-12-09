import { expect, it } from 'vitest';
import { createGPU } from '../src/gpu';
import lightingWGSL from '../src/shaders/lighting';
import structs from '../src/shaders/structs';
import { MeshLightSampling, VisibilityMode } from '../src/store';
import { deferredLightingWGSL } from '../src/rays/deferredLighting';

it('suspends only the NEE query, preserving MIS, signed RR and frozen ratio predictions', async () => {
  const gpu = await createGPU(new OffscreenCanvas(1, 1).getContext('webgpu')!);
  const errors: string[] = [];
  gpu.device.addEventListener('uncapturederror', (event) =>
    errors.push(event.error.message)
  );
  const output = gpu.createStorageBuffer(
    64 * 48,
    'Deferred light comparisons',
    GPUBufferUsage.COPY_SRC
  );
  const read = gpu.device.createBuffer({
    size: output.size,
    usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST,
  });
  try {
    for (const [method, mode, probability] of [
      [MeshLightSampling.Area, VisibilityMode.Off, 1],
      [MeshLightSampling.AreaBRDFMixture, VisibilityMode.Off, 1],
      [MeshLightSampling.Area, VisibilityMode.AssumeVisible, 0.25],
      [MeshLightSampling.AreaBRDFMixture, VisibilityMode.AssumeVisible, 0.25],
      [MeshLightSampling.Area, VisibilityMode.RatioRR, 1],
      [MeshLightSampling.Area, VisibilityMode.RatioRR, 0.25],
      [MeshLightSampling.Area, VisibilityMode.RatioScale, 0.25],
    ] as const) {
      const lighting = lightingWGSL(
        1,
        1,
        0,
        1,
        true,
        method,
        probability,
        mode
      );
      const pipeline = await gpu.computePipelineAsync({
        shader: (x) => /* wgsl */ `
          ${structs}
          const PI=3.141592653589793;const INV_PI=1./PI;const f32max=3.402823466e38;
          struct Interval{min:f32,max:f32}
          struct Surface{base:vec3f,normal:vec3f}
          struct BSDFSample{direction:vec3f,pdf:f32,delta:bool}
          struct BVHIntersectionResult{hit:bool,barycentric:vec3f,faceIdx:u32,objectIdx:u32}
          struct VisibilityPrediction{slot:u32,key:u32,ratio:vec3f,warm:bool}
          var<private> materials:array<Material,2>;
          var<private> faces:array<Face,1>;
          var<private> models:array<Model,1>;
          var<private> bvhFaces:array<u32,4>;
          var<private> checks:u32;var<private> learns:u32;var<private> index:u32;
          var<private> predictionRatio:vec3f;
          fn sceneAnyHit(ray:Ray,distance:f32)->bool{checks++;return (index&1u)!=0u;}
          fn rayGeometryIntersectBVH(ray:Ray,interval:Interval)->BVHIntersectionResult{
            checks++;return BVHIntersectionResult((index&1u)==0u,vec3f(length(vec3f(-.5,-.5,2)),.25,.25),0u,0u);
          }
          fn brdf(surface:Surface,view:vec3f,direction:vec3f)->vec3f{return surface.base*INV_PI;}
          fn bsdfPDF(surface:Surface,view:vec3f,direction:vec3f)->f32{return max(0.,dot(surface.normal,direction))*INV_PI;}
          fn sampleBSDFWithUV(surface:Surface,view:vec3f,uv:vec2f)->BSDFSample{
            let d=normalize(vec3f(-.5,-.5,2));return BSDFSample(d,bsdfPDF(surface,view,d),false);
          }
          fn facePoint(face:Face,uv:vec2f)->vec3f{return face.p0+face.e1*uv.x+face.e2*uv.y;}
          fn faceTexture(face:Face,uv:vec2f)->vec2f{return uv;}
          fn visibleMaterial(face:Face,uv:vec2f,front:bool)->bool{return true;}
          fn materialTexture(material:Material,slot:u32,uv:vec2f)->vec4f{return vec4f(1);}
          fn srgb_to_linear(color:vec3f)->vec3f{return color;}
          fn sample_intriangle(uv:vec2f)->vec2f{let s=sqrt(uv.x);return vec2f(1.-s,uv.y*s);}
          fn independent1D(dimension:u32)->f32{return select(.125,.875,(index&2u)!=0u);}
          fn sample2D(dimension:u32)->vec2f{return vec2f(.25,.75);}
          fn visibilityPrediction(point:vec3f,normal:vec3f)->VisibilityPrediction{return VisibilityPrediction(3u,7u,predictionRatio,true);}
          fn visibilityObserve(prediction:VisibilityPrediction,energy:vec3f,visible:bool,p:f32){learns++;}
          ${lighting}
          ${deferredLightingWGSL(lighting, mode)}
          ${x.bindVarBuffer('storage', 'output:array<vec4f>', output)}
          @compute @workgroup_size(64) fn main(@builtin(global_invocation_id) id:vec3u){
            index=id.x;
            materials[0].emission=vec3f(6,4,2);materials[0].alphaCutoff=-1.;materials[0].textureLayers=vec4i(-1);
            materials[1].metallic=0.;materials[1].roughness=3.;materials[1].color=vec3f(1,2,3);materials[1].textureTransforms[0]=vec4f(0,0,-1,0);
            faces[0].p0=vec3f(-1,-1,2);faces[0].e1=vec3f(2,0,0);faces[0].e2=vec3f(0,2,0);faces[0].plane=vec3f(0,0,-1);
            models[0].world=mat4x4f(vec4f(1,0,0,0),vec4f(0,1,0,0),vec4f(0,0,1,0),vec4f(0,0,0,1));models[0].inverseWorld=models[0].world;
            bvhFaces[2]=bitcast<u32>(1.);bvhFaces[3]=bitcast<u32>(2.);
            let surface=Surface(vec3f(.8,.7,.6),vec3f(0,0,1));
            let random=vec3f((f32(index)+.5)/64.,.25,.75);
            predictionRatio=vec3f(.25,.5,.75);
            let reference=meshRadiance(surface,vec3f(0),vec3f(0,0,1),random);
            let referenceChecks=checks;let referenceLearns=learns;checks=0u;learns=0u;
            var state:DeferredLightState;state.ratio=predictionRatio;state.predictionWarm=1u;state.predictionSlot=3u;state.predictionKey=7u;
            var result=deferredMesh(surface,vec3f(0),vec3f(0,0,1),random,&state);
            let firstChecks=checks;let firstLearns=learns;
            if state.blocked!=0u {
              if state.kind==3u{state.hit=u32(sceneAnyHit(state.ray,state.maximum));}
              else{let hit=rayGeometryIntersectBVH(state.ray,Interval(state.minimum,state.maximum));state.hit=u32(hit.hit);state.barycentric=hit.barycentric;state.face=hit.faceIdx;state.object=hit.objectIdx;}
              state.ready=1u;
              // Simulate a newer frame's learned prediction during resumption.
              predictionRatio=vec3f(.9);
              result=deferredMesh(surface,vec3f(0),vec3f(0,0,1),random,&state);
            }
            output[index*3u]=vec4f(abs(result-reference),f32(firstChecks+firstLearns));
            output[index*3u+1u]=vec4f(f32(checks),f32(referenceChecks),f32(learns),f32(referenceLearns));
            var punctual:DeferredLightState;
            checks=0u;let expectedPunctual=punctualLightRadiance(surface,vec3f(0),vec3f(0,0,1),0u,true);checks=0u;
            var actualPunctual=deferredPunctual(surface,vec3f(0),vec3f(0,0,1),0u,&punctual);
            let early=checks;
            if punctual.blocked!=0u{punctual.hit=u32(sceneAnyHit(punctual.ray,punctual.maximum));punctual.ready=1u;actualPunctual=deferredPunctual(surface,vec3f(0),vec3f(0,0,1),0u,&punctual);}
            output[index*3u+2u]=vec4f(abs(actualPunctual-expectedPunctual),f32(early));
          }`,
      });
      const encoder = gpu.device.createCommandEncoder();
      const pass = encoder.beginComputePass();
      pass.setPipeline(pipeline.pipeline);
      pipeline.bindGroups.forEach((group, i) => pass.setBindGroup(i, group));
      pass.dispatchWorkgroups(1);
      pass.end();
      encoder.copyBufferToBuffer(output, read);
      gpu.device.queue.submit([encoder.finish()]);
      await read.mapAsync(GPUMapMode.READ);
      const values = new Float32Array(read.getMappedRange());
      for (let i = 0; i < 64; i++) {
        expect(
          Array.from(values.slice(i * 12, i * 12 + 4)).every((v) => v < 1e-6)
        ).toBe(true);
        expect(values[i * 12 + 4]).toBe(values[i * 12 + 5]);
        expect(values[i * 12 + 6]).toBe(values[i * 12 + 7]);
        expect(
          Array.from(values.slice(i * 12 + 8, i * 12 + 12)).every(
            (v) => v < 1e-6
          )
        ).toBe(true);
      }
      read.unmap();
    }
    expect(errors).toEqual([]);
  } finally {
    read.destroy();
    output.destroy();
    gpu.dispose();
  }
}, 60000);
