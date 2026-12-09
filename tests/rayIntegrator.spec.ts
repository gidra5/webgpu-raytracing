import { expect, it } from 'vitest';
import { makeShaderDataDefinitions } from 'webgpu-utils';
import { createGPU } from '../src/gpu';
import { createRayJobs, rayJobWGSL } from '../src/rays/jobs';
import {
  completeJobIntegratorWGSL,
  rayObservationLayout,
} from '../src/rays/integrator';
import { jobSamplingModule } from '../src/rays/sampling';
import { deferredLightingWGSL } from '../src/rays/deferredLighting';
import lightingWGSL from '../src/shaders/lighting';
import pathtracing from '../src/shaders/pathtracing';
import structs from '../src/shaders/structs';
import rng from '../src/shaders/rng';
import {
  MeshLightSampling,
  SamplingMethod,
  SkyboxType,
  VisibilityMode,
} from '../src/store';
import { testSettings } from './support/appState';

it.each([
  {
    progressive: false,
    bounces: 3,
    emitters: 0,
    method: MeshLightSampling.Area,
    visibility: VisibilityMode.Off,
  },
  {
    progressive: true,
    bounces: 2,
    emitters: 0,
    method: MeshLightSampling.Area,
    visibility: VisibilityMode.Off,
  },
  {
    progressive: true,
    bounces: 1,
    emitters: 0,
    method: MeshLightSampling.Area,
    visibility: VisibilityMode.Off,
  },
  {
    progressive: true,
    bounces: 1,
    emitters: 1,
    method: MeshLightSampling.Area,
    visibility: VisibilityMode.Off,
  },
  {
    progressive: true,
    bounces: 1,
    emitters: 1,
    method: MeshLightSampling.AreaBRDFMixture,
    visibility: VisibilityMode.Off,
  },
  {
    progressive: true,
    bounces: 1,
    emitters: 1,
    method: MeshLightSampling.Area,
    visibility: VisibilityMode.AssumeVisible,
  },
])(
  'matches complete-job lighting across tiny budgets: progressive=$progressive bounces=$bounces emitters=$emitters method=$method visibility=$visibility',
  async ({ progressive, bounces, emitters, method, visibility }) => {
    const gpu = await createGPU(
      new OffscreenCanvas(1, 1).getContext('webgpu')!
    );
    const errors: string[] = [];
    gpu.device.addEventListener('uncapturederror', (event) =>
      errors.push(event.error.message)
    );
    const lighting = lightingWGSL(
      2,
      1,
      0,
      emitters,
      true,
      method,
      visibility === VisibilityMode.Off ? 1 : 0.25,
      visibility
    );
    const integrator = completeJobIntegratorWGSL({
      bounces,
      progressive,
      lightCount: 1,
      emitterCount: emitters,
      environment: false,
      skybox: SkyboxType.None,
      visibilityMode: visibility,
    });
    const layout = rayObservationLayout(bounces, progressive);
    const common = /* wgsl */ `
    ${structs}${rng}
    struct Surface{base:vec3f,emission:vec3f,normal:vec3f,metallic:f32,roughness:f32}
    struct BSDFSample{direction:vec3f,weight:vec3f,pdf:f32,delta:bool}
    struct BVHIntersectionResult{hit:bool,barycentric:vec3f,faceIdx:u32,objectIdx:u32}
    struct Interval{min:f32,max:f32}
    var<private> sampling:SamplingParameters;var<private> viewport:vec2u;
    var<private> counter:u32;var<private> layer:u32;var<private> surfaceLod:f32;
    var<private> materials:array<Material,3>;var<private> faces:array<Face,2>;var<private> models:array<Model,1>;var<private> bvhFaces:array<u32,4>;
    var<private> auditing:bool;var<private> observation:u32;var<private> referenceMode:bool;
    ${jobSamplingModule(SamplingMethod.WhiteNoise)}
    fn initFixture(frame:u32){
      viewport=vec2u(8u+frame%3u,8u);sampling.sequence=vec4u(712u,frame,frame*3u,${SamplingMethod.WhiteNoise}u);
      materials[2].roughness=2.;materials[2].color=vec3f(1,2,3);materials[2].textureTransforms[0]=vec4f(-.5,0,-.5,0);
      faces[0].plane=vec3f(0,0,1);faces[1].plane=vec3f(-1,0,0);faces[1].materialIdx=1u;
      ${bounces === 1 ? 'if observation==3u{faces[1].plane=vec3f(1,0,0);}' : ''}
      ${emitters ? 'faces[0].p0=vec3f(-1,-1,-2);faces[0].e1=vec3f(2,0,0);faces[0].e2=vec3f(0,2,0);materials[0].emission=vec3f(.1,.2,.3);bvhFaces[0]=0u;bvhFaces[1]=0u;bvhFaces[2]=bitcast<u32>(1.);bvhFaces[3]=bitcast<u32>(2.);' : ''}
      models[0].inverseWorld=mat4x4f(vec4f(1,0,0,0),vec4f(0,1,0,0),vec4f(0,0,1,0),vec4f(0,0,0,1));
      models[0].world=models[0].inverseWorld;
    }
    fn scene(ray:Ray,interval:Interval)->BVHIntersectionResult{
      if auditing{atomicAdd(&audit[observation],1u);}
      var hit:BVHIntersectionResult;var best=interval.max;
      ${bounces === 1 ? 'if observation==2u&&ray.pos.z< -1.{return hit;}' : ''}
      // For the reference path, replace the first retained endpoint by an
      // equal-radiance environment exit. Other observations trace fresh suffixes.
      ${progressive ? 'if referenceMode&&ray.dir.x>.5&&ray.pos.x<.005{return hit;}' : ''}
      if abs(ray.dir.z)>1e-7{let t=(-2.-ray.pos.z)/ray.dir.z;if t>max(interval.min,.00001)&&t<best{best=t;hit=BVHIntersectionResult(true,vec3f(t,.25,.25),0u,0u);}}
      if abs(ray.dir.x)>1e-7{let t=(2.-ray.pos.x)/ray.dir.x;if t>max(interval.min,.00001)&&t<best{hit=BVHIntersectionResult(true,vec3f(t,.25,.25),1u,0u);}}
      return hit;
    }
    fn primaryScene(ray:Ray,interval:Interval)->BVHIntersectionResult{return scene(ray,interval);}
    fn primaryCameraInterval(ray:Ray)->Interval{return Interval(.001,100.);}
    fn sceneAnyHit(ray:Ray,maximum:f32)->bool{if auditing{atomicAdd(&audit[observation],1u);}return ray.pos.x<.03${bounces === 1 ? '||observation==6u' : ''};}
    fn rayGeometryIntersectBVH(ray:Ray,interval:Interval)->BVHIntersectionResult{return scene(ray,interval);}
    fn textureLOD(hit:BVHIntersectionResult,ray:Ray)->f32{return .25;}
    fn surfaceAt(hit:BVHIntersectionResult,ray:Ray)->Surface {
      return Surface(select(vec3f(.8,.6,.4),vec3f(.5,.7,.9),hit.faceIdx==1u),vec3f(.1,.2,.3),faces[hit.faceIdx].plane,-1.,.5);
    }
    fn offsetRay(point:vec3f,normal:vec3f)->vec3f{return point+normal*.0001;}
    fn brdf(surface:Surface,view:vec3f,direction:vec3f)->vec3f{return surface.base*INV_PI;}
    fn bsdfPDF(surface:Surface,view:vec3f,direction:vec3f)->f32{return 1.;}
    fn sampleBSDF(surface:Surface,view:vec3f)->BSDFSample {
      let uv=sample2D(16u);
      let direction=normalize(select(vec3f(-1,0,-1),vec3f(1,0,1),surface.normal.z>.5));
      return BSDFSample(direction,surface.base*(.5+.5*uv.x),1.,false);
    }
    fn sampleSkybox(direction:vec3f)->vec3f{return vec3f(.3,.6,.9);}
    fn sampleSkyboxBackground(direction:vec3f)->vec3f{return sampleSkybox(direction);}
    fn facePoint(face:Face,uv:vec2f)->vec3f{return face.p0+face.e1*uv.x+face.e2*uv.y;}
    fn faceTexture(face:Face,uv:vec2f)->vec2f{return uv;}
    fn visibleMaterial(face:Face,uv:vec2f,front:bool)->bool{return true;}
    fn materialTexture(material:Material,index:u32,uv:vec2f)->vec4f{return vec4f(1);}
    fn srgb_to_linear(color:vec3f)->vec3f{return color;}
    fn sampleBSDFWithUV(surface:Surface,view:vec3f,uv:vec2f)->BSDFSample{return sampleBSDF(surface,view);}
    ${lighting}
    ${deferredLightingWGSL(lighting, visibility)}
  `;
    const output = gpu.createStorageBuffer(
      8 * 64,
      'Wavefront estimates and references',
      GPUBufferUsage.COPY_SRC
    );
    const audit = gpu.createStorageBuffer(
      32,
      'Actual traversal audit',
      GPUBufferUsage.COPY_SRC
    );
    const masks = gpu.device.createTexture({
      size: [1, 1, 1],
      format: 'rgba8uint',
      usage: GPUTextureUsage.TEXTURE_BINDING,
    });
    const bindings = (
      x: Parameters<Parameters<typeof createRayJobs>[1]['shader']>[0]
    ) => `
    ${x.bindVarBuffer('storage', 'output:array<vec4f>', output)}
    ${x.bindVarBuffer('storage', 'audit:array<atomic<u32>>', audit)}
    ${x.bindTexture('samplingMasks', 'uint', masks, true)}
  `;
    const queue = createRayJobs(gpu, {
      capacity: 8,
      payloadWords: layout.words,
      maximumSteps: 64,
      payloadType: 'WaveObservation',
      shader: (x) => /* wgsl */ `
      ${common}${bindings(x)}
      ${integrator.replace(/\bfn (waveSeed|waveShade|waveClosest|waveShadow)\(/g, 'fn integrator_$1(')}
      fn waveSeed(slot:u32,serial:u32)->bool{initFixture(waveParameters.frame);return integrator_waveSeed(slot,serial);}
      fn waveShade(slot:u32){initFixture(waveParameters.frame);integrator_waveShade(slot);}
      fn waveClosest(slot:u32){initFixture(waveParameters.frame);auditing=true;observation=rayJob.serial;integrator_waveClosest(slot);}
      fn waveShadow(slot:u32){initFixture(waveParameters.frame);auditing=true;observation=rayJob.serial;integrator_waveShadow(slot);}
      fn raySeedTarget(slot:u32,serial:u32)->bool {
        if serial>=8u{return false;}
        observation=serial;auditing=true;
        beginSampling(vec2u(serial,2u),0u,2u,serial);rng_state=42u^serial;
        rayJob.data.ray=Ray(vec3f(f32(serial)*.01,0,0),vec3f(0,0,-1));
        ${bounces === 1 ? `if serial==4u{let position=vec3f(.04,0,-2);let ray=Ray(position+vec3f(0,0,1),vec3f(0,0,-1));let hit=BVHIntersectionResult(true,vec3f(1,.25,.25),0u,0u);rayJob.data.ray=ray;rayJob.data.surface=surfaceAt(hit,ray);rayJob.data.point=vec4f(offsetRay(position,vec3f(0,0,1)),0);rayJob.data.geometric=vec4f(0,0,1,.25);rayJob.data.vertices[0].point=vec4f(position,.25);rayJob.data.vertices[0].identity=vec4u(0,0,1,0);rayJob.data.stage.x=1u;}` : ''}
        output[serial*4u]=vec4f(f32(waveParameters.frame),0,0,0);return true;
      }
      fn rayCachedRadiance(hit:BVHIntersectionResult,ray:Ray)->RayCachedRadiance{return RayCachedRadiance(ray.dir.x>.5&&ray.pos.x<.005,vec3f(.3,.6,.9));}
      fn rayPublishObservation(slot:u32){let job=rayJob.data;output[rayJob.serial*4u+1u]=vec4f(job.terminal.xyz,f32(job.stage.w));if job.stage.w>1u{output[rayJob.serial*4u+3u]=job.vertices[1].local;}}
    `,
    });
    const read = gpu.device.createBuffer({
      size: 128 + output.size + audit.size,
      usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST,
    });
    try {
      const reflected = makeShaderDataDefinitions(
        Array.from(
          `${common}${integrator}${rayJobWGSL(layout.words, 'WaveObservation')}`.matchAll(
            /\bstruct\s+\w+\s*\{[^}]+\}/g
          ),
          (m) => m[0]
        ).join('\n')
      );
      expect(reflected.structs.WaveObservation.size).toBe(layout.words * 4);
      expect(reflected.structs.WaveJob.size).toBe((layout.words + 4) * 4);
      await queue.prepare();
      let frame = 37,
        completed = 0;
      for (; frame < 150 && completed < 8; frame++) {
        const budget = [0, 1, 5, 6, 17][frame % 5];
        const encoder = gpu.device.createCommandEncoder();
        queue.begin(encoder, budget, 'queries', 1, frame);
        queue.encode(encoder);
        encoder.copyBufferToBuffer(queue.control, 0, read, 0, 128);
        gpu.device.queue.submit([encoder.finish()]);
        await read.mapAsync(GPUMapMode.READ);
        expect(new Uint32Array(read.getMappedRange())[26]).toBe(0);
        read.unmap();
        completed = Math.min(8, completed + Math.min(8, budget));
      }
      expect(completed).toBe(8);
      if (bounces === 1 && progressive) {
        const snapshot = async () => {
          const encoder = gpu.device.createCommandEncoder();
          encoder.copyBufferToBuffer(output, 0, read, 128, output.size);
          encoder.copyBufferToBuffer(
            audit,
            0,
            read,
            128 + output.size,
            audit.size
          );
          gpu.device.queue.submit([encoder.finish()]);
          await read.mapAsync(GPUMapMode.READ);
          const mapped = read.getMappedRange();
          const result = {
            values: new Float32Array(mapped, 128, output.size / 4).slice(),
            traversals: new Uint32Array(mapped, 128 + output.size, 8).slice(),
          };
          read.unmap();
          return result;
        };
        const expected = await snapshot();
        const direct = createRayJobs(gpu, {
          capacity: 8,
          payloadWords: layout.words,
          payloadType: 'WaveObservation',
          maximumSteps: 64,
          direct: true,
          shader: (x) => `
            ${common}${bindings(x)}${integrator}
            fn raySeedDirect(slot:u32,serial:u32)->RayDirectSeed{
              var initial:RayDirectSeed;initial.kind=0xffffffffu;
              if serial>=8u{return initial;}
              observation=serial;auditing=true;initFixture(waveParameters.frame);
              beginSampling(vec2u(serial,2u),0u,2u,serial);rng_state=42u^serial;
              initial.kind=0u;initial.receiver=0xffffffffu;initial.ray=Ray(vec3f(f32(serial)*.01,0,0),vec3f(0,0,-1));
              if serial==4u{initial.point=vec4f(.04,0,-2,1);initial.identity=vec4u(0,0,1,0);}
              output[serial*4u+3u]=vec4f(0);return initial;
            }
            fn rayDirectKnownSurface(initial:RayDirectSeed)->RayDirectSurface{
              let ray=Ray(initial.point.xyz+vec3f(0,0,1),vec3f(0,0,-1));let hit=BVHIntersectionResult(true,vec3f(1,.25,.25),0u,0u);
              surfaceLod=.25;return RayDirectSurface(surfaceAt(hit,ray),ray,vec4f(offsetRay(initial.point.xyz,vec3f(0,0,1)),0),vec4f(0,0,1,.25));
            }
            fn rayReleaseObservation(kind:u32,serial:u32){}
            fn rayPublishVertex(slot:u32,vertex:u32,kind:u32,receiver:u32,serial:u32,point:vec4f,identity:vec4u,value:vec3f){
              if vertex==0u{output[serial*4u+2u]=vec4f(value,1);}
              else{output[serial*4u+2u].w=2.;output[serial*4u+3u]=vec4f(value,0);}
            }
            fn rayCachedRadiance(hit:BVHIntersectionResult,ray:Ray)->RayCachedRadiance{return RayCachedRadiance(ray.dir.x>.5&&ray.pos.x<.005,vec3f(.3,.6,.9));}
          `,
        });
        try {
          await direct.prepare();
          completed = 0;
          for (frame = 37; frame < 150 && completed < 8; frame++) {
            const budget = [0, 1, 5, 6, 17][frame % 5];
            const encoder = gpu.device.createCommandEncoder();
            direct.begin(encoder, budget, 'queries', 1, frame);
            direct.encode(encoder);
            gpu.device.queue.submit([encoder.finish()]);
            await gpu.device.queue.onSubmittedWorkDone();
            completed = Math.min(8, completed + Math.min(8, budget));
          }
          const actual = await snapshot();
          for (let i = 0; i < 8; i++) {
            for (let c = 0; c < 4; c++) {
              expect(actual.values[i * 16 + 8 + c]).toBeCloseTo(
                expected.values[i * 16 + 4 + c],
                5
              );
              expect(actual.values[i * 16 + 12 + c]).toBeCloseTo(
                expected.values[i * 16 + 12 + c],
                5
              );
            }
            expect(actual.traversals[i] - expected.traversals[i]).toBe(
              expected.traversals[i]
            );
          }
          // Cached endpoint, miss and single-sided backface publish only root;
          // the known exact root bypasses its primary visibility query.
          for (const i of [0, 2, 3]) expect(actual.values[i * 16 + 11]).toBe(1);
          expect(actual.values[4 * 16 + 11]).toBe(2);
          expect(errors).toEqual([]);
        } finally {
          direct.dispose();
        }
        return;
      }
      const settings = {
        ...testSettings,
        skybox: SkyboxType.None,
        gi: { ...testSettings.gi, enabled: false, bouncesDepth: 3 },
      };
      const reference = await gpu.computePipelineAsync({
        shader: (x) => `
        ${common}${bindings(x)}${pathtracing(settings, 0)}
        @compute @workgroup_size(8) fn main(@builtin(global_invocation_id) id:vec3u){
          let serial=id.x;initFixture(u32(output[serial*4u].x));referenceMode=true;beginSampling(vec2u(serial,2u),0u,2u,serial);rng_state=42u^serial;
          var hit:BVHIntersectionResult;let ray=Ray(vec3f(f32(serial)*.01,0,0),vec3f(0,0,-1));
          output[serial*4u+2u]=vec4f(tracePath(&hit,ray),0);
        }`,
      });
      const encoder = gpu.device.createCommandEncoder();
      const pass = encoder.beginComputePass();
      pass.setPipeline(reference.pipeline);
      reference.bindGroups.forEach((group, i) => pass.setBindGroup(i, group));
      pass.dispatchWorkgroups(1);
      pass.end();
      encoder.copyBufferToBuffer(output, 0, read, 128, output.size);
      encoder.copyBufferToBuffer(audit, 0, read, 128 + output.size, audit.size);
      gpu.device.queue.submit([encoder.finish()]);
      await read.mapAsync(GPUMapMode.READ);
      const mapped = read.getMappedRange();
      const values = new Float32Array(mapped, 128, output.size / 4);
      for (let i = 0; i < 8; i++) {
        expect(values[i * 16 + 7]).toBe(progressive && i === 0 ? 1 : 3);
        for (let c = 0; c < 3; c++)
          expect(values[i * 16 + 4 + c]).toBeCloseTo(values[i * 16 + 8 + c], 5);
      }
      expect(
        Array.from(new Uint32Array(mapped, 128 + output.size, 8)).reduce(
          (sum, count) => sum + count,
          0
        )
      ).toBeGreaterThan(0);
      read.unmap();
      expect(errors).toEqual([]);
    } finally {
      read.destroy();
      queue.dispose();
      output.destroy();
      audit.destroy();
      masks.destroy();
      gpu.dispose();
    }
  },
  60000
);
