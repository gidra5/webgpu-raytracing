import { it, expect } from 'vitest';
import { createGPU } from '../src/gpu';
import { directionalSamplesShader } from '../src/shaders/directionalSamples';
import { completeJobIntegratorWGSL } from '../src/rays/integrator';
import { SkyboxType, VisibilityMode } from '../src/store';

it('keeps the resampled camera integrator identical when graph jobs are disabled', () => {
  const shader = (
    keepInterface: boolean,
    bounces: number,
    resampled: boolean
  ) =>
    completeJobIntegratorWGSL({
      bounces,
      keepInterface,
      resampled,
      progressive: false,
      lightCount: 0,
      emitterCount: 1,
      environment: false,
      skybox: SkyboxType.None,
      visibilityMode: VisibilityMode.Off,
    });
  expect(shader(false, 8, true)).toBe(shader(true, 8, true));
  expect(shader(false, 8, false)).not.toBe(shader(true, 8, false));
  expect(shader(false, 2, false)).toBe(shader(true, 2, false));
});

function fn(source: string, name: string) {
  const start = source.indexOf(`fn ${name}(`);
  let end = source.indexOf('{', start) + 1,
    depth = 1;
  if (start < 0) throw Error(name);
  while (depth && end < source.length) {
    if (source[end] === '{') depth++;
    if (source[end] === '}') depth--;
    end++;
  }
  return source.slice(start, end);
}

it('reuses Lambertian direct lighting across views and preserves cached emission without double-counting it in the parent path', async () => {
  const directional = directionalSamplesShader();
  const commit = fn(
    completeJobIntegratorWGSL({
      bounces: 2,
      progressive: false,
      lightCount: 0,
      emitterCount: 1,
      environment: false,
      skybox: SkyboxType.None,
      visibilityMode: VisibilityMode.Off,
    }),
    'waveCommit'
  );
  const gpu = await createGPU(new OffscreenCanvas(1, 1).getContext('webgpu')!);
  const errors: string[] = [];
  gpu.device.addEventListener('uncapturederror', (e) =>
    errors.push(e.error.message)
  );
  const output = gpu.createStorageBuffer(
    8 * 16,
    'Directional PBR estimates',
    GPUBufferUsage.COPY_SRC
  );
  const read = gpu.device.createBuffer({
    size: output.size,
    usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST,
  });
  try {
    const pipeline = gpu.computePipeline({
      shader: (x) => `
      struct SpecularConnection{origin:vec3f,direction:vec3f,weight:vec3f,direct:vec3f,face:u32,object:u32,state:u32,frame:u32}
      struct HistorySample{connection:SpecularConnection,birth:u32,directionUpdates:u32,directionObservations:u32,position:vec3f,direction:vec3f,contribution:vec3f,directionDirect:vec3f,directionOutgoing:vec3f,directionTransport:vec3f,directionPDF:f32,faceIdx:u32,objectIdx:u32,frontFace:u32,priority:u32,weight:f32}
      struct Surface{emission:vec3f,normal:vec3f,metallic:f32}
      struct Face{materialIdx:u32}const faces=array<Face,1>(Face(0u));
      struct Material{metallic:f32,roughness:f32,transmission:f32,textureLayers:vec4i}
      var<private> materials:array<Material,1>;
      ${directional.match(/struct DirectionalObservation\{[^}]*\}/)![0]}
      const viewMatrix=mat4x4f(vec4f(1,0,0,0),vec4f(0,1,0,0),vec4f(0,0,1,0),vec4f(0,0,1,1));
      var<private> surface:Surface;
      fn directionalSurface(sample:HistorySample)->Surface{return surface;}
      fn brdf(s:Surface,outgoing:vec3f,incoming:vec3f)->vec3f{return vec3f(1);}
      ${['directionalSameView', 'directionalEligibility', 'directionalEligible', 'directionalObservation', 'directionalPresented'].map((n) => fn(directional, n)).join('\n')}
      struct Vertex{point:vec4f,identity:vec4u,local:vec4f,edge:vec4f,emission:vec4f,outgoing:vec4f,transport:vec4f}
      struct JobData{vertices:array<Vertex,2>,stage:vec4u,terminal:vec4f,hitIds:vec4u,metadata:vec4u}
      struct Job{data:JobData,selected:u32,serial:u32}
      var<private> rayJob:Job;
      ${x.bindVarBuffer('storage', 'output:array<vec4f>', output)}
      fn rayPublishObservation(slot:u32){output[slot]=vec4f(rayJob.data.vertices[1].emission.xyz,rayJob.data.terminal.x);}
      const CACHE_NONE=0xffffffffu;const f32max=3.402823e38;
      const CONNECTION_DEPTH=0x00ffffffu;const CONNECTION_DELTA=0x20000000u;const CONNECTION_CLOSED=0x40000000u;const CONNECTION_RESOLVED=0x80000000u;const SPECULAR_UPDATE=0x80000000u;
      fn connectionPending(c:SpecularConnection)->bool{return c.state!=0u&&(c.state&0xc0000000u)==0u;}
      struct Frame{counter:u32}var<private> frame:Frame;
      var<private> rayConnectionActive:bool;struct RayConnectionSource{position:vec3f,face:u32,object:u32,side:u32,priority:u32,birth:u32,value:vec3f,direct:vec3f,direction:vec3f,pdf:f32,outgoing:vec3f,transport:vec3f,connection:SpecularConnection}var<private> rayConnectionSource:RayConnectionSource;var<private> rayCachedConnection:SpecularConnection;
      var<private> childDirect:vec3f;var<private> rootValue:vec3f;
      fn connectionReflective(face:u32)->bool{return false;}
      fn directionalUnpack(p:vec2f)->vec3f{return vec3f(0,0,1);}
      fn independent1D(d:u32)->f32{return 0.;}
      fn rescueWriteFresh(slot:u32,sample:HistorySample){}
      fn rayPublishVertex(slot:u32,vertex:u32,kind:u32,receiver:u32,serial:u32,point:vec4f,identity:vec4u,value:vec3f,direction:vec3f,pdf:f32,direct:vec3f,outgoing:vec3f,transport:vec3f,c:SpecularConnection){if vertex==1u{childDirect=direct;}else{rootValue=direct+rayJob.data.vertices[0].edge.xyz*value;}}
      fn rayReleaseObservation(kind:u32,serial:u32){output[serial]=vec4f(childDirect,rootValue.x);}
      ${commit}
      @compute @workgroup_size(1)fn main(){
        materials[0].roughness=.18;materials[0].textureLayers=vec4i(-1);
        surface=Surface(vec3f(0),vec3f(0,0,1),-1.);
        var s:HistorySample;s.direction=vec3f(0,0,1);s.directionPDF=1.;s.directionOutgoing=vec3f(1,0,0);s.directionDirect=vec3f(.5,.25,.125);
        let lambert=directionalObservation(s);output[0]=vec4f(directionalPresented(s),f32(lambert.hasDirect));
        surface.metallic=1.;let glossy=directionalObservation(s);output[1]=vec4f(directionalPresented(s),f32(glossy.hasDirect));
        s.directionPDF=-1.;s.contribution=vec3f(3);s.directionTransport=vec3f(1./3.);s.directionDirect=vec3f(0);
        output[2]=vec4f(directionalPresented(s),f32(directionalEligible(s)));
        s.directionOutgoing=vec3f(0,0,1);output[3]=vec4f(directionalPresented(s),f32(directionalEligible(s)));
        // The parent already estimated this emitter with NEE. The child's
        // cached observation still needs its own self-emission.
        rayJob.data.stage.w=2u;rayJob.data.vertices[0].local=vec4f(1,1,1,0);rayJob.data.vertices[0].edge=vec4f(1,1,1,1);
        rayJob.data.vertices[0].transport=vec4f(.25,.25,.25,0);
        rayJob.data.vertices[1].emission=vec4f(1,1,1,0);rayJob.data.vertices[1].edge=vec4f(0,0,0,-1);rayJob.serial=4u;waveCommit(4u);
        // A delta predecessor includes emission directly; do not add it twice.
        rayJob.data.vertices[0].local=vec4f(0);rayJob.data.vertices[0].edge=vec4f(1,1,1,-1);
        // The local BSDF gain and the streamed segment gain are separate.
        rayJob.data.vertices[0].transport=vec4f(1,1,1,0);
        rayJob.data.vertices[1].local=vec4f(1,1,1,0);rayJob.data.vertices[1].emission=vec4f(1,1,1,0);rayJob.data.terminal=vec4f(0);rayJob.serial=5u;waveCommit(5u);
        s.directionPDF=1.;materials[0].metallic=0.;materials[0].transmission=1.;output[6]=vec4f(f32(directionalEligible(s)));
        materials[0].metallic=1.;materials[0].transmission=0.;materials[0].roughness=0.;output[7]=vec4f(f32(directionalEligible(s)));
      }`,
    });
    const encoder = gpu.device.createCommandEncoder();
    gpu.computePass(encoder, {}, (pass) => {
      pass.setPipeline(pipeline.pipeline);
      pipeline.bindGroups.forEach((g, i) => pass.setBindGroup(i, g));
      pass.dispatchWorkgroups(1);
    });
    encoder.copyBufferToBuffer(output, read);
    gpu.device.queue.submit([encoder.finish()]);
    await read.mapAsync(GPUMapMode.READ);
    const data = new Float32Array(read.getMappedRange());
    expect(errors).toEqual([]);
    expect(Array.from(data.slice(0, 4))).toEqual([0.5, 0.25, 0.125, 1]);
    expect(Array.from(data.slice(4, 8))).toEqual([0, 0, 0, 0]);
    expect(Array.from(data.slice(8, 12))).toEqual([0, 0, 0, 0]);
    expect(Array.from(data.slice(12, 16))).toEqual([1, 1, 1, 1]);
    expect(Array.from(data.slice(16, 20))).toEqual([1, 1, 1, 1]);
    expect(Array.from(data.slice(20, 24))).toEqual([1, 1, 1, 1]);
    expect(Array.from(data.slice(24, 32))).toEqual(Array(8).fill(0));
  } finally {
    read.unmap();
    read.destroy();
    output.destroy();
    gpu.dispose();
  }
});

it('evaluates changed-view optical observations once and rejects unusable samples before shading', async () => {
  const directional = directionalSamplesShader(true);
  const gpu = await createGPU(new OffscreenCanvas(1, 1).getContext('webgpu')!);
  const errors: string[] = [];
  gpu.device.addEventListener('uncapturederror', (event) =>
    errors.push(event.error.message)
  );
  const cases = 10;
  // Each case writes value/hasDirect, direct/valid, optical calls, shading calls.
  const output = gpu.createStorageBuffer(
    cases * 4 * 16,
    'Directional optical observation regression',
    GPUBufferUsage.COPY_SRC
  );
  const read = gpu.device.createBuffer({
    size: output.size,
    usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST,
  });
  try {
    const pipeline = gpu.computePipeline({
      shader: (x) => `
      struct SpecularConnection{state:u32}
      struct HistorySample{connection:SpecularConnection,position:vec3f,direction:vec3f,directionOutgoing:vec3f,directionDirect:vec3f,directionTransport:vec3f,contribution:vec3f,directionPDF:f32,faceIdx:u32}
      struct Surface{emission:vec3f,normal:vec3f,metallic:f32}
      struct Face{materialIdx:u32}const faces=array<Face,1>(Face(0u));
      struct Material{metallic:f32,roughness:f32,transmission:f32,textureLayers:vec4i}
      var<private> materials:array<Material,1>;
      ${directional.match(/struct DirectionalObservation\{[^}]*\}/)![0]}
      struct OpticalEvaluation{radiance:vec3f,valid:bool,eligible:bool}
      const viewMatrix=mat4x4f(vec4f(1,0,0,0),vec4f(0,1,0,0),vec4f(0,0,1,0),vec4f(0,0,1,1));
      var<private> opticalValid:bool;var<private> opticalEligible:bool;
      var<private> evaluations:u32;var<private> checks:u32;
      var<private> surfaces:u32;var<private> brdfs:u32;
      fn connectionPending(c:SpecularConnection)->bool{return c.state==1u;}
      fn opticalEvaluate(s:HistorySample,p:vec3f,outgoing:vec3f)->OpticalEvaluation{evaluations++;return OpticalEvaluation(vec3f(4,5,6),opticalValid,opticalEligible);}
      fn opticalCanReproject(s:HistorySample,p:vec3f,outgoing:vec3f)->bool{checks++;return opticalValid;}
      fn directionalSurface(s:HistorySample)->Surface{surfaces++;return Surface(vec3f(0),vec3f(0,0,1),materials[0].metallic);}
      fn brdf(s:Surface,outgoing:vec3f,incoming:vec3f)->vec3f{brdfs++;return vec3f(2,3,4);}
      ${['directionalSameView', 'directionalEligibility', 'directionalObservation'].map((name) => fn(directional, name)).join('\n')}
      ${x.bindVarBuffer('storage', 'output:array<vec4f>', output)}
      fn observe(index:u32,s:HistorySample){
        evaluations=0u;checks=0u;surfaces=0u;brdfs=0u;
        let observation=directionalObservation(s);
        output[4u*index]=vec4f(observation.value,f32(observation.hasDirect));
        output[4u*index+1u]=vec4f(observation.direct,f32(observation.valid));
        output[4u*index+2u]=vec4f(f32(evaluations),f32(checks),0,0);
        output[4u*index+3u]=vec4f(f32(surfaces),f32(brdfs),0,0);
      }
      @compute @workgroup_size(1)fn main(){
        materials[0]=Material(1.,0.,0.,vec4i(-1));
        var s:HistorySample;s.direction=vec3f(0,0,1);s.directionOutgoing=vec3f(1,0,0);s.directionPDF=-2.;
        s.contribution=vec3f(2,4,6);s.directionTransport=vec3f(.25,.5,1);s.directionDirect=vec3f(.125,.25,.5);
        opticalValid=true;opticalEligible=true;observe(0u,s); // Changed-view delta, accepted optical map.
        opticalValid=false;opticalEligible=false;observe(1u,s); // Rejected map cannot count as an observation.
        materials[0].metallic=.5;materials[0].roughness=.25;s.directionPDF=2.;
        observe(2u,s); // Continuous proposal falls back to ordinary BRDF reweighting.
        s.connection.state=1u;opticalValid=true;observe(3u,s);
        s.connection.state=0u;materials[0].metallic=0.;materials[0].transmission=1.;observe(4u,s);
        materials[0].metallic=1.;materials[0].transmission=0.;materials[0].roughness=0.;observe(5u,s);
        s.directionPDF=-2.;s.directionOutgoing=vec3f(0,0,1);observe(6u,s); // Exact view, delta.
        s.directionPDF=2.;materials[0].metallic=.5;materials[0].roughness=.25;observe(7u,s); // Exact view, continuous.
        s.directionPDF=0.;observe(8u,s);
        // Preserve the existing stored-value fallback when the domain is
        // eligible but radiance evaluation fails, without another map walk.
        s.directionPDF=-2.;s.directionOutgoing=vec3f(1,0,0);opticalValid=false;opticalEligible=true;observe(9u,s);
      }`,
    });
    const encoder = gpu.device.createCommandEncoder();
    gpu.computePass(encoder, {}, (pass) => {
      pass.setPipeline(pipeline.pipeline);
      pipeline.bindGroups.forEach((group, i) => pass.setBindGroup(i, group));
      pass.dispatchWorkgroups(1);
    });
    encoder.copyBufferToBuffer(output, read);
    gpu.device.queue.submit([encoder.finish()]);
    await read.mapAsync(GPUMapMode.READ);
    const data = new Float32Array(read.getMappedRange());
    const record = (index: number) =>
      Array.from(data.slice(index * 16, (index + 1) * 16));
    expect(errors).toEqual([]);
    expect(record(0)).toEqual([4, 5, 6, 1, 0, 0, 0, 1, 1, 0, 0, 0, 0, 0, 0, 0]);
    expect(record(1)).toEqual([0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0]);
    expect(record(2)).toEqual([
      2, 6, 12, 0, 0.125, 0.25, 0.5, 1, 1, 0, 0, 0, 1, 1, 0, 0,
    ]);
    // Pending chains and impossible positive-PDF delta packets do no optics,
    // surface lookup or BRDF work, and cannot dilute valid observations.
    for (const index of [3, 4, 5, 8])
      expect(record(index)).toEqual(Array(16).fill(0));
    expect(record(6)).toEqual([
      0.5, 2, 6, 1, 0.125, 0.25, 0.5, 1, 0, 0, 0, 0, 1, 0, 0, 0,
    ]);
    expect(record(7)).toEqual([
      2, 6, 12, 1, 0.125, 0.25, 0.5, 1, 0, 0, 0, 0, 1, 1, 0, 0,
    ]);
    expect(record(9)).toEqual([
      0.5, 2, 6, 1, 0.125, 0.25, 0.5, 1, 1, 0, 0, 0, 1, 0, 0, 0,
    ]);
  } finally {
    read.unmap();
    read.destroy();
    output.destroy();
    gpu.dispose();
  }
});
