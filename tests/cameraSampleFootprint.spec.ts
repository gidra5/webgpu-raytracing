import { expect, it } from 'vitest';
import { mat4, quat } from 'gl-matrix';
import { createGPU } from '../src/gpu';
import raygen from '../src/shaders/raygen';
import reprojection from '../src/shaders/reprojection';
import { defaultSettings, FovOrientation, ProjectionType } from '../src/store';

it('keeps endpoint camera draws in their source pixels after rotated f32 surface round trips', async () => {
  const settings = structuredClone(defaultSettings);
  Object.assign(settings.camera, {
    projectionType: ProjectionType.Perspective,
    fov: Math.PI / 2,
    fovOrientation: FovOrientation.Horizontal,
    circleOfConfusion: 0,
    near: 0.001,
    far: 1000,
  });
  const cases = [];
  for (const [w, h] of [
    [320, 180],
    [512, 512],
    [1920, 1080],
  ])
    for (const [x, y] of [
      [0, 0],
      [Math.floor(w * 0.28), Math.floor(h * 0.72)],
      [w - 3, h - 3],
    ])
      for (const unit of [0, 0.99999994, 0.5]) cases.push({ w, h, x, y, unit });
  const view = mat4.fromRotationTranslation(
      mat4.create(),
      quat.setAxisAngle(quat.create(), [0, 1, 0], 0.05656854),
      [0.2828427, 0, 2.5656854]
    ),
    inverse = mat4.invert(mat4.create(), view)!;
  const wgslMatrix = (m: mat4) =>
    'mat4x4f(' +
    Array.from(m, (v) => (Number.isInteger(v) ? v + '.' : String(v))).join(
      ','
    ) +
    ')';
  const gpu = await createGPU(
    document.createElement('canvas').getContext('webgpu')!
  );
  const out = gpu.createStorageBuffer(
      cases.length * 32,
      'Camera footprint round trips',
      GPUBufferUsage.COPY_SRC
    ),
    read = gpu.device.createBuffer({
      size: out.size,
      usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
    });
  gpu.device.pushErrorScope('validation');
  try {
    const job = gpu.computePipeline({
      shader: (x) => `
   struct Ray{pos:vec3f,dir:vec3f} struct HistorySample{position:vec3f,objectIdx:u32}
   const MISS_OBJECT=0xffffffffu;const jitter=vec2f(0);var<private> viewportf:vec2f;
   const view=${wgslMatrix(view)};const viewInvMatrix=${wgslMatrix(inverse)};
   fn sampleLensPosition(square:bool)->vec2f{return vec2f(0);}
   ${raygen(settings, true)}${reprojection(settings)}
   ${x.bindVarBuffer('storage', 'result:array<vec4f>', out)}
   @compute @workgroup_size(1) fn main(@builtin(global_invocation_id) id:vec3u){
    let cases=array<vec4u,${cases.length}>(${cases.map((c) => 'vec4u(' + [c.x, c.y, c.w, c.h].map((v) => v + 'u').join(',') + ')').join(',')});
    let units=array<f32,${cases.length}>(${cases.map((c) => (c.unit === 0 ? '0.' : String(c.unit))).join(',')});
    let c=cases[id.x];viewportf=vec2f(c.zw);let film=cameraSampleFilm(c.xy,vec2f(units[id.x]),1.);
    let ray=cameraRay(film,view);let point=ray.pos+ray.dir*((-4.-ray.pos.z)/ray.dir.z);let projected=projectHistorySample(HistorySample(point,0u));
    result[id.x*2u]=vec4f(projected.xy,film);let oldFilm=vec2f(c.xy)+.5+(vec2f(units[id.x])-.5);let oldRay=cameraRay(oldFilm,view);let oldPoint=oldRay.pos+oldRay.dir*((-4.-oldRay.pos.z)/oldRay.dir.z);
    result[id.x*2u+1u]=vec4f(projectHistorySample(HistorySample(oldPoint,0u)).xy,oldFilm);
   }`,
    });
    const encoder = gpu.device.createCommandEncoder();
    gpu.computePass(encoder, {}, (p) => {
      p.setPipeline(job.pipeline);
      job.bindGroups.forEach((g, i) => p.setBindGroup(i, g));
      p.dispatchWorkgroups(cases.length);
    });
    encoder.copyBufferToBuffer(out, read);
    gpu.device.queue.submit([encoder.finish()]);
    await read.mapAsync(GPUMapMode.READ);
    const validation = await gpu.device.popErrorScope();
    expect(validation?.message ?? '').toBe('');
    const values = new Float32Array(read.getMappedRange());
    let oldFailures = 0;
    cases.forEach((c, i) => {
      expect(
        [Math.floor(values[i * 8]), Math.floor(values[i * 8 + 1])],
        JSON.stringify(c)
      ).toEqual([c.x, c.y]);
      oldFailures += Number(
        Math.floor(values[i * 8 + 4]) !== c.x ||
          Math.floor(values[i * 8 + 5]) !== c.y
      );
    });
    expect(
      oldFailures,
      'fixture must reproduce the unguarded ownership error'
    ).toBeGreaterThan(0);
  } finally {
    read.destroy();
    gpu.dispose();
  }
});
