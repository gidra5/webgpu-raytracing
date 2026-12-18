import { shutterScene, shutterPose } from '../src/shaders/shutterScene';
import { expect, it } from 'vitest';
import { createRoot } from 'solid-js';
import { createStore } from 'solid-js/store';
import { vec3 } from 'gl-matrix';
import { createGPU } from '../src/gpu';
import { createMotionBlur } from '../src/motionBlur';
import { createMotionExposure } from '../src/motionExposure';
import { motionTracingShader } from '../src/shaders/motionTracing';
import bvh from '../src/shaders/bvh';
import { createSceneUploader } from '../src/scene/upload';
import { uploadTextures } from '../src/scene/textures';
import { createFace, type Model } from '../src/scene/geometry';
import type { SceneAsset } from '../src/scene/gltf';
import { facesBVH } from '../src/bv';
import { defaultSettings, ProjectionType, SkyboxType } from '../src/store';
import { readTexture } from './support/readTexture';

function quad(
  name: string,
  z: number,
  size: number,
  materialIdx: number
): Model {
  const vertices = [
    vec3.fromValues(-size, -size, z),
    vec3.fromValues(size, -size, z),
    vec3.fromValues(size, size, z),
    vec3.fromValues(-size, size, z),
  ];
  const faces = [
    [0, 1, 2],
    [0, 2, 3],
  ].map((indices, idx) =>
    createFace({
      idx,
      materialIdx,
      p0: vertices[indices[0]],
      p1: vertices[indices[1]],
      p2: vertices[indices[2]],
      points: indices.map((position) => ({
        position,
        normal: 0,
        texture: 0,
      })) as any,
    })
  );
  return {
    name,
    vertices,
    faces,
    normals: [vec3.fromValues(0, 0, 1)],
    uvs: [vec3.create()],
    bvh: facesBVH(faces, vertices),
  };
}

it('traces reevaluated deforming geometry and shutter-time occlusion without retained lighting', async () => {
  const gpu = await createGPU(
    document.createElement('canvas').getContext('webgpu')!
  );
  const foreground = quad('Deforming foreground', -2, 1, 0),
    background = quad('Background', -4, 100, 1);
  const rest = foreground.vertices.map((v) => vec3.clone(v));
  const scene: SceneAsset = {
    name: 'Shutter occlusion',
    models: [foreground, background],
    materials: [
      { name: 'Red', color: vec3.create(), emission: vec3.fromValues(2, 0, 0) },
      {
        name: 'Blue',
        color: vec3.create(),
        emission: vec3.fromValues(0, 0, 3),
      },
    ],
    evaluate: (_clip, time) => {
      const shift = (time - 0.5) * 20;
      foreground.vertices.forEach((v, i) => {
        v[0] = rest[i][0] + shift;
      });
      foreground.faces = [
        [0, 1, 2],
        [0, 2, 3],
      ].map((indices, idx) =>
        createFace({
          idx,
          materialIdx: 0,
          p0: foreground.vertices[indices[0]],
          p1: foreground.vertices[indices[1]],
          p2: foreground.vertices[indices[2]],
          points: indices.map((position) => ({
            position,
            normal: 0,
            texture: 0,
          })) as any,
        })
      );
      foreground.bvh = facesBVH(foreground.faces, foreground.vertices);
      return 'geometry';
    },
  };
  const uploader = createSceneUploader(gpu);
  const geometry = await uploader.loadModelsToBuffers(
    scene.models,
    scene.materials
  );
  const materials = await uploader.loadMaterialsToBuffers(scene.materials);
  const interval = shutterScene(gpu, {
    models: geometry.modelsBuffer,
    bvh: geometry.bvhBuffer,
    faces: geometry.facesBuffer,
    normals: geometry.normalsBuffer,
    materials: materials.materialsBuffer,
  })!;
  const textures = await uploadTextures(gpu);
  const sampler = gpu.device.createSampler();
  const input = gpu.createTexture(
    { width: 8, height: 4, depthOrArrayLayers: 2 },
    { usage: GPUTextureUsage.STORAGE_BINDING }
  );
  let dispose = () => {};
  const blur = createRoot((cleanup) => {
    dispose = cleanup;
    const [settings] = createStore({
      ...structuredClone(defaultSettings),
      camera: {
        ...defaultSettings.camera,
        projectionType: ProjectionType.Orthographic,
        orthographicSize: 4,
        circleOfConfusion: 0,
      },
      skybox: SkyboxType.None,
      gi: { ...defaultSettings.gi, enabled: false, bouncesDepth: 1 },
      motionBlur: {
        ...defaultSettings.motionBlur,
        enabled: true,
        sampleTrue: true,
        controlVariate: 0,
      },
    });
    return createMotionBlur(
      gpu,
      settings,
      () => ({ texture: input, normalized: true }),
      {
        models: geometry.modelsBuffer,
        shader: () =>
          `fn motionVector(p:vec2i,layer:u32,valid:bool)->vec4f{return vec4f(0);}`,
      },
      (x) =>
        motionTracingShader(
          settings,
          {
            textures: textures.textures.length,
            materials: 2,
            lights: 0,
            emitterOffset: geometry.emitterOffset,
            emitters: geometry.emitterCount,
          },
          {
            interval: interval.bindings(x),
            bindings: `
        ${x.bindVarBuffer('read-only-storage', 'faces:array<Face>', geometry.facesBuffer)}
        ${x.bindVarBuffer('read-only-storage', 'normals:array<vec3f>', geometry.normalsBuffer)}
        ${x.bindVarBuffer('read-only-storage', 'uvs:array<vec2f>', geometry.uvsBuffer)}
        ${x.bindVarBuffer('read-only-storage', 'materials:array<Material>', materials.materialsBuffer)}
        ${x.bindVarBuffer('read-only-storage', 'models:array<Model>', geometry.modelsBuffer)}
        ${x.bindVarBuffer('read-only-storage', 'bvh:array<BoundingVolume>', geometry.bvhBuffer)}
        ${x.bindVarBuffer('read-only-storage', 'bvhFaces:array<u32>', geometry.bvhFacesBuffer)}
        ${x.bindTexture('materialTextures', 'float', textures.textures[0], true)}
        ${x.bindSampler('materialSampler', 'filtering', sampler)}
      `,
            traversal: bvh(
              geometry.tlasOffset,
              geometry.meshStackDepth,
              geometry.instanceStackDepth
            ),
            scene: `fn scene(ray:Ray,i:Interval)->BVHIntersectionResult{return rayIntersectBVH(ray,i);}
        fn primaryCameraInterval(ray:Ray)->Interval{return Interval(${settings.camera.near},${settings.camera.far});}
        fn primaryScene(ray:Ray,i:Interval)->BVHIntersectionResult{return scene(ray,i);}
        fn sceneAnyHit(ray:Ray,d:f32)->bool{return rayIntersectBVHAnyHit(ray,d);}`,
            skybox: `fn sampleSkybox(dir:vec3f)->vec3f{return vec3f(0);}fn sampleSkyboxBackground(dir:vec3f)->vec3f{return vec3f(0);}`,
            aperture: `fn aperturePosition(uv:vec2f,weighted:bool)->vec2f{return vec2f(0);}`,
            environment: false,
          }
        )
    );
  });
  const exposure = createMotionExposure(
    scene,
    { clip: 0, time: 0.5, speed: 1, loop: false, followCamera: false },
    { position: [0, 0, 0], orientation: [0, 0, 0, 1] },
    undefined,
    1 / 60,
    60,
    geometry.updateGeometry,
    materials.updateLights
  );
  gpu.device.pushErrorScope('validation');
  try {
    for (const time of [0, 0.5, 1]) {
      const view = exposure.at(time - 0.5);
      const encoder = gpu.device.createCommandEncoder();
      interval.capture(encoder);
      blur.encodeTrace(encoder, time, view, 123);
      blur.encodeSample(encoder, time, 0);
      gpu.device.queue.submit([encoder.finish()]);
      const pixels = await readTexture(gpu, blur.output()!);
      const error = await gpu.device.popErrorScope();
      gpu.device.pushErrorScope('validation');
      expect(error?.message).toBeUndefined();
      const at = (layer: number) =>
        Array.from(
          pixels.slice(
            ((layer * 4 + 2) * 8 + 4) * 4,
            ((layer * 4 + 2) * 8 + 4) * 4 + 3
          )
        );
      expect(at(0)).toEqual(time === 0.5 ? [2, 0, 0] : [0, 0, 3]);
      expect(at(1)).toEqual(time === 0.5 ? [0, 0, 3] : [0, 0, 0]);
    }
    // One interval spans the whole motion. At both endpoints the front
    // quad is outside the viewport, so a red hit proves per-ray evaluation.
    const start = shutterPose(exposure.at(-0.5));
    const copy = gpu.device.createCommandEncoder();
    interval.capture(copy);
    gpu.device.queue.submit([copy.finish()]);
    const view = exposure.at(0.5);
    const trace = gpu.device.createCommandEncoder();
    blur.encodeTrace(trace, 0.5, view, 123, {
      camera: { from: start, to: shutterPose(view), span: 1 },
      stream: 37,
      cohort: 0,
      strata: 1,
      interval: { segments: 1, padding: 0 },
    });
    gpu.device.queue.submit([trace.finish()]);
    const tex = [...gpu.resources].find(
      (r) => r.label === 'Motion blur shutter sample'
    ) as GPUTexture;
    const samples = await readTexture(gpu, tex);
    const times = new Set<number>();
    let hits = 0;
    for (let p = 0; p < 32; p++) {
      const t = samples[4 * p + 3];
      times.add(t);
      if (samples[4 * p] > 1) {
        hits++;
        expect(Math.abs(20 * (t - 0.5) - 0.5 * ((p % 8) - 3.5))).toBeLessThan(
          1.251
        );
      }
    }
    expect(times.size).toBe(32);
    expect(hits).toBeGreaterThan(0);
    expect((await gpu.device.popErrorScope())?.message).toBeUndefined();
  } finally {
    exposure.restore();
    expect(foreground.vertices.map((v) => Array.from(v))).toEqual(
      rest.map((v) => Array.from(v))
    );
    dispose();
    gpu.dispose();
  }
}, 120000);
