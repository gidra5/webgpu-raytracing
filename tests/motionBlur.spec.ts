import { readTexture } from './support/readTexture';
import { expect, it } from 'vitest';
import { createRoot, createSignal } from 'solid-js';
import { createStore } from 'solid-js/store';
import { mat4 } from 'gl-matrix';
import { createGPU } from '../src/gpu';
import { createMotionBlur } from '../src/motionBlur';
import { motionVectorShader } from '../src/shaders/motionBlur';
import { bloomReprojectionTypes } from '../src/shaders/bloomReprojection';
import {
  classifySettings,
  defaultSettings,
  normalizeSettings,
  ProjectionType,
  FovOrientation,
} from '../src/store';

it('validates motion blur controls and preserves traced samples', () => {
  expect(classifySettings({ motionBlur: { enabled: true, samples: 32 } })).toBe(
    'display'
  );
  expect(
    normalizeSettings(defaultSettings, {
      motionBlur: {
        shutterAngle: 500,
        maxRadius: -1,
        samples: 100,
        depthThreshold: -1,
        trueSamples: 0,
        controlVariate: 2,
        frameRate: 0,
      },
    }).motionBlur
  ).toMatchObject({
    shutterAngle: 360,
    maxRadius: 0,
    samples: 64,
    depthThreshold: 0,
    trueSamples: 1,
    controlVariate: 1,
    frameRate: 1,
  });
  for (const patch of [
    { enabled: 1 },
    { samples: '16' },
    { shutterAngle: NaN },
    { maxRadius: Infinity },
    { sampleTrue: 1 },
    { trueSamples: NaN },
    { frameRate: Infinity },
  ]) {
    expect(() =>
      normalizeSettings(defaultSettings, { motionBlur: patch as any })
    ).toThrow();
  }
});

it('gathers HDR along motion, rejects depth edges, isolates layers and releases resources', async () => {
  const gpu = await createGPU(
    document.createElement('canvas').getContext('webgpu')!
  );
  const width = 13,
    height = 3,
    layers = 2;
  const pixels = new Float32Array(width * height * layers * 4);
  const velocities = new Float32Array(pixels.length);
  for (let layer = 0; layer < layers; layer++)
    for (let y = 0; y < height; y++)
      for (let x = 0; x < width; x++) {
        const i = ((layer * height + y) * width + x) * 4;
        pixels.set([x === 6 ? 4 : 0, 0, 0, 4], i);
        velocities.set([10, 0, layer === 1 && x >= 6 ? 3 : 2, 1], i);
      }
  const size = { width, height, depthOrArrayLayers: layers };
  const texture = (data: Float32Array) =>
    gpu.createTexture(
      { ...size, data },
      { usage: GPUTextureUsage.STORAGE_BINDING }
    );
  const input = texture(pixels),
    vectors = texture(velocities);
  const models = gpu.createStorageBuffer(
    16,
    'Test instances',
    GPUBufferUsage.COPY_SRC
  );
  let dispose = () => {};
  const { blur, setSettings, setNormalized } = createRoot((cleanup) => {
    dispose = cleanup;
    const [settings, setSettings] = createStore(
      structuredClone(defaultSettings)
    );
    const [normalized, setNormalized] = createSignal(false);
    setSettings('bloom', 'enabled', false);
    setSettings('motionBlur', {
      enabled: true,
      sampleTrue: false,
      shutterAngle: 360,
      samples: 32,
    });
    return {
      setSettings,
      setNormalized,
      blur: createMotionBlur(
        gpu,
        settings,
        () => ({ texture: input, normalized: normalized() }),
        {
          models,
          shader: (x) => `
          ${x.bindStorageTexture('testVectors', 'read-only', vectors, true)}
          fn motionVector(p:vec2i,layer:u32,valid:bool)->vec4f {
            var v=textureLoad(testVectors,p,layer);
            if !valid{v=vec4f(0,0,v.z,v.w);}
            return v;
          }
        `,
        }
      ),
    };
  });
  gpu.device.pushErrorScope('validation');
  const frame = async (scale=1) => {
    const encoder = gpu.device.createCommandEncoder();
    blur.encode(encoder,scale);
    gpu.device.queue.submit([encoder.finish()]);
    return readTexture(gpu, blur.output()!);
  };
  const at = (data: Float32Array, x: number, layer = 0, channel = 0) =>
    data[((layer * height + 1) * width + x) * 4 + channel];
  try {
    const first = await frame();
    expect(at(first, 6)).toBe(1);
    expect(at(first, 5)).toBe(0);
    const resources = [...gpu.resources].filter((r) =>
      r.label.startsWith('Motion blur ')
    );
    const moving = await frame();
    expect(at(moving, 5)).toBeGreaterThan(0);
    expect(at(moving, 6)).toBeLessThan(1);
    expect(at(moving, 5, 1)).toBe(0);
    expect(at(moving, 6, 1)).toBeGreaterThan(0);
    expect([...moving].every(Number.isFinite)).toBe(true);
    // A stationary frame must not use vectors from the preceding move.
    expect(await frame(0)).toEqual(first);
    expect(await frame()).toEqual(moving);
    setSettings('motionBlur', 'depthThreshold', 1);
    expect(at(await frame(), 5, 1)).toBeGreaterThan(0);
    setSettings('motionBlur', 'maxRadius', 1);
    expect(at(await frame(), 3)).toBe(0);
    setSettings('motionBlur', 'shutterAngle', 0);
    const zero = await frame();
    expect(at(zero, 6)).toBe(1);
    expect(at(zero, 5)).toBe(0);
    setNormalized(true);
    expect(at(await frame(), 6)).toBe(4);
    setNormalized(false);
    expect(
      [...gpu.resources].filter((r) => r.label.startsWith('Motion blur '))
    ).toEqual(resources);
    setSettings('motionBlur', 'enabled', false);
    expect(blur.output()).toBeUndefined();
    expect(
      [...gpu.resources].some((r) => r.label.startsWith('Motion blur '))
    ).toBe(false);
    setSettings('motionBlur', { enabled: true, shutterAngle: 360 });
    expect(at(await frame(), 6)).toBe(1); // Re-enabling has no previous-frame motion.
    expect((await gpu.device.popErrorScope())?.message).toBeUndefined();
  } finally {
    dispose();
    gpu.dispose();
  }
}, 120000);

it('projects camera and rigid object motion without lens jitter and ignores background translation', async () => {
  const gpu = await createGPU(
    document.createElement('canvas').getContext('webgpu')!
  );
  const output = gpu.createTexture(
    { width: 1, height: 1 },
    { usage: GPUTextureUsage.STORAGE_BINDING | GPUTextureUsage.COPY_SRC }
  );
  const currentView = gpu.createUniformBuffer(64),
    previousView = gpu.createUniformBuffer(64),
    frame = gpu.createUniformBuffer(16);
  const currentModel = gpu.createStorageBuffer(
      128,
      undefined,
      GPUBufferUsage.COPY_DST
    ),
    previousModel = gpu.createStorageBuffer(
      128,
      undefined,
      GPUBufferUsage.COPY_DST
    );
  const identity = mat4.create();
  const packModel = (world: mat4) =>
    new Float32Array([...world, ...mat4.invert(mat4.create(), world)]);
  gpu.device.pushErrorScope('validation');
  try {
    for (const projectionType of [
      ProjectionType.Orthographic,
      ProjectionType.Perspective,
      ProjectionType.Panini,
      ProjectionType.Fisheye,
    ]) {
      for (const circleOfConfusion of [0, 0.1]) {
        const settings = normalizeSettings(defaultSettings, {
          camera: {
            projectionType,
            circleOfConfusion,
            fovOrientation: FovOrientation.Horizontal,
            orthographicSize: 8,
          },
        });
        const pipeline = gpu.computePipeline({
          shader: (x) => `
          const viewport=vec2u(16,12);const MISS_OBJECT=0xffffffffu;
          struct HistorySample{position:vec3f,objectIdx:u32,lens:vec2f}
          struct Model{world:mat4x4f,inverseWorld:mat4x4f}
          struct Frame{valid:u32,background:u32}
          ${bloomReprojectionTypes}
          ${x.bindVarBuffer('uniform', 'testFrame:Frame', frame)}
          ${x.bindVarBuffer('uniform', 'viewInvMatrix:mat4x4f', currentView)}
          ${x.bindVarBuffer('uniform', 'previousViewInvMatrix:mat4x4f', previousView)}
          ${x.bindVarBuffer('read-only-storage', 'models:array<Model>', currentModel)}
          ${x.bindVarBuffer('read-only-storage', 'motionPreviousModels:array<Model>', previousModel)}
          ${x.bindStorageTexture('outputImage', 'write-only', output, true)}
          fn bloomCurrentSurface(p:vec2i,layer:u32)->BloomSurface {
            if testFrame.background!=0u{return BloomSurface(vec3f(0,0,-1),MISS_OBJECT,vec3f(0),1u,vec2f(0));}
            return BloomSurface((models[0].world*vec4f(0,0,-4,1)).xyz,0u,vec3f(0,0,1),1u,vec2f(0.25,-0.1));
          }
          ${motionVectorShader(settings)}
          @compute @workgroup_size(1)
          fn main(){textureStore(outputImage,vec2i(0),0,motionVector(vec2i(8,6),0,testFrame.valid!=0u));}
        `,
        });
        const run = async (valid = true, background = false) => {
          gpu.writeBuffer(
            frame,
            0,
            new Uint32Array([Number(valid), Number(background), 0, 0])
          );
          const encoder = gpu.device.createCommandEncoder();
          gpu.computePass(encoder, {}, (pass) => {
            pass.setPipeline(pipeline.pipeline);
            pass.setBindGroup(0, pipeline.bindGroups[0]);
            pass.dispatchWorkgroups(1);
          });
          gpu.device.queue.submit([encoder.finish()]);
          return Array.from(await readTexture(gpu, output));
        };
        gpu.writeBuffer(currentModel, 0, packModel(identity));
        gpu.writeBuffer(previousModel, 0, packModel(identity));
        gpu.writeBuffer(currentView, 0, new Float32Array(identity));
        gpu.writeBuffer(previousView, 0, new Float32Array(identity));
        expect((await run()).slice(0, 2)).toEqual([0, 0]);
        const pan = mat4.fromTranslation(mat4.create(), [-0.5, 0, 0]);
        gpu.writeBuffer(currentView, 0, new Float32Array(pan));
        expect((await run(false)).slice(0, 2)).toEqual([0, 0]);
        const camera = await run();
        expect(camera[0]).toBeLessThan(0);
        if (projectionType === ProjectionType.Orthographic)
          expect(camera[0]).toBeCloseTo(-1, 4);
        if (projectionType !== ProjectionType.Orthographic)
          expect((await run(true, true)).slice(0, 2)).toEqual([0, 0]);
        gpu.writeBuffer(currentView, 0, new Float32Array(identity));
        const moved = mat4.fromTranslation(mat4.create(), [0.5, 0, 0]);
        gpu.writeBuffer(currentModel, 0, packModel(moved));
        const object = await run();
        expect(object[0]).toBeGreaterThan(0);
        if (projectionType === ProjectionType.Orthographic)
          expect(object[0]).toBeCloseTo(1, 4);
        gpu.writeBuffer(previousModel, 0, packModel(moved));
        expect((await run()).slice(0, 2)).toEqual([0, 0]);
      }
    }
    expect((await gpu.device.popErrorScope())?.message).toBeUndefined();
  } finally {
    gpu.dispose();
  }
}, 120000);
