import { expect, it } from 'vitest';
import { createRoot } from 'solid-js';
import { createStore } from 'solid-js/store';
import { mat4 } from 'gl-matrix';
import { createGPU } from '../src/gpu';
import { createMotionBlur } from '../src/motionBlur';
import { motionBlurCommon } from '../src/shaders/motionBlur';
import { shutterSamples } from '../src/motionExposure';
import { defaultSettings } from '../src/store';
import { readTexture } from './support/readTexture';

it('uses the exact proxy mean, retains signed corrections and reduces correlated shutter variance', async () => {
  const gpu = await createGPU(
    document.createElement('canvas').getContext('webgpu')!
  );
  const width = 13,
    height = 1,
    layers = 2;
  const colors = new Float32Array(width * layers * 4),
    velocities = new Float32Array(colors.length);
  for (let layer = 0; layer < layers; layer++)
    for (let x = 0; x < width; x++) {
      const i = (layer * width + x) * 4;
      colors.set([x === 6 ? 1 : 0, 0, 0, 1], i);
      velocities.set([10, 0, layer === 1 && x >= 6 ? 3 : 2, 1], i);
    }
  const size = { width, height, depthOrArrayLayers: layers };
  const input = gpu.createTexture(
    { ...size, data: colors },
    { usage: GPUTextureUsage.STORAGE_BINDING }
  );
  const vectors = gpu.createTexture(
    { ...size, data: velocities },
    { usage: GPUTextureUsage.STORAGE_BINDING }
  );
  const models = gpu.createStorageBuffer(
    16,
    undefined,
    GPUBufferUsage.COPY_SRC
  );
  const proxyFrame = gpu.createUniformBuffer(16);
  gpu.writeBuffer(proxyFrame, 0, new Float32Array([0, 0, 0, 1]));
  let dispose = () => {};
  const { blur, setSettings } = createRoot((cleanup) => {
    dispose = cleanup;
    const [settings, setSettings] = createStore(
      structuredClone(defaultSettings)
    );
    setSettings('motionBlur', {
      enabled: true,
      sampleTrue: true,
      shutterAngle: 360,
      samples: 8,
    });
    return {
      setSettings,
      blur: createMotionBlur(
        gpu,
        settings,
        () => ({ texture: input, normalized: true }),
        {
          models,
          shader: (x) => `
        ${x.bindStorageTexture('testVectors', 'read-only', vectors, true)}
        fn motionVector(p:vec2i,layer:u32,valid:bool)->vec4f{return textureLoad(testVectors,p,layer);}
      `,
        },
        (x) => `
      ${x.bindStorageTexture('inputImage', 'read-only', input, true)}
      ${x.bindStorageTexture('motionImage', 'read-only', vectors, true)}
      struct ProxyFrame{valid:u32,time:f32,index:u32,vectorScale:f32}
      ${x.bindVarBuffer('uniform', 'motionFrame:ProxyFrame', proxyFrame)}
      ${motionBlurCommon(settings.motionBlur, true)}
      fn trueMotionSample(pixel:vec2u,layer:u32,seed:u32)->vec3f {
        return proxyAt(vec2i(pixel),layer,motionTrace.time)+vec3f(0.25,-0.5,0.125);
      }
    `
      ),
    };
  });
  const freeze = () => {
    const encoder = gpu.device.createCommandEncoder();
    blur.encode(encoder);
    gpu.device.queue.submit([encoder.finish()]);
  };
  const sample = (time: number, index: number) => {
    const encoder = gpu.device.createCommandEncoder();
    blur.encodeTrace(encoder, time, mat4.create(), index + 1);
    blur.encodeSample(encoder, time, index);
    gpu.device.queue.submit([encoder.finish()]);
  };
  gpu.device.pushErrorScope('validation');
  try {
    freeze();
    const integral = await readTexture(gpu, blur.output()!);
    sample(0.123, 0);
    const corrected = await readTexture(gpu, blur.output()!);
    for (let i = 0; i < corrected.length; i += 4) {
      expect(corrected[i]).toBeCloseTo(integral[i] + 0.25, 5);
      expect(corrected[i + 1]).toBe(-0.5);
      expect(corrected[i + 2]).toBe(0.125);
    }
    // Ordinary sampling sees the time-varying stripe. CV gives the same answer
    // for every shutter draw, including edges and rejected depth connections.
    setSettings('motionBlur', 'controlVariate', 0);
    freeze();
    sample(0.123, 0);
    const plainA = await readTexture(gpu, blur.output()!);
    freeze();
    sample(0.9, 0);
    const plainB = await readTexture(gpu, blur.output()!);
    expect(plainA).not.toEqual(plainB);
    for (const beta of [0, 0.5, 1]) {
      setSettings('motionBlur', 'controlVariate', beta);
      freeze();
      for (let i = 0; i < 8; i++) sample((i + 0.5) / 8, i);
      const mean = await readTexture(gpu, blur.output()!);
      for (let i = 0; i < mean.length; i++)
        expect(mean[i]).toBeCloseTo(corrected[i], 5);
    }
    // Accumulation restarts at index zero; old signed residuals cannot leak.
    freeze();
    sample(0.9, 0);
    expect(await readTexture(gpu, blur.output()!)).toEqual(corrected);
    expect((await gpu.device.popErrorScope())?.message).toBeUndefined();
  } finally {
    dispose();
    gpu.dispose();
  }
}, 120000);

it('preserves the sampled true integral when proxy radius, taps and depth rejection change', async () => {
  const gpu = await createGPU(
    document.createElement('canvas').getContext('webgpu')!
  );
  const width = 5;
  const input = gpu.createTexture(
    {
      width,
      height: 1,
      data: new Float32Array([
        0, 0, 0, 1, 1, 0, 0, 1, 0, 0, 0, 1, 0, 1, 0, 1, 0, 0, 0, 1,
      ]),
    },
    { usage: GPUTextureUsage.STORAGE_BINDING }
  );
  const models = gpu.createStorageBuffer(
    16,
    undefined,
    GPUBufferUsage.COPY_SRC
  );
  let dispose = () => {};
  const { blur, setSettings } = createRoot((cleanup) => {
    dispose = cleanup;
    const [settings, setSettings] = createStore(
      structuredClone(defaultSettings)
    );
    setSettings('motionBlur', {
      enabled: true,
      sampleTrue: true,
      shutterAngle: 360,
      samples: 8,
    });
    return {
      setSettings,
      blur: createMotionBlur(
        gpu,
        settings,
        () => ({ texture: input, normalized: true }),
        {
          models,
          shader: () =>
            `fn motionVector(p:vec2i,layer:u32,valid:bool)->vec4f{return vec4f(8,0,select(2.0,3.0,p.x>2),1);}`,
        },
        () => `fn trueMotionSample(pixel:vec2u,layer:u32,seed:u32)->vec3f {
      let u=shutterTime;return vec3f(u*u+motionView[3].x,select(0.0,1.0,u>0.37),u);
    }`
      ),
    };
  });
  const times = shutterSamples(32, 123);
  const expected = times.reduce(
    (sum, t) => [
      sum[0] + (t * t) / 32,
      sum[1] + Number(t > 0.37) / 32,
      sum[2] + t / 32,
    ],
    [0, 0, 0]
  );
  gpu.device.pushErrorScope('validation');
  try {
    for (const [maxRadius, samples, depthThreshold, controlVariate] of [
      [0, 4, 0, 0],
      [4, 8, 0, 1],
      [2, 4, 1, 0.5],
    ]) {
      setSettings('motionBlur', {
        maxRadius,
        samples,
        depthThreshold,
        controlVariate,
      });
      let encoder = gpu.device.createCommandEncoder();
      blur.encode(encoder);
      gpu.device.queue.submit([encoder.finish()]);
      for (let i = 0; i < times.length; i++) {
        encoder = gpu.device.createCommandEncoder();
        blur.encodeTrace(encoder, times[i], mat4.create(), i + 1);
        blur.encodeSample(encoder, times[i], i);
        gpu.device.queue.submit([encoder.finish()]);
      }
      const output = await readTexture(gpu, blur.output()!);
      for (let x = 0; x < width; x++)
        for (let c = 0; c < 3; c++)
          expect(output[x * 4 + c]).toBeCloseTo(expected[c], 5);
    }
    const pose = (x: number) => ({
      position: [x, 0, 0],
      orientation: [0, 0, 0, 1],
    });
    const draw = (
      cohort: number,
      time: number,
      camera?: {
        from: ReturnType<typeof pose>;
        to: ReturnType<typeof pose>;
        span: number;
      }
    ) => {
      const encoder = gpu.device.createCommandEncoder();
      blur.encodeTrace(encoder, time, mat4.create(), 7, {
        stream: 82,
        cohort,
        strata: 2,
        camera,
      });
      gpu.device.queue.submit([encoder.finish()]);
    };
    draw(1, 0.5, { from: pose(0), to: pose(1), span: 1 });
    const pixels = await readTexture(gpu, blur.sampleTexture()!);
    const timesSeen = new Set<number>();
    for (let i = 0; i < pixels.length; i += 4) {
      const t = pixels[i + 3];
      timesSeen.add(t);
      expect(t).toBeGreaterThanOrEqual(0.5);
      expect(t).toBeLessThan(1);
      expect(pixels[i]).toBeCloseTo(t * t + 0.5 + t, 5);
    }
    expect(timesSeen.size).toBe(width);
    for (let i = 0; i < 4; i++) draw(i, (i + 0.5) / 4);
    const animated = await readTexture(gpu, blur.sampleTexture()!);
    for (let i = 0; i < animated.length; i += 4) {
      const t = animated[i + 3];
      expect([0.125, 0.375, 0.625, 0.875]).toContain(t);
      expect(animated[i]).toBeCloseTo(t * t, 5);
    }
    expect((await gpu.device.popErrorScope())?.message).toBeUndefined();
  } finally {
    dispose();
    gpu.dispose();
  }
}, 120000);
