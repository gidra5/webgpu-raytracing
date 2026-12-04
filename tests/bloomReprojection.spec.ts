import { expect, it } from 'vitest';
import { createRoot, createSignal } from 'solid-js';
import { createStore } from 'solid-js/store';
import { mat4 } from 'gl-matrix';
import { createGPU, type GPUContext, type PipelineBuilder } from '../src/gpu';
import { createBloom } from '../src/bloom';
import {
  bloomReprojectionShader,
  bloomReprojectionTypes,
} from '../src/shaders/bloomReprojection';
import {
  defaultSettings,
  ProjectionType,
  FovOrientation,
  BloomEstimator,
  LensShape,
  type RendererSettings,
} from '../src/store';

const width = 8,
  height = 6,
  layers = 2;
function fixture(
  gpu: GPUContext,
  projectionType = ProjectionType.Orthographic,
  lens = 0
) {
  const settings = structuredClone(defaultSettings);
  Object.assign(settings.camera, {
    projectionType,
    orthographicSize: width,
    fov: Math.PI / 2,
    fovOrientation: FovOrientation.Horizontal,
    circleOfConfusion: lens,
    focusDistance: 3,
  });
  Object.assign(settings.bloom, {
    enabled: true,
    estimator: BloomEstimator.ReservoirPSF,
    samples: 1,
    temporalReuse: true,
    reservoirHistoryFrames: 8,
    spatialReuse: false,
    historyFrames: 1,
    threshold: 0,
    radius: 2,
  });
  settings.camera.lensShape = LensShape.Square;
  const previous = gpu.createStorageBuffer(
    width * height * layers * 48,
    'Previous bloom surfaces',
    GPUBufferUsage.COPY_DST
  );
  const current = gpu.createStorageBuffer(
    previous.size,
    'Current bloom surfaces',
    GPUBufferUsage.COPY_DST
  );
  const oldView = gpu.createUniformBuffer(64),
    inverseView = gpu.createUniformBuffer(64),
    view = gpu.createUniformBuffer(64);
  const frame = gpu.createUniformBuffer(16);
  function update(
    shift = 1,
    dolly = 0,
    background = false,
    occlude = false,
    yaw = 0
  ) {
    const old = new ArrayBuffer(previous.size),
      now = new ArrayBuffer(current.size);
    for (const [buffer, cameraX, depthOffset] of [
      [old, 0, 0],
      [now, shift, dolly],
    ] as const) {
      const f = new Float32Array(buffer),
        u = new Uint32Array(buffer);
      for (let layer = 0; layer < layers; layer++)
        for (let y = 0; y < height; y++)
          for (let x = 0; x < width; x++) {
            const at = ((layer * height + y) * width + x) * 12;
            const depth = 4 + layer;
            const pixelSize =
              projectionType === ProjectionType.Orthographic
                ? 1
                : (2 * (depth - depthOffset)) / width;
            if (background) {
              const direction = [
                ((x + 0.5 - width / 2) * 2) / width,
                ((y + 0.5 - height / 2) * 2) / width,
                -1,
              ];
              if (buffer === now && yaw) {
                const x = direction[0];
                direction[0] = Math.cos(yaw) * x - Math.sin(yaw);
                direction[2] = -Math.sin(yaw) * x - Math.cos(yaw);
              }
              const length = Math.hypot(...direction);
              f.set(
                direction.map((v) => v / length),
                at
              );
              u[at + 3] = 0xffffffff;
            } else {
              f.set(
                [
                  (x + 0.5 - width / 2) * pixelSize +
                    cameraX +
                    0.4 * lens * (1 - (depth - depthOffset) / 3),
                  (y + 0.5 - height / 2) * pixelSize -
                    0.1 * lens * (1 - (depth - depthOffset) / 3),
                  -depth,
                ],
                at
              );
              if (buffer === now && yaw) {
                const dx = ((x + 0.5 - width / 2) * 2) / width,
                  dy = ((y + 0.5 - height / 2) * 2) / width;
                const worldX = Math.cos(yaw) * dx - Math.sin(yaw),
                  worldZ = -Math.sin(yaw) * dx - Math.cos(yaw);
                const t = (-depth + depthOffset) / worldZ;
                f.set([cameraX + worldX * t, dy * t, -depth], at);
              }
              u[at + 3] = 1 + layer;
            }
            f.set([0, 0, 1], at + 4);
            u[at + 7] = 1;
            f.set([0.4, -0.1], at + 8);
            if (occlude && buffer === now && x === 5 && y === 2 && layer === 0)
              u[at + 3] = 99;
          }
    }
    gpu.writeBuffer(previous, 0, old);
    gpu.writeBuffer(current, 0, now);
    const world = mat4.fromYRotation(mat4.create(), yaw);
    world[12] = shift;
    world[14] = -dolly;
    gpu.writeBuffer(view, 0, world as Float32Array);
    gpu.writeBuffer(
      inverseView,
      0,
      mat4.invert(mat4.create(), world) as Float32Array
    );
    gpu.writeBuffer(oldView, 0, mat4.create() as Float32Array);
    gpu.writeBuffer(frame, 0, new Uint32Array([1, 0, 1, 0]));
  }
  const shader = (x: PipelineBuilder) => `
    struct HistorySample {position:vec3f,objectIdx:u32,lens:vec2f}
    const MISS_OBJECT=0xffffffffu;
    ${x.bindVarBuffer('read-only-storage', 'oldSurfaces:array<BloomSurface>', previous)}
    ${x.bindVarBuffer('read-only-storage', 'newSurfaces:array<BloomSurface>', current)}
    ${x.bindVarBuffer('uniform', 'viewMatrix:mat4x4f', view)}
    ${x.bindVarBuffer('uniform', 'viewInvMatrix:mat4x4f', inverseView)}
    ${x.bindVarBuffer('uniform', 'previousViewInvMatrix:mat4x4f', oldView)}
    fn bloomCurrentSurface(p:vec2i,l:u32)->BloomSurface{return newSurfaces[(l*${height}u+u32(p.y))*${width}u+u32(p.x)];}
    fn bloomPreviousSurface(p:vec2i,l:u32)->BloomSurface{return oldSurfaces[(l*${height}u+u32(p.y))*${width}u+u32(p.x)];}
  `;
  return { settings, update, shader, frame };
}

async function readBuffer(gpu: GPUContext, source: GPUBuffer) {
  const readback = gpu.device.createBuffer({
    size: source.size,
    usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
  });
  try {
    const encoder = gpu.device.createCommandEncoder();
    encoder.copyBufferToBuffer(source, readback);
    gpu.device.queue.submit([encoder.finish()]);
    await readback.mapAsync(GPUMapMode.READ);
    const result = new Float32Array(readback.getMappedRange().slice(0));
    readback.unmap();
    return result;
  } finally {
    readback.destroy();
  }
}
async function readTexture(gpu: GPUContext, texture: GPUTexture) {
  const readback = gpu.device.createBuffer({
    size: 256 * height * layers,
    usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
  });
  try {
    const encoder = gpu.device.createCommandEncoder();
    encoder.copyTextureToBuffer(
      { texture },
      { buffer: readback, bytesPerRow: 256, rowsPerImage: height },
      [width, height, layers]
    );
    gpu.device.queue.submit([encoder.finish()]);
    await readback.mapAsync(GPUMapMode.READ);
    const padded = new Float32Array(readback.getMappedRange()),
      result = new Float32Array(width * height * layers * 4);
    for (let y = 0; y < height * layers; y++)
      result.set(padded.subarray(y * 64, y * 64 + width * 4), y * width * 4);
    readback.unmap();
    return result;
  } finally {
    readback.destroy();
  }
}

it('reprojects camera pans with retained lens coordinates, rejects occlusion, and corrects dolly area', async () => {
  const gpu = await createGPU(
    document.createElement('canvas').getContext('webgpu')!
  );
  try {
    for (const [projection, lens, dolly, background, occlude, yaw = 0] of [
      [ProjectionType.Orthographic, 0, 0, false, false],
      [ProjectionType.Perspective, 0, 0, false, false],
      [ProjectionType.Perspective, 0.2, 0, false, false],
      [ProjectionType.Perspective, 0, 1, false, false],
      [ProjectionType.Perspective, 0, 0, true, false],
      [ProjectionType.Orthographic, 0, 0, false, true],
      [ProjectionType.Perspective, 0, 0, false, false, 0.15],
      [ProjectionType.Perspective, 0, 0, true, false, 0.15],
    ] as const) {
      gpu.device.pushErrorScope('validation');
      const f = fixture(gpu, projection, lens);
      f.update(dolly || yaw ? 0 : 1, dolly, background, occlude, yaw);
      const output = gpu.createStorageBuffer(
        width * height * layers * 32,
        'Reprojection map',
        GPUBufferUsage.COPY_SRC
      );
      const pipeline = gpu.computePipeline({
        shader: (x) => `
        ${bloomReprojectionTypes}
        ${f.shader(x)}
        struct Frame {seed:u32,reset:u32,motion:u32,padding:u32}
        ${x.bindVarBuffer('uniform', 'frame:Frame', f.frame)}
        ${x.bindVarBuffer('storage', 'output:array<vec4f>', output)}
        const viewport=vec2u(${width},${height});
        ${bloomReprojectionShader(f.settings)}
        @compute @workgroup_size(8,8)
        fn main(@builtin(global_invocation_id) id:vec3u) {
          if any(id.xy>=viewport){return;}
          let at=((id.z*viewport.y+id.y)*viewport.x+id.x)*2u;
          let a=bloomCurrentLocation(vec2i(id.xy),id.z);let b=bloomPreviousLocation(vec2i(id.xy),id.z);
          output[at]=vec4f(vec2f(a.pixel),a.jacobian,f32(a.valid));output[at+1u]=vec4f(vec2f(b.pixel),b.jacobian,f32(b.valid));
        }
      `,
      });
      const encoder = gpu.device.createCommandEncoder();
      gpu.computePass(encoder, {}, (pass) => {
        pass.setPipeline(pipeline.pipeline);
        pass.setBindGroup(0, pipeline.bindGroups[0]);
        pass.dispatchWorkgroups(1, 1, layers);
      });
      gpu.device.queue.submit([encoder.finish()]);
      const result = await readBuffer(gpu, output);
      expect((await gpu.device.popErrorScope())?.message).toBeUndefined();
      if (yaw) {
        const at = (3 * width + 4) * 8;
        const localX = Math.cos(yaw) * 0.5 + Math.sin(yaw) * 4;
        const depth = Math.cos(yaw) * 4 - Math.sin(yaw) * 0.5;
        expect(result[at + 3]).toBe(1);
        expect(result[at]).toBe(
          Math.floor(((localX / depth) * width) / 2 + width / 2)
        );
        expect(result[at + 1]).toBe(
          Math.floor(((0.5 / depth) * width) / 2 + height / 2)
        );
        expect(result[at + 2]).toBeCloseTo((4 / depth) ** 3, 2);
      } else if (dolly) {
        const at = (2 * width + 4) * 8;
        expect(result[at + 3]).toBe(1);
        expect(result[at + 2]).toBeCloseTo(16 / 9, 2);
        expect(result[at + 7]).toBe(1);
        expect(result[at + 6]).toBeCloseTo(9 / 16, 2);
      } else if (occlude) {
        expect(result[(2 * width + 6) * 8 + 3]).toBe(0);
        expect(result[(2 * width + 5) * 8 + 7]).toBe(0);
        expect(result[(width * height + 2 * width + 6) * 8 + 3]).toBe(1);
      } else {
        for (let y = 0; y < height; y++)
          for (let x = 0; x < width; x++) {
            const at = (y * width + x) * 8;
            const delta = background ? 0 : 1;
            expect(result[at + 3]).toBe(x >= delta ? 1 : 0);
            expect(result[at + 7]).toBe(x + delta < width ? 1 : 0);
            if (x >= delta) {
              expect(result[at]).toBe(x - delta);
              expect(result[at + 1]).toBe(y);
              expect(result[at + 2]).toBeCloseTo(1, 3);
            }
            if (x + delta < width) {
              expect(result[at + 4]).toBe(x + delta);
              expect(result[at + 6]).toBeCloseTo(1, 3);
            }
          }
      }
    }
  } finally {
    gpu.dispose();
  }
}, 60000);

it('moves reservoir ownership and selected emitters, retaining M through motion without borrowing another layer', async () => {
  const gpu = await createGPU(
    document.createElement('canvas').getContext('webgpu')!
  );
  const f = fixture(gpu);
  f.update();
  const pixels = new Float32Array(width * height * layers * 4);
  pixels.set([100, 0, 0, 1], (2 * width + 5) * 4);
  pixels.set([0, 0, 100, 1], (width * height + 3 * width + 3) * 4);
  const input = gpu.createTexture(
    { width, height, depthOrArrayLayers: layers, data: pixels },
    { usage: GPUTextureUsage.STORAGE_BINDING }
  );
  let dispose = () => {};
  const { bloom, setIndex } = createRoot((cleanup) => {
    dispose = cleanup;
    const [settings] = createStore<RendererSettings>(f.settings);
    const [index, setIndex] = createSignal(0);
    return {
      bloom: createBloom(
        gpu,
        settings,
        () => ({ texture: input, normalized: true }),
        index,
        undefined,
        { shader: f.shader }
      ),
      setIndex,
    };
  });
  try {
    gpu.device.pushErrorScope('validation');
    const oldReservoir = [...gpu.resources].find(
      (r) => r.label === 'Bloom reservoir 1'
    ) as GPUTexture;
    const history = new Float32Array(pixels.length);
    for (let l = 0; l < layers; l++)
      for (let y = 0; y < height; y++)
        for (let x = 0; x < width; x++)
          history.set(
            [l ? 4 : 6, l ? 3 : 2, 1e9, x + 1],
            ((l * height + y) * width + x) * 4
          );
    gpu.device.queue.writeTexture(
      { texture: oldReservoir },
      history,
      { bytesPerRow: width * 16, rowsPerImage: height },
      [width, height, layers]
    );
    const encoder = gpu.device.createCommandEncoder();
    bloom.encode(encoder, 123, false, true);
    gpu.device.queue.submit([encoder.finish()]);
    const current = [...gpu.resources].find(
      (r) => r.label === 'Bloom reservoir 0'
    ) as GPUTexture;
    const reservoirs = await readTexture(gpu, current),
      color = await readTexture(gpu, bloom.output()!);
    expect((await gpu.device.popErrorScope())?.message).toBeUndefined();
    const energy = [0, 0];
    for (let l = 0; l < layers; l++)
      for (let y = 0; y < height; y++)
        for (let x = 0; x < width; x++) {
          const at = ((l * height + y) * width + x) * 4;
          expect(reservoirs[at + 3]).toBe(x < width - 1 ? x + 3 : 1);
          if (x < width - 1) {
            expect(reservoirs[at]).toBe(l ? 3 : 5);
            expect(reservoirs[at + 1]).toBe(l ? 3 : 2);
            expect(reservoirs[at + 2]).toBeGreaterThan(1e8);
            expect(color[at + (l ? 0 : 2)]).toBe(0);
            energy[l] += color[at + (l ? 2 : 0)];
          }
          expect(color[at + 3]).toBe(1);
        }
    expect(energy[0]).toBeGreaterThan(0);
    expect(energy[1]).toBeGreaterThan(0);
    // A hard reset still drops all represented history, even during motion.
    setIndex(1);
    const reset = gpu.device.createCommandEncoder();
    bloom.encode(reset, 456, true, true);
    gpu.device.queue.submit([reset.finish()]);
    const cleared = await readTexture(gpu, oldReservoir);
    for (let i = 3; i < cleared.length; i += 4) expect(cleared[i]).toBe(1);
  } finally {
    dispose();
    gpu.dispose();
  }
}, 60000);

it('rejects an occluded historical emitter without diluting newly visible fresh-source samples', async () => {
  const gpu = await createGPU(
    document.createElement('canvas').getContext('webgpu')!
  );
  const f = fixture(gpu);
  f.update(1, 0, false, true);
  const pixels = new Float32Array(width * height * layers * 4);
  pixels.set([100, 100, 100, 1], (2 * width + 5) * 4);
  const input = gpu.createTexture(
    { width, height, depthOrArrayLayers: layers, data: pixels },
    { usage: GPUTextureUsage.STORAGE_BINDING }
  );
  let dispose = () => {};
  const bloom = createRoot((cleanup) => {
    dispose = cleanup;
    const [settings] = createStore<RendererSettings>(f.settings);
    return createBloom(
      gpu,
      settings,
      () => ({ texture: input, normalized: true }),
      () => 0,
      undefined,
      { shader: f.shader }
    );
  });
  try {
    gpu.device.pushErrorScope('validation');
    const old = [...gpu.resources].find(
      (r) => r.label === 'Bloom reservoir 1'
    ) as GPUTexture;
    const history = new Float32Array(pixels.length);
    for (let i = 0; i < width * height * layers; i++)
      history.set([6, 2, 1e9, 8], i * 4);
    gpu.device.queue.writeTexture(
      { texture: old },
      history,
      { bytesPerRow: width * 16, rowsPerImage: height },
      [width, height, layers]
    );
    const encoder = gpu.device.createCommandEncoder();
    bloom.encode(encoder, 1234, false, true);
    gpu.device.queue.submit([encoder.finish()]);
    const texture = [...gpu.resources].find(
      (r) => r.label === 'Bloom reservoir 0'
    ) as GPUTexture;
    const current = await readTexture(gpu, texture);
    let admitted = 0;
    for (let y = 0; y < height; y++)
      for (let x = 0; x < width - 1; x++) {
        const at = (y * width + x) * 4;
        // Only the disoccluded destination restarts; other valid destinations
        // keep represented history even if its particular selected source died.
        expect(current[at + 3]).toBe(x === 5 && y === 2 ? 1 : 9);
        if (current[at] === 5 && current[at + 1] === 2) {
          admitted++;
          // The fresh proposal puts >=45% probability on the only bright pixel.
          // It alone covers this new emitter, so MIS uses M_fresh=1, not 1+8.
          expect(current[at + 2]).toBeGreaterThan(1.8);
          expect(current[at + 2]).toBeLessThan(2.3);
        }
        expect(current[at + 2]).toBeLessThan(1e5);
      }
    expect(admitted).toBeGreaterThan(10);
    expect((await gpu.device.popErrorScope())?.message).toBeUndefined();
  } finally {
    dispose();
    gpu.dispose();
  }
}, 60000);

it('converges after a pan with newly visible emitters instead of dimming sources outside historical coverage', async () => {
  const gpu = await createGPU(
    document.createElement('canvas').getContext('webgpu')!
  );
  const f = fixture(gpu);
  f.update();
  f.settings.bloom.samples = 8;
  const before = new Float32Array(width * height * layers * 4),
    after = new Float32Array(before.length);
  before.set([8, 1, 0, 1], (2 * width + 6) * 4);
  before.set([0, 0, 8, 1], (width * height + 3 * width + 4) * 4);
  after.set([8, 1, 0, 1], (2 * width + 5) * 4);
  after.set([0, 0, 8, 1], (width * height + 3 * width + 3) * 4);
  after.set([0, 8, 0, 1], (3 * width + 7) * 4);
  after.set([4, 0, 0, 1], (width * height + width + 7) * 4);
  const input = gpu.createTexture(
    { width, height, depthOrArrayLayers: layers },
    { usage: GPUTextureUsage.STORAGE_BINDING }
  );
  let dispose = () => {};
  const { bloom, setIndex } = createRoot((cleanup) => {
    dispose = cleanup;
    const [settings] = createStore<RendererSettings>(f.settings),
      [index, setIndex] = createSignal(0);
    return {
      bloom: createBloom(
        gpu,
        settings,
        () => ({ texture: input, normalized: true }),
        index,
        undefined,
        { shader: f.shader }
      ),
      setIndex,
    };
  });
  try {
    gpu.device.pushErrorScope('validation');
    const sum = gpu.createStorageBuffer(
      after.byteLength,
      'Motion convolution sum',
      GPUBufferUsage.COPY_SRC
    );
    const current = [...gpu.resources].find(
      (r) => r.label === 'Bloom history 1'
    ) as GPUTexture;
    const accumulate = gpu.computePipeline({
      shader: (x) => `
      ${x.bindStorageTexture('currentBloom', 'read-only', current, true)}
      ${x.bindVarBuffer('storage', 'sum:array<vec4f>', sum)}
      @compute @workgroup_size(8,8)
      fn main(@builtin(global_invocation_id) id:vec3u) {
        if any(id.xy>=vec2u(${width},${height})){return;}
        let at=(id.z*${height}u+id.y)*${width}u+id.x;sum[at]+=textureLoad(currentBloom,id.xy,id.z);
      }
    `,
    });
    const trials = 256;
    for (let trial = 0; trial < trials; trial++) {
      gpu.device.queue.writeTexture(
        { texture: input },
        before,
        { bytesPerRow: width * 16, rowsPerImage: height },
        [width, height, layers]
      );
      setIndex(0);
      let encoder = gpu.device.createCommandEncoder();
      bloom.encode(encoder, Math.imul(trial * 2 + 1, 747796405) >>> 0, true);
      gpu.device.queue.submit([encoder.finish()]);
      gpu.device.queue.writeTexture(
        { texture: input },
        after,
        { bytesPerRow: width * 16, rowsPerImage: height },
        [width, height, layers]
      );
      setIndex(1);
      encoder = gpu.device.createCommandEncoder();
      bloom.encode(
        encoder,
        Math.imul(trial * 2 + 2, 747796405) >>> 0,
        false,
        true
      );
      gpu.computePass(encoder, {}, (pass) => {
        pass.setPipeline(accumulate.pipeline);
        pass.setBindGroup(0, accumulate.bindGroups[0]);
        pass.dispatchWorkgroups(1, 1, layers);
      });
      gpu.device.queue.submit([encoder.finish()]);
    }
    const result = await readBuffer(gpu, sum);
    expect((await gpu.device.popErrorScope())?.message).toBeUndefined();
    const sinc = (x: number) =>
      Math.abs(x) < 1e-10 ? 1 : Math.sin(Math.PI * x) / (Math.PI * x);
    let error = 0,
      energy = 0;
    for (let layer = 0; layer < layers; layer++)
      for (let y = 0; y < height; y++)
        for (let x = 0; x < width; x++)
          for (let c = 0; c < 3; c++) {
            let expected = 0;
            for (let sy = 0; sy < height; sy++)
              for (let sx = 0; sx < width; sx++)
                expected +=
                  (after[((layer * height + sy) * width + sx) * 4 + c] *
                    (sinc((x - sx) / 2) * sinc((y - sy) / 2)) ** 2) /
                  4;
            error +=
              (result[((layer * height + y) * width + x) * 4 + c] / trials -
                expected) **
              2;
            energy += expected ** 2;
          }
    expect(Math.sqrt(error / energy)).toBeLessThan(0.15);
  } finally {
    dispose();
    gpu.dispose();
  }
}, 60000);
