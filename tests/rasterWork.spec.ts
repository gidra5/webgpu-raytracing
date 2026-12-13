import { expect, it } from 'vitest';
import { mat4 } from 'gl-matrix';
import { createGPU } from '../src/gpu';
import { createSceneUploader } from '../src/scene/upload';
import { createRasterWork, setRasterGeometryMode } from '../src/rasterWork';
import { createRasterDepthBounds } from '../src/rasterDepthBounds';
import { wall } from './support/secondaryScene';

it('copies exact stencil bytes for partial tiles and clears expired coverage', async () => {
  const gpu = await createGPU(new OffscreenCanvas(1, 1).getContext('webgpu')!);
  const { device } = gpu;
  try {
    const width = 17,
      height = 13,
      pitch = 256;
    const geometry = device.createTexture({
      size: [width, height, 3],
      format: 'rgba32float',
      usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST,
    });
    const stencil = device.createTexture({
      size: [width, height],
      format: device.features.has('depth32float-stencil8')
        ? 'depth32float-stencil8'
        : 'depth24plus-stencil8',
      usage:
        GPUTextureUsage.RENDER_ATTACHMENT |
        GPUTextureUsage.COPY_SRC |
        GPUTextureUsage.COPY_DST,
    });
    const input = new Float32Array(width * height * 4);
    const occupied = Array.from({ length: width * height }, (_, i) =>
      Number(i % 3 === 1 || i === width * height - 1)
    );
    occupied.forEach((v, i) => input.set([0, 0, v, 3], 4 * i));
    device.queue.writeTexture(
      { texture: geometry },
      input,
      { bytesPerRow: width * 16 },
      [width, height, 1]
    );
    const bounds = createRasterDepthBounds(gpu, geometry, false, 3, () => {});
    const read = device.createBuffer({
      size: pitch * height,
      usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
    });
    for (const layer of [1, 2]) {
      const e = device.createCommandEncoder();
      bounds.build(e, layer, stencil);
      e.copyTextureToBuffer(
        { texture: stencil, aspect: 'stencil-only' },
        { buffer: read, bytesPerRow: pitch },
        [width, height, 1]
      );
      device.queue.submit([e.finish()]);
      await read.mapAsync(GPUMapMode.READ);
      const raw = new Uint8Array(read.getMappedRange());
      const actual = occupied.map(
        (_, i) => raw[Math.floor(i / width) * pitch + (i % width)]
      );
      read.unmap();
      expect(actual).toEqual(layer === 1 ? occupied : occupied.map(() => 0));
    }
  } finally {
    gpu.dispose();
  }
});

it.each([false, true])(
  'compacts chunks, applies separation and rechecks moving frustum edges (packed %s)',
  async (packed) => {
    setRasterGeometryMode('temporal');
    const gpu = await createGPU(
      new OffscreenCanvas(1, 1).getContext('webgpu')!
    );
    const errors: string[] = [];
    gpu.device.addEventListener('uncapturederror', (e) =>
      errors.push(e.error.message)
    );
    const owned = new Set<GPUBuffer | GPUTexture>();
    try {
      const source = wall([
        [-0.1, -0.1, -2],
        [0.1, -0.1, -2],
        [0.1, 0.1, -2],
        [-0.1, 0.1, -2],
      ]);
      source.faces.forEach((f) => (f.materialIdx = 0));
      // Put one chunk halfway between pixel centers at z=4. Its bounds pass
      // the depth test but cannot cover a sample on this 17-wide projection.
      const betweenCenters = 257;
      const instances = Array.from({ length: 389 + 256 }, (_, i) => ({
        ...source,
        source,
        matrix: mat4.fromTranslation(mat4.create(), [
          i < 128
            ? 100
            : i < 256
              ? 2.2
              : i === betweenCenters
                ? 4 / 17
                : i % 3 === 0
                  ? 100
                  : 0,
          0,
          i < 256 ? 0 : -(i % 5),
        ]),
      }));
      const uploader = createSceneUploader(gpu);
      const scene = {
        ...(await uploader.loadModelsToBuffers(instances, [])),
        materialsBuffer: gpu.createStorageBuffer(256),
        materialTextures: [],
      };
      const inverse = gpu.device.createBuffer({
        size: 64,
        usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
      });
      owned.add(inverse);
      gpu.device.queue.writeBuffer(inverse, 0, new Float32Array(mat4.create()));
      const geometry = gpu.device.createTexture({
        size: [17, 13, 3],
        format: packed ? 'rgba32uint' : 'rgba32float',
        usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST,
      });
      owned.add(geometry);
      const input = new Float32Array(17 * 13 * 4);
      // Packed views have raw depth 1 but require depth > 3. Checking only
      // raw depth would incorrectly retain the front chunks at depth 2.
      const cell = packed ? [1, 0, 0, 3] : [0, 0, 1, 3];
      for (let i = 0; i < 17 * 13; i++) input.set(cell, i * 4);
      gpu.device.queue.writeTexture(
        { texture: geometry },
        input,
        { bytesPerRow: 17 * 16, rowsPerImage: 13 },
        [17, 13, 1]
      );
      if (packed) {
        const empty = new Uint32Array(input.length).fill(0xffffffff);
        gpu.device.queue.writeTexture(
          { texture: geometry, origin: [0, 0, 1] },
          empty,
          { bytesPerRow: 17 * 16 },
          [17, 13, 1]
        );
      }
      const work = createRasterWork(
        gpu,
        scene,
        inverse,
        [
          {
            view: 0,
            kind: 0,
            bounds: [1, 1, 0.01, 50],
            width: 17,
            height: 13,
            x: 0,
            y: 0,
            source: 0,
            linear: 0.1,
            accuracy: 1e-4,
          },
        ],
        3,
        packed,
        'Test geometry',
        (r) => owned.add(r)
      )!;
      async function read(buffer: GPUBuffer, bytes: number) {
        const b = gpu.device.createBuffer({
          size: bytes,
          usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
        });
        const e = gpu.device.createCommandEncoder();
        e.copyBufferToBuffer(buffer, 0, b, 0, bytes);
        gpu.device.queue.submit([e.finish()]);
        await b.mapAsync(GPUMapMode.READ);
        const values = new Uint32Array(b.getMappedRange().slice(0));
        b.destroy();
        return values;
      }
      const expected = Array.from(
        { length: instances.length },
        (_, i) => i
      ).filter((i) => i >= 256 && i % 3 !== 0);
      expect(work.beginFrame(mat4.create(), 1)).toBe(false);
      for (let layer = 0; layer < 3; layer++) {
        const e = gpu.device.createCommandEncoder();
        work.encode(e, layer, [geometry]);
        gpu.device.queue.submit([e.finish()]);
        await gpu.device.queue.onSubmittedWorkDone();
        expect(errors).toEqual([]);
        const args = await read(work.arguments, 16);
        const wanted =
          layer === 0
            ? expected
            : layer === 1
              ? expected.filter((i) => i % 5 >= 1 && i !== betweenCenters)
              : [];
        expect(args[1]).toBe(wanted.length);
        if (wanted.length)
          expect(
            Array.from(
              (
                await read(work.candidates(layer), instances.length * 4)
              ).subarray(0, args[1])
            )
          ).toEqual(wanted);
      }
      // The second group starts just outside the frustum. It must enter even
      // while the first, far-away group can reuse its rejection.
      const entered = [
        ...Array.from({ length: 128 }, (_, i) => i + 128),
        ...expected,
      ];
      for (const [x, revision, reuse, ids] of [
        [-0.2, 1, true, entered],
        [-0.3, 1, false, entered],
        [-0.3, 2, false, entered],
        [
          -100,
          2,
          false,
          Array.from({ length: instances.length }, (_, i) => i).filter(
            (i) => i < 128 || (i >= 256 && i % 3 === 0)
          ),
        ],
      ] as const) {
        const view = mat4.fromTranslation(mat4.create(), [x, 0, 0]);
        gpu.device.queue.writeBuffer(inverse, 0, new Float32Array(view));
        const e = gpu.device.createCommandEncoder();
        const useHistory = work.beginFrame(view, revision);
        expect(useHistory).toBe(reuse);
        work.encode(e, 0, [geometry], undefined, useHistory);
        gpu.device.queue.submit([e.finish()]);
        const args = await read(work.arguments, 16);
        expect(args[1]).toBe(ids.length);
        expect(
          Array.from(
            (await read(work.candidates(0), instances.length * 4)).subarray(
              0,
              args[1]
            )
          )
        ).toEqual(ids);
      }
      expect(errors).toEqual([]);
    } finally {
      owned.forEach((r) => r.destroy());
      gpu.dispose();
      setRasterGeometryMode('auto');
    }
  },
  120000
);
