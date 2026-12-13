import { sequentialReference } from '../scripts/support/sequential-reference';
import { scaledBinLayout } from '../scripts/support/adaptive-scale';
import { createRoot } from 'solid-js';
import { mat4, vec3 } from 'gl-matrix';
import { expect, it } from 'vitest';
import { createGPU } from '../src/gpu';
import { createGeometryMaps } from '../src/geometryMaps';
import { createAppState } from '../src/store';
import { createSceneUploader } from '../src/scene/upload';
import { wall, cube } from './support/secondaryScene';
import {
  adaptiveExperiment,
  requirements,
  depthTuning,
} from '../scripts/support/adaptive';
import {
  markMode,
  markLayout,
  compactMarks,
} from '../scripts/support/adaptive-marks';
import { binShaders } from '../scripts/support/adaptive-shaders';
import {
  cameraPath,
  compareGeometry,
  snapshotGeometry,
} from '../scripts/support/adaptive-benchmark';
import { inspectRasterBuild } from '../scripts/support/raster-inspection';

it('allocates only depth bins, packed depths and pixel state for deferred collection', () => {
  expect(requirements(8, 1, false, true, true)).toEqual({
    bins: 80,
    candidates: 32,
    status: 8,
    saved: 0,
    spill: 0,
  });
  expect(requirements(5, 1, false, true, true).bins).toBe(60);
});

it('packs only requested layer prefixes and keeps odd atlas boundaries separate', () => {
  const plane = { x: 1, y: 1, width: 5, height: 3 };
  const scaled = scaledBinLayout(8, 5, 5, [plane], 0.5);
  // 3x2, 1x1, 1x1, 1x1. The last three levels share a central pixel.
  expect(scaled.bins).toBe(9);
  expect(scaled.requests[2 * 8 + 3]).toBe(0b11100);
  expect(scaled.address[2 * 8 + 3] & 15).toBe(3);
  expect(scaled.address[2 * 8] & 15).toBe(0);
  expect(scaled.address[3 * 8 + 6] & 15).toBe(0);
  expect(scaledBinLayout(8, 5, 16, [plane], 1).bins).toBe(5 * 3 * 8);
});

it('sizes projection masks and only keeps per-bin references for hybrid marking', () => {
  expect(markLayout('chunks', 65, 4, 8192, 65 * 4 * 4).storage).toMatchObject({
    marks: 48,
    stream: 0,
  });
  expect(
    markLayout('triangles', 65, 4, 8192, 65 * 4 * 4).storage
  ).toMatchObject({ marks: 65 * 8 * 4, stream: 65 * 64 * 4 * 4 });
  expect(requirements(8, 1, false, true, true, true).bins).toBe(144);
});

it('compacts triangle bits in order across scan blocks and falls back on stream overflow', async () => {
  const gpu = await createGPU(new OffscreenCanvas(1, 1).getContext('webgpu')!);
  const { device } = gpu;
  try {
    const layout = markLayout('triangles', 70, 1, 1, 0);
    const bits = new Uint32Array(layout.words);
    const ids = [0, 31, 32, 63, 4095, 4096, 4479];
    for (const id of ids) bits[id >> 5] |= 1 << (id & 31);
    const buf = (size: number) =>
      device.createBuffer({
        size,
        usage:
          GPUBufferUsage.STORAGE |
          GPUBufferUsage.COPY_SRC |
          GPUBufferUsage.COPY_DST,
      });
    const marks = buf(bits.byteLength),
      scan = buf(layout.storage.scan),
      args = buf(16);
    device.queue.writeBuffer(marks, 0, bits);
    for (const overflow of [false, true]) {
      const stream = buf(overflow ? 4 : layout.storage.stream);
      const read = device.createBuffer({
        size: 16 + stream.size,
        usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
      });
      const e = device.createCommandEncoder();
      compactMarks(device, layout, marks, scan, stream, args)(e);
      e.copyBufferToBuffer(args, 0, read, 0, 16);
      e.copyBufferToBuffer(stream, 0, read, 16, stream.size);
      device.queue.submit([e.finish()]);
      await read.mapAsync(GPUMapMode.READ);
      const data = new Uint32Array(read.getMappedRange());
      expect([...data.slice(0, 4)]).toEqual(
        overflow ? [192, 70, 0, 0x80000000] : [21, 1, 0, 0]
      );
      if (!overflow) expect([...data.slice(4, 11)]).toEqual(ids);
      read.unmap();
      read.destroy();
      stream.destroy();
    }
  } finally {
    gpu.dispose();
  }
});

it('starts each motion sweep cold and visits the same intermediate poses', () => {
  const path = cameraPath([8, 32, 128]);
  expect(path.filter((p) => p.phase.startsWith('cold'))).toHaveLength(3);
  for (const steps of [8, 32, 128]) {
    const run = path.filter((p) => p.phase.startsWith(steps + '-'));
    expect(run).toHaveLength(steps);
    expect(run[steps / 2 - 1]).toMatchObject({
      x: 0.1,
      yaw: 0.02,
      inspect: true,
    });
    expect(run.at(-1)).toMatchObject({ x: 0.2, yaw: 0.04, inspect: true });
  }
});

it('borrows a single depth stack only within its own projection during warm starts', async () => {
  const gpu = await createGPU(new OffscreenCanvas(8, 1).getContext('webgpu')!);
  const { device } = gpu;
  try {
    const pipeline = device.createComputePipeline({
      layout: 'auto',
      compute: {
        module: device.createShaderModule({
          code: binShaders(4, false, false, false, 0, 1).setup,
        }),
        entryPoint: 'initialize',
      },
    });
    const buffer = (size: number, usage = GPUBufferUsage.STORAGE) =>
      device.createBuffer({ size, usage: usage | GPUBufferUsage.COPY_DST });
    const params = buffer(16, GPUBufferUsage.UNIFORM);
    const bins = buffer(
      8 * 2 * 28,
      GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC
    );
    const status = buffer(8 * 8);
    const domains = buffer(176);
    const predictions = buffer(8 * 4 * 4);
    // The camera rectangle occupies x=1..6. Its cold split is sqrt(1*100).
    const plane = new Float32Array(44);
    plane.set([1, 1, 1, 100]);
    new Uint32Array(plane.buffer).set([6, 1, 0, 0, 1, 0], 8);
    device.queue.writeBuffer(domains, 0, plane);
    device.queue.writeBuffer(
      predictions,
      0,
      new Float32Array(
        [
          [2, 3, 4, 5], // different projection
          [0, 0, 0, 0], // no direct neighbor in the rectangle
          [0, 0, 0, 0], // borrow x=3
          [2, 4, 9, 0], // own split 6
          [3, 7, 0, 0], // prefer x=3 over x=5 by nearest depth
          [12, 16, 25, 36], // own split 20
          [12, 0, 0, 0], // prefer x=5
          [12, 14, 15, 16], // different projection
        ].flat()
      )
    );
    const group = device.createBindGroup({
      layout: pipeline.getBindGroupLayout(0),
      entries: [params, bins, status, domains, predictions].map(
        (buffer, binding) => ({ binding, resource: { buffer } })
      ),
    });
    const read = buffer(bins.size, GPUBufferUsage.MAP_READ);
    for (const warm of [true, false]) {
      device.queue.writeBuffer(
        params,
        0,
        new Uint32Array([8, 1, 0, Number(warm)])
      );
      const encoder = device.createCommandEncoder();
      const pass = encoder.beginComputePass();
      pass.setPipeline(pipeline);
      pass.setBindGroup(0, group);
      pass.dispatchWorkgroups(1);
      pass.end();
      encoder.copyBufferToBuffer(bins, 0, read, 0, bins.size);
      device.queue.submit([encoder.finish()]);
      await read.mapAsync(GPUMapMode.READ);
      const data = new Float32Array(read.getMappedRange());
      for (const [i, split] of [10, 6, 6, 6, 20, 20].entries())
        expect(data[(i + 1) * 14 + 1]).toBeCloseTo(warm ? split : 10, 3);
      read.unmap();
    }
  } finally {
    gpu.dispose();
  }
});

it('preserves exact surfaces across motion, reset, near ties and transparent occluders', async () => {
  const gpu = await createGPU(
    new OffscreenCanvas(39, 31).getContext('webgpu')!
  );
  const { device } = gpu;
  const errors: string[] = [];
  device.addEventListener('uncapturederror', (e) =>
    errors.push(e.error.message)
  );
  const state = createAppState();
  try {
    const uploader = createSceneUploader(gpu);
    const mesh = cube();
    const models = [0.4, 2, 2, 2.000001, 2.0001, 2.1, 2.3, 3, 4, 6, 8].map(
      (z) =>
        wall([
          [-1, -1, -z],
          [1, -1, -z],
          [1, 1, -z],
          [-1, 1, -z],
        ])
    );
    models[0].faces.forEach((f) => (f.materialIdx = 2));
    models.push(
      wall([
        [0.45, -2, -1],
        [0.46, -2, -8],
        [0.46, 2, -8],
        [0.45, 2, -1],
      ])
    );
    models.push({
      ...mesh,
      matrix: mat4.fromTranslation(mat4.create(), vec3.fromValues(-1.5, 0, -3)),
    });
    models.push({
      ...mesh,
      source: mesh,
      matrix: mat4.fromTranslation(mat4.create(), vec3.fromValues(1.5, 0, -3)),
    });
    // Two separated walls seen by a Forward auxiliary grid. A zero camera
    // axis in the resolve makes the normal-based threshold infinite.
    for (const x of [-0.35, -1.65])
      models.push(
        wall([
          [x, -2, -3],
          [x, 2, -3],
          [x, 2, -8],
          [x, -2, -8],
        ])
      );
    const materials = Array.from({ length: 3 }, (_, i) => ({
      name: String(i),
      color: vec3.fromValues(1, 1, 1),
      emission: vec3.create(),
      opacity: i === 2 ? 0 : 1,
      alphaCutoff: 0.5,
    }));
    const scene = {
      ...(await uploader.loadModelsToBuffers(models, materials)),
      ...(await uploader.loadMaterialsToBuffers(materials)),
      materialTextures: [
        device.createTexture({
          size: [1, 1],
          format: 'rgba8unorm',
          usage: GPUTextureUsage.TEXTURE_BINDING,
        }),
      ],
    };
    state.setRuntime('view', [39, 31]);
    const inverse = device.createBuffer({
      size: 64,
      usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.UNIFORM,
    });
    for (const layers of [1, 3, 5]) {
      state.setSettings({
        camera: { near: 0.01, far: 50 },
        gBuffer: { layers },
        reprojection: {
          secondaryDepthResolution: 17,
          secondaryPlanes: true,
          secondaryViews: false,
        },
      });
      const reference: Uint32Array[][] = [];
      const gathered: Uint32Array[][] = [];
      const stacked: Uint32Array[][] = [];
      const unfiltered: Uint32Array[][] = [];
      let hashes: unknown;
      for (const variant of [
        'baseline',
        'A1',
        'A2',
        'B1',
        'B2',
        'upper',
        'compact',
        'anchored',
        'full',
        'chunks',
        'triangles',
        'hybrid',
        'compactFast2',
        'compactStats2',
        'compactGather2',
        'compactPlanes2',
        'compactFocus2',
        'compactCull2',
        'compactFine2',
        'compactFine3',
        'compactStack1',
        'compactWide1',
        'compactScaled2',
        'compactGuard2',
      ] as const) {
        const marking = markMode(variant);
        const tuning = depthTuning(variant);
        const policy =
          marking || tuning
            ? 'compact'
            : variant === 'compact' || variant === 'anchored'
              ? variant
              : undefined;
        const mode =
          variant === 'baseline' ||
          variant === 'A1' ||
          variant === 'A2' ||
          variant === 'B1' ||
          variant === 'B2'
            ? variant
            : 'A1';
        const stack = tuning === 'Stack' || tuning === 'Wide';
        const boundedRounds = stack ? 1 : variant === 'compactFine3' ? 3 : 2;
        const experiment =
          mode === 'baseline'
            ? undefined
            : adaptiveExperiment(
                mode,
                false,
                2,
                true,
                boundedRounds,
                policy,
                variant === 'upper',
                marking,
                tuning
              );
        state.setCamera([0, 0, 0]);
        let dispose = () => {};
        const maps = createRoot((d) => {
          dispose = d;
          return createGeometryMaps(
            gpu,
            state,
            scene,
            inverse,
            () => true,
            experiment?.attach ?? sequentialReference
          );
        });
        try {
          const textures = maps
            .bindingResources()
            .filter((t): t is GPUTexture => t instanceof GPUTexture);
          const reprojection: boolean[] = [];
          let cold: Uint32Array[] | undefined;
          for (const [step, dx] of [0, 0.21, 0].entries()) {
            state.setRuntime('position', vec3.fromValues(dx, 0, 0));
            if (step === 2) state.setRuntime('historyRevision', (v) => v + 1);
            device.queue.writeBuffer(
              inverse,
              0,
              new Float32Array(state.viewInvMatrix())
            );
            const e = device.createCommandEncoder();
            const begin = e.beginComputePass.bind(e);
            const render = e.beginRenderPass.bind(e);
            const draws: string[] = [];
            let indirect = 0;
            e.beginRenderPass = (d) => {
              draws.push(d.label ?? '');
              return render(d);
            };
            let projected = false;
            e.beginComputePass = (d) => {
              projected ||= d?.label === 'Adaptive reprojection';
              const pass = begin(d);
              if (d?.label === 'Adaptive refine') {
                const dispatch = pass.dispatchWorkgroupsIndirect.bind(pass);
                pass.dispatchWorkgroupsIndirect = (args, offset) => {
                  indirect++;
                  dispatch(args, offset);
                };
              }
              return pass;
            };
            expect(maps.encode(e)).toBe(true);
            expect(maps.encode(e)).toBe(false);
            if (mode.startsWith('A') && layers > 1) {
              const rounds = mode === 'A1' ? boundedRounds : layers;
              // Depth-only variants replay for IDs. Stacks capture IDs directly.
              expect(draws.filter((n) => !n.includes('fallback'))).toHaveLength(
                2 * (rounds + Number(!!policy && !stack))
              );
              expect(indirect).toBe(policy && !tuning ? 0 : 2 * (rounds - 1));
            }
            reprojection.push(projected);
            device.queue.submit([e.finish()]);
            const snapshot = await snapshotGeometry(device, textures);
            if (variant === 'compactGather2') gathered.push(snapshot);
            // These walls exceed the inline budget. Changing the split between
            // inline hits and linked records must preserve depth and identity.
            if (variant === 'compactStack1') stacked.push(snapshot);
            if (variant === 'compactWide1')
              expect(snapshot).toEqual(stacked[step]);
            if (
              ['compactPlanes2', 'compactCull2', 'compactFine2'].includes(
                variant
              )
            )
              expect(snapshot).toEqual(gathered[step]);
            if (
              (variant === 'compactFine2' || stack) &&
              layers > 1 &&
              step === 0
            ) {
              const aux = compareGeometry(reference[step], snapshot, layers)[1];
              expect(aux.deeper - aux.missing).toBeGreaterThan(0);
            }
            if (marking === 'full') unfiltered.push(snapshot);
            else if (marking) expect(snapshot).toEqual(unfiltered[step]);
            if (step === 0) cold = snapshot;
            if (step === 2) expect(snapshot).toEqual(cold);
            if (!experiment) reference.push(snapshot);
            for (const r of compareGeometry(
              reference[step],
              snapshot,
              layers
            )) {
              expect(r.front).toBe(0);
              expect(r.gaps).toBe(0);
              if (mode.endsWith('2'))
                expect(r.different, [layers, mode, step].join(' ')).toBe(0);
            }
            expect(errors.slice(0, 2)).toEqual([]);
          }
          const center = (15 * 39 + 19) * layers * 3;
          expect(cold![0][center + 2]).toBe(1);
          if (layers > 1) {
            expect(reference[0][0][center + 5]).toBe(4);
            if (stack)
              expect(cold![0].slice(center, center + layers * 3)).toEqual(
                reference[0][0].slice(center, center + layers * 3)
              );
          }
          expect(reprojection).toEqual([
            false,
            !!experiment &&
              layers > 1 &&
              (!tuning || tuning === 'Fast' || tuning === 'Stats'),
            false,
          ]);
          expect(experiment?.fallback ?? []).toEqual([]);
          if (!experiment || mode.endsWith('2')) {
            const res = await inspectRasterBuild(
              gpu,
              () => {},
              textures,
              layers
            );
            if (!experiment) hashes = res.hashes;
            expect(res.hashes).toEqual(hashes);
          }
          if (!experiment || layers === 1)
            expect(
              gpu.memoryReport.categories.find((c) => c.id === 'adaptive')
                ?.bytes ?? 0
            ).toBe(0);
        } finally {
          dispose();
        }
      }
    }
  } finally {
    state.disposeState();
    gpu.dispose();
  }
}, 120000);
