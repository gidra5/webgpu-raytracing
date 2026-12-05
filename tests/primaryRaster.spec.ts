import { expect, it, vi } from 'vitest';
import { vec3 } from 'gl-matrix';
import { createRenderer } from '../src/render';
import { SampleRetention } from '../src/store';
import { createTestState } from './support/appState';
import { cube, wall } from './support/secondaryScene';

it.each([false, true])(
  'rasterizes entry, exit and background geometry for single-sided objects (rescue: %s)',
  async (rescue) => {
    const canvas = document.createElement('canvas');
    canvas.style.cssText = 'width:32px;height:24px';
    document.body.append(canvas);
    const state = createTestState();
    state.setSettings({
      camera: { jitterStrength: 0, near: 0.01, far: 50 },
      reprojection: { secondaryPlanes: rescue, secondaryDepthResolution: 64 },
      gBuffer: { layers: 4, samples: 1, policy: SampleRetention.KeepFirst },
      gi: { enabled: false, bouncesDepth: 1 },
      bloom: { enabled: false },
      motionBlur: { enabled: false },
    });
    const renderer = await createRenderer(canvas, state);
    try {
      await renderer.loadScene({
        name: 'Single-sided depth peels',
        models: [
          cube(),
          wall([
            [-8, -8, -2],
            [8, -8, -2],
            [8, 8, -2],
            [-8, 8, -2],
          ]),
        ],
        materials: [
          {
            name: 'Cube',
            color: vec3.create(),
            emission: vec3.fromValues(0, 1, 0),
          },
          {
            name: 'Wall',
            color: vec3.create(),
            emission: vec3.fromValues(1, 0, 0),
          },
        ],
      });
      state.setCamera([0, 0, 5], [0, 0, 0, 1]);
      await renderer.renderFrame(0);
      const { device, resources } = renderer.debugGPU!;
      const geometry = [...resources].find(
        (r) => r.label === 'Layer geometry normals and depth'
      ) as GPUTexture;
      const identities = [...resources].find(
        (r) => r.label === 'Layer geometry triangle and instance IDs'
      ) as GPUTexture;
      expect(geometry).toBeDefined();
      const read = device.createBuffer({
        size: 8 * 256,
        usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
      });
      try {
        const encoder = device.createCommandEncoder();
        for (let layer = 0; layer < 4; layer++) {
          const origin = {
            x: 16,
            y: 12,
            z: geometry.depthOrArrayLayers - 4 + layer,
          };
          encoder.copyTextureToBuffer(
            { texture: geometry, origin },
            { buffer: read, offset: layer * 256, bytesPerRow: 256 },
            [1, 1, 1]
          );
          encoder.copyTextureToBuffer(
            { texture: identities, origin },
            { buffer: read, offset: (4 + layer) * 256, bytesPerRow: 256 },
            [1, 1, 1]
          );
        }
        device.queue.submit([encoder.finish()]);
        await read.mapAsync(GPUMapMode.READ);
        const mapped = read.getMappedRange(),
          f = new Float32Array(mapped),
          u = new Uint32Array(mapped);
        expect(f[3]).toBeCloseTo(4, 4);
        expect(f[64 + 3]).toBeCloseTo(6, 4);
        expect(f[128 + 3]).toBeCloseTo(7, 4);
        expect(f[2]).toBeCloseTo(1, 5);
        expect(f[64 + 2]).toBeCloseTo(-1, 5);
        expect([
          u[4 * 64 + 1],
          u[5 * 64 + 1],
          u[6 * 64 + 1],
          u[7 * 64 + 1],
        ]).toEqual([0, 0, 1, 0xffffffff]);
        read.unmap();
      } finally {
        read.destroy();
      }
      for (const layer of [0, 1]) {
        const raw = await renderer.captureLinear(layer);
        const i = (16 + 12 * 32) * 4;
        expect(raw.pixels[i + 1]).toBeCloseTo(1, 5);
        expect(raw.pixels[i + 3]).toBeGreaterThan(0);
      }
      state.setSettings({ pixelRenderProbability: 0 });
      await renderer.renderFrame(1);
      const passes = vi.spyOn(GPUCommandEncoder.prototype, 'beginRenderPass');
      try {
        await renderer.renderFrame(2);
        expect(state.runtime.error).toBe('');
        expect(
          passes.mock.calls.filter(([d]) =>
            d.label?.startsWith('Primary layer')
          )
        ).toHaveLength(0);
        state.setRuntime('position', vec3.fromValues(0.02, 0, 5));
        state.cameraMoved();
        await renderer.renderFrame(3);
        expect(
          passes.mock.calls.filter(([d]) =>
            d.label?.startsWith('Primary layer')
          )
        ).toHaveLength(4);
      } finally {
        passes.mockRestore();
      }
    } finally {
      await renderer.dispose();
      state.disposeState();
      canvas.remove();
    }
  },
  90000
);

it.each([1, 2])(
  'fills a newly visible occluder despite full cells holding hidden samples (grace %s)',
  async (grace) => {
    const canvas = document.createElement('canvas');
    canvas.style.cssText = 'width:32px;height:32px';
    document.body.append(canvas);
    const state = createTestState();
    state.setSettings({
      randomSeed: 42,
      camera: { jitterStrength: 0, near: 0.01, far: 50 },
      reprojection: {
        secondaryPlanes: true,
        secondaryDepthResolution: 64,
        preserveUnassigned: false,
      },
      multiview: { enabled: false, reprojectionCapacityScale: grace },
      gBuffer: { layers: 4, samples: 1, policy: SampleRetention.KeepFirst },
      gi: { enabled: false, bouncesDepth: 1 },
      reconstructionOptions: { fillHoles: false, emaEnabled: false },
      bloom: { enabled: false },
      motionBlur: { enabled: false },
    });
    const renderer = await createRenderer(canvas, state);
    try {
      const plane = (z: number, material: number) => {
        const m = wall([
          [-8, -8, z],
          [8, -8, z],
          [8, 8, z],
          [-8, 8, z],
        ]);
        for (const f of m.faces) f.materialIdx = material;
        return m;
      };
      await renderer.loadScene({
        name: 'Disocclusion coverage',
        models: [plane(1, 0), plane(-2, 1)],
        materials: [
          {
            name: 'Foreground',
            color: vec3.create(),
            emission: vec3.fromValues(0, 1, 0),
          },
          {
            name: 'Background',
            color: vec3.create(),
            emission: vec3.fromValues(1, 0, 0),
          },
        ],
      });
      state.setCamera([0, 0, 0], [0, 0, 0, 1]);
      await renderer.renderFrame(0);
      state.setSettings({ pixelRenderProbability: 0 });
      state.setRuntime('position', vec3.fromValues(0, 0, 5));
      state.cameraMoved();
      await renderer.renderFrame(1);
      const paused = await renderer.captureLinear(0);
      expect(
        paused.pixels.filter((_, i) => i % 4 === 3 && paused.pixels[i] > 0)
          .length
      ).toBe(0);
      state.setSettings({ pixelRenderProbability: 1 });
      await renderer.renderFrame(2);
      await renderer.renderFrame(3);
      const raw = await renderer.captureLinear(0);
      let missing = 0,
        wrong = 0;
      for (let i = 0; i < 1024; i++) {
        if (raw.pixels[i * 4 + 3] === 0) missing++;
        else if (raw.pixels[i * 4] > 0 || raw.pixels[i * 4 + 1] < 0.99) wrong++;
      }
      expect(state.runtime.error).toBe('');
      expect(wrong).toBe(0);
      expect(
        missing,
        'hidden cache occupants must not block fresh visible observations'
      ).toBe(0);
    } finally {
      await renderer.dispose();
      state.disposeState();
      canvas.remove();
    }
  },
  90000
);

it('keeps close primary surfaces separate and peels through textured cutouts', async () => {
  const canvas = document.createElement('canvas');
  canvas.style.cssText = 'width:8px;height:8px';
  document.body.append(canvas);
  const state = createTestState();
  state.setSettings({
    camera: { jitterStrength: 0, near: 0.01, far: 50 },
    gBuffer: { layers: 4, samples: 1 },
    gi: { enabled: false, bouncesDepth: 1 },
    reprojection: { secondaryPlanes: false },
    bloom: { enabled: false },
    motionBlur: { enabled: false },
  });
  const renderer = await createRenderer(canvas, state);
  try {
    const transparent = new OffscreenCanvas(1, 1);
    transparent.getContext('2d')!.clearRect(0, 0, 1, 1);
    const bytes = new Uint8Array(
      await (
        await transparent.convertToBlob({ type: 'image/png' })
      ).arrayBuffer()
    );
    const plane = (z: number, material: number) => {
      const m = wall([
        [-8, -8, z],
        [8, -8, z],
        [8, 8, z],
        [-8, 8, z],
      ]);
      for (const f of m.faces) f.materialIdx = material;
      return m;
    };
    await renderer.loadScene({
      name: 'Thin layers and cutouts',
      models: [plane(1, 0), plane(0, 1), plane(-0.001, 1), plane(-2, 1)],
      materials: [
        {
          name: 'Cutout',
          color: vec3.fromValues(1, 1, 1),
          emission: vec3.create(),
          alphaCutoff: 0.5,
          baseColorTexture: { index: 0 },
        },
        {
          name: 'Opaque',
          color: vec3.create(),
          emission: vec3.fromValues(0, 1, 0),
        },
      ],
      textures: [{ name: 'Transparent cutout', mimeType: 'image/png', bytes }],
    });
    state.setCamera([0, 0, 5], [0, 0, 0, 1]);
    await renderer.renderFrame(0);
    const { device, resources } = renderer.debugGPU!;
    const geometry = [...resources].find(
      (r) => r.label === 'Layer geometry normals and depth'
    ) as GPUTexture;
    const identities = [...resources].find(
      (r) => r.label === 'Layer geometry triangle and instance IDs'
    ) as GPUTexture;
    const read = device.createBuffer({
      size: 8 * 256,
      usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
    });
    try {
      const encoder = device.createCommandEncoder();
      for (let layer = 0; layer < 4; layer++) {
        const origin = { x: 4, y: 4, z: layer };
        encoder.copyTextureToBuffer(
          { texture: geometry, origin },
          { buffer: read, offset: layer * 256, bytesPerRow: 256 },
          [1, 1, 1]
        );
        encoder.copyTextureToBuffer(
          { texture: identities, origin },
          { buffer: read, offset: (4 + layer) * 256, bytesPerRow: 256 },
          [1, 1, 1]
        );
      }
      device.queue.submit([encoder.finish()]);
      await read.mapAsync(GPUMapMode.READ);
      const mapped = read.getMappedRange(),
        f = new Float32Array(mapped),
        u = new Uint32Array(mapped);
      expect([
        u[4 * 64 + 1],
        u[5 * 64 + 1],
        u[6 * 64 + 1],
        u[7 * 64 + 1],
      ]).toEqual([1, 2, 3, 0xffffffff]);
      expect(f[3]).toBeCloseTo(5, 4);
      expect(f[64 + 3]).toBeCloseTo(5.001, 4);
      expect(f[128 + 3]).toBeCloseTo(7, 4);
      read.unmap();
    } finally {
      read.destroy();
    }
    expect(state.runtime.error).toBe('');
  } finally {
    await renderer.dispose();
    state.disposeState();
    canvas.remove();
  }
}, 90000);
