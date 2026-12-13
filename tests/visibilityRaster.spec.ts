import { expect, it } from 'vitest';
import { createGPU } from '../src/gpu';
import { geometryMapShader } from '../src/shaders/geometryMaps';
import { createRoot } from 'solid-js';
import { mat4, vec3 } from 'gl-matrix';
import { createAppState } from '../src/store';
import { createSceneUploader } from '../src/scene/upload';
import { createGeometryMaps } from '../src/geometryMaps';
import { snapshotRasterVisibility } from '../src/visibility/rasterMaps';
import { wall } from './support/secondaryScene';

it('compiles quad-local model outputs in primary and packed G-buffer pipelines', async () => {
  const gpu = await createGPU(new OffscreenCanvas(2, 2).getContext('webgpu')!);
  try {
    expect(gpu.device.features.has('subgroups')).toBe(true);
    expect(
      gpu.device.limits.maxColorAttachmentBytesPerSample
    ).toBeGreaterThanOrEqual(88);
    for (const packed of [false, true]) {
      gpu.device.pushErrorScope('validation');
      const module = gpu.device.createShaderModule({
        code: geometryMapShader(1, packed, true),
      });
      const info = await module.getCompilationInfo();
      expect(
        info.messages.filter((m) => m.type === 'error').map((m) => m.message)
      ).toEqual([]);
      await gpu.device.createRenderPipelineAsync({
        layout: 'auto',
        vertex: { module, entryPoint: 'vertex' },
        fragment: {
          module,
          entryPoint: 'fragment',
          targets: [
            ...(packed
              ? [{ format: 'rgba32uint' as const }]
              : [
                  { format: 'rgba32float' as const },
                  { format: 'rg32uint' as const },
                ]),
            ...Array.from({ length: 4 }, () => ({
              format: 'rgba32float' as const,
            })),
          ],
        },
        depthStencil: {
          format: 'depth32float',
          depthWriteEnabled: true,
          depthCompare: 'greater',
        },
      });
      expect(await gpu.device.popErrorScope()).toBeNull();
    }
  } finally {
    gpu.dispose();
  }
}, 120000);

it('writes the depth winner and successive peel models during rasterization', async () => {
  const gpu = await createGPU(
    new OffscreenCanvas(16, 16).getContext('webgpu')!
  );
  const errors: string[] = [];
  gpu.device.addEventListener('uncapturederror', (e) =>
    errors.push(e.error.message)
  );
  const state = createAppState();
  state.setRuntime('view', [16, 16]);
  state.setSettings({
    debugVisibility: true,
    debugVisibilityLocal: true,
    gBuffer: { layers: 2 },
    reprojection: { secondaryPlanes: true },
  });
  state.setCamera([0, 0, 0], [0, 0, 0, 1]);
  const inverse = gpu.device.createBuffer({
    size: 64,
    usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
  });
  gpu.device.queue.writeBuffer(inverse, 0, new Float32Array(mat4.create()));
  const texture = gpu.device.createTexture({
    size: [1, 1, 1],
    format: 'rgba8unorm',
    usage: GPUTextureUsage.TEXTURE_BINDING,
  });
  try {
    const front = wall([
        [-1, -1, -2],
        [1, -1, -2],
        [1, 1, -2],
        [-1, 1, -2],
      ]),
      back = wall([
        [-2, -2, -4],
        [2, -2, -4],
        [2, 2, -4],
        [-2, 2, -4],
      ]);
    for (const m of [front, back]) m.faces.forEach((f) => (f.materialIdx = 0));
    const materials = [
      {
        name: 'opaque',
        color: vec3.fromValues(1, 1, 1),
        emission: vec3.create(),
      },
    ];
    for (const models of [
      [front, back],
      [back, front],
    ]) {
      const uploader = createSceneUploader(gpu);
      const scene = await uploader.loadModelsToBuffers(models, materials);
      const material = await uploader.loadMaterialsToBuffers(materials);
      let dispose = () => {};
      const maps = createRoot((d) => {
        dispose = d;
        return createGeometryMaps(
          gpu,
          state,
          { ...scene, ...material, materialTextures: [texture] },
          inverse,
          () => true
        );
      });
      try {
        const sources = maps.visibilitySources();
        expect(sources.length).toBe(5);
        const encoder = gpu.device.createCommandEncoder();
        expect(maps.encode(encoder)).toBe(true);
        gpu.device.queue.submit([encoder.finish()]);
        await gpu.device.queue.onSubmittedWorkDone();
        expect(errors).toEqual([]);
        const snapshot = await snapshotRasterVisibility(
          gpu,
          [
            { plane: 0, layer: 0, width: 16, height: 16, first: 0 },
            { plane: 0, layer: 1, width: 8, height: 8, first: 256 },
          ],
          sources,
          [{ view: 0, kind: 0 }]
        );
        expect(Math.abs(snapshot.models[(7 + 8 * 16) * 32 + 19])).toBeCloseTo(
          2,
          4
        );
        expect(
          Math.abs(snapshot.models[(256 + 3 + 4 * 8) * 32 + 19])
        ).toBeCloseTo(4, 4);
        expect(new Uint32Array(snapshot.models.buffer)[15]).toBe(0);
        expect(errors).toEqual([]);
      } finally {
        dispose();
      }
    }
  } finally {
    inverse.destroy();
    texture.destroy();
    gpu.dispose();
  }
}, 120000);
