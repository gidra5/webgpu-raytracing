import { expect, it } from 'vitest';
import { vec3 } from 'gl-matrix';
import { createRenderer } from '../src/render';
import { createTestState } from './support/appState';
import { createFace } from '../src/scene/geometry';
import { facesBVH } from '../src/bv';
import {
  ProjectionType,
  ReconstructionFilter,
  SkyboxType,
  BloomEstimator,
} from '../src/store';

it('retains bloom reservoir samples through renderer camera movement and explicit camera updates', async ({
  skip,
}) => {
  const canvas = document.createElement('canvas');
  canvas.style.cssText = 'width:16px;height:12px';
  document.body.append(canvas);
  const state = createTestState();
  state.setSettings({
    camera: {
      projectionType: ProjectionType.Orthographic,
      orthographicSize: 8,
      jitterStrength: 0,
    },
    skybox: SkyboxType.None,
    gBuffer: { samples: 1, layers: 1 },
    reconstruction: ReconstructionFilter.None,
    reconstructionOptions: {
      emaEnabled: false,
      fillHoles: false,
      diffuseLighting: false,
    },
    gi: { bouncesDepth: 1 },
    randomSeed: 123,
    bloom: {
      enabled: true,
      estimator: BloomEstimator.ReservoirPSF,
      threshold: 0,
      temporalReuse: true,
      samples: 1,
      historyFrames: 1,
    },
  });
  const renderer = await createRenderer(canvas, state);
  const gpu = renderer.debugGPU!;
  try {
    const vertices = [
      vec3.fromValues(-100, -100, -4),
      vec3.fromValues(100, -100, -4),
      vec3.fromValues(0, 100, -4),
    ];
    const faces = [
      createFace({
        idx: 0,
        materialIdx: 0,
        p0: vertices[0],
        p1: vertices[1],
        p2: vertices[2],
        points: [0, 1, 2].map((position) => ({
          position,
          normal: 0,
          texture: 0,
        })) as any,
      }),
    ];
    await renderer.loadScene({
      name: 'Motion bloom',
      models: [
        {
          name: 'Plane',
          vertices,
          faces,
          normals: [vec3.fromValues(0, 0, 1)],
          uvs: [vec3.create()],
          bvh: facesBVH(faces, vertices),
        },
      ],
      materials: [
        {
          name: 'Emitter',
          color: vec3.create(),
          emission: vec3.fromValues(2, 4, 8),
        },
      ],
    });
    async function counts(label: string) {
      const texture = [...gpu.resources].find(
        (r) => r.label === label
      ) as GPUTexture;
      const readback = gpu.device.createBuffer({
        size: 256 * 12,
        usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
      });
      try {
        const encoder = gpu.device.createCommandEncoder();
        encoder.copyTextureToBuffer(
          { texture },
          { buffer: readback, bytesPerRow: 256 },
          [16, 12, 1]
        );
        gpu.device.queue.submit([encoder.finish()]);
        await readback.mapAsync(GPUMapMode.READ);
        const values = new Float32Array(readback.getMappedRange());
        const result = Array.from(
          { length: 16 * 12 },
          (_, i) => values[Math.floor(i / 16) * 64 + (i % 16) * 4 + 3]
        );
        readback.unmap();
        return result;
      } finally {
        readback.destroy();
      }
    }
    await renderer.renderFrame(performance.now());
    expect(await counts('Bloom reservoir 0')).toEqual(Array(16 * 12).fill(1));
    state.setRuntime('position', [0.5, 0, 0]);
    state.cameraMoved();
    await renderer.renderFrame(performance.now());
    expect(
      (await counts('Bloom reservoir 1')).filter((m) => m > 1).length
    ).toBeGreaterThan(100);
    state.setCamera([1, 0, 0]);
    await renderer.renderFrame(performance.now());
    expect(
      (await counts('Bloom reservoir 0')).filter((m) => m > 2).length
    ).toBeGreaterThan(80);
    state.setSettings({ sunIntensity: 3 });
    await renderer.renderFrame(performance.now());
    expect(await counts('Bloom reservoir 1')).toEqual(Array(16 * 12).fill(1));
  } catch (error) {
    if (
      String(error).includes(
        'A valid external Instance reference no longer exists'
      )
    ) {
      skip(
        'The browser lost its external WebGPU instance before renderer readback.'
      );
    }
    throw error;
  } finally {
    await renderer.dispose();
    state.disposeState();
    canvas.remove();
  }
}, 120000);
