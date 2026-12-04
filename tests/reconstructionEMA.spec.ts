import { expect, it } from 'vitest';
import { mat4 } from 'gl-matrix';
import { createGPU } from '../src/gpu';
import { emaShader } from '../src/shaders/reconstruction';
import reproject from '../src/shaders/reprojection';
import {
  defaultReconstructionOptions,
  EMAMotionMode,
  defaultSettings,
  ProjectionType,
  FovOrientation,
} from '../src/store';

it('handles reprojected EMA and motion-dependent screen-pixel accumulation', async () => {
  const canvas = document.createElement('canvas');
  const gpu = await createGPU(canvas.getContext('webgpu')!);
  const { device } = gpu;
  try {
    const pixels = new Float32Array(4 * 2 * 4),
      history = new Float32Array(pixels.length);
    for (let layer = 0; layer < 2; layer++)
      for (let x = 0; x < 4; x++) {
        const offset = (layer * 4 + x) * 4;
        pixels.set(
          x === 1 || x === 3
            ? [0, 0, 0, -1]
            : [10 + layer, 10 + layer, 10 + layer, 4],
          offset
        );
        history.set(
          [
            2 + 2 * x + layer,
            2 + 2 * x + layer,
            2 + 2 * x + layer,
            x < 2 ? 1 : 0,
          ],
          offset
        );
      }
    const input = gpu.createTexture(
      { width: 4, height: 1, depthOrArrayLayers: 2, data: pixels },
      { usage: GPUTextureUsage.STORAGE_BINDING }
    );
    const previous = gpu.createTexture(
      { width: 4, height: 1, depthOrArrayLayers: 2, data: history },
      { usage: GPUTextureUsage.STORAGE_BINDING }
    );
    const output = gpu.createTexture(
      { width: 4, height: 1, depthOrArrayLayers: 2 },
      { usage: GPUTextureUsage.STORAGE_BINDING | GPUTextureUsage.COPY_SRC }
    );
    const current = gpu.createTexture(
      { width: 4, height: 1, depthOrArrayLayers: 2 },
      { usage: GPUTextureUsage.STORAGE_BINDING | GPUTextureUsage.COPY_SRC }
    );
    const geometry = gpu.createStorageBuffer(
      8 * 64,
      'Current EMA geometry',
      GPUBufferUsage.COPY_DST
    );
    const oldGeometry = gpu.createStorageBuffer(
      8 * 64,
      'Previous EMA geometry',
      GPUBufferUsage.COPY_DST
    );
    const frame = gpu.createUniformBuffer(32),
      view = gpu.createUniformBuffer(64),
      oldView = gpu.createUniformBuffer(64);
    gpu.writeBuffer(view, 0, mat4.create() as Float32Array);
    const settings = {
      ...structuredClone(defaultSettings),
      camera: {
        ...defaultSettings.camera,
        projectionType: ProjectionType.Orthographic,
        orthographicSize: 2,
        fovOrientation: FovOrientation.Horizontal,
      },
    };
    for (const [
      rate,
      counter,
      motion,
      shift,
      mismatch,
      reprojection = true,
      motionMode = EMAMotionMode['Discard history'],
      probability = 1,
      rotation = 0,
    ] of [
      [0, 1, 0, 0, ''],
      [0.25, 1, 0, 0, ''],
      [1, 1, 0, 0, ''],
      [0.25, 0, 0, 0, ''],
      [0.25, 1, 1, 0, ''],
      [0.25, 1, 1, 1, ''],
      [0.25, 0, 1, 1, ''],
      [0.25, 1, 1, 0.5, ''],
      [0.25, 1, 1, -1, ''],
      [0.25, 1, 1, 10, ''],
      [0.25, 1, 1, 1, 'object'],
      [0.25, 1, 1, 1, 'depth'],
      [0.25, 1, 1, 1, 'normal'],
      [0.25, 1, 1, 0.5, 'mixed'],
      [0.25, 1, 1, 1, 'missing geometry'],
      [0.25, 1, 1, 1, '', false],
      [0.25, 0, 1, 10, 'object', false],
      [0.25, 1, 1, 1, 'missing geometry', false],
      [0.25, 0, 0, 0, '', false],
      [0.25, 1, 0, 0, '', false],
      [0, 1, 1, 1, '', false],
      [0.25, 1, 1, 0, '', false, EMAMotionMode['Scale rate']],
      [0.25, 1, 1, 0.5, '', false, EMAMotionMode['Scale rate']],
      [0.25, 1, 1, -0.5, '', false, EMAMotionMode['Scale rate']],
      [0.25, 1, 1, 1, '', false, EMAMotionMode['Scale rate']],
      [0.25, 0, 1, 1, '', false, EMAMotionMode['Scale rate']],
      [0.25, 1, 1, 2, '', false, EMAMotionMode['Scale rate']],
      [0.25, 1, 1, 10, '', false, EMAMotionMode['Scale rate']],
      [0, 1, 1, 1, '', false, EMAMotionMode['Scale rate']],
      [0.25, 1, 1, 0.5, 'missing geometry', false, EMAMotionMode['Scale rate']],
      [0.25, 1, 0, 0, '', true, EMAMotionMode['Discard history'], 0.25],
      [0.25, 1, 0, 0, '', true, EMAMotionMode['Discard history'], 0],
      [0.25, 1, 0, 0, '', false, EMAMotionMode['Discard history'], 0.25],
      [0.25, 1, 0, 0, '', false, EMAMotionMode['Discard history'], 0],
      [0.25, 1, 1, 1, '', false, EMAMotionMode['Discard history'], 0.25],
      [0.25, 1, 1, 1, '', false, EMAMotionMode['Discard history'], 0],
      [0.25, 1, 1, 0.5, '', false, EMAMotionMode['Scale rate'], 0.25],
      [0.25, 1, 1, 0.5, '', false, EMAMotionMode['Scale rate'], 0],
      [0.25, 1, 1, 2, '', false, EMAMotionMode['Scale rate'], 0.25],
      [0.25, 1, 1, 2, '', false, EMAMotionMode['Scale rate'], 0],
      [0.25, 1, 1, 0, '', false, EMAMotionMode['Scale rate'], 1, Math.PI / 3],
      [0.25, 1, 1, 0, 'invalid projection', false, EMAMotionMode['Scale rate']],
      [0.25, 1, 0, 0, '', true, EMAMotionMode['Scale rate']],
      [0.25, 1, 1, 0, '', true, EMAMotionMode['Scale rate']],
      [0.25, 1, 1, 0.5, '', true, EMAMotionMode['Scale rate']],
      [0.25, 0, 1, 0.5, '', true, EMAMotionMode['Scale rate']],
      [0.25, 1, 1, 1, '', true, EMAMotionMode['Scale rate']],
      [0.25, 1, 1, -0.5, '', true, EMAMotionMode['Scale rate']],
      [0.25, 1, 1, 2, '', true, EMAMotionMode['Scale rate']],
      [0.25, 1, 1, 0.5, '', true, EMAMotionMode['Scale rate'], 0.25],
      [0.25, 1, 1, 0.5, '', true, EMAMotionMode['Scale rate'], 0],
      [0.25, 1, 1, 2, '', true, EMAMotionMode['Scale rate'], 0],
      [0.25, 1, 1, 0.5, 'mixed', true, EMAMotionMode['Scale rate']],
      [0.25, 1, 1, 0.5, 'object', true, EMAMotionMode['Scale rate']],
      [0.25, 1, 1, 0.5, 'missing geometry', true, EMAMotionMode['Scale rate']],
    ] as const) {
      device.pushErrorScope('validation');
      const currentData = new ArrayBuffer(8 * 64),
        oldData = new ArrayBuffer(8 * 64);
      const c = new Float32Array(currentData),
        o = new Float32Array(oldData),
        ids = new Uint32Array(oldData);
      for (let layer = 0; layer < 2; layer++)
        for (let x = 0; x < 4; x++) {
          const idx = (layer * 4 + x) * 16;
          c.set(
            [
              0,
              0,
              0,
              0,
              0,
              0,
              1,
              mismatch === 'missing geometry' ? 0 : 1,
              (x + 0.5 - 2) / 2,
              0,
              -2,
              0,
              0,
              0,
              1,
              0,
            ],
            idx
          );
          o.set(
            [
              0,
              0,
              0,
              0,
              0,
              0,
              1,
              1,
              (x + 0.5 - 2 - shift) / 2,
              0,
              mismatch === 'depth' ? -20 : -2,
              0,
              0,
              0,
              mismatch === 'normal' ? -1 : 1,
              0,
            ],
            idx
          );
          ids[idx + 11] =
            mismatch === 'object' || (mismatch === 'mixed' && x === 1) ? 1 : 0;
        }
      gpu.writeBuffer(geometry, 0, currentData);
      gpu.writeBuffer(oldGeometry, 0, oldData);
      const inverse = mat4.create();
      inverse[12] = shift / 2;
      if (rotation) mat4.rotateZ(inverse, inverse, rotation);
      if (mismatch === 'invalid projection') inverse[14] = 4;
      gpu.writeBuffer(oldView, 0, inverse as Float32Array);
      const frameData = new Uint32Array([counter, motion, 0, 0, 0, 0, 0, 0]);
      new Float32Array(frameData.buffer)[7] = probability;
      gpu.writeBuffer(frame, 0, frameData);
      const p = gpu.computePipeline({
        shader: (x) => `
        ${x.bindStorageTexture('inputImage', 'read-only', input, true)}
        ${x.bindStorageTexture('outputImage', 'write-only', output, true)}
        ${x.bindStorageTexture('previousEMA', 'read-only', previous, true)}
        ${x.bindStorageTexture('currentEMA', 'write-only', current, true)}
        ${x.bindVarBuffer('read-only-storage', 'currentReconstruction:array<ReconstructionPixel>', geometry)}
        ${x.bindVarBuffer('read-only-storage', 'previousReconstruction:array<ReconstructionPixel>', oldGeometry)}
        ${x.bindVarBuffer('uniform', 'viewMatrix:mat4x4f', view)}
        ${x.bindVarBuffer('uniform', 'viewInvMatrix:mat4x4f', view)}
        ${x.bindVarBuffer('uniform', 'previousViewInvMatrix:mat4x4f', oldView)}
        struct Frame{counter:u32,motion:u32,offset:vec2u,paused:u32,retainedOnly:u32,sampleOffset:u32,renderProbability:f32}
        ${x.bindVarBuffer('uniform', 'frame:Frame', frame)}
        struct HistorySample{position:vec3f,objectIdx:u32,lens:vec2f}
        const MISS_OBJECT=0xffffffffu;const viewport=vec2u(4,1);const viewportf=vec2f(viewport);const jitter=vec2f(0);
        ${reproject(settings)}
        ${emaShader(rate, { ...defaultReconstructionOptions, emaReprojection: reprojection, emaMotionMode: motionMode, emaMotionPixels: 2 })}
      `,
      });
      const encoder = device.createCommandEncoder();
      gpu.computePass(encoder, {}, (pass) => {
        pass.setPipeline(p.pipeline);
        pass.setBindGroup(0, p.bindGroups[0]);
        pass.dispatchWorkgroups(1, 1, 2);
      });
      const readback = device.createBuffer({
        size: 1024,
        usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST,
      });
      encoder.copyTextureToBuffer(
        { texture: output },
        { buffer: readback, bytesPerRow: 256, rowsPerImage: 1 },
        [4, 1, 2]
      );
      encoder.copyTextureToBuffer(
        { texture: current },
        { buffer: readback, offset: 512, bytesPerRow: 256, rowsPerImage: 1 },
        [4, 1, 2]
      );
      device.queue.submit([encoder.finish()]);
      await readback.mapAsync(GPUMapMode.READ);
      const values = new Float32Array(readback.getMappedRange());
      for (let layer = 0; layer < 2; layer++)
        for (let x = 0; x < 4; x++) {
          const oldX = x + (motion && reprojection ? shift : 0);
          const baseRate = rate * probability;
          const movement = Math.hypot(
            shift + (Math.cos(rotation) - 1) * (x + 0.5 - 2),
            Math.sin(rotation) * (x + 0.5 - 2)
          );
          const blendRate =
            motion &&
            (!reprojection || motionMode === EMAMotionMode['Scale rate'])
              ? motionMode === EMAMotionMode['Scale rate'] &&
                !['missing geometry', 'invalid projection'].includes(mismatch)
                ? baseRate + (1 - baseRate) * Math.min(movement / 2, 1)
                : 1
              : baseRate;
          let sum = 0,
            total = 0;
          if (
            (counter > 0 || motion !== 0) &&
            blendRate < 1 &&
            oldX + 0.5 >= 0 &&
            oldX + 0.5 < 4 &&
            (!reprojection ||
              !['object', 'depth', 'normal', 'missing geometry'].includes(
                mismatch
              ))
          ) {
            const origin = Math.floor(oldX),
              fraction = oldX - origin;
            for (let tap = 0; tap < 2; tap++) {
              const j = origin + tap;
              if (
                j < 0 ||
                j >= 2 ||
                (reprojection && mismatch === 'mixed' && j === 1)
              )
                continue;
              const w = tap ? fraction : 1 - fraction;
              sum += (2 + 2 * j + layer) * w;
              total += w;
            }
          }
          const valid = total > 0.001,
            hasColor = x === 0 || x === 2,
            old = valid ? sum / total : 0;
          const expected = hasColor
            ? valid
              ? old * (1 - blendRate) + (10 + layer) * blendRate
              : 10 + layer
            : old;
          const offset = layer * 64 + x * 4;
          expect(
            values[offset],
            JSON.stringify({
              rate,
              motion,
              shift,
              mismatch,
              reprojection,
              motionMode,
              probability,
              rotation,
              x,
              layer,
            })
          ).toBeCloseTo(expected, 5);
          expect(values[offset + 3]).toBe(hasColor ? 4 : valid ? 0 : -1);
          expect(values[128 + offset + 3]).toBe(hasColor || valid ? 1 : 0);
        }
      readback.unmap();
      readback.destroy();
      expect(await device.popErrorScope()).toBeNull();
    }
  } finally {
    gpu.dispose();
  }
}, 60000);
