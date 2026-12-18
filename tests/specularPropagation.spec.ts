import { expect, it } from 'vitest';
import { vec3 } from 'gl-matrix';
import { rayPriorityLayout } from '../src/rays/targets';
import { patchLayout } from '../src/gaussian';
import { createRenderer } from '../src/render';
import {
  cacheRecordWords,
  defaultSettings,
  SkyboxType,
} from '../src/store';
import { createTestState } from './support/appState';
import { wall } from './support/secondaryScene';

it.each([1, 2])(
  'carries cached indirect RGB through a mirror and a glass slab with %i bounce(s)',
  async (bouncesDepth) => {
    const canvas = document.createElement('canvas');
    canvas.style.cssText = 'width:16px;height:8px';
    document.body.append(canvas);
    const state = createTestState();
    state.setSettings({
      randomSeed: 42,
      skybox: SkyboxType.None,
      sunIntensity: 0,
      gi: { ...defaultSettings.gi, bouncesDepth },
      gBuffer: { samples: 2, layers: 4, neighborSamples: 1, graceSamples: 1 },
      camera: { jitterStrength: 0, far: 30, fov: Math.PI / 2 },
      reprojection: {
        enabled: true,
        secondaryViews: true,
        secondaryPlanes: true,
        secondaryDepthResolution: 8,
      },
      reconstructionOptions: {
        stochasticGather: false,
        cacheFill: false,
        fillHoles: false,
        emaEnabled: false,
      },
      rayBudget: { enabled: true, scaling: 'fixed', fixed: 512 },
      pathCache: { percent: 0 },
    });
    state.setCamera([0, 0, 0], [0, 0, 0, 1]);
    const renderer = await createRenderer(canvas, state);
    const gpu = renderer.debugGPU!;
    const panel = (x0: number, x1: number, z: number, m: number) => {
      const p = wall([
        [x0, -6, z],
        [x1, -6, z],
        [x1, 6, z],
        [x0, 6, z],
      ]);
      p.normals = [vec3.fromValues(0, 0, Math.sign(x1 - x0))];
      for (const f of p.faces) f.materialIdx = m;
      return p;
    };
    try {
      await renderer.loadScene({
        name: 'Unlit receivers',
        models: [
          panel(-6, 0, -1, 0),
          panel(0, 6, -1, 1),
          panel(6, 0, -1.25, 1),
          panel(6, -6, 1, 2),
          panel(-6, 6, -2, 2),
          // The far face of an opaque slab, hidden and facing away.
          panel(6, -6, -3, 2),
        ],
        materials: [
          {
            name: 'Mirror',
            color: vec3.fromValues(0.8, 0.8, 0.8),
            metallic: 1,
            roughness: 0,
            emission: vec3.create(),
          },
          {
            name: 'Glass',
            color: vec3.fromValues(1, 1, 1),
            metallic: 0,
            roughness: 0,
            transmission: 1,
            ior: 1.5,
            doubleSided: true,
            emission: vec3.create(),
          },
          {
            name: 'Receiver',
            color: vec3.fromValues(0.5, 0.5, 0.5),
            metallic: -1,
            roughness: 1,
            emission: vec3.create(),
          },
        ],
      });
      for (let i = 0; i < 8; i++) await renderer.renderFrame(i);
      const before = await renderer.captureLinear();
      expect(before.pixels.every((x, i) => i % 4 === 3 || x === 0)).toBe(true);
      // No light sources or sky. Only the hidden receivers get a signal.
      // The mirror sees the red panel behind the camera, glass sees green.
      const words = cacheRecordWords(state.store);
      const d = patchLayout(words).direction;
      const label = 'Stable cache point pool';
      const raw = new Uint32Array(await renderer.readBuffer(label));
      const pool = [...gpu.resources].find(
        (r) => r.label === label
      ) as GPUBuffer;
      const written = [0, 0];
      for (let i = 0; i < Math.min(raw[0], raw[2]); i++) {
        if (!(raw[4 + raw[2] * words + i] & 1)) continue;
        const off = 4 + i * words;
        const receiver = (raw[off + 7] & 0x7fffffff) - 3;
        if (receiver !== 0 && receiver !== 1) continue;
        const indirect = new Float32Array(3);
        indirect[receiver] = 1;
        gpu.device.queue.writeBuffer(pool, (off + d + 11) * 4, indirect);
        written[receiver]++;
      }
      for (const n of written) expect(n).toBeGreaterThan(0);
      for (let i = 8; i < 24; i++) await renderer.renderFrame(i);
      const { pixels, width, height } = await renderer.captureLinear();
      // Feedback is emitted even when the receiver is the last vertex.
      const { receiverWord, receiverWords } = rayPriorityLayout({
        pixels: width * height,
        refinement: raw[2],
        discovery: 1,
        samples: state.store.gBuffer.samples,
        receiverFeedback: true,
      });
      const hints = new Uint32Array(
        await renderer.readBuffer(
          'Ray priorities and coverage claims',
          receiverWord * 4,
          receiverWords * 4
        )
      );
      expect(hints.some((word) => word >>> 12 >= 8)).toBe(true);
      const sums = [0, 0];
      for (let i = 0; i < width * height; i++) {
        const side = Number(i % width >= width / 2);
        sums[side] += pixels[4 * i + side];
      }
      expect(sums[0]).toBeGreaterThan(0.01);
      expect(sums[1]).toBeGreaterThan(0.01);

      // All previous mirror observations are red. Change only the hidden
      // receiver to blue, then translate far outside the old mirror lobe.
      // With no jobs, only a lookup at the new reflected hit can show blue.
      const history = new Uint32Array(await renderer.readBuffer(label));
      // Check stored transport independently of any display fallback.
      const stored = new Float32Array(history.buffer);
      let rearUpdates = 0;
      const totals = [0, 0];
      for (let i = 0; i < Math.min(history[0], history[2]); i++) {
        if (!(history[4 + history[2] * words + i] & 1)) continue;
        const off = 4 + i * words;
        const model = history[off + 7] & 0x7fffffff;
        if (model === 5) {
          // Its receiver is outside the slab. Starting the discovery
          // ray at the camera would flip the side and give zero throughput.
          expect(history[off + 7] >>> 31).toBe(1);
          expect(stored[off + d + 10]).toBeLessThan(0);
          if (
            raw[off + 7] === history[off + 7] &&
            raw[off + 8] === history[off + 8] &&
            history[off + d + 7] > raw[off + d + 7] &&
            stored[off + d + 3] > 0
          )
            rearUpdates++;
        }
        if (model < 2) totals[model] += stored[off + d + 11 + model];
      }
      expect(rearUpdates).toBeGreaterThan(0);
      for (const sum of totals) expect(sum).toBeGreaterThan(0.01);
      const blue = new Float32Array([0, 0, 1]);
      // The unlit receiver now carries a constant blue incident field.
      // Reset RGB correlations as well as the mean so the fit cannot
      // reconstruct the old red signal from its spatial gradients.
      const incident = new Float32Array([0, 0, 2]);
      const layout = patchLayout(words);
      for (let i = 0; i < Math.min(history[0], history[2]); i++) {
        if (!(history[4 + history[2] * words + i] & 1)) continue;
        const off = 4 + i * words;
        if ((history[off + 7] & 0x7fffffff) !== 3) continue;
        gpu.device.queue.writeBuffer(pool, (off + 4) * 4, incident);
        gpu.device.queue.writeBuffer(pool, (off + d + 11) * 4, blue);
        const cov = history.slice(
          off + layout.covariance,
          off + layout.covariance + 55
        );
        let entry = 0;
        for (let row = 0; row < 10; row++) {
          for (let col = row; col < 10; col++) {
            if (col >= 7) cov[entry] = 0;
            entry++;
          }
        }
        gpu.device.queue.writeBuffer(pool, (off + layout.covariance) * 4, cov);
      }
      state.setSettings({ rayBudget: { fixed: 0 } });
      state.setRuntime('position', [0.25, 0, 0]);
      state.cameraMoved();
      for (let frame = 24; frame <= 25; frame++) {
        await renderer.renderFrame(frame);
        const moved = await renderer.captureLinear();
        // The receiver samples cover the rear view. At z=+1 the virtual
        // camera is three times farther away than the real camera. The
        // middle rows at x=5 hit the covered region, x=4 crosses its seam.
        for (const y of [3, 4]) {
          for (const x of [4, 5]) {
            const at = 4 * (y * width + x);
            expect(moved.pixels[at]).toBeCloseTo(0, 3);
            expect(moved.pixels[at + 2]).toBeCloseTo(0.8, 3);
          }
          // A cell on the same triangle well outside the reflected
          // pixel footprint must not paint the rest of the mirror blue.
          expect(moved.pixels[4 * y * width + 2]).toBe(0);
        }
      }
      if (bouncesDepth === 1) {
        // Observe one pixel switching from a display estimate to a real
        // point. Verify that the point itself carries the indirect signal.
        const pixel = 3 * width + 5;
        const representative = async () =>
          new Uint32Array(
            await renderer.readBuffer(
              'Cell admission and presentation scratch',
              (4 + pixel) * 4,
              4
            )
          )[0];
        expect(await representative()).toBe(0xffffffff);
        state.setSettings({ rayBudget: { fixed: 512 } });
        let recorded = false;
        for (let frame = 26; frame < 42; frame++) {
          await renderer.renderFrame(frame);
          const id = await representative();
          if (id >= 0xfffffffe) continue;
          const point = await renderer.readBuffer(
            label,
            (4 + id * words) * 4,
            words * 4
          );
          expect(new Uint32Array(point)[7] & 0x7fffffff).toBe(0);
          expect(new Float32Array(point)[d + 13]).toBeGreaterThan(0);
          const image = await renderer.captureLinear();
          expect(image.pixels[pixel * 4 + 2]).toBeGreaterThan(0);
          recorded = true;
          break;
        }
        expect(recorded).toBe(true);
      }
    } finally {
      await renderer.dispose();
      state.disposeState();
      canvas.remove();
    }
  },
  240000
);
