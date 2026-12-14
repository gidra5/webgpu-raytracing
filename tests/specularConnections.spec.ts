import { expect, it } from 'vitest';
import { vec3 } from 'gl-matrix';
import { createRenderer } from '../src/render';
import {
  cacheRecordWords,
  SampleRetention,
  ShadingModel,
  SkyboxType,
} from '../src/store';
import { sparseRecordFields } from '../src/sparseHistory';
import { createTestState } from './support/appState';
import { wall } from './support/secondaryScene';

it.each([true, false])(
  'GI=%s extends retained glass prefixes beyond a two-vertex job and freezes them at zero budget',
  async (gi) => {
    const canvas = document.createElement('canvas');
    canvas.style.cssText = 'width:4px;height:4px';
    document.body.append(canvas);
    const state = createTestState();
    state.setSettings({
      shadingModel: ShadingModel.MetallicRoughness,
      skybox: SkyboxType.None,
      sunIntensity: 0,
      environmentIntensity: 0,
      randomSeed: 42,
      camera: { jitterStrength: 0 },
      gi: { enabled: gi, bouncesDepth: 2 },
      rayBudget: { enabled: true, scaling: 'per-pixel', perPixel: 4 },
      reprojection: {
        secondaryPlanes: true,
        secondaryViews: true,
        secondaryDepthResolution: 8,
      },
      gBuffer: {
        samples: 2,
        neighborSamples: 1,
        graceSamples: 1,
        layers: 5,
        policy: SampleRetention.KeepFirst,
      },
      reconstructionOptions: {
        emaEnabled: false,
        fillHoles: false,
        storeJacobian: false,
        storeHessian: false,
        cacheFill: false,
        uvGradientFill: false,
      },
    });
    state.setCamera([0, 0, 0], [0, 0, 0, 1]);
    const renderer = await createRenderer(canvas, state),
      errors: string[] = [];
    renderer.debugGPU!.device.addEventListener('uncapturederror', (e) =>
      errors.push(e.error.message)
    );
    function plane(z: number, front: boolean, material: number) {
      const corners = [
        [-20, -20, z],
        [20, -20, z],
        [20, 20, z],
        [-20, 20, z],
      ];
      if (!front) corners.reverse();
      const model = wall(corners);
      model.normals = [vec3.fromValues(0, 0, front ? 1 : -1)];
      model.faces.forEach((f) => (f.materialIdx = material));
      return model;
    }
    const words = cacheRecordWords(state.store),
      fields = sparseRecordFields(words),
      at = fields.connection;
    const readRoots = async () => {
      const raw = new Uint32Array(
          await renderer.readBuffer('Stable cache point pool')
        ),
        f = new Float32Array(raw.buffer);
      const roots: {
        id: number;
        depth: number;
        state: number;
        frame: number;
        origin: number;
        object: number;
        rgb: number[];
        optical: number;
      }[] = [];
      for (let p = 0; p < Math.min(raw[0], raw[2]); p++) {
        if (!(raw[4 + raw[2] * words + p] & 1)) continue;
        const base = 4 + p * words;
        if (
          (raw[base + 7] & 0x7fffffff) !== 0 ||
          raw[base + 8] === 0 ||
          raw[base + at + 14] === 0
        )
          continue;
        roots.push({
          id: p,
          depth: raw[base + at + 14] & 0x00ffffff,
          state: raw[base + at + 14],
          frame: raw[base + at + 15],
          origin: f[base + at + 2],
          object: raw[base + at + 13],
          rgb: Array.from(f.slice(base + 4, base + 7)),
          optical: fields.optical ? raw[base + fields.optical] : 0,
        });
      }
      return roots;
    };
    try {
      await renderer.loadScene({
        name: 'Two glass slabs and an emitter',
        models: [
          plane(-1, true, 0),
          plane(-1.2, false, 0),
          plane(-2, true, 0),
          plane(-2.2, false, 0),
          plane(-4, true, 1),
        ],
        materials: [
          {
            name: 'Tinted glass',
            color: vec3.fromValues(0.8, 0.9, 1),
            emission: vec3.create(),
            metallic: 0,
            roughness: 0,
            transmission: 1,
            ior: 1,
            doubleSided: true,
          },
          {
            name: 'Emitter',
            color: vec3.create(),
            emission: vec3.fromValues(1, 1, 1),
          },
        ],
      });
      for (let frame = 0; frame < 30; frame++) {
        await renderer.renderFrame(frame);
      }
      const roots = await readRoots(),
        resolved = roots.filter((r) => (r.state & 0x80000000) !== 0);
      console.info('Resolved glass connections', {
        roots: roots.length,
        resolved: resolved.length,
        optical: resolved.filter((r) => r.optical !== 0).length,
        maximumError: Math.max(
          ...resolved.flatMap((r) =>
            r.rgb.map((v, c) =>
              Math.abs(v - [0.8 ** 3, 0.9 ** 3, 1][c] * 1.0001 ** 2)
            )
          )
        ),
      });
      expect(resolved.length).toBeGreaterThan(4);
      expect(resolved.filter((r) => r.optical !== 0).length).toBeGreaterThan(0);
      for (const r of resolved) {
        expect(r.depth).toBe(4);
        expect(r.object).toBe(3);
        expect(r.origin).toBeCloseTo(-2.2, 5);
        expect(r.rgb[0]).toBeCloseTo(0.8 ** 3 * 1.0001 ** 2, 4);
        expect(r.rgb[1]).toBeCloseTo(0.9 ** 3 * 1.0001 ** 2, 4);
        expect(r.rgb[2]).toBeCloseTo(1.0001 ** 2, 4);
      }
      const image = (await renderer.captureLinear()).pixels;
      for (let p = 0; p < image.length; p += 4) {
        expect(image[p + 3]).toBeGreaterThan(0);
        for (let c = 0; c < 3; c++)
          expect(image[p + c]).toBeCloseTo([0.8 ** 4, 0.9 ** 4, 1][c], 3);
      }
      state.setSettings({ rayBudget: { perPixel: 0 } });
      await renderer.renderFrame(30);
      const frozen = await readRoots();
      for (let frame = 31; frame < 34; frame++)
        await renderer.renderFrame(frame);
      expect(await readRoots()).toEqual(frozen);
      state.setRuntime('position', [0.001, 0, 0]);
      state.cameraMoved();
      await renderer.renderFrame(34);
      const moved = (await renderer.captureLinear()).pixels;
      let retained = 0;
      for (let p = 0; p < moved.length; p += 4) {
        if (moved[p + 3] > 0 && moved[p] > 0.1) retained++;
      }
      expect(retained).toBeGreaterThan(0);
      expect(state.store.gi.enabled).toBe(gi);
      expect(errors).toEqual([]);
      expect(state.runtime.error).toBe('');
    } finally {
      await renderer.dispose();
      state.disposeState();
      canvas.remove();
    }
  },
  480000
);
