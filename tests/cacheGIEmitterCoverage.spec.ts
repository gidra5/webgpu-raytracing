import { expect, it } from 'vitest';
import { vec3 } from 'gl-matrix';
import { createRenderer } from '../src/render';
import { createTestState } from './support/appState';
import { wall } from './support/secondaryScene';
import {
  SamplingMethod,
  SampleRetention,
  SkyboxType,
  MeshLightSampling,
} from '../src/store';
import { CacheResolution } from '../src/multiview/types';

it('replenishes interior and silhouette coverage after camera movement with full-probability GI', async () => {
  const canvas = document.createElement('canvas');
  canvas.style.cssText = 'width:256px;height:144px';
  document.body.append(canvas);
  const state = createTestState();
  const views = state.store.multiview.views.map((v) => ({
    ...v,
    enabled: true,
    resolutionMode: CacheResolution.Absolute,
    resolution: { u: 16, v: 16, w: 32 },
    layers: 2,
  }));
  state.setSettings({
    randomSeed: 20250802,
    skybox: SkyboxType.None,
    meshLightSampling: MeshLightSampling.AreaBRDFMixture,
    pixelRenderProbability: 1,
    sampling: { method: SamplingMethod.FAST },
    camera: { jitterStrength: 1, far: 1000 },
    gBuffer: {
      layers: 3,
      samples: 1,
      neighborSamples: 1,
      graceSamples: 1,
      policy: SampleRetention.KeepFirst,
    },
    reprojection: {
      cellFootprint: 2,
      secondaryPlanes: true,
      secondaryViews: true,
      secondaryDepthResolution: 128,
    },
    multiview: { views },
    gi: {
      enabled: true,
      progressive: true,
      bouncesDepth: 1,
      walkDepth: 1,
      cacheSize: 8,
      referencesPerPath: 1,
    },
  });
  const light = wall([
    [-2.839624, 3.194402, -5.53629],
    [2.516707, 3.194402, -5.53629],
    [2.516707, 3.195239, -1.868192],
    [-2.839624, 3.195239, -1.868192],
  ]);
  light.faces.forEach((f) => (f.materialIdx = 0));
  const ceiling = wall([
    [-8, 3.20475, -12],
    [8, 3.20475, -12],
    [8, 3.20475, 1],
    [-8, 3.20475, 1],
  ]);
  ceiling.faces.forEach((f) => (f.materialIdx = 1));
  const renderer = await createRenderer(canvas, state);
  try {
    await renderer.loadScene({
      name: 'Thin ceiling emitter over opaque ceiling',
      models: [light, ceiling],
      materials: [
        {
          name: 'Light',
          color: vec3.create(),
          emission: vec3.fromValues(3, 3, 3),
        },
        {
          name: 'Ceiling',
          color: vec3.create(),
          emission: vec3.fromValues(1, 1, 1),
        },
      ],
    });
    state.setCamera([0, 0, 2]);
    for (let frame = 0; frame < 56; frame++) {
      if (frame >= 4 && frame <= 20) {
        const x =
          frame < 20 ? 0.3 * Math.sin(((frame - 3) / 16) * Math.PI * 2) : 0;
        state.setRuntime('position', [x, 0, 2]);
        state.cameraMoved();
      }
      if (frame >= 20 && frame < 36) {
        const angle = Math.PI * Math.sin(((frame - 19) / 16) * Math.PI * 2);
        state.setRuntime('orientation', [
          0,
          Math.sin(angle / 2),
          0,
          Math.cos(angle / 2),
        ]);
        state.cameraMoved();
      } else if (frame === 36) {
        state.setRuntime('orientation', [0, 0, 0, 1]);
        state.cameraMoved();
      }
      await renderer.renderFrame(frame);
      expect(state.runtime.error).toBe('');
      const image = await renderer.captureLinear();
      // Check moving frames too. Every corner hits the emissive ceiling inside
      // its outer boundary, so a jittered primary ray must have real coverage.
      const tx =
        frame >= 4 && frame < 20
          ? 0.3 * Math.sin(((frame - 3) / 16) * Math.PI * 2)
          : 0;
      const yaw =
        frame >= 20 && frame < 36
          ? Math.PI * Math.sin(((frame - 19) / 16) * Math.PI * 2)
          : 0;
      const c = Math.cos(yaw),
        sn = Math.sin(yaw),
        missing = [];
      for (let y = 0; y < 144; y++)
        for (let x = 0; x < 256; x++) {
          const covered = [
            [0, 0],
            [1, 0],
            [0, 1],
            [1, 1],
          ].every(([ox, oy]) => {
            const rx = (2 * (x + ox) - 256) / 256,
              ry = (2 * (y + oy) - 144) / 256;
            if (ry <= 0) return false;
            const t = 3.20475 / ry,
              px = tx + (c * rx - sn) * t,
              pz = 2 + (-sn * rx - c) * t;
            return (
              Math.abs(px) < 7.99 &&
              pz > -11.99 &&
              pz < 0.99 &&
              t * Math.hypot(rx, ry, 1) < 999
            );
          });
          if (!covered) continue;
          const at = (x + y * 256) * 4;
          if (image.pixels[at + 3] === 0 || image.pixels[at] < 0.99)
            missing.push({
              x,
              y,
              c: Array.from(image.pixels.slice(at, at + 4)),
            });
        }
      expect(missing, 'full-footprint coverage, moving frame ' + frame).toEqual(
        []
      );
      if (frame >= 20 && frame < 40) continue;
      const bad = [];
      for (let y = 131; y < 141; y++)
        for (let x = 88; x < 168; x++) {
          const at = (x + y * 256) * 4;
          const c = Array.from(image.pixels.slice(at, at + 4));
          if (c[3] === 0 || Math.abs(c[0] - 3) > 1e-4) bad.push({ x, y, c });
        }
      if (bad.length) {
        console.info(
          'Ceiling emitter failures',
          frame,
          bad.slice(0, 20),
          await renderer.inspectSamples(bad[0].x, bad[0].y),
          await renderer.inspectGI()
        );
      }
      expect(bad, 'ceiling emitter coverage, frame ' + frame).toEqual([]);
      // Both sheets emit. Their subpixel boundary must never turn black merely
      // because all retained points in a full bucket belong to a deeper peel.
      if (frame >= 40) {
        const holes = [];
        for (let y = 120; y < 143; y++)
          for (let x = 86; x < 170; x++) {
            const at = (x + y * 256) * 4;
            if (image.pixels[at + 3] === 0 || image.pixels[at] < 0.99)
              holes.push({
                x,
                y,
                color: Array.from(image.pixels.slice(at, at + 4)),
              });
          }
        expect(holes, 'emissive silhouette coverage, frame ' + frame).toEqual(
          []
        );
      }
    }
  } finally {
    await renderer.dispose();
    state.disposeState();
    canvas.remove();
  }
}, 240000);
