import { createStackRaster } from '../src/geometryRaster';
import { adaptiveExperiment } from '../scripts/support/adaptive';
import { expect, it, vi } from 'vitest';
import { createRoot } from 'solid-js';
import { mat4, vec3 } from 'gl-matrix';
import { createGPU } from '../src/gpu';
import { createAppState } from '../src/store';
import { createSceneUploader } from '../src/scene/upload';
import { createGeometryMaps } from '../src/geometryMaps';
import { createAdditionalViewMaps } from '../src/additionalViewMaps';
import { packRasterAtlas } from '../src/rasterAtlas';
import { snapshotRasterVisibility } from '../src/visibility/rasterMaps';
import { wall } from './support/secondaryScene';
import { setRasterGeometryMode } from '../src/rasterWork';

it('packs projection rectangles without overlap or exceeding the texture limit', () => {
  const atlas = packRasterAtlas(
    [
      { width: 64, height: 80 },
      ...Array.from({ length: 4 }, () => ({ width: 24, height: 40 })),
    ],
    128
  );
  expect(atlas.width).toBeLessThanOrEqual(128);
  expect(atlas.height).toBeLessThanOrEqual(128);
  for (const [i, a] of atlas.rects.entries())
    for (const b of atlas.rects.slice(i + 1))
      expect(
        a.x + a.width <= b.x ||
          b.x + b.width <= a.x ||
          a.y + a.height <= b.y ||
          b.y + b.height <= a.y
      ).toBe(true);
});

it.each([
  [false, 2],
  [true, 2],
  [true, 8],
] as const)(
  'collects geometry and visibility models in one pass per atlas (auxiliary %s, layers %s)',
  async (auxiliary, layers) => {
    const gpu = await createGPU(
      new OffscreenCanvas(32, 24).getContext('webgpu')!
    );
    const errors: string[] = [];
    gpu.device.addEventListener('uncapturederror', (e) =>
      errors.push(e.error.message)
    );
    const state = createAppState();
    state.setRuntime('view', [32, 24]);
    state.setSettings({
      debugVisibility: true,
      debugVisibilityLocal: true,
      camera: { near: 0.01, far: 50 },
      gBuffer: { layers },
      reprojection: {
        secondaryPlanes: auxiliary,
        secondaryViews: true,
        secondaryDepthResolution: 16,
      },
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
    let dispose = () => {};
    try {
      // Two concentric boxes make every view's first and second peel observable.
      const radii = layers === 8 ? [2, 4, 6, 8, 10, 12] : [2, 4];
      const models = radii.flatMap((r) =>
        [0, 1, 2].flatMap((axis) =>
          [-1, 1].map((sign) => {
            const points = [
              [-r, -r],
              [r, -r],
              [r, r],
              [-r, r],
            ].map(([a, b]) => {
              const p = [0, 0, 0];
              p[axis] = r * sign;
              p[(axis + 1) % 3] = a;
              p[(axis + 2) % 3] = b;
              return p;
            });
            const m = wall(points);
            m.faces.forEach((f) => (f.materialIdx = 0));
            return m;
          })
        )
      );
      const materials = [
        {
          name: 'opaque',
          color: vec3.fromValues(1, 1, 1),
          emission: vec3.create(),
        },
      ];
      const uploader = createSceneUploader(gpu),
        scene = {
          ...(await uploader.loadModelsToBuffers(models, materials)),
          ...(await uploader.loadMaterialsToBuffers(materials)),
          materialTextures: [texture],
        };
      const snapshots = [];
      const passes = vi.spyOn(GPUCommandEncoder.prototype, 'beginRenderPass');
      try {
        for (const [culled, mode, strips] of [
          [false],
          [true],
          [true, undefined, true],
          ...(auxiliary
            ? (['A1', 'A2', 'B1', 'B2'] as const).map((m) => [true, m] as const)
            : []),
        ] as const) {
          setRasterGeometryMode(culled ? 'depth' : 'legacy');
          const exp = mode ? adaptiveExperiment(mode, true) : undefined;
          const raster = createStackRaster(
            'Stack',
            undefined,
            strips ? 128 * 1024 : Infinity
          );
          const maps = createRoot((d) => {
            dispose = d;
            return {
              forward: createGeometryMaps(
                gpu,
                state,
                scene,
                inverse,
                () => auxiliary,
                exp?.attach,
                raster
              ),
              other: createAdditionalViewMaps(
                gpu,
                state,
                scene,
                inverse,
                exp?.attach,
                raster
              ),
            };
          });
          const sources = [
            ...maps.forward.visibilitySources(),
            ...maps.other.visibilitySources(),
          ];
          const planes = Array.from({ length: 6 }, (_, view) =>
            Array.from({ length: auxiliary ? 5 : 1 }, (_, kind) => ({
              view,
              kind,
            }))
          ).flat();
          const grids = planes.flatMap((p, plane) => {
            const source = sources.find(
              (s) => s.view === p.view && s.kind === p.kind
            )!;
            return Array.from({ length: layers }, (_, layer) => ({
              plane,
              layer,
              width: source.width,
              height: source.height,
              first: 0,
            }));
          });
          let first = 0;
          for (const g of grids) {
            g.first = first;
            first += g.width * g.height;
          }
          state.setRuntime('historyRevision', (v) => v + 1);
          passes.mockClear();
          const encoder = gpu.device.createCommandEncoder();
          exp?.inspections.add(encoder);
          maps.forward.encode(encoder);
          maps.other.encode(encoder);
          if (!mode) {
            for (const [descriptor] of passes.mock.calls) {
              expect(
                descriptor.depthStencilAttachment?.stencilLoadOp
              ).toBeUndefined();
              expect(
                descriptor.depthStencilAttachment?.stencilStoreOp
              ).toBeUndefined();
            }
          }
          gpu.device.queue.submit([encoder.finish()]);
          await gpu.device.queue.onSubmittedWorkDone();
          expect(errors.slice(0, 2)).toEqual([]);
          expect(exp?.fallback ?? []).toEqual([]);
          if (!mode) {
            const atlases = auxiliary ? 3 : 2;
            if (strips)
              expect(passes.mock.calls.length).toBeGreaterThan(atlases);
            else expect(passes.mock.calls.length).toBe(atlases);
          }
          if (mode && layers === 2) {
            const two = await snapshotRasterVisibility(
              gpu,
              grids,
              sources,
              planes
            );
            for (const grid of grids.filter(
              (g) => planes[g.plane].kind === 0
            )) {
              const mid =
                grid.first +
                Math.floor(grid.width / 2) +
                Math.floor(grid.height / 2) * grid.width;
              expect(Math.abs(two.models[mid * 32 + 19]), mode).toBeCloseTo(
                radii[grid.layer],
                4
              );
            }
          }
          if (!mode || mode.endsWith('2'))
            snapshots.push({
              ...(await snapshotRasterVisibility(gpu, grids, sources, planes)),
              planes,
            });
          dispose();
          dispose = () => {};
        }
      } finally {
        passes.mockRestore();
      }
      for (const snapshot of snapshots.slice(1)) {
        expect(new Uint32Array(snapshot.models.buffer)).toEqual(
          new Uint32Array(snapshots[0].models.buffer)
        );
        expect(snapshot.states).toEqual(snapshots[0].states);
      }
      const { planes, grids } = snapshots[1];
      for (let view = 0; view < 6; view++)
        for (let layer = 0; layer < layers; layer++) {
          const plane = planes.findIndex(
              (p) => p.view === view && p.kind === 0
            ),
            g = grids.find((g) => g.plane === plane && g.layer === layer)!;
          const index =
            g.first +
            Math.floor(g.width / 2) +
            Math.floor(g.height / 2) * g.width;
          expect(
            Math.abs(snapshots[1].models[index * 32 + 19]),
            'view ' + view + ' layer ' + layer
          ).toBeCloseTo(radii[layer] ?? 0, 4);
        }
      expect(errors).toEqual([]);
    } finally {
      setRasterGeometryMode('auto');
      dispose();
      inverse.destroy();
      texture.destroy();
      gpu.dispose();
    }
  },
  120000
);
