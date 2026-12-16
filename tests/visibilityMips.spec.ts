import { expect, it } from 'vitest';
import { vec3 } from 'gl-matrix';
import { createRenderer } from '../src/render';
import { wall } from './support/secondaryScene';
import { facesBVH } from '../src/bv';
import { mipLayout } from '../src/visibility/mips';
import {
  createAppState,
  ProjectionType,
  SampleRetention,
  ShadingModel,
  SkyboxType,
} from '../src/store';

it('packs odd, scaled and one-cell grids without padding out smaller pyramids', () => {
  const layout = mipLayout([
    { plane: 0, layer: 0, width: 5, height: 3, first: 0 },
    { plane: 0, layer: 1, width: 1, height: 1, first: 15 },
    { plane: 1, layer: 0, width: 1, height: 3, first: 16 },
  ]);
  expect(layout.levels.map((l) => l.count)).toEqual([19, 8, 3, 1]);
  expect(layout.nodes).toBe(12);
  expect(layout.planes).toEqual([
    { first: 0, count: 2 },
    { first: 2, count: 1 },
  ]);
});

it.each([false, true])(
  'classifies segments by position through visibility mips (secondary views %s)',
  async (views) => {
    const canvas = document.createElement('canvas');
    canvas.style.cssText = views
      ? 'width:32px;height:25px'
      : 'width:33px;height:25px';
    document.body.append(canvas);
    const state = createAppState();
    state.setSettings({
      resolutionScale: 1,
      debugVisibilityLocal: false,
      shadingModel: ShadingModel.Diffuse,
      skybox: SkyboxType.None,
      sunIntensity: 0,
      camera: { projectionType: ProjectionType.Perspective },
      rayBudget: { enabled: true, scaling: 'per-pixel', perPixel: 1 },
      gi: { enabled: false, bouncesDepth: 1 },
      gBuffer: {
        layers: 2,
        samples: 1,
        neighborSamples: 0,
        graceSamples: 0,
        policy: SampleRetention.KeepFirst,
      },
      reprojection: {
        enabled: true,
        secondaryPlanes: true,
        secondaryViews: views,
        secondaryDepthResolution: 8,
        layerResolutionScale: 0.75,
      },
      reconstructionOptions: {
        storeJacobian: false,
        storeHessian: false,
        cacheFill: false,
        uvGradientFill: false,
        emaEnabled: false,
        fillHoles: false,
      },
    });
    const renderer = await createRenderer(canvas, state),
      errors: string[] = [];
    renderer.debugGPU!.device.addEventListener('uncapturederror', (e) =>
      errors.push(e.error.message)
    );
    try {
      const model = wall([
        [-5, -5, -2],
        [views ? 0 : 5, -5, -2],
        [views ? 0 : 5, 5, -2],
        [-5, 5, -2],
      ]);
      if (views) {
        // H=-1/z is flat on the left and has slope +1/4 on the right.
        // This crease falls exactly on the seam between the root's children.
        const right = wall([
          [0, -5, -2],
          [6, -5, -5],
          [6, 5, -5],
          [0, 5, -2],
        ]);
        for (const face of right.faces) {
          for (const v of face.points) v.position += 4;
          face.idx += 2;
        }
        model.vertices.push(...right.vertices);
        model.faces.push(...right.faces);
        model.bvh = facesBVH(model.faces, model.vertices);
      }
      model.faces.forEach((f) => (f.materialIdx = 0));
      const second = wall([
        [-6, -6, -4],
        [6, -6, -4],
        [6, 6, -4],
        [-6, 6, -4],
      ]);
      second.faces.forEach((f) => (f.materialIdx = 0));
      await renderer.loadScene({
        name: 'Visibility edge',
        models: [model, second],
        materials: [
          {
            name: 'Emitter',
            color: vec3.create(),
            emission: vec3.fromValues(1, 2, 3),
          },
        ],
      });
      state.setCamera([0, 0, 0], [0, 0, 0, 1]);
      await renderer.renderFrame(0);
      expect(
        [...renderer.debugGPU!.resources].filter((r) =>
          r.label.startsWith('Visibility ')
        )
      ).toHaveLength(0);

      const queries = [
        { a: [-0.15, -0.1, -1], b: [-0.18, -0.14, -3] },
        { a: [-0.15, -0.1, -1], b: [-0.16, -0.12, -1.5] },
        { a: [0, 0, -1], b: [0, 0, -1] },
        { a: [-0.25, -0.2, -1], b: [-0.5, -0.4, -2] },
        { a: [-0.15, -0.1, -1], b: [0.15, 0.1, -3] },
        // Starts behind the first surface. Only the reduced second grid
        // contains the separating wall.
        { a: [-0.3, -0.3, -3], b: [-0.5, -0.5, -5] },
      ] as const;
      const first = await renderer.queryVisibilityMips(queries, {
        reference: true,
      });
      expect(first.coverageBytes).toBe(0);
      expect(first.footprintBytes).toBe(0);
      const footprintOptions = {
        build: {
          footprints: true,
          geometricSeams: true,
          shared: true,
          packed: true,
          multi: true,
        },
        policy: 'probe' as const,
        reference: true,
      };
      const certified = await renderer.queryVisibilityMips(
        queries,
        footprintOptions
      );
      expect(certified.footprintBytes).toBeGreaterThan(0);
      expect(certified.coverageBytes).toBe(0);
      expect(certified.footprintStats?.dropped).toBe(0);
      expect(certified.results[1].visibility).toBe(1);
      expect(certified.results[0].visibility).toBe(0);
      if (!views) {
        // The diagonal of the quad crosses the center of this odd grid.
        // Neither triangle covers the cell alone. Together they do.
        const joinedPlanes = new Uint32Array(
          await renderer.readBuffer('Footprint joined planes', 0, 33 * 25 * 16)
        );
        expect(
          joinedPlanes[4 * (12 * 33 + 16) + 3] & 0x7fffffff
        ).toBeGreaterThan(0);
        const central = await renderer.queryVisibilityMips(
          [{ a: [0, 0, -1], b: [0, 0, -1.5] }],
          footprintOptions
        );
        expect(central.results[0].visibility).toBe(1);
      }
      expect(
        (await renderer.queryVisibilityMips(queries, footprintOptions)).rebuilt
      ).toBe(false);
      if (!views) {
        // There are two walls over every camera pixel, even though the
        // transient list here has room for only one entry per grid cell.
        const full = await renderer.queryVisibilityMips(queries, {
          ...footprintOptions,
          build: { ...footprintOptions.build, listCapacity: 1 },
          fallback: 'unknown',
        });
        expect(full.footprintStats?.frontDropped).toBeGreaterThan(0);
        expect(full.results[0].visibility).toBe(0);
        expect(full.results[1].visibility).toBe(1);
      }
      const checked = await renderer.queryVisibilityMips(queries, {
        build: { conservative: 'clipped' },
        reference: true,
      });
      expect(checked.results[1].visibility).toBe(1);
      expect(checked.results[0].visibility).toBe(0);
      await renderer.queryVisibilityMips(queries, { reference: true });
      expect(first.projections).toBe(views ? 30 : 5);
      expect(first.rebuilt).toBe(true);
      if (views) {
        const rootLevel = Math.ceil(Math.log2(32));
        // The first grid starts each level. Read its final node via descriptors.
        const descriptors = new Uint32Array(
          await renderer.readBuffer('Visibility mip addressing')
        );
        const root = descriptors[4 * rootLevel * first.projections * 2];
        const node = await renderer.readBuffer(
          'Visibility mip bounds and masks',
          32 * root,
          32
        );
        const values = new Float32Array(node);
        expect(values[0]).toBeCloseTo(-0.5);
        expect(values[1]).toBeCloseTo(-0.25);
        expect(values[2]).toBeCloseTo(0);
        expect(values[4]).toBeCloseTo(0.25);
        const bits = new Uint32Array(node)[6];
        expect(bits & 1).toBe(1);
        expect(bits & 2).toBe(2);
        expect(bits & 32).toBe(0);
      }
      expect(first.results.map((r) => r.visibility)).toEqual([
        0,
        1,
        null,
        1,
        0,
        0,
      ]);
      expect(first.results.map((r) => r.referenceVisibility)).toEqual([
        0, 1, 0, 1, 0, 0,
      ]);
      await renderer.renderFrame(1);
      const next = await renderer.queryVisibilityMips(queries, {
        prune: false,
      });
      expect(next.rebuilt).toBe(false);
      expect(next.results.map((r) => r.visibility)).toEqual(
        first.results.map((r) => r.visibility)
      );
      expect(first.results.some((r) => r.skipped > 0)).toBe(true);
      for (const build of [
        { fused: true },
        { addressed: true },
        { shared: true },
        { packed: true },
        { multi: true },
        { shared: true, packed: true, multi: true, direct: true },
      ]) {
        const variant = await renderer.queryVisibilityMips(queries, { build });
        expect(
          variant.results.map((r) => r.visibility),
          JSON.stringify(build)
        ).toEqual(first.results.map((r) => r.visibility));
        if (build.direct) expect(variant.bytes).toBeLessThan(first.bytes);
        if (build.packed && views) {
          const descriptors = new Uint32Array(
            await renderer.readBuffer('Visibility mip addressing')
          );
          const root = descriptors[4 * 5 * first.projections * 2];
          const node = await renderer.readBuffer(
            'Visibility mip bounds and masks',
            24 * root,
            24
          );
          expect(new Float32Array(node)[0]).toBeCloseTo(-0.5);
          expect(new Uint32Array(node)[4] & 35).toBe(3);
        }
      }
      if (views) {
        for (const source of ['depth', 'triangle', 'compact'] as const) {
          const result = await renderer.queryVisibilityMips(queries, {
            build: { source, shared: true, multi: true, packed: true },
            earlyContinuity: true,
            reuseLeaf: true,
            policy: 'probe',
            fallback: 'blockers',
            reference: true,
          });
          expect(result.results.map((r) => r.visibility)).toEqual(
            result.results.map((r) => r.referenceVisibility)
          );
          expect(result.results[0].traced).toBe(false);
          expect(result.results[1].traced).toBe(true);
        }
      }
      const hybrid = {
        policy: 'probe',
        fallback: 'unknown',
        reference: true,
      } as const;
      const mixed = await renderer.queryVisibilityMips(
        Array.from({ length: 137 }, (_, i) => queries[i % queries.length]),
        hybrid
      );
      expect(
        mixed.results.every((r) => r.visibility === r.referenceVisibility)
      ).toBe(true);
      expect(mixed.results.some((r) => r.traced)).toBe(true);
      // The free-space ray is clear on both layouts. A wall crossing may
      // fall on a different triangle than either endpoint in the odd grid.
      const none = await renderer.queryVisibilityMips([queries[1]], hybrid);
      expect(none.results[0].traced).toBe(false);
      const all = await renderer.queryVisibilityMips([queries[2]], hybrid);
      expect(all.results[0].traced).toBe(true);
      expect(all.rebuilt).toBe(false);
      state.setCamera([0.01, 0, 0], [0, 0, 0, 1]);
      await expect(renderer.queryVisibilityMips(queries)).rejects.toThrow(
        /Render/
      );
      await renderer.renderFrame(2);
      expect(
        (await renderer.queryVisibilityMips(queries, hybrid)).rebuilt
      ).toBe(true);
      for (const frontOnly of ['triangle', 'chord'] as const) {
        const front = await renderer.queryVisibilityMips(queries, {
          frontOnly,
          fallback: 'unknown',
          reference: true,
        });
        expect(front.nodes).toBe(0);
        expect(front.rebuilt).toBe(false);
        expect(front.results[0].traced).toBe(false);
        expect(front.results[1].traced).toBe(frontOnly === 'triangle');
        expect(
          front.results.every((r) => r.visibility === r.referenceVisibility)
        ).toBe(true);
      }
      await renderer.releaseVisibilityMips();
      expect(
        [...renderer.debugGPU!.resources].filter((r) =>
          r.label.startsWith('Visibility ')
        )
      ).toHaveLength(0);
      const emptyRegions = await renderer.queryVisibilityMips(queries, {
        regions: { strict: true, tries: 8 },
      });
      expect(emptyRegions.results.every((r) => !r.pair)).toBe(true);
      const emptyLinks = await renderer.queryVisibilityMips(queries, {
        regions: { alignment: 'cosine' },
      });
      expect(emptyLinks.totalWeight).toBe(0);
      expect(emptyLinks.results.every((r) => !r.pair)).toBe(true);
      if (views) {
        // A concave crease exactly on the x=0 raster seam. A chord from
        // the left wall to the right wall passes in front of both.
        const left = wall([
          [-5, -5, -2],
          [0, -5, -2],
          [0, 5, -2],
          [-5, 5, -2],
        ]);
        const right = wall([
          [0, -5, -2],
          [2, -5, -1],
          [2, 5, -1],
          [0, 5, -2],
        ]);
        for (const f of right.faces) {
          for (const v of f.points) v.position += 4;
          f.idx += 2;
        }
        left.vertices.push(...right.vertices);
        left.faces.push(...right.faces);
        left.faces.forEach((f) => (f.materialIdx = 0));
        left.bvh = facesBVH(left.faces, left.vertices);
        await renderer.loadScene({
          name: 'Concave crease',
          models: [left, second],
          materials: [
            {
              name: 'White',
              color: vec3.fromValues(1, 1, 1),
              emission: vec3.create(),
            },
          ],
        });
        state.setCamera([0, 0, 0], [0, 0, 0, 1]);
        await renderer.renderFrame(0);
        for (const selectPairs of [
          'facing',
          'concave',
          'horizon',
          'interval',
        ] as const) {
          const run = await renderer.queryVisibilityMips(
            [{ a: [-0.4, 0, -2], b: [0, 0, 0] }],
            { selectPairs }
          );
          const { pair, visibility } = run.results[0];
          expect(visibility).toBeNull();
          expect(pair).toBeDefined();
          expect(pair!.from % 32).toBeLessThan(16);
          expect(pair!.to % 32).toBeGreaterThanOrEqual(16);
          expect(pair!.to - pair!.from).toEqual(pair!.distance);
        }
        const seeds = Array.from(
          { length: 137 },
          () => ({ a: [-0.4, 0, -2], b: [0, 0, 0] }) as const
        );
        const randomPairs = async (strict: boolean) =>
          (
            await renderer.queryVisibilityMips(seeds, {
              regions: { strict, tries: 16, seed: 42 },
            })
          ).results.map((v) => v.pair);
        const sampled = await randomPairs(true);
        expect(sampled.filter(Boolean).length).toBeGreaterThan(100);
        for (const pair of sampled)
          if (pair) {
            expect(pair.from < 800 && pair.to < 800).toBe(true);
            expect(pair.from % 32 < 16).not.toBe(pair.to % 32 < 16);
          }
        await randomPairs(false);
        expect(await randomPairs(true)).toEqual(sampled);
        for (const alignment of ['uniform', 'cosine', 'squared'] as const) {
          const r = await renderer.queryVisibilityMips(seeds, {
            regions: { alignment },
          });
          expect(r.totalWeight).toBeGreaterThan(0);
          const map = new Uint8Array(
            await renderer.readBuffer(
              'Visibility alignment map',
              0,
              4 * r.regionTiles
            )
          );
          expect(map.reduce((sum, w) => sum + w, 0)).toBe(r.totalWeight);
          // The only eligible horizontal links cross the center seam
          // of the root 32x32 tile. Its third and fourth slots are vertical.
          const root = map.length - 4;
          for (const v of r.results) {
            const row = Math.floor(v.pair!.from / 32);
            const weight = map[root + Number(row >= 16)];
            expect(v.pair!.probability).toBe(weight / (2 * r.totalWeight));
            expect(v.pair!.from % 32 < 16).not.toBe(v.pair!.to % 32 < 16);
            expect(v.pair!.probability).toBeGreaterThan(0);
          }
        }
        // Same crease across separate instances. The heights still agree.
        const makePanel = (xs: number[][]) => {
          const m = wall(xs);
          m.faces.forEach((f) => (f.materialIdx = 0));
          return m;
        };
        const panels = [
          makePanel([
            [-5, -5, -2],
            [0, -5, -2],
            [0, 5, -2],
            [-5, 5, -2],
          ]),
          makePanel([
            [0, -5, -2],
            [2, -5, -1],
            [2, 5, -1],
            [0, 5, -2],
          ]),
        ];
        await renderer.loadScene({
          name: 'Split crease',
          models: panels,
          materials: [
            {
              name: 'White',
              color: vec3.fromValues(1, 1, 1),
              emission: vec3.create(),
            },
          ],
        });
        state.setCamera([0, 0, 0], [0, 0, 0, 1]);
        await renderer.renderFrame(0);
        const links = (geometricSeams: boolean, splitIntervals: boolean) =>
          renderer.queryVisibilityMips(seeds, {
            build: { geometricSeams },
            splitIntervals,
            regions: { alignment: 'uniform' },
          });
        expect((await links(false, false)).totalWeight).toBe(0);
        expect((await links(false, true)).totalWeight).toBeGreaterThan(0);
        expect((await links(false, false)).totalWeight).toBe(0);
        expect((await links(true, false)).totalWeight).toBeGreaterThan(0);
        const joined = await renderer.queryVisibilityMips(seeds, {
          build: footprintOptions.build,
          regions: { alignment: 'uniform' },
        });
        expect(joined.totalWeight).toBeGreaterThan(0);
        // Shifting the near edge in depth makes this a discontinuity.
        // Geometric seams alone must no longer join the two panels.
        await renderer.loadScene({
          name: 'Depth step',
          models: [
            panels[0],
            makePanel([
              [0, -5, -1.9],
              [2, -5, -1],
              [2, 5, -1],
              [0, 5, -1.9],
            ]),
          ],
          materials: [
            {
              name: 'White',
              color: vec3.fromValues(1, 1, 1),
              emission: vec3.create(),
            },
          ],
        });
        state.setCamera([0, 0, 0], [0, 0, 0, 1]);
        await renderer.renderFrame(0);
        expect((await links(true, false)).totalWeight).toBe(0);
        const stepMap = await renderer.queryVisibilityMips(seeds, {
          build: footprintOptions.build,
          regions: { alignment: 'uniform' },
        });
        expect(stepMap.totalWeight).toBe(0);
      }
      if (!views) {
        // An odd grid samples exactly x=y=0. The open segment crosses at
        // (.006,.005,-2) inside the center cell. Opposite half-planes at its
        // ends keep the camera as the only voting projection.
        const segment = [
          { a: [-0.001, -0.001, -1.9], b: [0.013, 0.011, -2.1] },
        ] as const;
        for (const shift of [0, 0.006]) {
          const patch = wall([
            [shift - 0.002, -0.002 + shift, -2],
            [shift + 0.002, -0.002 + shift, -2],
            [shift + 0.002, 0.002 + shift, -2],
            [shift - 0.002, 0.002 + shift, -2],
          ]);
          patch.faces.forEach((f) => (f.materialIdx = 0));
          await renderer.loadScene({
            name: 'Subpixel patch',
            models: [patch, second],
            materials: [
              {
                name: 'White',
                color: vec3.fromValues(1, 1, 1),
                emission: vec3.create(),
              },
            ],
          });
          state.setCamera([0, 0, 0], [0, 0, 0, 1]);
          await renderer.renderFrame(0);
          const [raw] = (
            await renderer.queryVisibilityMips(segment, { inspect: true })
          ).results;
          const [guarded] = (
            await renderer.queryVisibilityMips(segment, {
              policy: 'agreement',
              reference: true,
            })
          ).results;
          if (shift !== 0) {
            // The front equation walk alone still misses the hidden patch.
            const chord = await renderer.queryVisibilityMips(segment, {
              guardClear: true,
              policy: 'probe',
            });
            expect(chord.results[0].visibility).toBe(1);
          }
          const patchMap = await renderer.queryVisibilityMips(
            segment,
            footprintOptions
          );
          expect(patchMap.results[0].visibility).toBeNull();
          const completed = await renderer.queryVisibilityMips(segment, {
            ...footprintOptions,
            fallback: 'unknown',
          });
          expect(completed.results[0].traced).toBe(true);
          expect(completed.results[0].visibility).toBe(shift === 0 ? 1 : 0);
          for (const conservative of [
            'relative',
            'depth',
            'clipped',
          ] as const) {
            const opts = {
              build: {
                conservative,
                shared: true,
                multi: true,
                fused: true,
                packed: true,
              },
              policy: 'probe' as const,
            };
            const guardedPatch = await renderer.queryVisibilityMips(
              segment,
              opts
            );
            expect(guardedPatch.coverageBytes).toBe(
              33 * 25 * 4 + (conservative === 'clipped' ? 1048580 : 0)
            );
            expect(guardedPatch.results[0].visibility).toBeNull();
            const fallback = await renderer.queryVisibilityMips(segment, {
              ...opts,
              fallback: 'unknown',
            });
            expect(fallback.rebuilt).toBe(false);
            expect(fallback.results[0].traced).toBe(true);
            expect(fallback.results[0].visibility).toBe(shift === 0 ? 1 : 0);
          }
          expect(guarded.referenceVisibility).toBe(shift === 0 ? 1 : 0);
          expect(guarded.visibility).toBeNull();
          if (shift === 0) {
            // The extrapolated plane crosses, but the finite patch ends first.
            expect(raw.visibility).toBe(0);
            expect(raw.details?.closest).toBeNull();
          } else {
            // The patch now blocks the ray but misses the raster sample.
            expect(raw.visibility).toBe(1);
            expect(raw.details?.closest?.fraction).toBeCloseTo(0.5, 3);
            expect(raw.details!.closest!.represented & 1).toBe(0);
          }
        }
      }
      expect(errors).toEqual([]);
    } finally {
      await renderer.dispose();
      state.disposeState();
      canvas.remove();
    }
  },
  180000
);
