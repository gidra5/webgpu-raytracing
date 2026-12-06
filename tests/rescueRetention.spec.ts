import { expect, it, vi } from 'vitest';
import { mat4, quat, vec3 } from 'gl-matrix';
import { createRenderer } from '../src/render';
import { SampleRetention, viewportSampleCapacity } from '../src/store';
import { sampleHistoryLayout } from '../src/shaders/sampleHistory';
import { createTestState } from './support/appState';
import { createRescueValidator } from './support/rescueValidation';
import {
  sparseHistoryAddress,
  sparseHistoryLayoutFromHeader,
} from '../src/sparseHistory';
import { cube } from './support/secondaryScene';

it.each([1.5, 2])(
  'attributes bounded cube-orbit losses without an unassigned pool (footprint %s)',
  async (cellFootprint) => {
    const originalURL = location.href;
    const diagnosticURL = new URL(originalURL);
    diagnosticURL.searchParams.set('rescueRetentionDiagnostics', '1');
    history.replaceState(null, '', diagnosticURL);
    const canvas = document.createElement('canvas');
    canvas.style.cssText = 'width:32px;height:32px';
    document.body.append(canvas);
    const state = createTestState();
    state.setSettings({
      randomSeed: 42,
      camera: { near: 0.01, far: 50 },
      multiview: {
        enabled: false,
        reprojectionCapacityScale: 2,
        linearRange: 1,
      },
      reprojection: {
        secondaryPlanes: true,
        secondaryDepthResolution: 128,
        cellFootprint,
      },
      gBuffer: { layers: 4, samples: 1, policy: SampleRetention.KeepFirst },
      gi: { enabled: false, bouncesDepth: 1, samplesPerBounce: 1 },
      reconstructionOptions: { fillHoles: false, emaEnabled: false },
      bloom: { enabled: false },
      motionBlur: { enabled: false },
    });
    const renderer = await createRenderer(canvas, state);
    let validator:
      | Awaited<ReturnType<typeof createRescueValidator>>
      | undefined;
    let frames = 0;
    const pose = (angle: number, initial = false) => {
      const position = vec3.fromValues(
        5 * Math.sin(angle),
        1.4,
        5 * Math.cos(angle)
      );
      const world = mat4.targetTo(
        mat4.create(),
        position,
        [0, 0, 0],
        [0, 1, 0]
      );
      const orientation = mat4.getRotation(quat.create(), world);
      if (initial)
        state.setCamera(Array.from(position), Array.from(orientation));
      else {
        state.setRuntime('position', position);
        state.setRuntime('orientation', orientation);
        state.cameraMoved();
      }
    };
    try {
      await renderer.loadScene({
        name: 'Retained cube',
        models: [cube()],
        materials: [
          {
            name: 'Cube',
            color: vec3.create(),
            emission: vec3.fromValues(0, 1, 0),
            doubleSided: true,
          },
        ],
      });
      pose(0.5, true);
      await renderer.renderFrame(frames++);
      validator = await createRescueValidator(
        renderer,
        sampleHistoryLayout(4096, viewportSampleCapacity(state.store)),
        frames
      );
      const initial = await validator.check(frames);
      expect(initial.finite).toBeGreaterThan(100);
      expect(initial.background).toBe(0);
      state.setSettings({ pixelRenderProbability: 0 });
      const losses = {
        inDomain: 0,
        outOfDomain: 0,
        retiredByPolicy: 0,
        inDomainFinite: 0,
        inDomainBackground: 0,
        noCapacity: 0,
        noDepthRange: 0,
        competition: 0,
        unreachable: 0,
      };
      for (let step = 1; step <= 64; step++) {
        pose(step === 64 ? 0.5 : 0.5 + (step * Math.PI) / 32);
        await renderer.renderFrame(frames++);
        expect(state.runtime.error).toBe('');
        const metrics = (await renderer.inspectSecondaryMetrics())!;

        expect(metrics.dropped).toBe(
          metrics.unmatched.inDomain + metrics.unmatched.outOfDomain
        );
        for (const key of Object.keys(losses) as (keyof typeof losses)[])
          losses[key] +=
            key in metrics.unmatched
              ? metrics.unmatched[key as keyof typeof metrics.unmatched]
              : metrics.placement![
                  key as keyof NonNullable<typeof metrics.placement>
                ];
        const check = await validator.check(frames);
        expect(check.duplicates).toBe(0);
        expect(check.changedRadiance).toBe(0);
        expect(check.unknown).toBe(0);
      }
      const final = await validator.check(frames);
      console.log('No-fallback cube orbit', { initial, final, losses });
      // Normal-derived bands and neighbor-only grace impose real representation
      // limits. Keep those losses explicit instead of treating arbitrary storage
      // outside a surface's interval as successful reprojection.
      expect(final.finite + losses.inDomainFinite).toBe(initial.finite);
      expect(losses.inDomainFinite).toBeLessThanOrEqual(
        cellFootprint === 2 ? 0 : 7
      );
      expect(losses.noDepthRange).toBeLessThanOrEqual(
        cellFootprint === 2 ? 0 : 1
      );
      expect(losses.unreachable).toBe(0);
      expect(losses.competition).toBe(0);
      expect(losses.noCapacity + losses.noDepthRange).toBe(losses.inDomain);
      expect(losses.inDomain).toBe(
        losses.inDomainFinite + losses.inDomainBackground
      );
      expect(losses.outOfDomain).toBe(0);
      expect(losses.inDomainBackground).toBe(0);
      expect(final.background).toBe(0);
      expect(losses.retiredByPolicy).toBe(0);
      expect(final.missing).toBe(losses.inDomain + losses.outOfDomain);
      const compile = vi.spyOn(
        renderer.debugGPU!.device,
        'createComputePipeline'
      );
      try {
        await renderer.renderFrame(frames++);
        await renderer.renderFrame(frames++);
        expect(compile).not.toHaveBeenCalled();
      } finally {
        compile.mockRestore();
      }

      // Counts must describe packed assigned prefixes, not unassigned payloads or
      // old display counts. Check both physical banks against the completed frame.
      const capacity = viewportSampleCapacity(state.store);
      const primaryCells = 4096;
      const secondaryCells = 4 * 32 * 128 * 4;
      const slots = primaryCells * capacity;
      const secondarySlots = secondaryCells * capacity;
      const anchorWord =
        Math.ceil(
          (4 +
            2 *
              (slots +
                secondarySlots +
                primaryCells * state.store.gi.samplesPerBounce)) /
            4
        ) * 4;
      const countWord = anchorWord + slots;
      const input = new Uint32Array(
        await renderer.readBuffer('Cell admission and presentation scratch')
      );
      const primary = new Uint32Array(
        await renderer.readBuffer('Sample history ' + ((frames - 1) % 2))
      );
      const secondary = new Uint32Array(
        await renderer.readBuffer('Secondary samples ' + (frames % 2))
      );
      const primaryLayout = sparseHistoryLayoutFromHeader(primary)!;
      const secondaryLayout = sparseHistoryLayoutFromHeader(secondary)!;
      for (let cell = 0; cell < primaryCells + secondaryCells; cell++) {
        const packed =
          input[
            countWord + (frames % 2) * (primaryCells + secondaryCells) + cell
          ];
        const own = packed & 255,
          neighbors = (packed >>> 8) & 255,
          grace = (packed >>> 16) & 255,
          count = own + neighbors + grace;
        expect(own).toBeLessThanOrEqual(state.store.gBuffer.samples);
        expect(neighbors).toBeLessThanOrEqual(
          state.store.gBuffer.neighborSamples
        );
        expect(grace).toBeLessThanOrEqual(state.store.gBuffer.graceSamples);
        expect(count).toBeLessThanOrEqual(capacity);
        for (let k = 0; k < capacity; k++) {
          const words = cell < primaryCells ? primary : secondary;
          const at = sparseHistoryAddress(
            cell < primaryCells ? primaryLayout : secondaryLayout,
            words,
            (cell < primaryCells ? cell : cell - primaryCells) * capacity + k
          );
          const birth = at < 0 ? 0 : words[at + 8];
          expect(birth !== 0, `cell ${cell}, slot ${k}`).toBe(k < count);
        }
      }
    } finally {
      validator?.dispose();
      await renderer.dispose();
      state.disposeState();
      canvas.remove();
      history.replaceState(null, '', originalURL);
    }
  },
  180000
);

it.each([SampleRetention.ReplaceOldest, SampleRetention.UniformReservoir])(
  'retires deliberate replacements instead of adding them to fallback (policy %s)',
  async (policy) => {
    const canvas = document.createElement('canvas');
    canvas.style.cssText = 'width:16px;height:16px';
    document.body.append(canvas);
    const state = createTestState();
    state.setSettings({
      randomSeed: 42,
      multiview: { enabled: false, reprojectionCapacityScale: 1 },
      reprojection: {
        secondaryPlanes: true,
        secondaryDepthResolution: 16,
      },
      gBuffer: { layers: 2, samples: 1, policy },
      gi: { enabled: false, bouncesDepth: 1, samplesPerBounce: 1 },
      bloom: { enabled: false },
      motionBlur: { enabled: false },
    });
    const renderer = await createRenderer(canvas, state);
    try {
      await renderer.loadScene({
        name: 'Refreshing cube',
        models: [cube()],
        materials: [
          {
            name: 'Cube',
            color: vec3.create(),
            emission: vec3.fromValues(0, 1, 0),
            doubleSided: true,
          },
        ],
      });
      state.setCamera([0, 0, 5], [0, 0, 0, 1]);
      let retired = 0;
      for (let frame = 0; frame < 4; frame++) {
        await renderer.renderFrame(frame);
        expect(state.runtime.error).toBe('');
        const metrics = (await renderer.inspectSecondaryMetrics())!;
        retired += metrics.unmatched.retiredByPolicy;

        expect(metrics.dropped).toBe(0);
        expect(metrics.retained).toBe(0);
      }
      expect(retired).toBeGreaterThan(0);
      expect(await renderer.inspectSecondary()).toEqual([]);
    } finally {
      await renderer.dispose();
      state.disposeState();
      canvas.remove();
    }
  },
  90000
);
