import { expect, it } from 'vitest';
import { createRenderer } from '../src/render';
import { createTestState } from './support/appState';
import { cube } from './support/secondaryScene';
import { createRescueValidator } from './support/rescueValidation';
import { sampleHistoryLayout } from '../src/shaders/sampleHistory';
import { SampleRetention, viewportSampleCapacity } from '../src/store';
import { vec3 } from 'gl-matrix';
import {
  sparseHistoryAddress,
  sparseHistoryLayoutFromHeader,
  sparseHistoryWGSL,
} from '../src/sparseHistory';

it('detects lost, duplicated, unknown and changed-radiance orbit records', async () => {
  const canvas = document.createElement('canvas');
  canvas.style.cssText = 'width:8px;height:8px';
  document.body.append(canvas);
  const state = createTestState();
  state.setSettings({
    randomSeed: 42,
    multiview: { reprojectionCapacityScale: 2 },
    reprojection: {
      secondaryPlanes: true,
      secondaryDepthResolution: 8,
    },
    gBuffer: { samples: 1, layers: 2, policy: SampleRetention.KeepFirst },
    gi: { enabled: false, samplesPerBounce: 1 },
  });
  const renderer = await createRenderer(canvas, state);
  let validator: Awaited<ReturnType<typeof createRescueValidator>> | undefined;
  try {
    await renderer.loadScene({
      name: 'Validator cube',
      models: [cube()],
      materials: [
        {
          name: 'Diffuse',
          color: vec3.fromValues(1, 1, 1),
          emission: vec3.create(),
        },
      ],
    });
    state.setCamera([0, 0, 5], [0, 0, 0, 1]);
    await renderer.renderFrame(performance.now());
    expect(state.runtime.error).toBe('');
    expect(await renderer.inspectSecondaryFailures()).toBeNull();
    const layout = sampleHistoryLayout(
      8 * 8 * 2,
      viewportSampleCapacity(state.store)
    );
    const gpu = renderer.debugGPU!;
    const primary = [...gpu.resources].find(
      (r) => r.label === 'Sample history 0'
    ) as GPUBuffer;
    let raw = new Uint32Array(await renderer.readBuffer('Sample history 0'));
    const sparseLayout = sparseHistoryLayoutFromHeader(raw)!;
    const capacity = viewportSampleCapacity(state.store);
    let first = -1,
      second = -1,
      emptySlot = -1;
    for (let slot = 0; slot < layout.slots; slot += capacity) {
      const at = sparseHistoryAddress(sparseLayout, raw, slot);
      if (at >= 0 && raw[at + 8] !== 0) {
        const candidate = slot + capacity - 1;
        const address = sparseHistoryAddress(sparseLayout, raw, candidate);
        if (address >= 0 && raw[address + 8] !== 0) continue;
        first = at;
        second = address;
        emptySlot = candidate;
        break;
      }
    }
    expect(first).toBeGreaterThanOrEqual(0);
    if (second < 0) {
      // Empty quotas do not own payloads. Reserve one empty grace record for
      // fault injection before freezing the validator's original population.
      expect(raw[14]).toBeLessThan(raw[15]);
      const pipeline = gpu.computePipeline({
        shader: (x) => `struct Words{values:array<atomic<u32>>}
        ${x.bindVarBuffer('storage', 'history:Words', primary)}
        ${sparseHistoryWGSL('inject', sparseLayout, 'history', 'history')}
        @compute @workgroup_size(1) fn main(){
          let at=injectEnsure(${emptySlot}u);
          if at!=0xffffffffu{atomicStore(&history.values[at+8u],0u);}
        }`,
      });
      const encoder = gpu.device.createCommandEncoder();
      gpu.computePass(encoder, {}, (pass) => {
        pass.setPipeline(pipeline.pipeline);
        pipeline.bindGroups.forEach((group, index) =>
          pass.setBindGroup(index, group)
        );
        pass.dispatchWorkgroups(1);
      });
      gpu.device.queue.submit([encoder.finish()]);
      raw = new Uint32Array(await renderer.readBuffer('Sample history 0'));
      second = sparseHistoryAddress(sparseLayout, raw, emptySlot);
    }
    expect(second).toBeGreaterThanOrEqual(0);
    validator = await createRescueValidator(renderer, layout, 1);
    const baseline = await validator.check(1);
    expect(baseline.finite).toBeGreaterThan(0);
    expect(baseline.background).toBe(0);
    const fields = { births: first + 8, radiance: first + 4, positions: first };
    const assertClean = async () => {
      expect(await validator!.check(1)).toEqual({
        total: baseline.total,
        finite: expect.any(Number),
        background: 0,
        unknown: 0,
        duplicates: 0,
        changedRadiance: 0,
        missing: 0,
      });
    };
    const put = (at: number, words: Uint32Array) =>
      gpu.device.queue.writeBuffer(primary, at * 4, words);
    await assertClean();
    expect(raw[fields.births]).toBe(1);
    expect(raw[second + 8]).toBe(0);

    put(fields.births, new Uint32Array([0]));
    expect(await validator.check(1)).toMatchObject({
      total: baseline.total - 1,
      missing: 1,
    });
    put(fields.births, raw.slice(fields.births, fields.births + 1));
    await assertClean();

    // Clone one valid observation into an unused grace slot.
    put(second, raw.slice(first, first + 10));
    expect(await validator.check(1)).toMatchObject({
      total: baseline.total + 1,
      duplicates: 1,
      missing: 0,
    });
    put(second, raw.slice(second, second + 10));
    await assertClean();

    put(fields.radiance, new Uint32Array([raw[fields.radiance] ^ 1]));
    expect(await validator.check(1)).toMatchObject({
      changedRadiance: 1,
      missing: 0,
    });
    put(fields.radiance, raw.slice(fields.radiance, fields.radiance + 1));

    put(fields.positions, new Uint32Array([raw[fields.positions] ^ 1]));
    expect(await validator.check(1)).toMatchObject({ unknown: 1, missing: 1 });
    put(fields.positions, raw.slice(fields.positions, fields.positions + 1));
    await assertClean();
  } finally {
    validator?.dispose();
    await renderer.dispose();
    state.disposeState();
    canvas.remove();
  }
}, 60000);
