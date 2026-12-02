import { expect, it } from 'vitest';
import giMathWGSL, { giAtomicWGSL } from '../src/shaders/giMath';
import {
  alpha,
  backwardSweep,
  commit,
  pairCorrection,
  randomStream,
  residual,
  sampledResidual,
  solve,
  physicalSweep,
  progressiveSweep,
  type System,
} from './support/giReference';

const room: System = {
  source: [1, 0.2, 0, 0.6],
  transport: [
    [0, 0.3, 0.1, 0.05],
    [0.2, 0, 0.25, 0],
    [0.1, 0.4, 0, 0.1],
    [0, 0.2, 0.3, 0],
  ],
};
it('solves an isolated pair in one exact undamped update without recirculating stored totals', () => {
  const system = {
    source: [1, 2],
    transport: [
      [0, 0.3],
      [0.5, 0],
    ],
  };
  const initial = [5, 8];
  const delta = pairCorrection(
    0.3,
    0.5,
    residual(system, initial, 0),
    residual(system, initial, 1)
  );
  const expected = solve(system);
  expect(initial[0] + delta.i).toBeCloseTo(expected[0], 12);
  expect(initial[1] + delta.j).toBeCloseTo(expected[1], 12);
  const settled = pairCorrection(
    0.3,
    0.5,
    residual(system, expected, 0),
    residual(system, expected, 1)
  );
  expect(Math.abs(settled.i) + Math.abs(settled.j)).toBeLessThan(1e-12);
});
it('gathers unbiased residuals under different source probabilities, including BRDF-shaped probabilities', () => {
  const values = [5, 1, 2, 9];
  for (let i = 0; i < 4; i++)
    for (const pmf of [
      [0.25, 0.25, 0.25, 0.25],
      [0.05, 0.6, 0.25, 0.1],
    ]) {
      let previous = 0,
        mean = 0;
      pmf.forEach((p) => {
        mean += p * sampledResidual(room, values, i, pmf, previous + p / 2);
        previous += p;
      });
      expect(mean).toBeCloseTo(residual(room, values, i), 12);
    }
});
it('uses refreshed values in a backward sweep and publishes once per repeated identity', () => {
  const calls: number[][] = [];
  const result = backwardSweep(
    room,
    [0, 0, 0, 0],
    [0, 1, 2, 3],
    [0, 0, 0, 0],
    (values, i) => {
      calls.push([...values]);
      return residual(room, values, i);
    },
    () => 1
  );
  expect(calls[0]).toEqual(calls[1]);
  expect(calls[2][2]).not.toBe(0);
  expect(calls[2]).toEqual(calls[3]);
  expect(calls[4][1]).not.toBe(0);
  expect(result.length).toBe(4);
  const repeated = backwardSweep(
    room,
    [0, 0, 0, 0],
    [0, 1, 2, 1, 0],
    [0, 0, 0, 0]
  );
  expect(repeated.length).toBe(3);
  expect(new Set(repeated.map((x) => x.node)).size).toBe(3);
});
it('averages across paths, applies damping once, and counts accepted commits rather than visits', () => {
  const proposal = backwardSweep(
    room,
    [0, 0, 0, 0],
    [0, 1, 2, 3],
    [0, 0, 0, 0]
  );
  const once = commit([0, 0, 0, 0], [0, 0, 0, 0], [proposal]);
  const repeated = commit(
    [0, 0, 0, 0],
    [0, 0, 0, 0],
    [proposal, proposal, proposal]
  );
  once.values.forEach((x, i) => expect(repeated.values[i]).toBeCloseTo(x, 12));
  expect(once.counts).toEqual([1, 1, 1, 1]);
  expect(repeated.counts).toEqual(once.counts);
  expect(alpha(0)).toBeGreaterThan(alpha(100));
  expect(commit([0], [100], [[{ node: 0, delta: 1 }]]).counts).toEqual([101]);
  expect(commit([0], [0], [[{ node: 0, delta: 1 }]]).counts).toEqual([1]);
});
it('converges to the same full fixed system across walk policies with noisy independent gathering', () => {
  const expected = solve(room);
  for (const layerProbability of [0, 0.5, 1]) {
    const random = randomStream(903);
    let values = [10, 0, 5, 0],
      counts = [0, 0, 0, 0];
    for (let round = 0; round < 20000; round++) {
      const path = random() < layerProbability ? [0, 1, 2, 3] : [3, 1, 0, 2];
      const proposals = backwardSweep(room, values, path, counts, (local, i) =>
        sampledResidual(room, local, i, [0.25, 0.25, 0.25, 0.25], random())
      );
      ({ values, counts } = commit(values, counts, [proposals]));
    }
    values.forEach((x, i) => expect(x).toBeCloseTo(expected[i], 1));
  }
});
it('rejects unsafe pair inverses and demonstrates why changing the residual operator changes its solution', () => {
  expect(pairCorrection(1, 0.95, 2, -1)).toEqual({
    i: 2,
    j: -1,
    accelerated: false,
  });
  const approximate = {
    ...room,
    transport: room.transport.map((row) => row.map((t) => t * 1.2)),
  };
  const physical = solve(room),
    wrong = solve(approximate);
  expect(
    Math.max(...wrong.map((x, i) => Math.abs(x - physical[i])))
  ).toBeGreaterThan(0.1);
  // Fresh physical samples plus a biased cache equation do not automatically cancel.
  const p = 0.5;
  const blended = solve({
    source: room.source.map((s, i) => p * s + (1 - p) * physical[i]),
    transport: approximate.transport.map((row) => row.map((t) => p * t)),
  });
  expect(
    Math.max(...blended.map((x, i) => Math.abs(x - physical[i])))
  ).toBeGreaterThan(0.05);
});

it('keeps the solution invariant when a source node is duplicated with split integration weights', () => {
  const node = 1,
    n = room.source.length;
  const originalIndex = Array.from({ length: n + 1 }, (_, i) =>
    i === n ? node : i
  );
  const duplicated: System = {
    source: originalIndex.map((i) => room.source[i]),
    transport: originalIndex.map((i) =>
      originalIndex.map(
        (j, k) => room.transport[i][j] * (k === node || k === n ? 0.5 : 1)
      )
    ),
  };
  const expected = solve(room),
    actual = solve(duplicated);
  originalIndex.forEach((i, k) =>
    expect(actual[k]).toBeCloseTo(expected[i], 12)
  );
  const unweightedDuplicate = {
    ...duplicated,
    transport: duplicated.transport.map((row) =>
      row.map((v, k) => v * (k === node || k === n ? 2 : 1))
    ),
  };
  expect(Math.abs(solve(unweightedDuplicate)[0] - expected[0])).toBeGreaterThan(
    0.1
  );
});

it('converts a BRDF edge density to area measure without introducing an extra area factor', () => {
  const bsdf = 0.8 / Math.PI,
    cosineReceiver = 0.4,
    cosineSource = 0.7;
  const qOmega = cosineReceiver / Math.PI;
  for (const distance of [0.1, 1, 100]) {
    const qArea = (qOmega * cosineSource) / (distance * distance);
    const kernel =
      (bsdf * cosineReceiver * cosineSource) / (distance * distance);
    expect(kernel / qArea).toBeCloseTo(0.8, 12);
  }
  // A new receiver changes the kernel, not the old sample's creation density.
  const creationDensity = (qOmega * cosineSource) / 4;
  const newKernel = (bsdf * cosineReceiver * cosineSource) / 25;
  expect(newKernel / creationDensity).toBeCloseTo((0.8 * 4) / 25, 12);
});

it('separates generation densities from record-selection probabilities for mixed-origin samples', () => {
  const areas = [1, 4],
    radiance = [7, 11],
    kernel = [2, 3];
  const expected = areas.reduce(
    (s, area, j) => s + area * kernel[j] * radiance[j],
    0
  );
  // Two different full-support generators: uniform area and a strongly guided sampler.
  const generators = [
      [0.2, 0.8],
      [0.9, 0.1],
    ],
    selection = [0.3, 0.7];
  let expectation = 0;
  for (let x = 0; x < 2; x++)
    for (let y = 0; y < 2; y++) {
      const realizationProbability = generators[0][x] * generators[1][y];
      const samples = [x, y];
      let selectedMean = 0;
      samples.forEach((j, record) => {
        const qArea = generators[record][j] / areas[j];
        const integrationWeight = 1 / (2 * qArea);
        selectedMean +=
          (selection[record] * kernel[j] * radiance[j] * integrationWeight) /
          selection[record];
      });
      expectation += realizationProbability * selectedMean;
    }
  expect(expectation).toBeCloseTo(expected, 12);
  // A generator with zero support on a contributing region cannot estimate that region.
  const restrictedEstimate = kernel[0] * radiance[0] * areas[0];
  expect(restrictedEstimate).not.toBe(expected);
});

it('physical-reference sweeps preserve the true radiance target with inaccurate preconditioners and sparse observations', () => {
  const truth = solve(room);
  const wrong = room.transport.map((row) =>
    row.map((t) => Math.min(0.9, t * 2))
  );
  for (const layerProbability of [0, 0.5, 1]) {
    const random = randomStream(432);
    let values = [10, -3, 0, 4],
      counts = [0, 0, 0, 0];
    for (let round = 0; round < 30000; round++) {
      const path = random() < layerProbability ? [0, 1, 2, 3] : [3, 0, 2, 1];
      const observations = new Map<number, number>();
      for (let i = 0; i < 4; i++)
        if (random() < 0.25)
          observations.set(i, truth[i] + 2 * (random() - 0.5));
      const proposal = physicalSweep(
        wrong,
        values,
        path,
        counts,
        observations,
        0.25
      );
      ({ values, counts } = commit(values, counts, [proposal]));
    }
    values.forEach((x, i) => expect(x).toBeCloseTo(truth[i], 1));
  }
});

it('limits a strong physical preconditioner and leaves its target fixed even when initial errors are large', () => {
  const coefficients = [
      [0, 0.99],
      [0.94, 0],
    ],
    truth = [2, 0.1];
  let values = [100, -100],
    counts = [0, 0];
  for (let n = 0; n < 10000; n++) {
    const proposal = physicalSweep(
      coefficients,
      values,
      [0, 1],
      [0, 0], // deterministic observations: hold the step fixed to test the stability bound
      new Map(truth.map((value, i) => [i, value]))
    );
    ({ values, counts } = commit(values, counts, [proposal]));
    expect(values.every(Number.isFinite)).toBe(true);
  }
  values.forEach((x, i) => expect(x).toBeCloseTo(truth[i], 2));
});

it('converges under sparse progressive observations without negative light or aging unsampled records', () => {
  const random = randomStream(893),
    truth = solve(room);
  let values = [10, 1, 3, 0.2],
    counts = [0, 0, 0, 0];
  const repeated = [0, 1, 0, 2, 3, 0, 3, 1, 2, 3, 0, 1, 2, 0, 1, 3];
  for (let round = 0; round < 60000; round++) {
    const observations = new Map<number, number>();
    for (let i = 0; i < 4; i++)
      if (random() < 0.25) {
        const j = Math.floor(random() * 4);
        observations.set(
          i,
          room.source[i] + 4 * room.transport[i][j] * values[j]
        );
      }
    const proposal = progressiveSweep(values, repeated, counts, observations);
    if (round < 16)
      expect(proposal).toEqual(
        progressiveSweep(values, [0, 1, 2, 3], counts, observations)
      );
    const before = [...counts];
    ({ values, counts } = commit(values, counts, [proposal]));
    values.forEach((value, i) => {
      expect(Number.isFinite(value) && value >= 0).toBe(true);
      expect(counts[i]).toBe(before[i] + Number(observations.has(i)));
    });
  }
  values.forEach((x, i) => expect(x).toBeCloseTo(truth[i], 1));
  expect(progressiveSweep(values, [0, 1], counts, new Map([[0, NaN]]))).toEqual(
    []
  );
});

it('matches GPU pair algebra and loses no signed corrections under atomic contention', async () => {
  const adapter = await navigator.gpu.requestAdapter();
  expect(adapter).not.toBeNull();
  const device = await adapter!.requestDevice();
  const storage = device.createBuffer({
    size: 128,
    usage:
      GPUBufferUsage.STORAGE |
      GPUBufferUsage.COPY_SRC |
      GPUBufferUsage.COPY_DST,
  });
  const readback = device.createBuffer({
    size: 128,
    usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
  });
  try {
    device.pushErrorScope('validation');
    const module = device.createShaderModule({
      code: `
      struct GIAccum {values:array<atomic<u32>,8>}
      struct History {giAccum:array<GIAccum,1>,giMetrics:array<atomic<u32>,16>,result:array<f32,8>}
      @group(0) @binding(0) var<storage,read_write> currentHistory:History;
      ${giMathWGSL}${giAtomicWGSL}
      @compute @workgroup_size(64)
      fn main(@builtin(global_invocation_id) id:vec3u) {
        giPublish(0u,vec3f(1,-2,0.125));
        if id.x==0u {
          let pair=giPairCorrection(vec3f(0.3),vec3f(0.5),vec3f(2,-1,4),vec3f(-2,3,0));
          for(var c=0u;c<3u;c++){currentHistory.result[c]=pair.first[c];currentHistory.result[c+3u]=pair.second[c];}
          currentHistory.result[6]=giAlpha(7u,1,4,0.75);
          currentHistory.result[7]=f32(pair.accelerated);
        }
      }
      @compute @workgroup_size(1)
      fn invalid() {
        giPublish(0u,vec3f(currentHistory.result[7],1,1));
        giPublish(0u,vec3f(3e38));giPublish(0u,vec3f(3e38));
      }`,
    });
    const pipeline = await device.createComputePipelineAsync({
      layout: 'auto',
      compute: { module, entryPoint: 'main' },
    });
    const group = device.createBindGroup({
      layout: pipeline.getBindGroupLayout(0),
      entries: [{ binding: 0, resource: { buffer: storage } }],
    });
    const encoder = device.createCommandEncoder(),
      pass = encoder.beginComputePass();
    pass.setPipeline(pipeline);
    pass.setBindGroup(0, group);
    pass.dispatchWorkgroups(16);
    pass.end();
    encoder.copyBufferToBuffer(storage, readback);
    device.queue.submit([encoder.finish()]);
    await readback.mapAsync(GPUMapMode.READ);
    const mapped = readback.getMappedRange(),
      f = new Float32Array(mapped),
      u = new Uint32Array(mapped);
    expect([...f.slice(0, 3)]).toEqual([1024, -2048, 128]);
    expect(u[3]).toBe(1024);
    expect(u[12]).toBe(1024);
    for (let c = 0; c < 3; c++) {
      const expected = pairCorrection(0.3, 0.5, [2, -1, 4][c], [-2, 3, 0][c]);
      expect(f[24 + c]).toBeCloseTo(expected.i, 5);
      expect(f[27 + c]).toBeCloseTo(expected.j, 5);
    }
    expect(f[30]).toBeCloseTo(alpha(7), 6);
    expect(f[31]).toBe(1);
    expect(await device.popErrorScope()).toBeNull();
    readback.unmap();
    device.queue.writeBuffer(storage, 124, new Float32Array([NaN]));
    const invalidPipeline = await device.createComputePipelineAsync({
      layout: 'auto',
      compute: { module, entryPoint: 'invalid' },
    });
    const invalidGroup = device.createBindGroup({
      layout: invalidPipeline.getBindGroupLayout(0),
      entries: [{ binding: 0, resource: { buffer: storage } }],
    });
    const invalidEncoder = device.createCommandEncoder(),
      invalidPass = invalidEncoder.beginComputePass();
    invalidPass.setPipeline(invalidPipeline);
    invalidPass.setBindGroup(0, invalidGroup);
    invalidPass.dispatchWorkgroups(1);
    invalidPass.end();
    invalidEncoder.copyBufferToBuffer(storage, readback);
    device.queue.submit([invalidEncoder.finish()]);
    await readback.mapAsync(GPUMapMode.READ);
    const invalidData = readback.getMappedRange(),
      invalidFloats = new Float32Array(invalidData),
      invalidWords = new Uint32Array(invalidData);
    expect([...invalidFloats.slice(0, 3)].every(Number.isFinite)).toBe(true);
    expect(invalidWords[3]).toBe(1026);
    expect(invalidWords[7]).toBe(1);
    expect(invalidWords[21]).toBe(4);
    readback.unmap();
  } finally {
    storage.destroy();
    readback.destroy();
    device.destroy();
  }
});
