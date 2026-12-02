import { expect, it } from 'vitest';
import {
  guideDensity,
  guideMap,
  inverseGuideMap,
  normalizeGuide,
  wrappedNormal,
  mixtureDensity,
  metropolisAcceptance,
  residualCorrection,
  guideScore,
  drift,
  kernelDensity,
} from './support/transportMath';
import mathWGSL from '../src/shaders/transportMath';
import rngWGSL from '../src/shaders/rng';
import utilsWGSL from '../src/shaders/utils';

function randomStream(seed = 42) {
  return () => {
    seed = (Math.imul(seed, 1664525) + 1013904223) >>> 0;
    return (seed + 0.5) / 4294967296;
  };
}
it('normalizes positive guides and maps/inverts conditional primary coordinates with the right Jacobian', () => {
  const weights = normalizeGuide(
    Array.from({ length: 64 }, (_, i) => 1 + i * i),
    undefined,
    1
  );
  expect(weights.reduce((a, b) => a + b, 0) / 64).toBeCloseTo(1, 12);
  expect(Math.min(...weights)).toBeGreaterThanOrEqual(0.1);
  const rng = randomStream();
  for (const spatial of [true, false])
    for (let j = 0; j < 50; j++) {
      const base = Array.from({ length: 6 }, rng),
        u = guideMap(weights, base, spatial);
      const inverse = inverseGuideMap(weights, u, spatial);
      inverse.forEach((x, d) => expect(x).toBeCloseTo(base[d], 10));
      let jacobian = 1;
      for (let d = spatial ? 0 : 2; d < 6; d++) {
        const b = [...base];
        b[d] += 1e-7;
        const shifted = guideMap(weights, b, spatial);
        jacobian *= (shifted[d] - u[d]) / 1e-7;
      }
      expect(jacobian * guideDensity(weights, u, spatial)).toBeCloseTo(1, 6);
      if (!spatial) expect(u.slice(0, 2)).toEqual(base.slice(0, 2));
    }
});
it('wrapped kernels integrate to one across seams and defensive mixtures retain support', () => {
  for (const step of [0.001, 1 / 32]) {
    let integral = 0;
    for (let i = 0; i < 20000; i++)
      integral += wrappedNormal((i + 0.5) / 20000, 0.99, 2 * step) / 20000;
    expect(integral).toBeCloseTo(1, 9);
    expect(
      mixtureDensity(Array(6).fill(0.5), [Array(6).fill(0)], step)
    ).toBeGreaterThanOrEqual(0.1);
  }
});
it('Metropolis guide-change mass correction preserves absolute integrals at finite update counts', () => {
  const old = [0.2, 0.3, 0.5],
    next = [0.5, 0.1, 0.4],
    f = [2, 7, 3];
  const q = (i: number, j: number) => 0.05 + 0.85 * (i === j ? 0.6 : 0.2);
  let result = 0;
  for (let i = 0; i < 3; i++) {
    let stay = 1;
    for (let j = 0; j < 3; j++)
      if (i !== j) {
        const move =
          q(i, j) * metropolisAcceptance(next[i], next[j], q(i, j), q(j, i));
        stay -= move;
        result += (old[i] * (next[i] / old[i]) * move * f[j]) / next[j];
      }
    result += (old[i] * (next[i] / old[i]) * stay * f[i]) / next[i];
  }
  expect(result).toBeCloseTo(12, 12);
});
it('Bernoulli residual correction preserves RGB expectation and signed contributions', () => {
  const prediction = [10, 2, 0],
    truth = [1, 5, 3],
    p = 0.25;
  const a = residualCorrection(prediction, truth, p, false),
    b = residualCorrection(prediction, truth, p, true);
  expect(b[0]).toBeLessThan(0);
  a.map((x, i) => (1 - p) * x + p * b[i]).forEach((x, i) =>
    expect(x).toBe(truth[i])
  );
});
it('GPU guide maps, conditional densities, scores and wrapped proposals agree with the CPU oracle', async () => {
  const adapter = await navigator.gpu.requestAdapter();
  const device = await adapter!.requestDevice();
  const weights = normalizeGuide(
    Array.from({ length: 64 }, (_, i) => 1 + (i % 7) ** 2),
    undefined,
    1
  );
  const random = randomStream();
  const inputs = Array.from({ length: 16 }, () =>
    Array.from({ length: 6 }, () => 0.05 + 0.9 * random())
  );
  const input = device.createBuffer({
    size: 16 * 6 * 4,
    usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
  });
  const output = device.createBuffer({
    size: 16 * 32 * 4,
    usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC,
  });
  const readback = device.createBuffer({
    size: output.size,
    usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
  });
  device.pushErrorScope('validation');
  try {
    device.queue.writeBuffer(input, 0, new Float32Array(inputs.flat()));
    const module = device.createShaderModule({
      code: `${rngWGSL}${utilsWGSL}${mathWGSL}
      @group(0) @binding(0) var<storage,read> data:array<f32>;
      @group(0) @binding(1) var<storage,read_write> results:array<f32>;
      @compute @workgroup_size(16) fn main(@builtin(global_invocation_id) id:vec3u) {
        let weights=array<f32,64>(${weights.join(',')});for(var j=0u;j<64u;j++){guideWeights[j]=weights[j];}
        var base:Primary;for(var j=0u;j<6u;j++){base[j]=data[id.x*6u+j];}
        for(var mode=0u;mode<2u;mode++) {
          let spatial=mode==0u;let mapped=transportMap(base,spatial);let score=transportScore(base,spatial);
          let center=transportDrift(base,score,0.001);let o=id.x*32u+mode*16u;
          for(var j=0u;j<6u;j++){results[o+j]=mapped[j];}
          results[o+6u]=transportDensity(mapped,spatial);
          results[o+7u]=transportKernel(mapped,center,0.001,spatial);
          for(var j=0u;j<4u;j++){results[o+8u+j]=score[j];}
        }
      }`,
    });
    const pipeline = await device.createComputePipelineAsync({
      layout: 'auto',
      compute: { module, entryPoint: 'main' },
    });
    const group = device.createBindGroup({
      layout: pipeline.getBindGroupLayout(0),
      entries: [
        { binding: 0, resource: { buffer: input } },
        { binding: 1, resource: { buffer: output } },
      ],
    });
    const encoder = device.createCommandEncoder(),
      pass = encoder.beginComputePass();
    pass.setPipeline(pipeline);
    pass.setBindGroup(0, group);
    pass.dispatchWorkgroups(1);
    pass.end();
    encoder.copyBufferToBuffer(output, readback);
    device.queue.submit([encoder.finish()]);
    await readback.mapAsync(GPUMapMode.READ);
    const result = new Float32Array(readback.getMappedRange());
    inputs.forEach((base, i) =>
      [true, false].forEach((spatial, mode) => {
        const u = guideMap(weights, base, spatial),
          score = guideScore(weights, base, spatial),
          center = drift(base, score, 0.001),
          offset = i * 32 + mode * 16;
        u.forEach((x, d) => expect(result[offset + d]).toBeCloseTo(x, 5));
        expect(result[offset + 6]).toBeCloseTo(
          guideDensity(weights, u, spatial),
          4
        );
        const kernel = kernelDensity(u, center, 0.001, spatial);
        expect(
          Math.abs(result[offset + 7] - kernel) / Math.max(1, kernel)
        ).toBeLessThan(0.002);
        [0, 1, 4, 5].forEach((d, j) =>
          expect(result[offset + 8 + j]).toBeCloseTo(score[d], 3)
        );
      })
    );
    expect(await device.popErrorScope()).toBeNull();
    readback.unmap();
  } finally {
    input.destroy();
    output.destroy();
    readback.destroy();
    device.destroy();
  }
});
