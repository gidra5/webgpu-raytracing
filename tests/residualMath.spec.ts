import { it, expect } from 'vitest';
import { createGPU } from '../src/gpu';
import {
  imageProbeRows,
  readResidual,
  RESIDUAL_BYTES,
  residualMomentsWGSL,
  residualTailWGSL,
} from '../src/rays/residuals';
import {
  defaultSettings,
  normalizeSettings,
  classifySettings,
} from '../src/store';

it('only combines sparse warm grids inside the segment and pixel limits', () => {
  expect(imageProbeRows(2560, 1440, 0.1, 8, true)).toBe(1440);
  expect(imageProbeRows(2560, 1440, 0.1, 8)).toBe(408);
  expect(imageProbeRows(2560, 1440, 2, 8, true)).toBe(408);
  const rows = imageProbeRows(3840, 2160, 0.25, 32, true);
  expect(rows % 8).toBe(0);
  expect(rows * 3840).toBeLessThanOrEqual(4194304);
  expect(rows * 3840 * 0.0025 * 32).toBeLessThanOrEqual(262144);
});

it('bounds large probe grids and keeps partial final rows in the image', () => {
  expect(imageProbeRows(320, 181, 2, 6)).toBe(181);
  for (const [width, height, percent, depth] of [
    [2560, 1440, 2, 6],
    [2559, 1371, 25, 8],
    [1920, 1080, 100, 6],
  ]) {
    const rows = imageProbeRows(width, height, percent, depth);
    expect(rows).toBeGreaterThan(0);
    expect(rows % 8).toBe(0);
    expect(rows * width).toBeLessThanOrEqual(1048576);
    expect(rows * width * (percent / 100) * depth).toBeLessThanOrEqual(262144);
    const last = rows * (Math.ceil(height / rows) - 1);
    expect(last).toBeLessThan(height);
    expect(last + rows).toBeGreaterThanOrEqual(height);
  }
});

it('enables image correction by default and bounds rates and reference depth', () => {
  expect(defaultSettings.residuals.graphPercent).toBe(0);
  expect(defaultSettings.residuals.imagePercent).toBe(2);
  const patch = {
    residuals: {
      graphPercent: -1,
      imagePercent: 110,
      bounces: 0,
      guidePercent: 99,
    },
  };
  expect(normalizeSettings(defaultSettings, patch).residuals).toEqual({
    graphPercent: 0,
    imagePercent: 100,
    bounces: 1,
    guidePercent: 80,
    reuse: false,
  });
  expect(classifySettings(patch)).toBe('display');
  expect(() =>
    normalizeSettings(defaultSettings, { residuals: { bounces: NaN } })
  ).toThrow();
});

it('cancels a changing control, counts misses, preserves signed RGB and resets recycled records', async () => {
  const gpu = await createGPU(new OffscreenCanvas(1, 1).getContext('webgpu')!);
  const device = gpu.device;
  const size = 2 * RESIDUAL_BYTES;
  const out = gpu.createStorageBuffer(
    size,
    'Residual math',
    GPUBufferUsage.COPY_SRC
  );
  const read = device.createBuffer({
    size,
    usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST,
  });
  try {
    const p = gpu.computePipeline({
      shader: (x) => `
  ${x.bindVarBuffer('storage', 'records:array<Residual>', out)}
  ${residualMomentsWGSL}
  ${residualTailWGSL}
  @compute @workgroup_size(1) fn main(){
    var r:Residual;
    let truth=vec3f(2,1,0);
    // Enumerate all outcomes at p=.5 and .25. The control changes halfway.
    for(var i=0u;i<8u;i++){
      let a=select(vec3f(4,0,1),vec3f(0,3,2),i>=4u);
      let pick=i==0u||i==2u||i==4u;
      let rate=select(.5,.25,i>=4u);
      r=residualUpdate(r,1u,a,select(vec3f(0),(truth-a)/rate,pick),u32(pick));
    }
    for(var k=0u;k<4u;k++){
      let tail=residualTail(vec4f(6,0,2,.75),f32(k)*.25);
      r.latest+=.25*(tail.xyz+truth*tail.w);
    }
    records[0]=r;
    records[1]=residualUpdate(r,2u,vec3f(0),vec3f(-3,2,1),1u);
  }`,
    });
    const cmd = device.createCommandEncoder();
    const pass = cmd.beginComputePass();
    pass.setPipeline(p.pipeline);
    pass.setBindGroup(0, p.bindGroups[0]);
    pass.dispatchWorkgroups(1);
    pass.end();
    cmd.copyBufferToBuffer(out, 0, read, 0, size);
    device.queue.submit([cmd.finish()]);
    await read.mapAsync(GPUMapMode.READ);
    const data = read.getMappedRange();
    const r = readResidual(data, 0);
    r.latest.forEach((x, i) => expect(x).toBeCloseTo([2, 1, 0][i], 5));
    expect(r.count).toBe(8);
    expect(r.probes).toBe(3);
    [2, 1, 0].forEach((v, k) => expect(r.corrected[k]).toBeCloseTo(v, 5));
    expect(r.variance[0]).toBeCloseTo(96 / 7, 4);
    expect(readResidual(data, 1)).toMatchObject({
      stamp: 2,
      count: 1,
      probes: 1,
      variance: [0, 0, 0],
      mean: [-3, 2, 1],
    });
  } finally {
    out.destroy();
    read.destroy();
    gpu.dispose();
  }
});
