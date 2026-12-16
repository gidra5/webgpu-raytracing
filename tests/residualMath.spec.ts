import { it, expect } from 'vitest';
import { createGPU } from '../src/gpu';
import {
  readResidual,
  RESIDUAL_BYTES,
  residualMomentsWGSL,
} from '../src/rays/residuals';
import {
  defaultSettings,
  normalizeSettings,
  classifySettings,
} from '../src/store';

it('keeps residual sampling opt-in and bounds rates and reference depth', () => {
  expect(defaultSettings.residuals.graphPercent).toBe(0);
  expect(defaultSettings.residuals.imagePercent).toBe(0);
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
