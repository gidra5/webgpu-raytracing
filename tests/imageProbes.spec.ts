import { expect, it } from 'vitest';
import { createGPU } from '../src/gpu';
import { defaultSettings, MeshLightSampling } from '../src/store';
import {
  RESIDUAL_BYTES,
  imageResidualShader,
  probeQueueWGSL,
  readResidual,
  residualDrawWGSL,
  residualMomentsWGSL,
} from '../src/rays/residuals';

it('compacted and direct probes agree on empty, full and adaptive partial strips', async () => {
  const gpu = await createGPU(new OffscreenCanvas(1, 1).getContext('webgpu')!);
  const { device } = gpu;
  device.pushErrorScope('validation');
  const width = 33,
    height = 13,
    count = width * height;
  const settings = {
    ...defaultSettings,
    meshLightSampling: MeshLightSampling.Resampled,
  };
  const bytes = count * RESIDUAL_BYTES;
  const stats = [0, 1].map(() =>
    gpu.createStorageBuffer(bytes, 'Moments', GPUBufferUsage.COPY_SRC)
  );
  const list = gpu.createStorageBuffer(
    16 + 4 * count,
    'Queue',
    GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST
  );
  const args = device.createBuffer({
    size: 12,
    usage: GPUBufferUsage.INDIRECT | GPUBufferUsage.COPY_DST,
  });
  const uniforms = gpu.createUniformBuffer(16);
  const control = gpu.createTexture(
    { width, height, data: new Float32Array(4 * count).fill(1) },
    { usage: GPUTextureUsage.STORAGE_BINDING }
  );
  const output = stats.map(() =>
    gpu.createTexture(
      { width, height },
      { usage: GPUTextureUsage.STORAGE_BINDING | GPUTextureUsage.COPY_SRC }
    )
  );
  const pitch = Math.ceil((width * 16) / 256) * 256;
  const section = bytes + pitch * height;
  const read = device.createBuffer({
    size: 2 * section,
    usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
  });
  try {
    const build = (mode: 'direct' | 'trace' | 'select', entryPoint: string) => {
      const bank = Number(mode !== 'direct');
      return gpu.computePipeline({
        entryPoint,
        shader: (x) => `
        ${residualMomentsWGSL}
        ${probeQueueWGSL}
        ${x.bindVarBuffer('storage', 'probeQueue:ProbeQueue', list)}
        ${x.bindVarBuffer('uniform', 'filmSequence:vec4u', uniforms)}
        ${x.bindVarBuffer('uniform', 'seed:u32', uniforms)}
        ${x.bindVarBuffer('uniform', 'budget:vec4f', uniforms)}
        ${x.bindVarBuffer('storage', 'pixelResidual:array<Residual>', stats[bank])}
        ${x.bindStorageTexture('controlImage', 'read-only', control, true)}
        ${x.bindStorageTexture('correctedImage', 'write-only', output[bank], true)}
        const viewport=vec2u(${width},${height});
        var<private> rng_state:u32;
        var<private> guidePoint:u32;
        ${residualDrawWGSL}
        fn random_2()->vec2f{return vec2f(vec2u(rng_state & 255u,rng_state>>24u))/256.;}
        struct BVHIntersectionResult {v:u32}
        fn cameraSampleFilm(xy:vec2u,u:vec2f,j:f32)->vec2f{return vec2f(xy)+u;}
        const viewMatrix=0u;
        fn cameraRay(p:vec2f,m:u32)->vec2f{return p;}
        fn tracePath(hit:ptr<function,BVHIntersectionResult>,p:vec2f)->vec3f{return vec3f(p,.25);}
        ${imageResidualShader(
          settings,
          false,
          undefined,
          true,
          false,
          true,
          mode,
          'filmSequence.w'
        ).replaceAll('probeFirstRow', 'filmSequence.z')}
      `,
      });
    };
    const direct = build('direct', 'probeImage');
    const select = build('select', 'selectImage');
    const trace = build('trace', 'traceImage');
    for (const [frame, rate] of [1, 0, 0.17, 0.13, 0.08].entries()) {
      for (const y of [0, 8]) {
        const data = new Uint32Array([
          42 + frame,
          0,
          y,
          [1, 1, 4, 16, 32][frame],
        ]);
        new Float32Array(data.buffer)[1] = rate;
        device.queue.writeBuffer(uniforms, 0, data);
        const cmd = device.createCommandEncoder();
        const run = (p: typeof direct) => {
          const pass = cmd.beginComputePass();
          pass.setPipeline(p.pipeline);
          p.bindGroups.forEach((g, i) => pass.setBindGroup(i, g));
          if (p === trace) pass.dispatchWorkgroupsIndirect(args, 0);
          else pass.dispatchWorkgroups(Math.ceil(width / 8), 1);
          pass.end();
        };
        run(direct);
        cmd.clearBuffer(list, 0, 16);
        run(select);
        cmd.copyBufferToBuffer(list, 0, args, 0, 12);
        run(trace);
        device.queue.submit([cmd.finish()]);
      }
      const cmd = device.createCommandEncoder();
      for (let k = 0; k < 2; k++) {
        cmd.copyBufferToBuffer(stats[k], 0, read, k * section, bytes);
        cmd.copyTextureToBuffer(
          { texture: output[k] },
          { buffer: read, offset: k * section + bytes, bytesPerRow: pitch },
          [width, height]
        );
      }
      device.queue.submit([cmd.finish()]);
      await read.mapAsync(GPUMapMode.READ);
      const error = await device.popErrorScope();
      device.pushErrorScope('validation');
      expect(error?.message).toBeUndefined();
      const raw = read.getMappedRange();
      const words = new Uint32Array(raw);
      const offset = section / 4;
      expect(
        words.subarray(0, offset).every((v, i) => v === words[i + offset])
      ).toBe(true);
      const rows = Array.from({ length: count }, (_, i) =>
        readResidual(raw, i)
      );
      expect(rows.every((r) => r.count === frame + 1 && r.probes >= 1)).toBe(
        true
      );
      if (frame === 1) expect(rows.every((r) => r.probes === 1)).toBe(true);
      if (frame === 3) expect(rows.some((r) => r.probes > 1)).toBe(true);
      read.unmap();
    }
  } finally {
    await device.popErrorScope();
    for (const resource of [
      ...stats,
      ...output,
      control,
      list,
      read,
      uniforms,
      args,
    ])
      resource.destroy();
    gpu.dispose();
  }
});
