import { expect, it } from 'vitest';
import { createGPU } from '../src/gpu';
import { cachePresentationShader } from '../src/shaders/cachePresentation';

it.each([undefined, 0, 1, 0.25])(
  'averages a unique, uniformly addressed subset of classified observations (stop probability %s)',
  async (probability) => {
    const gpu = await createGPU(
      new OffscreenCanvas(1, 1).getContext('webgpu')!
    );
    const errors: string[] = [];
    gpu.device.addEventListener('uncapturederror', (event) =>
      errors.push(event.error.message)
    );
    // Identical lists at independently addressed display pixels exercise the
    // production compose kernel without making scatter scheduling part of the
    // sampling distribution. Include empty and singleton pixels between the
    // populated lists, so neither can be accidentally skipped or over-read.
    const trials = 8192;
    const pixels = trials * 3;
    const population = 17;
    const input = gpu.createStorageBuffer(
      (pixels * 2 + population) * 4,
      'Stochastic presentation classified lists',
      GPUBufferUsage.COPY_DST
    );
    const output = gpu.createStorageBuffer(
      pixels * 32,
      'Stochastic presentation observations',
      GPUBufferUsage.COPY_SRC
    );
    const staging = gpu.device.createBuffer({
      size: output.size,
      usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST,
    });
    try {
      const classified = new Uint32Array(pixels * 2 + population);
      for (let pixel = 0; pixel < pixels; pixel++)
        classified[pixel] = [0, 1, population][pixel % 3];
      for (let source = 0; source < population; source++)
        classified[pixels * 2 + source] = source;
      gpu.device.queue.writeBuffer(input, 0, classified);
      const pipeline = gpu.computePipeline({
        entryPoint: 'rescueComposeClassified',
        shader: (x) => `
          struct Input{inverse:array<atomic<u32>,${pixels}>,offerCounts:array<atomic<u32>,${pixels}>,transient:array<atomic<u32>,${population}>}
          struct Sample{contribution:vec3f}
          struct Presented{sum:vec4f,metadata:vec4u}
          struct Frame{counter:u32}
          ${x.bindVarBuffer('storage', 'rescueInput:Input', input)}
          ${x.bindVarBuffer('storage', 'presented:array<Presented>', output)}
          const CACHE_NONE=0xffffffffu;const viewport=vec2u(${pixels},1u);
          const frame=Frame(1234567u);
          var<private> cacheBackgroundReady:bool;var<private> counter:u32;
          var<private> cacheDisplay:bool;var<private> cacheDisplayPixel:vec2u;
          var<private> cacheDisplayLayer:u32;var<private> cacheExpected:u32;
          var<private> cacheSum:vec3f;var<private> cacheWeight:f32;
          var<private> cacheRepresentative:u32;var<private> mask:u32;
          var<private> loads:u32;
          fn rescueInvocation(id:vec3u)->u32{return id.x;}
          fn rescueOfferIndex(index:u32)->u32{return index;}
          fn cacheBindPoint(source:u32,current:bool){loads++;mask|=1u<<source;}
          fn cacheCurrent(source:u32)->Sample{return Sample(vec3f(f32(source),f32(source*source),1.));}
          fn cachePresent(cell:u32){presented[cell]=Presented(vec4f(cacheSum,cacheWeight),vec4u(mask,loads,cacheExpected,cacheRepresentative));}
          ${cachePresentationShader(
            [{ count: pixels, offset: 0 }],
            1024,
            '1u',
            false,
            probability === undefined ? undefined : `${probability}`
          )}
        `,
      });
      const encoder = gpu.device.createCommandEncoder();
      gpu.computePass(encoder, {}, (pass) => {
        pass.setPipeline(pipeline.pipeline);
        pipeline.bindGroups.forEach((group, index) =>
          pass.setBindGroup(index, group)
        );
        pass.dispatchWorkgroups(Math.ceil(pixels / 64));
      });
      encoder.copyBufferToBuffer(output, staging);
      gpu.device.queue.submit([encoder.finish()]);
      await staging.mapAsync(GPUMapMode.READ);
      const result = staging.getMappedRange();
      const floats = new Float32Array(result);
      const words = new Uint32Array(result);
      let observed = 0;
      let average = 0;
      let averageSquared = 0;
      let selected = 0;
      for (let pixel = 0; pixel < pixels; pixel++) {
        const at = pixel * 8;
        const full = [0, 1, population][pixel % 3];
        const count = floats[at + 3];
        const mask = words[at + 4];
        expect(words[at + 5]).toBe(count);
        expect(words[at + 6]).toBe(full);
        expect(count).toBeLessThanOrEqual(full);
        expect(mask.toString(2).replaceAll('0', '').length).toBe(count);
        expect(mask >>> full).toBe(0);
        if (full === 0) {
          expect(count).toBe(0);
          expect(words[at + 7]).toBe(0xffffffff);
        } else {
          expect(count).toBeGreaterThanOrEqual(1);
          expect(floats[at + 2]).toBe(count);
          expect((mask & (1 << words[at + 7])) !== 0).toBe(true);
          if (probability === 1) expect(count).toBe(1);
          if (!probability) expect(count).toBe(full);
          if (full === population) {
            observed += count;
            average += floats[at] / count;
            averageSquared += floats[at + 1] / count;
            selected |= mask;
          } else {
            expect(count).toBe(1);
            expect(floats[at]).toBe(0);
            expect(floats[at + 1]).toBe(0);
          }
        }
      }
      const expectedCount = probability
        ? (1 - (1 - probability) ** population) / probability
        : population;
      expect(Math.abs(observed / trials - expectedCount)).toBeLessThan(0.15);
      // Heterogeneous radiance makes any preference for list order visible.
      // A random stopping count alone would favor the first few sources.
      expect(Math.abs(average / trials - 8)).toBeLessThan(0.2);
      expect(Math.abs(averageSquared / trials - 88)).toBeLessThan(2);
      expect(selected).toBe((1 << population) - 1);
      expect(errors).toEqual([]);
    } finally {
      staging.unmap();
      staging.destroy();
      input.destroy();
      output.destroy();
      gpu.dispose();
    }
  },
  60000
);
