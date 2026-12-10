import { expect, it } from 'vitest';
import { createGPU, type GPUContext, type PipelineBuilder } from '../src/gpu';
import {
  cachePresentationLayout,
  cachePresentationShader,
} from '../src/shaders/cachePresentation';

type Pipeline = ReturnType<GPUContext['computePipeline']>;

function storage(gpu: GPUContext, bytes: number) {
  return gpu.device.createBuffer({
    size: Math.max(4, bytes),
    usage:
      GPUBufferUsage.STORAGE |
      GPUBufferUsage.COPY_SRC |
      GPUBufferUsage.COPY_DST,
  });
}

function dispatch(
  gpu: GPUContext,
  encoder: GPUCommandEncoder,
  pipeline: Pipeline,
  count: number,
  groupSize: number,
  rowGroups: number
) {
  const groups = Math.ceil(count / groupSize);
  gpu.computePass(encoder, {}, (pass) => {
    pass.setPipeline(pipeline.pipeline);
    pipeline.bindGroups.forEach((group, i) => pass.setBindGroup(i, group));
    pass.dispatchWorkgroups(
      Math.min(groups, rowGroups),
      Math.ceil(groups / rowGroups)
    );
  });
}

function encodeScan(
  gpu: GPUContext,
  encoder: GPUCommandEncoder,
  shader: (x: PipelineBuilder) => string,
  layout: ReturnType<typeof cachePresentationLayout>,
  rowGroups: number
) {
  for (const [i, level] of layout.levels.entries())
    dispatch(
      gpu,
      encoder,
      gpu.computePipeline({ shader, entryPoint: `rescuePresentationScan${i}` }),
      level.count,
      256,
      rowGroups
    );
  for (let i = layout.levels.length - 2; i >= 0; i--)
    dispatch(
      gpu,
      encoder,
      gpu.computePipeline({
        shader,
        entryPoint: `rescuePresentationOffset${i}`,
      }),
      layout.levels[i].count,
      64,
      rowGroups
    );
}

async function read(
  gpu: GPUContext,
  encoder: GPUCommandEncoder,
  buffers: GPUBuffer[]
) {
  const offsets: number[] = [];
  const bytes = buffers.reduce((sum, buffer) => {
    offsets.push(sum);
    return sum + buffer.size;
  }, 0);
  const staging = gpu.device.createBuffer({
    size: bytes,
    usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST,
  });
  try {
    buffers.forEach((buffer, i) =>
      encoder.copyBufferToBuffer(buffer, 0, staging, offsets[i], buffer.size)
    );
    gpu.device.queue.submit([encoder.finish()]);
    await staging.mapAsync(GPUMapMode.READ);
    const data = staging.getMappedRange();
    return buffers.map((buffer, i) =>
      data.slice(offsets[i], offsets[i] + buffer.size)
    );
  } finally {
    staging.unmap();
    staging.destroy();
  }
}

it.each(
  [17, 65793].flatMap((count) =>
    [false, true].map((physical) => ({ count, physical }))
  )
)(
  'computes exact exclusive presentation offsets for $count destinations (view-specific direct: $physical)',
  async ({ count, physical }) => {
    const gpu = await createGPU(
      new OffscreenCanvas(1, 1).getContext('webgpu')!
    );
    const errors: string[] = [];
    gpu.device.addEventListener('uncapturederror', (event) =>
      errors.push(event.error.message)
    );
    const layout = cachePresentationLayout(count);
    const input = storage(gpu, (count * 2 + 1) * 4);
    const scratch = storage(gpu, layout.words * 4);
    // A short row forces the production shaders' two-dimensional addressing,
    // including partial rows and a third hierarchy level in the large case.
    const rowGroups = 3;
    const shader = (x: PipelineBuilder) => `
      struct Input{inverse:array<atomic<u32>,${count}>,offerCounts:array<atomic<u32>,${count}>,transient:array<atomic<u32>,1>}
      ${x.bindVarBuffer('storage', 'rescueInput:Input', input)}
      ${x.bindVarBuffer('storage', 'presentationScratch:array<u32>', scratch)}
      fn rescueInvocation(id:vec3u)->u32{return id.x+id.y*${rowGroups * 64}u;}
      ${cachePresentationShader(layout.levels, rowGroups, '1u', true, undefined, undefined, undefined, undefined, physical)}
    `;
    try {
      const data = new Uint32Array(count * 2 + 1);
      const expected: number[] = [];
      let total = 0;
      for (let i = 0; i < count; i++) {
        const population = (i * 13 + Math.floor(i / 251)) % 7;
        expected.push(
          (total | (physical && i % 11 === 0 ? 0x80000000 : 0)) >>> 0
        );
        total += population;
        data[i] = population | (i % 11 === 0 ? 0x80000000 : 0);
        data[count + i] = 0xdeadbeef;
      }
      gpu.device.queue.writeBuffer(input, 0, data);
      const encoder = gpu.device.createCommandEncoder();
      encodeScan(gpu, encoder, shader, layout, rowGroups);
      const [result] = await read(gpu, encoder, [input]);
      const words = new Uint32Array(result);
      expect(Array.from(words.slice(count, count * 2))).toEqual(expected);
      expect(words.slice(0, count).every((value) => value === 0)).toBe(true);
      expect(errors).toEqual([]);
    } finally {
      input.destroy();
      scratch.destroy();
      gpu.dispose();
    }
  },
  60000
);

it.each([false, true])(
  'scatters and composes all classified samples (view-specific direct: %s)',
  async (physical) => {
    const gpu = await createGPU(
      new OffscreenCanvas(1, 1).getContext('webgpu')!
    );
    const errors: string[] = [];
    gpu.device.addEventListener('uncapturederror', (event) =>
      errors.push(event.error.message)
    );
    const none = 0xffffffff;
    const destinations = 6;
    const sources = [
      { destination: 0, valid: true, triangle: 1, layer: 0, value: 1 },
      { destination: 0, valid: true, triangle: 7, layer: 3, value: 10 },
      { destination: 1, valid: true, triangle: 3, layer: 2, value: 2 },
      { destination: 3, valid: true, triangle: 4, layer: 1, value: 4 },
      { destination: 2, valid: false, triangle: 2, layer: 0, value: 100 },
      { destination: 0, valid: true, triangle: 99, layer: 2, value: 8 },
      { destination: 5, valid: true, triangle: 6, layer: 1, value: 3 },
      { destination: 6, valid: true, triangle: 6, layer: 2, value: 50 },
      { destination: 2, valid: true, triangle: 9, layer: 0, value: 5 },
      { destination: 3, valid: true, triangle: 10, layer: 4, value: 6 },
    ];
    const cells = new Uint32Array([0, 2, 2, 2, 4, 1, 5, 1, 6, 1, 7, 2, 9, 1]);
    const expected = Array.from({ length: destinations }, () => [] as number[]);
    sources.forEach((source, i) => {
      if (source.valid && source.destination < destinations)
        expected[source.destination].push(i);
    });
    const layout = cachePresentationLayout(destinations);
    const input = storage(gpu, (destinations * 2 + sources.length) * 4);
    const scratch = storage(gpu, layout.words * 4);
    const samples = storage(gpu, sources.length * 32);
    const cellData = storage(gpu, cells.byteLength);
    const output = storage(gpu, destinations * 32);
    const rowGroups = 2;
    const shader = (x: PipelineBuilder) => `
    struct Input{inverse:array<atomic<u32>,${destinations}>,offerCounts:array<atomic<u32>,${destinations}>,transient:array<atomic<u32>,${sources.length}>}
    struct Sample{contribution:vec3f,destination:u32,valid:u32,triangle:u32,layer:u32,pad:u32}
    struct Presented{sum:vec4f,metadata:vec4u}
    struct Frame{counter:u32}
    ${x.bindVarBuffer('storage', 'rescueInput:Input', input)}
    ${x.bindVarBuffer('storage', 'presentationScratch:array<u32>', scratch)}
    ${x.bindVarBuffer('storage', 'samples:array<Sample>', samples)}
    ${x.bindVarBuffer('storage', 'cells:array<vec2u>', cellData)}
    ${x.bindVarBuffer('storage', 'presented:array<Presented>', output)}
    const CACHE_PRIMARY_CELLS=3u;const CACHE_AUX_CELLS=4u;const CACHE_NONE=0xffffffffu;
    const viewport=vec2u(3,1);const frame=Frame(17u);
    var<private> cacheBoundPoint:u32;var<private> cacheBackgroundReady:bool;
    var<private> counter:u32;var<private> cacheDisplay:bool;
    var<private> cacheDisplayPixel:vec2u;var<private> cacheDisplayLayer:u32;
    var<private> cacheSum:vec3f;var<private> cacheWeight:f32;
    var<private> cacheRepresentative:u32;var<private> cacheExpected:u32;
    fn rescueInvocation(id:vec3u)->u32{return id.x+id.y*${rowGroups * 64}u;}
    fn cacheBase(cell:u32)->u32{return cells[cell].x;}
    fn cacheCount(cell:u32)->u32{return cells[cell].y;}
    fn cacheBindPoint(source:u32,current:bool){cacheBoundPoint=samples[source].valid;}
    fn cacheMetadata(source:u32,current:bool)->u32{return source;}
    fn rescueValue(index:u32)->u32{return samples[index-4u].destination;}
    fn rescueOfferIndex(index:u32)->u32{return index;}
    fn cacheCurrent(source:u32)->Sample{return samples[source];}
    fn cachePresent(cell:u32){presented[cell]=Presented(vec4f(cacheSum,cacheWeight),vec4u(cacheRepresentative,cacheExpected,cacheDisplayLayer,counter));}
    ${cachePresentationShader(layout.levels, rowGroups, '2u', false, physical ? '1.' : undefined, undefined, undefined, undefined, physical)}
  `;
    try {
      const counts = new Uint32Array(destinations * 2 + sources.length);
      expected.forEach(
        (indices, i) =>
          (counts[i] =
            (indices.length |
              (physical && indices.length > 0 ? 0x80000000 : 0)) >>>
            0)
      );
      gpu.device.queue.writeBuffer(input, 0, counts);
      gpu.device.queue.writeBuffer(cellData, 0, cells);
      const payload = new ArrayBuffer(sources.length * 32);
      const floats = new Float32Array(payload);
      const words = new Uint32Array(payload);
      sources.forEach((source, i) => {
        floats.set([source.value, source.value * 2, source.value * 3], i * 8);
        words.set(
          [
            source.destination,
            Number(source.valid),
            source.triangle,
            source.layer,
          ],
          i * 8 + 3
        );
      });
      gpu.device.queue.writeBuffer(samples, 0, payload);
      const encoder = gpu.device.createCommandEncoder();
      encodeScan(gpu, encoder, shader, layout, rowGroups);
      for (const [entryPoint, count] of [
        ['rescuePresentationScatter', cells.length / 2],
        ['rescueComposeClassified', 3],
      ] as const)
        dispatch(
          gpu,
          encoder,
          gpu.computePipeline({ shader, entryPoint }),
          count,
          64,
          rowGroups
        );
      const [inputResult, outputResult] = await read(gpu, encoder, [
        input,
        output,
      ]);
      const classified = new Uint32Array(inputResult);
      const sums = new Float32Array(outputResult);
      const metadata = new Uint32Array(outputResult);
      let offset = 0;
      expected.forEach((indices, destination) => {
        expect(classified[destinations + destination]).toBe(
          (offset | (physical && indices.length > 0 ? 0x80000000 : 0)) >>> 0
        );
        expect(classified[destination]).toBe(indices.length);
        expect(
          Array.from(
            classified.slice(
              destinations * 2 + offset,
              destinations * 2 + offset + indices.length
            )
          ).sort((a, b) => a - b)
        ).toEqual(indices);
        const value = indices.reduce((sum, i) => sum + sources[i].value, 0);
        expect(
          Array.from(sums.slice(destination * 8, destination * 8 + 4))
        ).toEqual([value, value * 2, value * 3, indices.length]);
        expect(
          Array.from(metadata.slice(destination * 8 + 4, destination * 8 + 8))
        ).toEqual([
          indices.length ? Math.min(...indices) : none,
          indices.length,
          Math.floor(destination / 3),
          17,
        ]);
        offset += indices.length;
      });
      expect(errors).toEqual([]);
    } finally {
      input.destroy();
      scratch.destroy();
      samples.destroy();
      cellData.destroy();
      output.destroy();
      gpu.dispose();
    }
  },
  60000
);
