import { expect, it } from 'vitest';
import { partitionPointWGSL } from '../src/shaders/search';

const counts = [0, 1, 7, 8, 9, 29, 257];
const scratch = new ArrayBuffer(4),
  float = new Float32Array(scratch),
  word = new Uint32Array(scratch);
function bits(value: number) {
  float[0] = value;
  return word[0];
}
function neighbor(value: number, up: boolean) {
  float[0] = value;
  if (value === 0) word[0] = up ? 1 : 0x80000001;
  else word[0] += value > 0 === up ? 1 : -1;
  return float[0];
}
function reference(values: Float32Array, choice: number) {
  const partition = (count: number, before: (index: number) => boolean) => {
    let low = 0,
      high = count;
    while (low < high) {
      const middle = Math.floor((low + high) / 2);
      if (before(middle)) low = middle + 1;
      else high = middle;
    }
    return low;
  };
  const n = values.length,
    last = Math.max(0, n - 1);
  return [
    partition(n, (index) => values[index] <= choice),
    partition(n, (index) => values[index] < choice),
    partition(last, (index) => values[index] <= choice),
    partition(last, (index) => values[index + 1] <= choice),
  ];
}

/** Four distinct contracts: true upper/lower bounds retain the count sentinel;
 * CDF selection and grid ownership saturate to a valid final/first entry. */
function searchFunction(name: string, count: number | string) {
  const last =
    typeof count === 'number' ? Math.max(0, count - 1) : 'max(1u,count)-1u';
  return `fn ${name}(${typeof count === 'string' ? 'count:u32,' : ''}offset:u32,choice:f32)->vec4u{
    ${partitionPointWGSL(count, (index) => `values[offset+${index}]<=choice`, 'upper')}
    ${partitionPointWGSL(count, (index) => `values[offset+${index}]<choice`, 'lower')}
    ${partitionPointWGSL(last, (index) => `values[offset+${index}]<=choice`, 'saturated')}
    ${partitionPointWGSL(last, (index) => `values[offset+${index}+1u]<=choice`, 'predecessor')}
    return vec4u(upper,lower,saturated,predecessor);
  }`;
}

it('matches CPU binary bounds for generated static and runtime GPU searches at CDF boundaries', async () => {
  const adapter = await navigator.gpu.requestAdapter();
  expect(adapter).not.toBeNull();
  const device = await adapter!.requestDevice(),
    buffers: GPUBuffer[] = [],
    cdf: number[] = [],
    queries: {
      count: number;
      offset: number;
      choice: number;
      pattern: number;
      values: Float32Array;
    }[] = [];
  for (const count of counts) {
    const patterns = [
      Float32Array.from({ length: count }, (_, i) => (i + 1) / count),
      Float32Array.from({ length: count }, (_, i) =>
        count === 1
          ? 1
          : Math.floor(i / 3) / Math.max(1, Math.floor((count - 1) / 3))
      ),
      new Float32Array(count),
      new Float32Array(count).fill(1),
    ];
    patterns.forEach((values, pattern) => {
      const offset = cdf.length;
      cdf.push(...values);
      const choices = new Map<number, number>();
      for (const boundary of new Set([0, 1, ...values]))
        for (const choice of [
          neighbor(boundary, false),
          boundary,
          neighbor(boundary, true),
        ])
          choices.set(bits(choice), choice);
      for (const choice of [-1, -0, Math.fround(0.99999994), 2])
        choices.set(bits(choice), choice);
      for (const choice of choices.values())
        queries.push({ count, offset, choice, pattern, values });
    });
  }
  const queryData = new Uint32Array(queries.length * 4);
  queries.forEach((query, i) => {
    queryData.set([query.count, query.offset, bits(query.choice), 0], i * 4);
  });
  const storage = (data: Float32Array | Uint32Array, label: string) => {
    const buffer = device.createBuffer({
      label,
      size: Math.max(4, data.byteLength),
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
    });
    buffers.push(buffer);
    if (data.byteLength) device.queue.writeBuffer(buffer, 0, data);
    return buffer;
  };
  const values = storage(new Float32Array(cdf), 'Search fixture CDFs'),
    inputs = storage(queryData, 'Search fixture queries'),
    output = device.createBuffer({
      size: queries.length * 32,
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC,
    }),
    readback = device.createBuffer({
      size: output.size,
      usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
    });
  buffers.push(output, readback);
  let scopeOpen = true;
  device.pushErrorScope('validation');
  try {
    const module = device.createShaderModule({
      code: `
      @group(0) @binding(0) var<storage,read> values:array<f32>;
      @group(0) @binding(1) var<storage,read> queries:array<vec4u>;
      @group(0) @binding(2) var<storage,read_write> results:array<vec4u>;
      ${counts.map((count) => searchFunction(`staticSearch${count}`, count)).join('\n')}
      ${searchFunction('runtimeSearch', 'count')}
      fn staticSearch(count:u32,offset:u32,choice:f32)->vec4u{
        switch count {
          ${counts.map((count) => `case ${count}u:{return staticSearch${count}(offset,choice);}`).join('\n')}
          default:{return vec4u(0xffffffffu);}
        }
      }
      @compute @workgroup_size(64) fn main(@builtin(global_invocation_id) id:vec3u){
        if id.x>=arrayLength(&queries){return;}
        let query=queries[id.x];let choice=bitcast<f32>(query.z);
        results[id.x*2u]=staticSearch(query.x,query.y,choice);
        results[id.x*2u+1u]=runtimeSearch(query.x,query.y,choice);
      }`,
    });
    const compilation = await module.getCompilationInfo();
    expect(
      compilation.messages.filter((message) => message.type === 'error')
    ).toEqual([]);
    const pipeline = await device.createComputePipelineAsync({
      layout: 'auto',
      compute: { module, entryPoint: 'main' },
    });
    const group = device.createBindGroup({
      layout: pipeline.getBindGroupLayout(0),
      entries: [values, inputs, output].map((buffer, binding) => ({
        binding,
        resource: { buffer },
      })),
    });
    const encoder = device.createCommandEncoder(),
      pass = encoder.beginComputePass();
    pass.setPipeline(pipeline);
    pass.setBindGroup(0, group);
    pass.dispatchWorkgroups(Math.ceil(queries.length / 64));
    pass.end();
    encoder.copyBufferToBuffer(output, 0, readback, 0, output.size);
    device.queue.submit([encoder.finish()]);
    await readback.mapAsync(GPUMapMode.READ);
    const actual = new Uint32Array(readback.getMappedRange().slice(0));
    readback.unmap();
    queries.forEach((query, i) => {
      const fixed = Array.from(actual.subarray(i * 8, i * 8 + 4)),
        runtime = Array.from(actual.subarray(i * 8 + 4, i * 8 + 8)),
        expected = reference(query.values, query.choice),
        label = `count ${query.count}, pattern ${query.pattern}, choice bits ${bits(query.choice)}`;
      expect(runtime, label).toEqual(fixed);
      // WGSL permits flushing subnormal floats to zero. Include the literal
      // adjacent ULPs around0 while accepting either allowed comparison result.
      const alternatives = [expected];
      if (query.choice !== 0 && Math.abs(query.choice) < 2 ** -126)
        alternatives.push(reference(query.values, 0));
      expect(alternatives, label).toContainEqual(fixed);
    });
    const validation = await device.popErrorScope();
    scopeOpen = false;
    expect(validation).toBeNull();
  } finally {
    if (scopeOpen) await device.popErrorScope();
    buffers.forEach((buffer) => buffer.destroy());
    device.destroy();
  }
});
