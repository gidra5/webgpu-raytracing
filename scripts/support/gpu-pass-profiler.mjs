// Opt-in timestamp instrumentation. Ordinary frames contain none of these
// queries or readbacks. Install before loading a scene so pipelines are named.
export function createGpuPassProfiler(device, nativeMarkers = false) {
  if (!device.features.has('timestamp-query'))
    throw Error('GPU pass profiling requires timestamp-query support');
  const count = 4096;
  const queries = [device.createQuerySet({ type: 'timestamp', count })];
  let resolved = device.createBuffer({
    size: count * 8,
    usage: GPUBufferUsage.QUERY_RESOLVE | GPUBufferUsage.COPY_SRC,
  });
  let readback = device.createBuffer({
    size: resolved.size,
    usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
  });
  const names = new WeakMap();
  const originalCompute = device.createComputePipeline;
  const originalComputeAsync = device.createComputePipelineAsync;
  const originalRender = device.createRenderPipeline;
  const originalEncoder = device.createCommandEncoder;
  let recording = false,
    records = [],
    spanGpuMs = 0;
  device.createComputePipeline = function (descriptor) {
    if (nativeMarkers && !descriptor.label)
      descriptor = {
        ...descriptor,
        label: descriptor.compute.entryPoint ?? 'main',
      };
    const pipeline = originalCompute.call(this, descriptor);
    names.set(pipeline, descriptor.compute.entryPoint ?? 'main');
    return pipeline;
  };
  device.createComputePipelineAsync = async function (descriptor) {
    if (nativeMarkers && !descriptor.label)
      descriptor = {
        ...descriptor,
        label: descriptor.compute.entryPoint ?? 'main',
      };
    const pipeline = await originalComputeAsync.call(this, descriptor);
    names.set(pipeline, descriptor.compute.entryPoint ?? 'main');
    return pipeline;
  };
  device.createRenderPipeline = function (descriptor) {
    const pipeline = originalRender.call(this, descriptor);
    names.set(pipeline, descriptor.label ?? 'presentation');
    return pipeline;
  };
  device.createCommandEncoder = function (descriptor) {
    const encoder = originalEncoder.call(this, descriptor);
    for (const [method, kind] of [
      ['beginComputePass', 'compute'],
      ['beginRenderPass', 'render'],
    ]) {
      const begin = encoder[method].bind(encoder);
      encoder[method] = (descriptor = {}) => {
        let record;
        // Preserve the renderer's own timestamp markers. Overwriting them
        // disables GPU feedback and changes the controller's workload.
        if (recording && !descriptor.timestampWrites) {
          const index = records.length * 2;
          const chunk = Math.floor(index / count),
            local = index % count;
          if (chunk >= 32) throw Error('GPU profile query capacity exceeded');
          queries[chunk] ??= device.createQuerySet({
            type: 'timestamp',
            count,
          });
          record = {
            index,
            name: kind + ':' + (descriptor.label ?? 'unlabelled'),
          };
          records.push(record);
          descriptor = {
            ...descriptor,
            timestampWrites: {
              querySet: queries[chunk],
              beginningOfPassWriteIndex: local,
              endOfPassWriteIndex: local + 1,
            },
          };
        }
        const pass = begin(descriptor),
          setPipeline = pass.setPipeline.bind(pass);
        let grouped = false;
        if (nativeMarkers) {
          const end = pass.end.bind(pass);
          pass.end = () => {
            if (grouped) pass.popDebugGroup();
            end();
          };
        }
        pass.setPipeline = (pipeline) => {
          if (nativeMarkers) {
            if (grouped) pass.popDebugGroup();
            pass.pushDebugGroup(
              kind +
                ':' +
                (descriptor.label ||
                  names.get(pipeline) ||
                  pipeline.label ||
                  'unknown')
            );
            grouped = true;
          }
          if (record && !descriptor.label)
            record.name =
              kind + ':' + (names.get(pipeline) ?? 'cached-pipeline');
          setPipeline(pipeline);
        };
        return pass;
      };
    }
    return encoder;
  };
  return {
    get spanGpuMs() {
      return spanGpuMs;
    },
    begin() {
      records = [];
      spanGpuMs = 0;
      recording = true;
    },
    async end(timeline) {
      recording = false;
      if (!records.length) return {};
      const bytes = records.length * 16;
      if (resolved.size < bytes) {
        resolved.destroy();
        readback.destroy();
        resolved = device.createBuffer({
          size: queries.length * count * 8,
          usage: GPUBufferUsage.QUERY_RESOLVE | GPUBufferUsage.COPY_SRC,
        });
        readback = device.createBuffer({
          size: resolved.size,
          usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
        });
      }
      const encoder = originalEncoder.call(device);
      for (let chunk = 0; chunk * count < records.length * 2; chunk++)
        encoder.resolveQuerySet(
          queries[chunk],
          0,
          Math.min(count, records.length * 2 - chunk * count),
          resolved,
          chunk * count * 8
        );
      encoder.copyBufferToBuffer(resolved, 0, readback, 0, records.length * 16);
      device.queue.submit([encoder.finish()]);
      await readback.mapAsync(GPUMapMode.READ);
      try {
        const times = new BigUint64Array(readback.getMappedRange()),
          stages = {};
        spanGpuMs = Number(times[records.at(-1).index + 1] - times[0]) / 1e6;
        for (const record of records) {
          const begin = times[record.index],
            end = times[record.index + 1];
          if (!begin || end < begin)
            throw Error('Invalid timestamp: ' + record.name);
          if (timeline) timeline.push({ name: record.name, begin, end });
          const stage = (stages[record.name] ??= { passes: 0, gpuMs: 0 });
          stage.passes++;
          stage.gpuMs += Number(end - begin) / 1e6;
        }
        return stages;
      } finally {
        readback.unmap();
      }
    },
    dispose() {
      device.createComputePipeline = originalCompute;
      device.createComputePipelineAsync = originalComputeAsync;
      device.createRenderPipeline = originalRender;
      device.createCommandEncoder = originalEncoder;
      readback.destroy();
      resolved.destroy();
      queries.forEach((q) => q.destroy());
    },
  };
}
