import { makeShaderDataDefinitions } from 'webgpu-utils';

/** A maintenance module can have many kernels with different resource needs.
 * Reflect each entry point once, so unused resources do not inflate stage
 * limits and ordinary frames only bind cached groups, rather than rebuilding
 * a complete scene pipeline's bindings for each small dispatch.
 */
export function createGpuKernels(
  device: GPUDevice,
  code: string,
  resources: Record<string, GPUBindingResource>,
  label: string
) {
  const module = device.createShaderModule({ label, code });
  let definitions: ReturnType<typeof makeShaderDataDefinitions>;
  try {
    definitions = makeShaderDataDefinitions(code);
  } catch (error) {
    const message = String(error),
      line = Number(/Line:\s*(\d+)/.exec(message)?.[1]);
    const context = line
      ? code
          .split('\n')
          .slice(Math.max(0, line - 2), line + 1)
          .join('\n')
      : '';
    throw Error(`${label}: ${message}\n${context}`, { cause: error });
  }
  const kernels = new Map<
    string,
    { pipeline: GPUComputePipeline; group: GPUBindGroup }
  >();
  for (const [entry, definition] of Object.entries(definitions.entryPoints)) {
    if (definition.resources.some((r) => r.group !== 0))
      throw Error('Cache maintenance kernels use one bind group');
    const pipeline = device.createComputePipeline({
      label: label + ' ' + entry,
      layout: 'auto',
      compute: { module, entryPoint: entry },
    });
    const entries = definition.resources.map((r) => {
      const resource = resources[r.name];
      if (!resource) throw Error(`Missing ${label} binding: ${r.name}`);
      return { binding: r.entry.binding, resource };
    });
    const group = device.createBindGroup({
      layout: pipeline.getBindGroupLayout(0),
      entries,
    });
    kernels.set(entry, { pipeline, group });
  }
  return {
    encode(
      encoder: GPUCommandEncoder,
      entry: string,
      count: number,
      size = 64
    ) {
      if (!Number.isSafeInteger(count) || count < 0)
        throw Error('Invalid GPU work count');
      if (!count) return;
      const kernel = kernels.get(entry);
      if (!kernel) throw Error('Unknown cache kernel ' + entry);
      const groups = Math.ceil(count / size),
        width = device.limits.maxComputeWorkgroupsPerDimension,
        y = Math.ceil(groups / width);
      if (y > width)
        throw Error('Cache dispatch exceeds device workgroup limits');
      const pass = encoder.beginComputePass({ label: label + ' ' + entry });
      pass.setPipeline(kernel.pipeline);
      pass.setBindGroup(0, kernel.group);
      pass.dispatchWorkgroups(Math.min(groups, width), y);
      pass.end();
    },
  };
}
