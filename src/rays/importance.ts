import type { GPUContext, PipelineBuilder } from '../gpu';

export function importanceLayout(capacity: number) {
  if (!Number.isSafeInteger(capacity) || capacity < 1 || capacity > 0x10000000)
    throw new Error('Invalid importance hierarchy capacity');
  const levels = [{ offset: 0, count: capacity }];
  let words = capacity;
  while (levels.at(-1)!.count > 1) {
    const count = Math.ceil(levels.at(-1)!.count / 4);
    levels.push({ offset: words, count });
    words += count;
  }
  return { capacity, levels, words };
}

export const refinementPriority = (
  updates: number,
  error: number,
  age: number,
  layer: number,
  auxiliaryDistance = 0
) =>
  (1 / ((1 + Math.max(0, layer)) * (1 + Math.max(0, auxiliaryDistance)))) *
  (1 / Math.sqrt(1 + Math.max(0, updates)) +
    Math.max(0, error) +
    Math.min(Math.max(age, 0) / 64, 1));

export const priorityWGSL = /* wgsl */ `
fn rayRefinementPriority(updates:u32,error:f32,age:u32,layer:u32,auxiliaryDistance:f32)->f32 {
  return (1./((1.+f32(layer))*(1.+auxiliaryDistance)))*(inverseSqrt(1.+f32(updates))+max(0.,error)+min(f32(age)/64.,1.));
}
`;

/** Compact four-way sum pyramid. No padded power-of-two image/job list. */
export function importanceWGSL(
  layout: ReturnType<typeof importanceLayout>,
  name = 'rayImportance',
  storage = name,
  base = 0
) {
  const { levels } = layout;
  return /* wgsl */ `
fn ${name}Total()->f32{return ${storage}[${base + levels.at(-1)!.offset}u];}
fn ${name}Pick(unit:f32)->u32 {
  let total=${name}Total();if !(total>0.){return 0xffffffffu;}
  // Multiplication can round to total; use its preceding positive f32 so
  // half-open ownership also holds at the upper endpoint and for tiny weights.
  var residual=min(clamp(unit,0.,.99999994)*total,bitcast<f32>(bitcast<u32>(total)-1u));
  var node=0u;
  ${levels
    .slice(0, -1)
    .reverse()
    .map(
      ({ offset, count }) => `{
    let first=node*4u;var chosen=first;var last=first;
    for(var child=0u;child<4u;child++){
      let index=first+child;if index>=${count}u{break;}
      let weight=${storage}[${base + offset}u+index];if !(weight>0.){continue;}
      last=index;if residual<weight{chosen=index;break;}
      residual-=weight;chosen=last;
    }
    node=chosen;
  }`
    )
    .join('\n')}
  return node;
}
`;
}

export function createImportanceHierarchy(
  gpu: GPUContext,
  capacity: number,
  shader: (builder: PipelineBuilder) => string,
  name = 'rayImportance'
) {
  if (!/^[A-Za-z][A-Za-z0-9]*$/.test(name))
    throw new Error('Invalid importance hierarchy name');
  const layout = importanceLayout(capacity);
  if (layout.words * 4 > gpu.device.limits.maxStorageBufferBindingSize)
    throw new Error('Importance hierarchy exceeds the storage binding limit');
  const buffer = gpu.createStorageBuffer(
    layout.words * 4,
    'Ray importance hierarchy',
    GPUBufferUsage.COPY_SRC
  );
  const pipelines: Awaited<ReturnType<GPUContext['computePipelineAsync']>>[] =
    [];
  const bindings = (x: PipelineBuilder, write = false) =>
    x.bindVarBuffer(
      write ? 'storage' : 'read-only-storage',
      `${name}:array<f32>`,
      buffer
    );
  return {
    buffer,
    layout,
    bindings,
    shader: importanceWGSL(layout, name),
    async prepare() {
      for (let level = 0; level < layout.levels.length; level++) {
        const { offset, count } = layout.levels[level];
        const previous = layout.levels[level - 1];
        pipelines[level] = await gpu.computePipelineAsync({
          shader: (x) => /* wgsl */ `
            ${bindings(x, true)}
            ${level === 0 ? shader(x) : ''}
            @compute @workgroup_size(64) fn main(@builtin(global_invocation_id) id:vec3u){
              let index=id.x+id.y*${gpu.device.limits.maxComputeWorkgroupsPerDimension * 64}u;if index>=${count}u{return;}
              ${
                level === 0
                  ? `let weight=rayImportanceWeight(index);
                ${name}[index]=select(0.,min(weight,1e20),weight>=0.&&weight<=3.402823466e38);`
                  : `var sum=0.;for(var child=0u;child<4u;child++){
                let at=index*4u+child;if at<${previous.count}u{sum+=${name}[${previous.offset}u+at];}}
                ${name}[${offset}u+index]=sum;`
              }
            }`,
        });
      }
    },
    encode(encoder: GPUCommandEncoder) {
      if (pipelines.length !== layout.levels.length)
        throw new Error('Prepare the importance hierarchy first');
      pipelines.forEach((pipeline, level) => {
        const pass = encoder.beginComputePass({
          label: `Ray priorities ${level}`,
        });
        pass.setPipeline(pipeline.pipeline);
        pipeline.bindGroups.forEach((group, i) => pass.setBindGroup(i, group));
        const groups = Math.ceil(layout.levels[level].count / 64);
        const maximum = gpu.device.limits.maxComputeWorkgroupsPerDimension;
        pass.dispatchWorkgroups(
          Math.min(groups, maximum),
          Math.ceil(groups / maximum)
        );
        pass.end();
      });
    },
    dispose() {
      buffer.destroy();
      pipelines.length = 0;
    },
  };
}
