import type { GPUContext, PipelineBuilder } from '../gpu';

/** Legacy serialized units are accepted; both now size job dispatches. */
export type RayBudgetUnit = 'queries' | 'samples';
export type RayBudgetScaling = 'per-pixel' | 'fixed';

export function resolveRayAllowance(
  unit: RayBudgetUnit,
  scaling: RayBudgetScaling,
  perPixel: number,
  fixed: number,
  pixels: number
) {
  if (unit !== 'queries' && unit !== 'samples')
    throw Error('Unknown ray budget unit');
  const value = scaling === 'per-pixel' ? perPixel * pixels : fixed;
  return Math.floor(Math.min(0xffffffff, Math.max(0, value || 0)));
}

/** Job state is shader-private. Only dispatch controls and a sampling serial persist. */
export function rayJobWGSL(
  payloadWords: number,
  payloadType = `array<u32,${payloadWords}>`
) {
  return /* wgsl */ `
const WAVE_FREE=0u;const WAVE_SHADE=1u;const WAVE_CLOSEST=2u;
const WAVE_SHADOW=3u;const WAVE_COMPLETE=4u;
struct WaveJob{state:u32,selected:u32,epoch:u32,serial:u32,data:${payloadType}}
// Preserve the 32-word control ABI used by allocation readback. Each ordinary
// field has one writer per pass; pass boundaries make it visible to jobRun.
struct RayDispatchControl{
  nextSerial:u32,reserved1:array<u32,13>,remaining:u32,reserved15:u32,
  batchCount:u32,batchSerial:u32,reserved18:array<u32,4>,allocationAllowed:u32,
  primaryRequired:atomic<u32>,auxiliaryRequired:atomic<u32>,reserved25:u32,
  incomplete:atomic<u32>,reserved27:array<u32,5>
}
struct WaveParameters{allowance:u32,pad0:u32,epoch:u32,frame:u32,pad1:u32,pad2:u32,pad3:u32,shadeSteps:u32}
var<private> rayJob:WaveJob;
`;
}

export function createRayJobs(
  gpu: GPUContext,
  options: {
    capacity: number;
    payloadWords: number;
    payloadType?: string;
    maximumSteps: number;
    /** Complete specialized kernel; the generic state driver remains the fallback. */
    direct?: boolean;
    allocationGuard?: boolean;
    shader: (builder: PipelineBuilder) => string;
  }
) {
  const { capacity, payloadWords, maximumSteps } = options;
  if (
    ![capacity, payloadWords, maximumSteps].every(
      (n) => Number.isSafeInteger(n) && n > 0
    ) ||
    capacity > gpu.device.limits.maxComputeWorkgroupsPerDimension * 64 ||
    (options.payloadType !== undefined &&
      (!/^[A-Za-z][A-Za-z0-9_]*$/.test(options.payloadType) ||
        payloadWords % 4 !== 0))
  )
    throw Error('Invalid complete ray job dimensions');
  const control = gpu.createStorageBuffer(
    128,
    'Ray job dispatch state',
    GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST
  );
  const indirect = gpu.createStorageBuffer(
    12,
    'Ray job dispatch arguments',
    GPUBufferUsage.INDIRECT | GPUBufferUsage.COPY_SRC
  );
  const parameters = gpu.createUniformBuffer(32, 'Ray job allowance');
  gpu.tagResource(control, 'history');
  gpu.tagResource(indirect, 'history');
  gpu.tagResource(parameters, 'uniforms');
  const source = (x: PipelineBuilder) => /* wgsl */ `
    ${rayJobWGSL(payloadWords, options.payloadType)}
    ${x.bindVarBuffer('storage', 'rayDispatch:RayDispatchControl', control)}
    ${x.bindVarBuffer('storage', 'waveArgumentsBuffer:array<u32>', indirect)}
    ${x.bindVarBuffer('uniform', 'waveParameters:WaveParameters', parameters)}
    ${options.shader(x)}
    @compute @workgroup_size(1) fn jobBegin(){
      atomicStore(&rayDispatch.primaryRequired,0u);atomicStore(&rayDispatch.auxiliaryRequired,0u);atomicStore(&rayDispatch.incomplete,0u);
      rayDispatch.remaining=waveParameters.allowance;
      rayDispatch.allocationAllowed=1u;
    }
    @compute @workgroup_size(1) fn jobPrepareBatch(){
      let remaining=rayDispatch.remaining;
      let count=select(0u,min(${capacity}u,remaining),rayDispatch.allocationAllowed!=0u);
      rayDispatch.remaining=remaining-count;
      rayDispatch.batchCount=count;
      rayDispatch.batchSerial=rayDispatch.nextSerial;
      rayDispatch.nextSerial+=count;
      waveArgumentsBuffer[0]=(count+63u)/64u;
      waveArgumentsBuffer[1]=1u;waveArgumentsBuffer[2]=1u;
    }
    // One invocation per scheduled sampling/GI job. No diagnostic counters, reductions or workgroup barriers.
    @compute @workgroup_size(64) fn jobRun(@builtin(global_invocation_id) id:vec3u){
      if id.x<rayDispatch.batchCount{
        let slot=id.x;let serial=rayDispatch.batchSerial+slot;
        ${
          options.direct
            ? 'waveRunDirect(slot,serial);'
            : `
        var empty:WaveJob;rayJob=empty;rayJob.serial=serial;rayJob.epoch=waveParameters.epoch;rayJob.state=WAVE_SHADE;
        var done=false;
        if waveSeed(slot,serial){
          for(var step=0u;step<min(${maximumSteps}u,waveParameters.shadeSteps);step++){
            if rayJob.state==WAVE_COMPLETE{waveCommit(slot);done=true;break;}
            if rayJob.state==WAVE_CLOSEST{waveClosest(slot);}
            else if rayJob.state==WAVE_SHADOW{waveShadow(slot);}
            else if rayJob.state==WAVE_SHADE{waveShade(slot);}
            else{break;}
          }
          if !done{atomicStore(&rayDispatch.incomplete,1u);}
        }
        `
        }
      }
    }
  `;
  type Pipeline = Awaited<ReturnType<GPUContext['computePipelineAsync']>>;
  let pipelines = new Map<string, Pipeline>();
  const variants = new Map<unknown, typeof pipelines>();
  const dispatch = (
    encoder: GPUCommandEncoder,
    entry: string,
    indirectRun = false
  ) => {
    const p = pipelines.get(entry);
    if (!p) throw Error('Prepare complete ray jobs first');
    const pass = encoder.beginComputePass({ label: entry });
    pass.setPipeline(p.pipeline);
    p.bindGroups.forEach((g, i) => pass.setBindGroup(i, g));
    if (indirectRun) pass.dispatchWorkgroupsIndirect(indirect, 0);
    else pass.dispatchWorkgroups(1);
    pass.end();
  };
  return {
    control,
    indirect,
    parameters,
    capacity,
    payloadWords,
    async prepare(
      bindingKey?: unknown,
      onCompile?: (entry: string) => void,
      signal?: AbortSignal
    ) {
      signal?.throwIfAborted();
      if (bindingKey !== undefined && variants.has(bindingKey)) {
        pipelines = variants.get(bindingKey)!;
        return;
      }
      const previous = pipelines;
      pipelines = new Map();
      for (const entryPoint of [
        ...(options.allocationGuard ? ['waveCheckAllocation'] : []),
        'jobBegin',
        'jobPrepareBatch',
        'jobRun',
      ])
        pipelines.set(
          entryPoint,
          await gpu.computePipelineAsync(
            { shader: source, entryPoint },
            previous.get(entryPoint)?.pipeline,
            () => onCompile?.(entryPoint),
            signal
          )
        );
      if (bindingKey !== undefined) {
        variants.set(bindingKey, pipelines);
        if (variants.size > 4) variants.delete(variants.keys().next().value);
      }
    },
    begin(
      encoder: GPUCommandEncoder,
      allowance: number,
      _unit: RayBudgetUnit,
      epoch: number,
      frame: number
    ) {
      if (
        !Number.isInteger(allowance) ||
        allowance < 0 ||
        allowance > 0xffffffff
      )
        throw Error('Ray allowance must be an unsigned integer');
      gpu.device.queue.writeBuffer(
        parameters,
        0,
        new Uint32Array([allowance, 0, epoch, frame, 0, 0, 0, maximumSteps])
      );
      dispatch(encoder, 'jobBegin');
    },
    encode(encoder: GPUCommandEncoder) {
      if (options.allocationGuard) dispatch(encoder, 'waveCheckAllocation');
      dispatch(encoder, 'jobPrepareBatch');
      dispatch(encoder, 'jobRun', true);
    },
    dispose() {
      control.destroy();
      indirect.destroy();
      parameters.destroy();
      pipelines.clear();
      variants.clear();
    },
  };
}
