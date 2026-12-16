import { SampleRetention } from '../store';
import { patchMembers, isPatch } from '../gaussian';
import { opticalPathTypeWGSL } from './opticalPath';
import {
  sparseSampleAccessors,
  sparseRecordFields,
  type SparseHistoryLayout,
} from '../sparseHistory';
export const LOGICAL_SAMPLE_BYTES = 48;
export const STORED_SAMPLE_BYTES = 36;
export enum GISampleFlags {
  Secondary = 1,
  SunVisibilityKnown = 2,
  SunVisible = 4,
}
const sampleColumns = (lens: boolean, reservoir: boolean) => [
  { name: 'births', stride: 4, type: 'u32', align: 4 },
  ...(reservoir
    ? [{ name: 'priorities', stride: 4, type: 'u32', align: 4 }]
    : []),
  { name: 'surfaces', stride: 8, type: 'vec2u', align: 8 },
  { name: 'positions', stride: 12, type: 'PackedSampleVector', align: 4 },
  { name: 'radiance', stride: 12, type: 'PackedSampleVector', align: 4 },
  ...(lens ? [{ name: 'lenses', stride: 8, type: 'vec2f', align: 8 }] : []),
];
export function sampleHistoryLayout(
  pixels: number,
  capacity: number,
  lens = false,
  reservoir = false
) {
  const slots = pixels * capacity;
  const logicalSampleBytes = LOGICAL_SAMPLE_BYTES + (lens ? 16 : 0);
  const sampleBytes =
    STORED_SAMPLE_BYTES + (reservoir ? 4 : 0) + (lens ? 8 : 0);
  let arrayOffset = 0;
  const sampleArrays = sampleColumns(lens, reservoir).map(
    ({ name, stride, type, align }) => {
      arrayOffset = Math.ceil(arrayOffset / align) * align;
      const field = {
        name,
        stride,
        offset: arrayOffset,
        type,
      };
      arrayOffset += slots * field.stride;
      return field;
    }
  );
  return {
    pixels,
    capacity,
    slots,
    sampleBytes,
    logicalSampleBytes,
    sampleArrays,
    lens,
    reservoir,
    bytes: arrayOffset,
  };
}
/** Preserve columnar viewport records when only its grace reservation changes.
 * Each dispatch owns one old/new slot pair; no CPU payload readback is needed.
 */
export function copyHistoryCapacity(
  device: GPUDevice,
  encoder: GPUCommandEncoder,
  source: GPUBuffer[],
  destination: GPUBuffer[],
  from: ReturnType<typeof sampleHistoryLayout>,
  to: ReturnType<typeof sampleHistoryLayout>
) {
  const kept = Math.min(from.capacity, to.capacity),
    count = from.pixels * kept,
    width = device.limits.maxComputeWorkgroupsPerDimension;
  const writes = to.sampleArrays
    .map((field) => {
      const old = from.sampleArrays.find((s) => s.name === field.name)!;
      return `for(var word=0u;word<${field.stride / 4}u;word++){newHistory[${field.offset / 4}u+newSlot*${field.stride / 4}u+word]=oldHistory[${old.offset / 4}u+oldSlot*${old.stride / 4}u+word];}`;
    })
    .join('\n');
  const module = device.createShaderModule({
    label: 'Resize primary history grace',
    code: `
    @group(0) @binding(0) var<storage,read> oldHistory:array<u32>;
    @group(0) @binding(1) var<storage,read_write> newHistory:array<u32>;
    @compute @workgroup_size(64) fn main(@builtin(global_invocation_id) id:vec3u){
      let i=id.x+id.y*${width}u*64u;if i>=${count}u{return;}
      let cell=i/${kept}u;let sample=i%${kept}u;let oldSlot=cell*${from.capacity}u+sample;let newSlot=cell*${to.capacity}u+sample;
      ${writes}
    }
  `,
  });
  const pipeline = device.createComputePipeline({
    layout: 'auto',
    compute: { module, entryPoint: 'main' },
  });
  destination.forEach((buffer, i) => {
    const group = device.createBindGroup({
      layout: pipeline.getBindGroupLayout(0),
      entries: [
        { binding: 0, resource: { buffer: source[i] } },
        { binding: 1, resource: { buffer } },
      ],
    });
    const pass = encoder.beginComputePass({
      label: 'Resize primary history grace',
    });
    pass.setPipeline(pipeline);
    pass.setBindGroup(0, group);
    const groups = Math.ceil(count / 64);
    pass.dispatchWorkgroups(Math.min(groups, width), Math.ceil(groups / width));
    pass.end();
  });
}
/** Validate the complete history layout against the actual device limits. */
export function validateSampleHistoryAllocation(
  width: number,
  height: number,
  layers: number,
  capacity: number,
  limits: Pick<
    GPUSupportedLimits,
    'maxTextureDimension2D' | 'maxStorageBufferBindingSize' | 'maxBufferSize'
  >,
  lens = false,
  reservoir = false
) {
  const pixels = width * height * layers;
  const layout = sampleHistoryLayout(pixels, capacity, lens, reservoir);
  if (Math.max(width, height) > limits.maxTextureDimension2D)
    throw new Error(
      'Render resolution exceeds this GPU’s texture dimension limit. Reduce resolution scale.'
    );
  const bufferLimit = Math.min(
    limits.maxStorageBufferBindingSize,
    limits.maxBufferSize
  );
  if (layout.bytes > bufferLimit)
    throw new Error(
      `Each sample-history buffer needs ${(layout.bytes / 1048576).toFixed(0)} MiB, but this WebGPU device allows ${(bufferLimit / 1048576).toFixed(0)} MiB per buffer. Reduce retained samples, resolution scale, or depth layers.`
    );
  const totalBytes = 2 * (layout.bytes + pixels * 16);
  return { ...layout, totalBytes };
}
export function sampleHistoryTypes(
  pixels: number,
  capacity: number,
  lens = false,
  readOnly = false,
  reservoir = false,
  sparse?: SparseHistoryLayout
) {
  const gi = sparse && sparseRecordFields(sparse.recordWords).gi;
  const word = readOnly ? 'u32' : 'atomic<u32>';
  return /* wgsl */ `
  // Baseline contributions are complete Monte Carlo observations.
  // GI contributions are updated local radiance; geometry positions are never averaged.
  ${gi ? 'struct GIState {updates:u32,lastUpdate:u32,owner:u32,flags:u32}' : ''}
  struct PackedSampleVector {x:f32,y:f32,z:f32}
  // Ordinary GPU storage uses columns below: weight is implicit and side is one bit.
  ${sparse && !isPatch(sparse.recordWords) && sparseRecordFields(sparse.recordWords).physical ? opticalPathTypeWGSL + 'struct SpecularConnection{origin:vec3f,direction:vec3f,weight:vec3f,direct:vec3f,face:u32,object:u32,state:u32,frame:u32}' : ''}
  struct HistorySample {
    position: vec3f,
    faceIdx: u32,
    contribution: vec3f,
    objectIdx: u32,
    birth: u32,
    priority: u32,
    weight: f32,
    frontFace: u32,
    ${gi ? 'gi:GIState,' : ''}
    ${gi && sparse ? 'giError:f32,' : ''}
    ${sparse && isPatch(sparse.recordWords) ? patchMembers : sparse && sparseRecordFields(sparse.recordWords).physical ? 'directionOutgoing:vec3f,directionTransport:vec3f,directionObservations:u32,connection:SpecularConnection,optical:OpticalPath,' : ''}
    ${sparse && sparseRecordFields(sparse.recordWords).directional ? 'direction:vec3f,directionPDF:f32,directionDirect:vec3f,directionUpdates:u32,' : ''}
    ${sparse && sparseRecordFields(sparse.recordWords).gradients ? 'radianceGradientU:vec3f,radianceGradientV:vec3f,' : ''}
    ${sparse && sparseRecordFields(sparse.recordWords).hessians ? 'radianceHessianUU:vec3f,radianceHessianUV:vec3f,radianceHessianVU:vec3f,radianceHessianVV:vec3f,' : ''}
    ${sparse && sparseRecordFields(sparse.recordWords).directional && sparseRecordFields(sparse.recordWords).gradients ? 'directionGradientU:vec3f,directionGradientV:vec3f,' : ''}
    ${sparse && sparseRecordFields(sparse.recordWords).directional && sparseRecordFields(sparse.recordWords).hessians ? 'directionHessian:array<vec3f,12>,' : ''}
    ${lens ? 'lens:vec2f,' : ''}
  }

  struct SampleHistory {
    ${
      sparse
        ? `allocation:array<${word},${sparse.lookup}>,values:array<u32>,`
        : `
    ${(() => {
      let end = 0;
      return sampleHistoryLayout(pixels, capacity, lens, reservoir)
        .sampleArrays.map((field, i) => {
          const padding = field.offset - end;
          end = field.offset + pixels * capacity * field.stride;
          return `${padding ? `_columnPad${i}:array<u32,${padding / 4}>,` : ''}${field.name}:array<${field.type},${pixels * capacity}>,`;
        })
        .join('\n');
    })()}`
    }
  }

  const SAMPLE_CAPACITY = ${capacity}u;
  const HISTORY_PIXELS = ${pixels}u;
  const MISS_OBJECT = 0xffffffffu;
  ${
    gi
      ? `
  const GI_SECONDARY=${GISampleFlags.Secondary}u;
  const GI_SUN_KNOWN=${GISampleFlags.SunVisibilityKnown}u;
  const GI_SUN_VISIBLE=${GISampleFlags.SunVisible}u;
  fn giPrimary(s:HistorySample)->bool{return (s.gi.flags&GI_SECONDARY)==0u;}
  `
      : ''
  }
  `;
}
/** Register-local records stay convenient; storage reads touch separate columns. */
export function sampleHistoryAccessors(
  lens: boolean,
  writable = true,
  reservoir = false,
  sparse?: SparseHistoryLayout
) {
  if (sparse) return sparseSampleAccessors(sparse, writable);
  const readers = ['Current', 'Previous']
    .map((name) => {
      const history = name === 'Current' ? 'currentHistory' : 'previousHistory';
      return /* wgsl */ `
    fn ${name.toLowerCase()}SampleBirth(slot:u32)->u32{return ${history}.births[slot];}
    fn loadRaw${name}Radiance(slot:u32)->vec3f {

      let p=${history}.radiance[slot];return vec3f(p.x,p.y,p.z);
    }
    fn load${name}Radiance(slot:u32)->vec3f {
      return loadRaw${name}Radiance(slot);
    }
    fn load${name}Geometry(slot:u32)->HistorySample {

      var s:HistorySample;let surface=${history}.surfaces[slot];
      let p=${history}.positions[slot];s.position=vec3f(p.x,p.y,p.z);
      s.birth=${history}.births[slot];${reservoir ? `s.priority=${history}.priorities[slot];` : ''}s.faceIdx=surface.x;
      s.objectIdx=select(surface.y&0x7fffffffu,MISS_OBJECT,surface.y==0xffffffffu);
      s.frontFace=select(surface.y>>31u,0u,surface.y==0xffffffffu);s.weight=1.0;
      ${lens ? `s.lens=${history}.lenses[slot];` : ''}
      return s;
    }
    fn load${name}Sample(slot:u32)->HistorySample {

      var s=load${name}Geometry(slot);s.contribution=load${name}Radiance(slot);
      return s;
    }`;
    })
    .join('\n');
  if (!writable) return readers;
  return (
    readers +
    `
    fn storeCurrentSample(slot:u32,s:HistorySample) {

      currentHistory.births[slot]=s.birth;
      ${reservoir ? 'currentHistory.priorities[slot]=s.priority;' : ''}
      let object=select(s.objectIdx|(s.frontFace<<31u),0xffffffffu,s.objectIdx==MISS_OBJECT);
      currentHistory.surfaces[slot]=vec2u(s.faceIdx,object);
      currentHistory.positions[slot]=PackedSampleVector(s.position.x,s.position.y,s.position.z);
      currentHistory.radiance[slot]=PackedSampleVector(s.contribution.x,s.contribution.y,s.contribution.z);
      ${lens ? 'currentHistory.lenses[slot]=s.lens;' : ''}
    }
    fn storeCurrentRadiance(slot:u32,value:vec3f) {
      currentHistory.radiance[slot]=PackedSampleVector(value.x,value.y,value.z);
    }
  `
  );
}
/** Readback is explicit diagnostics only. Expand columns to the logical ABI on CPU. */
export function unpackHistoryReadback(
  data: ArrayBuffer,
  layout: ReturnType<typeof sampleHistoryLayout>,
  capacity: number
) {
  const raw = new Uint32Array(data);
  const output = new ArrayBuffer(capacity * layout.logicalSampleBytes);
  const u = new Uint32Array(output),
    f = new Float32Array(output);
  let offset = 0;
  const fields = Object.fromEntries(
    layout.sampleArrays.map((field) => {
      const result = [
        field.name,
        { offset: offset / 4, stride: field.stride / 4 },
      ];
      offset += capacity * field.stride;
      return result;
    })
  ) as Record<
    string,
    {
      offset: number;
      stride: number;
    }
  >;
  for (let i = 0; i < capacity; i++) {
    const out = (i * layout.logicalSampleBytes) / 4;
    const copy = (name: string, target: number, count: number) => {
      const field = fields[name],
        start = field.offset + i * field.stride;
      u.set(raw.subarray(start, start + count), out + target);
    };
    copy('positions', 0, 3);
    copy('radiance', 4, 3);
    copy('births', 8, 1);
    if (layout.reservoir) copy('priorities', 9, 1);
    const surface = fields.surfaces.offset + i * 2,
      packed = raw[surface + 1];
    u[out + 3] = raw[surface];
    u[out + 7] = packed === 0xffffffff ? 0xffffffff : packed & 0x7fffffff;
    u[out + 11] = packed === 0xffffffff ? 0 : packed >>> 31;
    f[out + 10] = 1;
    if (layout.lens) copy('lenses', layout.logicalSampleBytes / 4 - 4, 2);
  }
  return output;
}
export function sampleOrderWGSL(policy: SampleRetention) {
  return /* wgsl */ `
  // Stable random priorities make selection independent of atomic list order.
  // Keeping the N smallest keys is a uniform reservoir for a stationary bucket.
  fn samplePriority(s: HistorySample) -> u32 {
    var x = s.priority ^ (s.birth * 747796405u + 2891336453u);
    x = (x ^ (x >> 16u)) * 2246822519u;
    x = (x ^ (x >> 13u)) * 3266489917u;
    return x ^ (x >> 16u);
  }

  fn sampleBefore(a: HistorySample, b: HistorySample) -> bool {
    ${
      policy === SampleRetention.UniformReservoir
        ? `
    let pa = samplePriority(a);
    let pb = samplePriority(b);
    if pa != pb { return pa < pb; }
    `
        : ''
    }
    ${
      policy === SampleRetention.ReplaceOldest
        ? `
    if a.birth != b.birth { return a.birth > b.birth; }
    return true;`
        : `
    if a.birth != b.birth { return a.birth < b.birth; }
    return true;`
    }
  }

  `;
}
export function sampleRetentionWGSL(
  capacity: number,
  policy: SampleRetention,
  freshCapacity = capacity
) {
  return /* wgsl */ `${sampleOrderWGSL(policy)}
  fn retainSampleWithLimit(
    selected: ptr<function, array<HistorySample, ${capacity}>>,
    count: ptr<function, u32>,
    s: HistorySample,
    limit:u32
  ) {
    if s.birth == 0u || !(s.weight > 0.0) || !all(abs(s.position) < vec3f(3.402823e38)) ||
       !all(abs(s.contribution) < vec3f(3.402823e38)) {
      return;
    }
    var insertion = 0u;
    for (var i = 0u; i < *count; i++) {
      let previous = (*selected)[i];
      if sampleBefore(previous, s) { insertion++; }
    }
    let maximum=min(${capacity}u,max(*count,limit));
    if insertion >= maximum { return; }

    var i = min(*count, maximum-1u);
    while i > insertion {
      (*selected)[i] = (*selected)[i - 1u];
      i--;
    }
    (*selected)[insertion] = s;
    *count = min(*count + 1u, maximum);
  }
  fn retainSample(selected:ptr<function,array<HistorySample,${capacity}>>,count:ptr<function,u32>,s:HistorySample){retainSampleWithLimit(selected,count,s,${capacity}u);}
  fn retainFreshSample(selected:ptr<function,array<HistorySample,${capacity}>>,count:ptr<function,u32>,s:HistorySample){retainSampleWithLimit(selected,count,s,${freshCapacity}u);}
  `;
}
