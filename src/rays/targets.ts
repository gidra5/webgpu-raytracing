import type { GPUContext, PipelineBuilder } from '../gpu';
import { importanceLayout, priorityWGSL } from './importance';

// A/B experiments configure this before creating the renderer. It is not an
// application setting; production uses the stratified importance addresses.
let orderedTargetCDF = true;
export function setRayTargetOrderedCDF(enabled: boolean) {
  if (import.meta.env.DEV) orderedTargetCDF = enabled;
}
export const rayTargetOrderedCDFEnabled = () =>
  !import.meta.env.DEV || orderedTargetCDF;

export type RayPriorityCapacities = {
  pixels: number;
  refinement: number;
  discovery: number;
  samples: number;
  /** Normalize point jobs by allocated population, rather than reserved slots. */
  pointRefinement?: boolean;
  receiverFeedback?: boolean;
  mirrorQueue?: boolean;
};

// Advisory spatial feedback only. A slot stores a surface fingerprint and
// the latest frame in which a specular path reached that neighborhood.
export const receiverHintWords = (pixels: number) =>
  2 ** Math.min(18, Math.max(10, Math.ceil(Math.log2(pixels / 8))));

export function rayPriorityLayout(c: RayPriorityCapacities) {
  if (!Number.isInteger(c.samples) || c.samples < 1 || c.samples > 64)
    throw new Error('Invalid coverage sample selection');
  const trees = [c.pixels, c.refinement, c.discovery].map((count) =>
    importanceLayout(count)
  );
  const descriptorWords = 102;
  const offsets = [
    descriptorWords,
    descriptorWords + trees[0].words,
    descriptorWords + trees[0].words + trees[1].words,
  ];
  const treeWords =
    descriptorWords + trees.reduce((n, tree) => n + tree.words, 0);
  const controlWord = 0,
    claimWord = 5,
    outputWord = claimWord + c.pixels,
    colorWord = outputWord + c.pixels,
    geometryWord = colorWord + c.pixels * 3,
    receiverWord = geometryWord + c.pixels * 5,
    receiverWords = c.receiverFeedback ? receiverHintWords(c.pixels) : 0,
    mirrorWord = receiverWord + receiverWords,
    weightsWord = mirrorWord + (c.mirrorQueue ? 4 : 0);
  return {
    trees,
    offsets,
    treeWords,
    descriptorWords,
    controlWord,
    claimWord,
    weightsWord,
    outputWord,
    colorWord,
    geometryWord,
    receiverWord,
    receiverWords,
    mirrorWord,
    words: weightsWord + treeWords,
  };
}

export function rayPresentedSampleWGSL(
  layout: ReturnType<typeof rayPriorityLayout>
) {
  return /*wgsl*/ `
      fn rayPresentedSample(pixel:u32)->HistorySample{
        var s:HistorySample;
        if rayPresentedWords[${layout.outputWord}u+pixel]==0u{return s;}
        let at=${layout.geometryWord}u+pixel*5u;
        s.position=bitcast<vec3f>(vec3u(rayPresentedWords[at],rayPresentedWords[at+1u],rayPresentedWords[at+2u]));
        s.faceIdx=rayPresentedWords[at+3u];let identity=rayPresentedWords[at+4u];s.objectIdx=select(identity&0x7fffffffu,MISS_OBJECT,identity==MISS_OBJECT);s.frontFace=identity>>31u;s.birth=1u;s.weight=1.;return s;
      }`;
}

export function rayTargetWGSL(c: RayPriorityCapacities) {
  const bits = Math.ceil(Math.log2(c.pixels));
  return /* wgsl */ `
// The priority build publishes the sweep state. Pressure passes reserve
// refinement work and report any unfulfilled releases before job selection.
struct RayPriorityControl{initialCursor:atomic<u32>,initialDone:u32,reserved:array<u32,1>,pressureRemaining:atomic<u32>,plannedRefinements:u32}
struct RayPriorities {
  control:RayPriorityControl,
  claims:array<atomic<u32>,${c.pixels}>,
  freshCounts:array<atomic<u32>,${c.pixels}>,
  freshColors:array<atomic<u32>,${c.pixels * 3}>,
  freshGeometry:array<u32,${c.pixels * 5}>,
  ${c.receiverFeedback ? `receivers:array<atomic<u32>,${receiverHintWords(c.pixels)}>,` : ''}
  ${c.mirrorQueue ? 'mirror:array<atomic<u32>,4>,' : ''}
  weights:array<f32>,
}
struct RayTarget{kind:u32,index:u32,owner:u32}
var<private> rayTargetOrderedCDF:bool;
var<private> rayTargetCDFConfig:vec3u;
${priorityWGSL}
fn rayTreeWord(tree:u32,word:u32)->u32{return bitcast<u32>(rayPriorities.weights[tree*34u+word]);}
// A descriptor has room for sixteen (offset,count) pairs. A missing root
// must never turn into a 0xffffffff-level walk in the job shader.
fn rayTreeTotal(tree:u32)->f32{
  let levels=rayTreeWord(tree,1u);
  if levels==0u||levels>16u{return 0.;}
  return rayPriorities.weights[rayTreeWord(tree,2u+(levels-1u)*2u)];
}
fn rayTreePick(tree:u32,unit:f32)->u32{
  let total=rayTreeTotal(tree);if !(total>0.){return 0xffffffffu;}
  var residual=min(clamp(unit,0.,.99999994)*total,bitcast<f32>(bitcast<u32>(total)-1u));
  var node=0u;var level=rayTreeWord(tree,1u)-1u;
  while level>0u{level--;let offset=rayTreeWord(tree,2u+level*2u);let count=rayTreeWord(tree,3u+level*2u);
    let first=node*4u;var chosen=first;var last=first;
    for(var child=0u;child<4u;child++){let index=first+child;if index>=count{break;}let weight=rayPriorities.weights[offset+index];if !(weight>0.){continue;}last=index;if residual<weight{chosen=index;break;}residual-=weight;chosen=last;}
    node=chosen;
  }return node;
}
fn rayCoverageTotal()->f32{return rayTreeTotal(0u);}
fn rayCoveragePick(unit:f32)->u32{return rayTreePick(0u,unit);}
fn rayRefinementTotal()->f32{return rayTreeTotal(1u);}fn rayRefinementPick(unit:f32)->u32{return rayTreePick(1u,unit);}
fn rayDiscoveryTotal()->f32{return rayTreeTotal(2u);}fn rayDiscoveryPick(unit:f32)->u32{return rayTreePick(2u,unit);}
fn rayTargetHash(value:u32)->u32{
  var x=value;x=(x^(x>>16u))*0x7feb352du;x=(x^(x>>15u))*0x846ca68bu;return x^(x>>16u);
}
${
  c.receiverFeedback
    ? `
// World-aligned neighborhoods grow with viewing distance. Include instance
// and triangle so a near occluder cannot inherit a hidden receiver's demand.
// Collisions can only affect scheduling. No radiance or handles live here.
fn rayReceiverKey(p:vec3f,eye:vec3f,face:u32,object:u32)->u32{
  let scale=bitcast<u32>(max(1e-5,distance(p,eye)))&0x7f800000u;
  let q=bitcast<vec3u>(vec3i(floor(p*(16./bitcast<f32>(scale)))));
  return rayTargetHash((face*0x9e3779b9u)^(object*0x85ebca6bu)^scale^
    (q.x*73856093u)^(q.y*19349663u)^(q.z*83492791u));
}
fn rayRequestReceiver(key:u32,stamp:u32){
  atomicStore(&rayPriorities.receivers[key&${receiverHintWords(c.pixels) - 1}u],(stamp<<12u)|((key>>20u)|1u));
}
fn rayReceiverDemand(key:u32,stamp:u32)->f32{
  let value=atomicLoad(&rayPriorities.receivers[key&${receiverHintWords(c.pixels) - 1}u]);
  if (value&4095u)!=((key>>20u)|1u){return 0.;}
  let age=(stamp&0xfffffu)-(value>>12u);
  return max(0.,1.-f32(age)/32.);
}
`
    : ''
}
fn rayTargetUnit(value:u32)->f32{return f32(rayTargetHash(value)>>8u)/16777216.;}
fn rayConfigureTargetCDF(slot:u32,count:u32,frameSeed:u32){
  rayTargetOrderedCDF=count>0u&&slot<count;rayTargetCDFConfig=vec3u(slot,count,frameSeed);
}
fn rayTargetCDFUnit(seed:u32,attempt:u32)->f32{
  let jitter=rayTargetUnit(seed^0x967a889bu);if !rayTargetOrderedCDF{return jitter;}
  // A uniform translation on the unit circle preserves every lane's marginal
  // CDF distribution. The complete batch still spans all strata, while nearby
  // invocations walk nearby weighted leaves. Category draws remain independent.
  let shift=rayTargetUnit(rayTargetCDFConfig.z^(attempt*0x68bc21ebu)^0x731e8d95u);
  return min(fract(shift+(f32(rayTargetCDFConfig.x)+jitter)/f32(rayTargetCDFConfig.y)),.99999994);
}
fn rayClaimTarget(pixel:u32,owner:u32)->bool{
  loop{
    let result=atomicCompareExchangeWeak(&rayPriorities.claims[pixel],0u,owner);
    if result.exchanged{return true;}if result.old_value!=0u{return false;}
  }
}
fn rayReleaseTarget(selection:RayTarget){
  if selection.kind!=0u&&selection.kind!=3u{return;}
  if selection.index>=${c.pixels}u{return;}
  loop{
    let result=atomicCompareExchangeWeak(&rayPriorities.claims[selection.index],selection.owner,0u);
    if result.exchanged||result.old_value!=selection.owner{return;}
  }
}
fn rayInitialPixel(index:u32)->u32 {
  ${
    c.pixels === 1
      ? 'return 0u;'
      : `
  // A keyed Feistel network is bijective. Scrambling all
  // index bits avoids the fixed rows/columns produced by 1D bit reversal at
  // power-of-two image widths. Cycle walking preserves one visit per pixel
  // for rectangular, non-power-of-two populations too.
  var pixel=index;loop{
    var left=pixel>>${Math.ceil(bits / 2)}u;var right=pixel&${2 ** Math.ceil(bits / 2) - 1}u;
    ${[0xa511e9b3, 0x63d83595, 0x9e3779b9, 0x02e5be93, 0x967a889b, 0x368cc8b7].map((key) => `{let next=left^((rayTargetHash(right^${key}u)>>16u)&${2 ** Math.ceil(bits / 2) - 1}u);left=right;right=next;}`).join('\n    ')}
    pixel=(left<<${Math.ceil(bits / 2)}u)|right;
    if pixel<${c.pixels}u{return pixel;}
  }`
  }
}
fn rayInitialTarget(owner:u32)->RayTarget{
  let cursor=atomicAdd(&rayPriorities.control.initialCursor,1u);
  if cursor<${c.pixels}u{let pixel=rayInitialPixel(cursor);if rayClaimTarget(pixel,owner){return RayTarget(0u,pixel,owner);}}

  return RayTarget(0xffffffffu,0xffffffffu,owner);
}
fn rayChooseTarget(random:u32,owner:u32)->RayTarget{
  if owner==0u{return RayTarget(0xffffffffu,0xffffffffu,0u);}
  if rayPriorities.control.initialDone==0u{let initial=rayInitialTarget(owner);if initial.kind!=0xffffffffu{return initial;}}
  let coverage=8.*rayCoverageTotal()/${c.pixels * c.samples}.;
  let refinement=rayRefinementTotal()/${c.pointRefinement ? 'max(1.,f32(rayPriorities.control.reserved[0]))' : 'f32(rayTreeWord(1u,0u))'};
  let discovery=select(0.,.1,rayDiscoveryTotal()>0.);
  let total=coverage+refinement+discovery;
  for(var attempt=0u;attempt<16u;attempt++){
    let seed=random^(attempt*0x9e3779b9u);
    if rayTargetUnit(seed)<.05||!(total>0.){
      let pixel=min(${c.pixels - 1}u,u32(rayTargetUnit(seed^0x68bc21ebu)*f32(${c.pixels}u)));
      if rayClaimTarget(pixel,owner){return RayTarget(3u,pixel,owner);}continue;
    }
    let choice=rayTargetUnit(seed^0x02e5be93u)*total;
    let uv=rayTargetCDFUnit(seed,attempt);
    if choice<coverage{
      let pixel=rayCoveragePick(uv);
      if pixel!=0xffffffffu&&rayClaimTarget(pixel,owner){return RayTarget(0u,pixel,owner);}
    }else if choice<coverage+refinement{return RayTarget(1u,rayRefinementPick(uv),owner);}
    else{return RayTarget(2u,rayDiscoveryPick(uv),owner);}
  }
  return RayTarget(0xffffffffu,0xffffffffu,owner);
}
fn rayChooseBatchTarget(random:u32,owner:u32,count:u32)->RayTarget{
  // Redirect the planned share and most failed releases. Keep some camera
  // trials for holes and merges, even when every existing point is protected.
  let shortfall=atomicLoad(&rayPriorities.control.pressureRemaining);
  let redirected=min(.875*f32(count),f32(rayPriorities.control.plannedRefinements)+.875*f32(shortfall));
  if redirected>0.&&owner!=0u&&rayTargetUnit(random^0x51836abdu)*f32(count)<redirected{
    let point=rayRefinementPick(rayTargetCDFUnit(random,0u));
    if point!=0xffffffffu{return RayTarget(1u,point,owner);}
  }
  return rayChooseTarget(random,owner);
}
`;
}

/** All three pyramids and coverage claims occupy one storage binding. */
export function createRayPriorities(
  gpu: GPUContext,
  capacities: RayPriorityCapacities,
  shader: (builder: PipelineBuilder) => string
) {
  const layout = rayPriorityLayout(capacities);
  if (layout.words * 4 > gpu.device.limits.maxStorageBufferBindingSize)
    throw new Error('Ray priorities exceed the storage binding limit');
  const buffer = gpu.createStorageBuffer(
    layout.words * 4,
    'Ray priorities and coverage claims',
    GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST
  );
  gpu.tagResource(buffer, 'history');
  const descriptors = new Uint32Array(layout.descriptorWords);
  layout.trees.forEach((tree, i) => {
    descriptors[i * 34] = tree.capacity;
    descriptors[i * 34 + 1] = tree.levels.length;
    tree.levels.forEach((level, j) =>
      descriptors.set(
        [layout.offsets[i] + level.offset, level.count],
        i * 34 + 2 + j * 2
      )
    );
  });
  gpu.device.queue.writeBuffer(buffer, layout.weightsWord * 4, descriptors);
  const source = rayTargetWGSL(capacities);
  const bindings = (x: PipelineBuilder) =>
    x.bindVarBuffer('storage', 'rayPriorities:RayPriorities', buffer);
  let pipelines: {
    count: number;
    job: Awaited<ReturnType<GPUContext['computePipelineAsync']>>;
  }[] = [];
  const bindingVariants = new Map<unknown, typeof pipelines>();
  return {
    buffer,
    layout,
    bindings,
    shader: source,
    async prepare(
      bindingKey?: unknown,
      onCompile?: (entry: string) => void,
      signal?: AbortSignal
    ) {
      signal?.throwIfAborted();
      if (bindingKey !== undefined && bindingVariants.has(bindingKey)) {
        pipelines = bindingVariants.get(bindingKey)!;
        return;
      }
      pipelines = [];
      for (let tree = 0; tree < 3; tree++) {
        const name = [
          'rayCoverageWeight',
          'rayRefinementWeight',
          'rayDiscoveryWeight',
        ][tree];
        for (let level = 0; level < layout.trees[tree].levels.length; level++) {
          const { count } = layout.trees[tree].levels[level];
          const job = await gpu.computePipelineAsync(
            {
              entryPoint: 'rayBuildPriority',
              shader: (x) => `
              ${source}${bindings(x)}${level === 0 ? shader(x) : ''}
              @compute @workgroup_size(64) fn rayBuildPriority(@builtin(global_invocation_id) id:vec3u){
                let count=rayTreeWord(${tree}u,${3 + level * 2}u);
                let offset=rayTreeWord(${tree}u,${2 + level * 2}u);
                let index=id.x+id.y*${gpu.device.limits.maxComputeWorkgroupsPerDimension * 64}u;if index>=count{return;}
                ${
                  tree === 0 && level === 0
                    ? `if index==0u{
                  rayPriorities.control.initialDone=u32(atomicLoad(&rayPriorities.control.initialCursor)>=${capacities.pixels}u);
                  atomicStore(&rayPriorities.control.pressureRemaining,0u);
                  rayPriorities.control.plannedRefinements=0u;
                }`
                    : ''
                }
                ${tree === 1 && level === 0 && capacities.pointRefinement ? 'if index==0u{rayPriorities.control.reserved[0]=min(pointPool.capacity,pointPoolHighWater());}' : ''}
                ${level === 0 ? `let weight=${name}(index);rayPriorities.weights[offset+index]=select(0.,min(weight,1e20),weight>=0.&&weight<=3.402823466e38);` : `let previousCount=rayTreeWord(${tree}u,${1 + level * 2}u);let previousOffset=rayTreeWord(${tree}u,${level * 2}u);var sum=0.;for(var c=0u;c<4u;c++){let i=index*4u+c;if i<previousCount{sum+=rayPriorities.weights[previousOffset+i];}}rayPriorities.weights[offset+index]=sum;`}
              }`,
            },
            undefined,
            () => onCompile?.('priorities'),
            signal
          );
          pipelines.push({ count, job });
        }
      }
      if (bindingKey !== undefined) {
        bindingVariants.set(bindingKey, pipelines);
        if (bindingVariants.size > 4)
          bindingVariants.delete(bindingVariants.keys().next().value);
      }
    },
    encode(encoder: GPUCommandEncoder) {
      if (
        pipelines.length !==
        layout.trees.reduce((n, tree) => n + tree.levels.length, 0)
      )
        throw new Error('Prepare ray priorities first');
      for (const { count, job } of pipelines) {
        const pass = encoder.beginComputePass({
          label: 'Ray priority reduction',
        });
        pass.setPipeline(job.pipeline);
        job.bindGroups.forEach((group, i) => pass.setBindGroup(i, group));
        const groups = Math.ceil(count / 64);
        const maximum = gpu.device.limits.maxComputeWorkgroupsPerDimension;
        pass.dispatchWorkgroups(
          Math.min(groups, maximum),
          Math.ceil(groups / maximum)
        );
        pass.end();
      }
    },
    // A zero count hides stale RGB and geometry. The first contribution
    // overwrites the complete geometry before any consumer can read it.
    clearFresh(encoder: GPUCommandEncoder, tracing: boolean) {
      const end = tracing ? layout.geometryWord : layout.colorWord;
      encoder.clearBuffer(
        buffer,
        layout.outputWord * 4,
        (end - layout.outputWord) * 4
      );
    },
    reset(encoder: GPUCommandEncoder) {
      encoder.clearBuffer(buffer, 0, layout.weightsWord * 4);
      encoder.clearBuffer(
        buffer,
        (layout.weightsWord + layout.descriptorWords) * 4
      );
    },
    dispose() {
      buffer.destroy();
      pipelines.length = 0;
      bindingVariants.clear();
    },
  };
}
