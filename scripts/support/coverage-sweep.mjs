import { readFileSync } from 'node:fs';
const integrated = process.env.COVERAGE_REUSE === '1';
function controlShader(source, entry) {
  // Exact compacted baseline. Do not update the point marks consumed by
  // production. Both paths use the very same retained points and materials.
  const pack = entry === 'covControlPack';
  const original = pack ? 'rescueCompactCoverage' : 'rescueTraceCoverage';
  const result = source
    .replace('fn ' + original + '(', 'fn ' + entry + '(')
    .replace('if coverageReuse(point,sample,p){continue;}', '')
    .replace('coverageRememberTrace(point);', '')
    .replaceAll(
      'pointPoolInvalidateClassification(point-1u);continue;',
      'continue;'
    )
    .replace(
      'if (frame.padding&2u)!=0u&&pointPoolReconstructed(point-1u){continue;}',
      ''
    );
  if (
    !result.includes('fn ' + entry + '(') ||
    result.includes('if coverageReuse(point,sample,p)')
  )
    throw Error('Missing control hook');
  return result;
}
const checks = readFileSync(
  new URL('./coverage-checks.wgsl', import.meta.url),
  'utf8'
);
const capacity = 12 * 1024 * 1024,
  bins = 81 * 64,
  extra = capacity * 3 + 5 + bins;
const local = (mode, verify) =>
  'select(9u,0u,covLocal(sample,p,' + mode + 'u,' + verify + 'u))';
const center = (mode) => 'select(9u,0u,covCenter(sample,p,' + mode + 'u))';
const rank = (neighbors, prefilter) =>
  'covEstimateRank(sample,p,' + neighbors + ',' + prefilter + ')';
const modes =
  process.env.COVERAGE_PRODUCTION === '1'
    ? { Production: '' }
    : process.env.COVERAGE_GUARDS === '1'
      ? {
          QueueAll: '9u',
          QueueId: center(0),
          QueueCross: local(0, 1),
          QueueVote: local(1, 2),
          QueuePlane: local(3, 2),
          QueueCenter: local(5, 2),
          QueueWide: local(4, 2),
          QueueLookup: 'covFindLayer(sample,p)',
          QueueNoPlane: rank(true, false),
          QueueRank: rank(true, true),
        }
      : {
          Id: center(0),
          Coplanar: center(1),
          Across: center(2),
          Neighbors: center(3),
          Cross: local(0, 0),
          Vote: local(1, 0),
          Object: local(2, 0),
          Plane: local(3, 0),
          Target: local(1, 1),
          Block: local(1, 2),
          Prefilter: local(1, 3),
          CheckedNeighbors: local(6, 2),
          CenterBlock: local(5, 2),
          Lookup: 'covFindLayer(sample,p)',
          Rank: rank(false, false),
          Rank9: rank(true, false),
          Rank9Plane: rank(true, true),
          Hybrid: local(4, 2),
          HybridPlane: local(4, 3),
          HybridRank: rank(true, true),
          Queue: local(4, 2),
          QueueRank: rank(true, true),
          Reuse: '9u',
        };
const names = Object.keys(modes);
const helpers = `
 const COV_CAP=${capacity}u;
 fn covBase()->u32{return arrayLength(&rescueInput.transient)-${extra}u;}
 fn covRead(i:u32)->u32{return atomicLoad(&rescueInput.transient[covBase()+i]);}
 fn covWrite(i:u32,v:u32){atomicStore(&rescueInput.transient[covBase()+i],v);}
 fn covOutput(m:u32)->u32{return min(8u,rescueValue(4u+m)/(viewport.x*viewport.y));}
 fn covEnqueue(slot:u32){
  let baseIndex=covBase();
  let k=atomicAdd(&rescueInput.transient[baseIndex+3u],1u);
  if k>=COV_CAP{return;}
  covWrite(4u+k,slot);
  if (k%16384u)==0u{
    covWrite(0u,256u);covWrite(2u,1u);
    atomicAdd(&rescueInput.transient[baseIndex+1u],1u);
  }
 }
`;
function coverageProbe(entry, source, modes, checks, helpers) {
  const name = entry.slice(3);
  const key = 'let visible=visibleSampleLayer(sample,CACHE_NONE);';
  if (!source.includes(key)) throw Error('Expected Emerald diffuse coverage');
  let body = '';
  if (name === 'Trace') {
    return (
      source +
      helpers +
      `
   @compute @workgroup_size(64) fn covTrace(@builtin(global_invocation_id) id:vec3u){
    let k=rescueInvocation(id);if k>=covRead(3u)||k>=COV_CAP{return;}
    let slot=covRead(4u+k);cacheBindPoint(slot,true);rescueClassifyOne(slot);
   }`
    );
  }
  if (name === 'Save' || name === 'Check') {
    source = source.replace('rescueSetValue(4u+metadata,CACHE_NONE);', '');
    body =
      name === 'Save'
        ? 'if metadata==0u||metadata>COV_CAP{covWrite(4u+3u*COV_CAP,1u);return;}covWrite(3u+COV_CAP+metadata,covOutput(metadata));'
        : `let bucket=(metadata&63u)*81u+covRead(3u+COV_CAP+metadata)*9u+covOutput(metadata);
    atomicAdd(&rescueInput.transient[covBase()+5u+3u*COV_CAP+bucket],1u);`;
    source =
      source.slice(0, source.indexOf(key)) +
      body +
      '\n }\n' +
      source.slice(source.indexOf('fn rescueClassifyOne('));
  } else {
    if (name === 'Restore') body = 'let visible=covRead(3u+COV_CAP+metadata);';
    else if (name === 'Reuse') {
      body = `let at=3u+2u*COV_CAP+metadata;
    let prev=covRead(at);
    var visible=prev&15u;
    if frame.motion!=0u||rescueConfig.pad.x!=0u||rescueConfig.pad.z!=0u||sample.birth>=frame.counter||frame.counter==0u||(prev>>4u)!=frame.counter{
     visible=visibleSampleLayer(sample,CACHE_NONE);
    }
    covWrite(at,((frame.counter+1u)<<4u)|min(visible,8u));`;
    } else {
      body = 'var visible=' + modes[name] + ';';
      if (name.startsWith('Queue'))
        body += 'if visible==9u{covEnqueue(slot);return;}';
      if (name.startsWith('Hybrid'))
        body +=
          'if visible==9u{visible=visibleSampleLayer(sample,CACHE_NONE);}';
    }
    source = source.replace(key, body);
  }
  return source
    .replace(
      'fn rescueClassifySample(',
      helpers + checks + ' fn rescueClassifySample('
    )
    .replace('fn rescueClassifyCoverage(', 'fn ' + entry + '(');
}
function sub(code, from, to) {
  if (!code.includes(from)) throw Error('Missing coverage hook ' + from);
  return code.replace(from, () => to);
}
function imageProbe(code, id) {
  const variants = names.filter(
    (n) =>
      n !== 'Reuse' &&
      (!n.startsWith('Queue') || process.env.COVERAGE_GUARDS === '1')
  );
  if (id.endsWith('/src/render.ts')) {
    const needle =
      'if (secondaryEnabled())\n      secondaryCache.end(encoder, dispatchRescue, scheduled);';
    return sub(
      code,
      needle,
      `
    const compare=(globalThis as any).coverageImage;
    if(compare){
      const ctx=(globalThis as any).coverageSweep.ctx;
      dispatchRescue('covSave',encoder,Math.ceil(ctx.countCells/64));
      await compare.measure(async(name:string)=>{
        const queued=name.startsWith('Queue');
        const offset=ctx.input.size-${4 * extra};
        if(queued)encoder.clearBuffer(ctx.input,offset,16);
        if(name==='Production')secondaryCache.prepareDisplay(encoder,dispatchRescue,true);
        else if(name!=='Original')secondaryCache.prepareDisplay(encoder,(_,e,g)=>dispatchRescue('cov'+name,e,g));
        if(queued)dispatchRescue('covTrace',encoder,{buffer:ctx.input,offset},'imageFallback');
        secondaryCache.end(encoder,dispatchRescue,true);
        dispatchRayExtra(encoder,'rayComposeFresh',runtime.view[0]*runtime.view[1]);
        await submitIntermediate();
        return submittedHistory.imageTexture;
      });
      secondaryCache.prepareDisplay(encoder,(_,e,g)=>dispatchRescue('covRestore',e,g));
    }
    ${needle}`
    );
  }
  if (id.endsWith('/scripts/support/stack-frames.ts')) {
    const needle =
      'if (opts.timing){ (globalThis as any).coverageSweep={f};profiler.begin();}';
    code = sub(
      code,
      needle,
      `
    const hdr:any={};
    if([7,12,23,28].includes(f)){
      (globalThis as any).coverageImage={f,measure:async(present:any)=>{
        const get=(name:string)=>pairedImage({gpu,r:{width,height},present:()=>present(name)} as any);
        const ref=await get('Original');
        if(f===12)await capture('original',width,height,ref,undefined,state.store.exposure);
        for(const n of ['Restore',...${JSON.stringify(variants)}]){
          const sample=await get(n);
          hdr[n]=compareHDR(ref,sample,width);
          if(f===12&&['Id','Across','CheckedNeighbors','Rank9Plane','HybridRank','Hybrid','QueueVote','QueueCross','QueueNoPlane','QueueWide'].includes(n)){
            await capture(n,width,height,sample,undefined,state.store.exposure);
            await capture(n+'-error',width,height,sample,ref,state.store.exposure);
          }
        }
        await progress({phase:'hdr',f,moving,hdr});
      }};
    }
    ${needle}`
    );
    return sub(
      code,
      'frames.push({matrices,queues,',
      `
    delete (globalThis as any).coverageImage;
    frames.push({hdr,matrices,queues,`
    );
  }
}

export default {
  name: 'coverage-sweep',
  enforce: 'pre',
  transform(code, id) {
    // Uninstrumented frame control. Both the pipeline list and the dispatch
    // select the original shader without allocating any comparison buffers.
    if (process.env.COVERAGE_INLINE === '1') {
      if (id.endsWith('/src/secondaryCache.ts')) {
        const call = 'usesCompactedCoverage(state.store, r)';
        if (code.split(call).length !== 3)
          throw Error('Missing compact coverage routing');
        return code.replaceAll(call, 'false');
      }
      return;
    }
    if (id.endsWith('/src/render.ts')) {
      const start = "if (entry === 'cacheFillGradientGaps') {";
      code = sub(
        code,
        start,
        `if(entry.startsWith('covControl'))return (${controlShader.toString()})(rescueShader('rescueTraceCoverage')(x),entry);
    if(entry.startsWith('cov')){
     return (${coverageProbe.toString()})(entry,rescueShader('rescueClassifyCoverage')(x),${JSON.stringify(modes)},${JSON.stringify(checks)},${JSON.stringify(helpers)});
   }
   ${start}`
      );
      code = sub(
        code,
        'const entries = secondaryCache.entryPoints();',
        `const entries=[...secondaryCache.entryPoints(),'rescueClassifyCoverage',${integrated ? "'covControlPack','covControlTrace'," : ''}...${JSON.stringify([...names.filter((n) => n !== 'Production'), 'Trace', 'Save', 'Check', 'Restore'].map((n) => 'cov' + n))}];`
      );
      return imageProbe(
        sub(
          code,
          'if (scheduled) secondaryCache.prepareDisplay(encoder, dispatchRescue);',
          `
     const sweep=(globalThis as any).coverageSweep;
     if(sweep&&${integrated})secondaryCache.prepareDisplay(encoder,(entry,e,g)=>dispatchRescue(entry==='rescueCompactCoverage'?'covControlPack':'covControlTrace',e,g),true);
     else secondaryCache.prepareDisplay(encoder, dispatchRescue);
     if(sweep){
       const ctx=sweep.ctx;
       const groups=Math.ceil(ctx.countCells/64);
       const offset=ctx.input.size-${4 * extra};
       const histOffset=ctx.input.size-${4 * bins};
       const bytes=${4 * bins + 4};
       const order=${JSON.stringify(names)};
       if(sweep.f%2)order.reverse();
       const read=device.createBuffer({size:bytes*order.length+4,usage:GPUBufferUsage.MAP_READ|GPUBufferUsage.COPY_DST});
       Object.assign(sweep,{order,read,bytes});
       encoder.clearBuffer(ctx.input,histOffset-4,4);
       dispatchRescue('covSave',encoder,groups);
       encoder.copyBufferToBuffer(ctx.input,histOffset-4,read,bytes*order.length,4);
       let heavy=1;
       for(const [index,n] of order.entries()){
         const queued=n.startsWith('Queue');
         if(queued)encoder.clearBuffer(ctx.input,offset,16);
         if(n==='Production')secondaryCache.prepareDisplay(encoder,dispatchRescue,true);
         else secondaryCache.prepareDisplay(encoder,(_,e,g)=>dispatchRescue('cov'+n,e,g));
         if(queued)dispatchRescue('covTrace',encoder,{buffer:ctx.input,offset},'trace'+n);
         encoder.clearBuffer(ctx.input,histOffset,bytes-4);
         dispatchRescue('covCheck',encoder,groups);
         encoder.copyBufferToBuffer(ctx.input,histOffset,read,index*bytes,bytes-4);
         if(queued)encoder.copyBufferToBuffer(ctx.input,offset+12,read,(index+1)*bytes-4,4);
         if(n==='Production')encoder.copyBufferToBuffer(ctx.input,ctx.offerCountWord*4+12,read,(index+1)*bytes-4,4);
         if((queued||n.startsWith('Hybrid')||n==='Reuse')&&++heavy===2){await submitIntermediate(false);heavy=0;}
       }
       secondaryCache.prepareDisplay(encoder,(_,e,g)=>dispatchRescue('covRestore',e,g));
     }
   `
        ),
        id
      );
    }
    if (id.endsWith('/src/secondaryCache.ts')) {
      // Force the original single dispatch for the reference and shader probes.
      code = sub(
        code,
        'prepareDisplay(encoder: GPUCommandEncoder, dispatch: Dispatch)',
        'prepareDisplay(encoder: GPUCommandEncoder, dispatch: Dispatch, useProduction = !(globalThis as any).coverageSweep)'
      );
      code = sub(
        code,
        'if (usesCompactedCoverage(state.store, r)) {',
        'if (useProduction && usesCompactedCoverage(state.store, r)) {'
      );
      code = sub(
        code,
        'const inputWords = offerWord + offerSlots;',
        'const inputWords = offerWord + offerSlots + ' + extra + ';'
      );
      const start =
        'const linearPoints = usesLinearPointClassification(state.store, r);';
      return sub(
        code,
        start,
        `${start}
    const sweep=(globalThis as any).coverageSweep;
    if(sweep){if(linearPoints)throw Error('Unexpected linear classifier');sweep.ctx=r;}`
      );
    }
    if (id.endsWith('/scripts/support/stack-frames.ts')) {
      if (process.env.COVERAGE_REUSE === '1') {
        // Eight still frames followed by rotation, zoom, then translation.
        code = sub(
          code,
          'move(0.2 * x, 0.04 * x);',
          'move(f<16?0:0.2*(1-x),0.04*x);'
        );
        code = sub(
          code,
          'const frameCount = cycle ? 32 : count + 8;',
          `
          const baseFov=state.store.camera.fov;
          const frameCount=32;`
        );
        code = sub(
          code,
          'const moving = (f & 8) !== 0;',
          `
          if(f===16||f===20)state.setSettings({camera:{fov:f===16?baseFov*.8:baseFov}});
          const moving = (f & 8) !== 0;`
        );
      }
      code = sub(
        code,
        'if (opts.timing) profiler.begin();',
        'if (opts.timing){ (globalThis as any).coverageSweep={f};profiler.begin();}'
      );
      return imageProbe(
        sub(
          code,
          'frames.push({\n                      ...info,',
          `
    const sweep=(globalThis as any).coverageSweep;
    delete (globalThis as any).coverageSweep;
    const {read,bytes,order}=sweep;
    await read.mapAsync(GPUMapMode.READ);
    const values=new Uint32Array(read.getMappedRange());
    if(values[values.length-1])throw Error('sample identifier overflow');const matrices:any={};const queues:any={};
    for(const [j,name] of order.entries()){
      const a=Array(81).fill(0);
      for(let i=0;i<${bins};i++)a[i%81]+=values[j*bytes/4+i];
      const count=values[(j+1)*bytes/4-1];
      if(count>${capacity})throw Error('Queue overflow');
      if(name.startsWith('Queue')||name==='Production')queues[name]=count;
      matrices[name]=a;
    }
    read.unmap();read.destroy();
    await progress({phase:'coverage',f,moving,queues,queries:matrices[order[0]].reduce((a,b)=>a+b)});
    frames.push({matrices,queues,
                      ...info,`
        ),
        id
      );
    }
  },
};
