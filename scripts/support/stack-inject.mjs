// Vite transform used only by the isolated replay page. Keep production
// shaders, allocation flags and scheduling untouched.
export function injectMigration(code, id) {
  // Loss telemetry is confined to paired runs. Record the furthest stage
  // reached by each old point, over all retries and alternate projections.
  const auditLoss =
    process.env.STACK_TIMING !== '1' && process.env.STACK_PAIRED !== '0';
  if (auditLoss && id.endsWith('/src/shaders/secondaryCache.ts')) {
    const start = code.indexOf('fn cacheChooseOwner(source:u32)');
    const end = code.indexOf('fn rescueSelectOne(', start);
    if (start < 0 || end < 0) throw Error('Missing owner search');
    const body = code
      .slice(start, end)
      .replace('let pressure=', 'var reason=1u;let pressure=')
      .replace(
        'if home!=CACHE_NONE{return home;}',
        'if home!=CACHE_NONE{recordOfferStage(source,8u);return home;}'
      )
      .replace(
        'depth);if !${r.nativeLayout',
        'depth);if cacheDepthInterval(cell).z!=0.{reason|=2u;}if !${r.nativeLayout'
      )
      .replace('let admission=', 'reason|=4u;let admission=')
      .replace(
        'if plane==0u&&best!=CACHE_NONE&&bestVacancy{return best;}',
        'if plane==0u&&best!=CACHE_NONE&&bestVacancy{recordOfferStage(source,8u);return best;}'
      )
      .replace(
        /\n    return best;/,
        '\n    recordOfferStage(source,select(reason,8u,best!=CACHE_NONE));return best;'
      );
    if (!body.includes('reason|=2u;') || !body.includes('select(reason'))
      throw Error('Missing offer instrumentation');
    return (
      code.slice(0, start) +
      `
    fn recordOfferStage(source:u32,flag:u32){
      if source>=CACHE_SOURCE_COUNT{return;}
      let point=cacheMetadata(source,false)-1u;let word=point>>3u;
      if word<REASON_WORDS{atomicOr(&rescueInput.transient[arrayLength(&rescueInput.transient)-REASON_WORDS+word],flag<<((point&7u)*4u));}
    }
    ` +
      body +
      code.slice(end)
    );
  }
  if (id.endsWith('/src/geometryRaster.ts'))
    return code.replace(
      'const ctx: Context = {',
      'const ctx: Context = {configs,'
    );
  if (id.endsWith('/src/secondaryCache.ts')) {
    let next = code.replace(
      'giBuffer: () => giResources()?.buffer,',
      'benchState: () => ({r:resources()!,bank:bank()}), giBuffer: () => giResources()?.buffer,'
    );
    if (next === code) throw Error('Missing secondary cache hook');
    if (auditLoss) {
      next = next
        .replace(
          'const inputWords = offerWord + offerSlots;',
          `
      const auditWords=Math.max(0,Math.min(Math.ceil(sourceSlots/8),Math.floor(device.limits.maxStorageBufferBindingSize/16)*4-offerWord-offerSlots));
      const inputWords=offerWord+offerSlots+auditWords;`
        )
        .replace('        transientWord,', '        auditWords,transientWord,')
        .replace(
          'fn rescueOwnerIndex(i:u32)',
          'const REASON_WORDS=${r.auditWords}u;fn rescueOwnerIndex(i:u32)'
        );
      if (!next.includes('auditWords,transientWord'))
        throw Error('Missing loss buffer');
    }
    return next;
  }
  if (!id.endsWith('/src/render.ts')) return;
  const end = code.match(/secondaryCache\.begin\([^;]*\);/)?.[0];
  if (!end) throw Error('Missing migration call');
  const at = code.indexOf(end);
  const start = code.indexOf(
    'if (',
    code.indexOf(
      'primaryGeometryChanged || otherGeometryChanged || retryGeometry;'
    )
  );
  if (at < 0 || start < 0 || start >= at)
    throw Error('Missing migration boundary');
  const body = code.slice(start, at + end.length);
  return (
    code.slice(0, start) +
    `
 const migrate=()=>{${body}}
 const audit=(globalThis as any).migrationAudit
 if(audit&&geometryChanged&&scheduled&&secondaryEnabled()){
   await submitIntermediate()
   await audit({gpu, ...secondaryCache.benchState(), pool:pointPool()!,primary:sparsePrimary()!.buffers(),index:submittedIndex,
     present:async()=>{
       secondaryCache.end(encoder,dispatchRescue,true);
       await submitIntermediate();
       return submittedHistory.imageTexture;
     },
     migrate:async(classify=true)=>{migrate(); if(classify)secondaryCache.prepareDisplay(encoder,dispatchRescue);await submitIntermediate()}
   })
 }else migrate()
 ${code.slice(at + end.length)}`
  )
    .replace(
      'const allowance = rayAllowance();',
      'const allowance = (globalThis as any).noAdmissions ? 0 : rayAllowance();'
    )
    .replace(
      'if (secondaryEnabled()) secondaryCache.finish();',
      `if (secondaryEnabled()) {
 secondaryCache.finish();
 const census=(globalThis as any).cacheCensus;
 if(census&&scheduled)await census({gpu,...secondaryCache.benchState(),pool:pointPool()!,primary:sparsePrimary()!.buffers(),index:submittedIndex});
 }`
    );
}

// The raw geometry comparator can independently pack the slices, even
// when the application's cache is disabled, or stream visibility payloads.
export function injectAtlas(code, id) {
  if (id.endsWith('/src/geometryMaps.ts'))
    return code
      .replace(
        'primaryGrid?.slices ?? layers',
        '(globalThis as any).compactSlices?.([{width,height}],width,height) ?? primaryGrid?.slices ?? layers'
      )
      .replace(
        'auxGrid?.slices ?? layers',
        '(globalThis as any).compactSlices?.(auxAtlas.rects,auxAtlas.width,auxAtlas.height) ?? auxGrid?.slices ?? layers'
      )
      .replace(
        /(localTexture\(\s*width,\s*height,\s*)layers/,
        '$1((globalThis as any).streamVisibility?1:mainCount)'
      )
      .replace(
        /(localTexture\(\s*auxAtlas.width,\s*auxAtlas.height,\s*)layers/,
        '$1((globalThis as any).streamVisibility?1:auxCount)'
      );
  if (id.endsWith('/src/additionalViewMaps.ts'))
    return code
      .replace(
        'grid?.slices ?? layers',
        '(globalThis as any).compactSlices?.(work.projections,atlas.width,atlas.height) ?? grid?.slices ?? layers'
      )
      .replace(
        'layers * 4]',
        '((globalThis as any).streamVisibility?1:sliceCount)*4]'
      );
}
