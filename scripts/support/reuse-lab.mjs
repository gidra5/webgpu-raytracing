import { readFileSync } from 'node:fs';
const wgsl = readFileSync(new URL('./reuse-lab.wgsl', import.meta.url), 'utf8');
const study = process.env.FALLBACK_LAB === '1';
const small = process.env.RASTER_WIDTHS === '512';
const cap = (small ? 2 : 12) * 1024 * 1024;
const words =
  128 + cap * (study ? 6 : 4) + (small ? 512 * 384 : 1920 * 1080) / 16;
const entries = [
  ...(study ? ['Direct', 'Masked', 'Group', 'Cost', 'Stats'] : []),
  'Setup',
  'Oracle',
  'Build',
  'Filter',
  'Trace',
  'Check',
  'Save',
  'Clearance',
  'Finish',
].map((k) => 'vr' + k);
// Guard, inherited pose, new pose and optional depth-changing occluder.
// The panel is injected into query traversal only. It never enters admissions.
function path() {
  const steps = [];
  const add = (kind, dx, angle, modes, panel = [0, 0, 0, 0], radius = 0.003) =>
    steps.push({ kind, dx, angle, modes, panel, radius });
  add('prime', 0, 0, [0]);
  if (study) {
    for (let i = 1; i <= 5; i++) add('translate', i * 0.002, 0, [0, 3, 4]);
    for (let i = 1; i <= 3; i++)
      add('combined', 0.01 + i * 0.025, -i * 0.005, [0, 4]);
    return steps;
  }
  for (let i = 0; i < 4; i++) add('still', 0, 0, [0]);
  for (const zoom of [1.2, 1.5, 1.1, 1]) {
    add('zoom', 0, 0, [0]);
    steps.at(-1).zoom = zoom;
  }
  for (let i = 1; i <= 5; i++) add('rotate', 0, 0.005 * i, [0, 1, 2, 11, 5]);
  for (let i = 1; i <= 4; i++)
    add('translate', 0.002 * i, 0.025, [0, 3, 4, 5, 9, 10]);
  for (let i = 1; i <= 4; i++)
    add(
      'combined',
      0.008 + 0.025 * i,
      0.025 - 0.005 * i,
      [0, 3, 4, 5, 9, 10],
      [0, 0, 0, 0],
      0.03
    );
  add('reset', 0, 0, [0], [0, 0, 0, 0], 0.03);
  const z = small ? 5 : 12;
  for (let i = 0; i < 4; i++)
    add(
      'behind',
      0,
      0,
      [6, 7, 8, 9],
      [(-0.18 + i * 0.12) * z, 0.18 * z, 0.16 * z, z]
    );
  for (let i = 0; i < 4; i++)
    add('object', 0, 0, [6, 7, 8, 9], [-0.15 + i * 0.09, 0.05, 0.1, 0.6]);
  for (let i = 0; i < 4; i++)
    add(
      'deform',
      0,
      0,
      [6, 7, 8, 9],
      [0.12, 0.025 + i * 0.035, 0.15 - i * 0.02, 0.6]
    );
  add('alphaOff', 0, 0, [6, 7, 8, 9]);
  add('alphaOn', 0, 0, [6, 7, 8, 9], [0, 0.16, 0.12, 0.6]);
  add('litOnly', 0, 0, [0], [0, 0.16, 0.12, 0.6]);
  for (const clip of [1, 0, 1, 0]) {
    add('clip', 0, 0, [2, 9], [0, 0.16, 0.12, 0.6]);
    steps.at(-1).clip = clip;
  }
  for (let i = 1; i <= 3; i++)
    add('both', 0.002 * i, 0.003 * i, [5, 7, 9], [i * 0.05, 0.1, 0.12, 0.6]);
  return steps;
}
const steps = path();
function sub(code, key, body) {
  if (!code.includes(key)) throw Error('Missing reuse hook ' + key);
  return code.replace(key, () => body);
}
function shader(source, root, camera, tol) {
  const begin = source.indexOf('fn visibleSampleLayerGeometry(');
  const end = source.indexOf('struct ReprojectionAnchor', begin);
  if (begin < 0 || end < 0 || camera.circleOfConfusion > 0)
    throw Error('Expected pinhole visibility');
  const oracle = source
    .slice(begin, end)
    .replace('fn visibleSampleLayerGeometry(', 'fn vrVisible(')
    .replaceAll('primaryScene(ray, interval)', 'vrScene(ray, interval)')
    .replace('primaryCameraInterval(ray)', 'vrInterval(ray)');
  if (!oracle.includes('vrScene('))
    throw Error('Missing oracle intersection hook');
  return (
    source +
    '\nconst VR_ROOT=' +
    root +
    'u; const VR_NEAR=f32(' +
    camera.near +
    '); const VR_FAR=f32(' +
    camera.far +
    '); const VR_TOL=f32(' +
    tol +
    ');\n' +
    oracle
  );
}
// Only the untimed cost kernel increments these private counters.
function costProbe(source) {
  const marker = 'while top>0u {';
  const begin = source.indexOf('fn traceObject('),
    end = source.indexOf('fn rayIntersectBVH(', begin);
  const traversal = source.slice(begin, end);
  if (begin < 0 || end < 0 || traversal.split(marker).length !== 3)
    throw Error('Missing BVH cost hooks');
  return (
    source.slice(0, begin) +
    traversal
      .replaceAll(marker, marker + 'vrNodes++;')
      .replace(
        'let faceIdx=model.faces.offset',
        'vrTriangles++;let faceIdx=model.faces.offset'
      )
      .replace('if !validRay(ray)', 'vrQueries++;if !validRay(ray)') +
    source.slice(end)
  );
}
export default {
  name: 'visibility-replay',
  enforce: 'pre',
  transform(code, id) {
    if (id.endsWith('/src/shaders/secondaryCache.ts')) {
      // Replay must start from every in-view handle, including reusable ones.
      return sub(code, 'if coverageReuse(point,sample,p){continue;}', '');
    }
    if (id.endsWith('/src/secondaryCache.ts')) {
      code = sub(
        code,
        'const inputWords = offerWord + offerSlots;',
        'const inputWords = offerWord + offerSlots + ' + words + ';'
      );
      return sub(
        code,
        'const args = { buffer: r.input, offset: r.offerCountWord * 4 };',
        `
     const args = { buffer: r.input, offset: r.offerCountWord * 4 };
     if((globalThis as any).vrReplay)(globalThis as any).vrReplay.ctx=r;`
      );
    }
    if (id.endsWith('/src/render.ts')) {
      const extra =
        'const VR_WORDS=' +
        words +
        'u;const VR_CAP=' +
        cap +
        'u;const VR_RADIUS=' +
        (small ? '.012' : '.004') +
        ';\n' +
        (study
          ? wgsl.replace(
              'vrPut(VR_LIST+j,i);',
              'vrPut(VR_LIST+j,i);vrPut(VR_DIRECT+j,point);vrPut(VR_OUTPUT+i,31u);'
            ) +
            readFileSync(new URL('./fallback.wgsl', import.meta.url), 'utf8')
          : wgsl);
      code = sub(
        code,
        "if (entry === 'cacheFillGradientGaps') {",
        `
     ${study ? `if(entry==='vrCost')return (${costProbe.toString()})((${shader.toString()})(rescueShader('rescueTraceCoverage')(x),sceneGPU.tlasOffset,store.camera,store.reprojection.pointAccuracy)+${JSON.stringify(extra)});` : ''}
     if(entry.startsWith('vr'))return (${shader.toString()})(rescueShader('rescueTraceCoverage')(x),sceneGPU.tlasOffset,store.camera,store.reprojection.pointAccuracy)+${JSON.stringify(extra)};
     if (entry === 'cacheFillGradientGaps') {`
      );
      code = sub(
        code,
        'const entries = secondaryCache.entryPoints();',
        `const entries=[...secondaryCache.entryPoints(),...${JSON.stringify(entries)}];`
      );
      return sub(
        code,
        'if (scheduled) secondaryCache.prepareDisplay(encoder, dispatchRescue);',
        `
    secondaryCache.prepareDisplay(encoder, dispatchRescue);
    const lab=(globalThis as any).vrReplay;
    if(lab){
      const {ctx,modes,panel,prior,f,radius}=lab;
      const b=ctx.input,off=b.size-${4 * words};
      const list={buffer:b,offset:ctx.offerCountWord*4};
      const read=device.createBuffer({size:16+${study ? 100 : 64}*modes.length,usage:GPUBufferUsage.MAP_READ|GPUBufferUsage.COPY_DST});
      const params=device.createBuffer({size:64+4*modes.length,usage:GPUBufferUsage.COPY_SRC,mappedAtCreation:true});
      const data=params.getMappedRange(),u=new Uint32Array(data),v=new Float32Array(data);
      u[0]=f;v[2]=radius;u[3]=Number(panel.some((n,i)=>n!==prior[i]));
      v[12]=lab.zoom??1;v[13]=lab.clip??0;v[14]=lab.prevClip;u[15]=Number(!lab.dx&&!lab.angle);v.set(panel,4);v.set(prior,8);u.set(modes,16);params.unmap();
      Object.assign(lab,{read,params});
      if(!f)encoder.clearBuffer(b,off,${words * 4});
      encoder.copyBufferToBuffer(params,0,b,off+16,48);
      encoder.copyBufferToBuffer(params,48,b,off+52*4,16);
      dispatchRescue('vrSetup',encoder,1);
      dispatchRescue('vrOracle',encoder,list);
      encoder.copyBufferToBuffer(b,list.offset+12,read,0,4);
      encoder.copyBufferToBuffer(b,off+57*4,read,4,4);
      if(modes.includes(4)||modes.includes(5))
        dispatchRescue('vrBuild',encoder,Math.ceil(ctx.width*ctx.height/1024));
      await submitIntermediate(false);
      ${study ? "dispatchRescue('vrCost',encoder,list);" : ''}
      for(const [j,m] of modes.entries()){
        encoder.copyBufferToBuffer(params,64+j*4,b,off+20,4);
        encoder.clearBuffer(b,off,16);
        dispatchRescue('vrFilter',encoder,list,'filter'+m);
        dispatchRescue('vrTrace',encoder,{buffer:b,offset:off},'fallback'+m);
        ${
          study
            ? `
        const verify=(label:string)=>{
          encoder.clearBuffer(b,off+256,60);
          dispatchRescue('vrCheck',encoder,list,label+m);
          encoder.copyBufferToBuffer(b,off+73*4,read,16+64*modes.length+(j*3+Number(label.slice(-1)))*4,4);
        };
        verify('test0');
        encoder.clearBuffer(b,off+80*4,24);
        dispatchRescue('vrStats',encoder,list,'stats'+m);
        encoder.copyBufferToBuffer(b,off+80*4,read,16+76*modes.length+j*24,24);
        dispatchRescue('vrDirect',encoder,{buffer:b,offset:off},'direct'+m);
        verify('test1');
        dispatchRescue('vrMasked',encoder,list,'masked'+m);
        verify('test2');
        await submitIntermediate(false);
        encoder.clearBuffer(b,off,16);
        dispatchRescue('vrGroup',encoder,list,'pack'+m);
        dispatchRescue('vrDirect',encoder,{buffer:b,offset:off},'group'+m);
        `
            : ''
        }
        encoder.clearBuffer(b,off+256,60);
        dispatchRescue('vrCheck',encoder,list,'check'+m);
        encoder.copyBufferToBuffer(b,off+12,read,16+j*64,4);
        encoder.copyBufferToBuffer(b,off+256,read,20+j*64,60);
        if(j%2===1)await submitIntermediate(false);
      }
      dispatchRescue('vrSave',encoder,list);
      if(lab.buildClearance)dispatchRescue('vrClearance',encoder,list);
      dispatchRescue('vrFinish',encoder,1);
    }`
      );
    }
    if (id.endsWith('/scripts/support/stack-frames.ts')) {
      code = sub(
        code,
        'const frameCount = cycle ? 32 : count + 8;',
        `const plan=${JSON.stringify(steps)};const frameCount=plan.length;`
      );
      const a = code.indexOf('const moving = (f & 8) !== 0;'),
        z = code.indexOf('global.noAdmissions =', a);
      if (a < 0 || z < 0) throw Error('Missing camera path');
      code =
        code.slice(0, a) +
        `
     const step=plan[f],prev=plan[Math.max(f-1,0)],next=plan[f+1];
     const moving=prev.dx!==step.dx||prev.angle!==step.angle;
     if(moving)move(step.dx,step.angle);
     const lab:any={...step,f,prevClip:prev.clip??0,prior:prev.panel,modes:f%2?[...step.modes].reverse():step.modes,
       buildClearance:!!next&&(next.modes.includes(3)||next.modes.includes(5)),
       radius:next?.radius??step.radius};
     (globalThis as any).vrReplay=lab;
   ` +
        code.slice(z);
      return sub(
        code,
        'frames.push({\n                      ...info,',
        `
     delete (globalThis as any).vrReplay;
     const {read,params,modes,kind}=lab;
     if(!read)throw Error('No compact coverage dispatch');
     await read.mapAsync(GPUMapMode.READ);
     const data=new Uint32Array(read.getMappedRange());
     if(data.slice(4+16*modes.length,4+19*modes.length).some(Boolean))throw Error('Fallback mismatch');
     const n=data[0],stats:any={};if(data[1]||!n)throw Error('Invalid replay count or handle');
     for(const [j,m] of modes.entries()){
       const [fallback,...h]=data.slice(4+j*16,20+j*16);
       if(fallback+h[14]+h.slice(0,9).reduce((x,y)=>x+y,0)!==n)throw Error('Incomplete replay');
       stats[m]={outside:h[14],fallback,reused:h.slice(0,9),errors:h[9],fn:h[10],fp:h[11],traceErrors:h[12],oracleErrors:h[13]};
     }
     if(data.length>4+16*modes.length)for(const [j,m] of modes.entries()){
       const [casts,nodes,triangles,waveMax,fullMax,invalid]=data.slice(4+19*modes.length+j*6);
       if(invalid)throw Error('Cost counter overflow or mismatch '+invalid);
       Object.assign(stats[m],{casts,nodes,triangles,waveMax,fullMax});
     }
     read.unmap();read.destroy();params.destroy();
     await progress({phase:'reuse',kind,f,n,summary:modes.map(m=>[m,stats[m].errors,stats[m].oracleErrors])});
     frames.push({kind,n,stats,
                      ...info,`
      );
    }
  },
};
