import { expect, it } from 'vitest';
import { defaultSettings, SampleRetention } from '../src/store';
import { sparseHistoryLayout, sparseHistoryWGSL } from '../src/sparseHistory';
import secondaryCacheShader from '../src/shaders/secondaryCache';
import { pointPoolWGSL } from '../src/pointPool';
import { pointPoolAccessWGSL } from '../src/pointPoolPaging';
import {
  cacheCellSignatureWGSL,
  cacheCellSignaturesEnabled,
  setCacheCellSignatures,
} from '../src/shaders/cacheCellSignature';

function declaration(source: string, name: string) {
  const first = source.indexOf(`fn ${name}(`);
  if (first < 0) throw Error('Missing production helper ' + name);
  let end = source.indexOf('{', first) + 1,
    depth = 1;
  while (depth && end < source.length) {
    if (source[end] === '{') depth++;
    else if (source[end] === '}') depth--;
    end++;
  }
  return source.slice(first, end).replaceAll(/@builtin\([^)]+\)/g, '');
}
function hash(value: number) {
  let x = value >>> 0;
  x = Math.imul(x ^ (x >>> 16), 0x7feb352d);
  x = Math.imul(x ^ (x >>> 15), 0x846ca68b);
  return (x ^ (x >>> 16)) >>> 0;
}
const triangleBit = (face: number, object: number) =>
  1 << (hash(face ^ hash(object ^ 0x68bc21eb)) & 7);

it('keeps cell signatures conservative across sparse references, collisions and multiple admission batches', async () => {
  const previousEnabled = cacheCellSignaturesEnabled();
  setCacheCellSignatures(true);
  const settings = structuredClone(defaultSettings);
  settings.gi.enabled = true;
  settings.rayBudget.enabled = true;
  settings.gBuffer = {
    layers: 2,
    samples: 1,
    neighborSamples: 1,
    graceSamples: 1,
    policy: SampleRetention.KeepFirst,
  };
  const capacity = 3,
    words = 13,
    poolCapacity = 8,
    primary = sparseHistoryLayout(
      [{ width: 2, height: 1, layers: 2 }],
      capacity,
      words,
      true
    ),
    auxiliary = sparseHistoryLayout(
      [{ width: 1, height: 1, layers: 3 }],
      capacity,
      words,
      true
    ),
    primarySlots = primary.cells * capacity,
    cells = primary.cells + auxiliary.cells;
  const generated = secondaryCacheShader(
    settings,
    {
      primaryLayout: primary,
      sparseLayout: auxiliary,
      slots: auxiliary.cells * capacity,
      sourceSlots: cells * capacity,
      offerPrimary: 0,
      offerSlots: cells * capacity,
      metadataPrimary: poolCapacity,
      metadataAuxiliary: 0,
      metadataSlots: 1 + poolCapacity,
      freshSlots: 0,
      primaryFresh: 0,
      recordWords: words,
      cells: auxiliary.cells,
      primarySlots,
      inverseSlots: primary.cells,
      capacity,
      retentionDiagnostics: false,
      diagnosticCapacity: 0,
      independentOwners: false,
      backwardOnly: false,
      neighborCapacity: 1,
      graceCapacity: 1,
      inlineVisibility: false,
    },
    65535
  );
  const production = [
    'cacheBase',
    'cachePackedCounts',
    'cacheCounts',
    'cacheCount',
    'cacheSetCounts',
    'cacheLinkReference',
    'cacheReference',
    'rescueClassifyCoverage',
  ]
    .map((name) => declaration(generated, name))
    .join('\n');
  expect(production).toContain('cacheSignaturePack');
  expect(production).toContain('&=0xffffffu');
  setCacheCellSignatures(previousEnabled);

  type Identity = { face: number; object: number; bit: number };
  const identities: Identity[] = [];
  let used = 0;
  for (let face = 1; identities.length < 5; face++) {
    const object = 2 + (face % 7),
      bit = triangleBit(face, object);
    if (!(used & bit)) {
      identities.push({ face, object, bit });
      used |= bit;
    }
  }
  const [a, b, c, d, e] = identities;
  let collision: Identity | undefined;
  for (let face = 10000; !collision; face++)
    if (triangleBit(face, 99) === a.bit)
      collision = { face, object: 99, bit: a.bit };
  expect(collision.face).not.toBe(a.face);
  const points = [a, b, collision, c, d, e];
  const pointWords = new Uint32Array(poolCapacity * (words + 1));
  points.forEach((point, i) => {
    const at = i * words;
    pointWords[at + 3] = point.face;
    pointWords[at + 7] = (point.object | (i % 2 << 31)) >>> 0;
    pointWords[at + 8] = i === 3 ? 0 : 1; // C is immature but referenced.
    pointWords[poolCapacity * words + i] = Number(i !== 5); // E is mature but unmarked.
  });
  const lists = [[1, 2], [3], [4, 0], [], [1, 6], [1, 2, 3], []];
  const lowCounts = [0x000101, 1, 0x000101, 0, 0x010001, 0x010101, 0];
  const packedCounts = new Uint32Array(cells * 2);
  for (let i = 0; i < cells; i++) {
    packedCounts[i] = (0x5a000000 | lowCounts[i]) >>> 0;
    packedCounts[cells + i] = (0xa5000000 | lowCounts[i]) >>> 0;
  }
  function history(layout: typeof primary, offset: number, handles: number[]) {
    const deep = layout.cells - layout.dense,
      valueWords = layout.payload - layout.lookup + layout.cells * capacity,
      data = new Uint32Array(layout.lookup + valueWords);
    data[0] = deep;
    data[2] = deep;
    for (let cell = 0; cell < layout.cells; cell++) {
      const handle = cell < layout.dense ? 0 : handles[cell - layout.dense];
      const record =
        cell < layout.dense ? cell : handle ? layout.dense + handle - 1 : -1;
      if (cell >= layout.dense) {
        const index = cell - layout.dense;
        data[layout.directory + index] = handle;
        data[layout.lookup + index] = handle;
      }
      if (record >= 0)
        lists[offset + cell].forEach((point, k) => {
          data[layout.payload + record * capacity + k] = point;
        });
    }
    return { data, valueWords };
  }
  // Deep cells deliberately use permuted handles instead of their logical cell
  // number. The final auxiliary cell has an absent sparse directory entry.
  const mainHistory = history(primary, 0, [2, 1]),
    auxHistory = history(auxiliary, primary.cells, [2, 0]);
  const helperCases = 256 * 3 * 8,
    snapshotWords = cells * 8,
    outputWords = helperCases * 4 + snapshotWords * 4;
  const adapter = await navigator.gpu.requestAdapter();
  expect(adapter).not.toBeNull();
  const device = await adapter!.requestDevice(),
    buffers: GPUBuffer[] = [];
  const storage = (data: Uint32Array) => {
    const buffer = device.createBuffer({
      size: data.byteLength,
      usage:
        GPUBufferUsage.STORAGE |
        GPUBufferUsage.COPY_DST |
        GPUBufferUsage.COPY_SRC,
    });
    buffers.push(buffer);
    device.queue.writeBuffer(buffer, 0, data);
    return buffer;
  };
  const input = storage(packedCounts),
    pool = storage(new Uint32Array([...pointWords, poolCapacity])),
    main = storage(mainHistory.data),
    aux = storage(auxHistory.data);
  const output = storage(new Uint32Array(outputWords));
  const parameters = device.createBuffer({
    size: 16,
    usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
  });
  const readback = device.createBuffer({
    size: outputWords * 4 + packedCounts.byteLength,
    usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
  });
  buffers.push(parameters, readback);
  let scopeOpen = true;
  device.pushErrorScope('validation');
  try {
    const module = device.createShaderModule({
      code: `
      struct Input{cellCounts:array<u32,${cells * 2}>}
      struct Pool{values:array<u32,${pointWords.length}>,capacity:u32}
      ${pointPoolAccessWGSL()}
      ${declaration(pointPoolWGSL(words), 'pointPoolRecordWord')}
      struct Primary{allocation:array<atomic<u32>,${primary.lookup}>,values:array<u32,${mainHistory.valueWords}>}
      struct Auxiliary{allocation:array<atomic<u32>,${auxiliary.lookup}>,values:array<u32,${auxHistory.valueWords}>}
      struct Parameters{stage:u32,pad0:u32,pad1:u32,pad2:u32}
      struct Config{pad:vec4u}
      @group(0) @binding(0) var<storage,read_write> rescueInput:Input;
      @group(0) @binding(1) var<storage,read_write> pointPool:Pool;
      @group(0) @binding(2) var<storage,read_write> currentHistory:Primary;
      @group(0) @binding(3) var<storage,read_write> rescueCurrent:Auxiliary;
      @group(0) @binding(4) var<storage,read_write> output:array<u32,${outputWords}>;
      @group(0) @binding(5) var<uniform> parameters:Parameters;
      const CACHE_NONE=0xffffffffu;const CACHE_PRIMARY_CELLS=${primary.cells}u;const CACHE_AUX_CELLS=${auxiliary.cells}u;
      const SAMPLE_CAPACITY=${capacity}u;
      var<private> rescueConfig:Config;var<private> cacheBoundPoint:u32;var<private> classified:u32;
      // Fixture points already exist. Keep their marks immutable so deliberately
      // aliased identities in different cells cannot create test-only races.
      fn cacheInfo(cell:u32)->vec4u{return vec4u(0u);}
 fn pointPoolMark(point:u32){}
      fn pointPoolAllocate()->u32{return CACHE_NONE;}
      ${sparseHistoryWGSL('primarySparse', primary, 'currentHistory', 'currentHistory', true, true, [true, true])}
      ${sparseHistoryWGSL('auxSparse', auxiliary, 'rescueCurrent', 'rescueCurrent', true, true, [true, true])}
      ${cacheCellSignatureWGSL}
      fn rescueInvocation(id:vec3u)->u32{return id.x;}
      fn cacheBindPoint(source:u32,current:bool){
        var at=CACHE_NONE;if source<${primarySlots}u{at=primarySparseCurrentAddress(source);}else{at=auxSparseCurrentAddress(source-${primarySlots}u);}
        cacheBoundPoint=0u;if at!=CACHE_NONE{cacheBoundPoint=at/${words}u+1u;}
      }
      fn rescueClassifyOne(source:u32){
        if cacheBoundPoint==0u{return;}let point=cacheBoundPoint-1u;
        if pointPool.values[point*${words}u+8u]==0u||pointPool.values[${poolCapacity * words}u+point]==0u{return;}
        classified++;
      }
      ${production}
      fn snapshot(cell:u32){
        let packed=cachePackedCounts(cell);var allowed=0u;
        for(var bit=1u;bit<=128u;bit*=2u){if cacheSignatureAllows(packed,bit){allowed|=bit;}}
        cacheBindPoint(cacheBase(cell),true);
        let at=${helperCases * 4}u+(parameters.stage-1u)*${snapshotWords}u+cell*8u;
        output[at]=packed;output[at+1u]=cacheCountFromPacked(packed);output[at+2u]=allowed;output[at+3u]=classified;
        output[at+4u]=cacheBoundPoint;output[at+5u]=cacheSignaturePack(packed,0xa5u);output[at+6u]=u32(cacheSignatureAllows(packed&0xffffffu,${d.bit}u));output[at+7u]=packed&0xffffffu;
      }
      @compute @workgroup_size(64) fn main(@builtin(global_invocation_id) id:vec3u){
        if parameters.stage==0u{
          if id.x>=${helperCases}u{return;}let signature=id.x/24u;let kind=(id.x/8u)%3u;
          let low=select(select(0u,0x010203u,kind==1u),0xffffffu,kind==2u);let packed=cacheSignaturePack(low,signature);let at=id.x*4u;
          output[at]=packed;output[at+1u]=cacheCountFromPacked(packed);output[at+2u]=u32(cacheSignatureAllows(packed,1u<<(id.x%8u)));output[at+3u]=low;return;
        }
        if id.x>=${cells}u{return;}let cell=id.x;classified=0u;
        if parameters.stage==1u||parameters.stage==4u{rescueClassifyCoverage(id);}
        if parameters.stage==2u{
          if cell==0u{cacheReference(cell,0u,4u);}
          if cell==1u{cacheReference(cell,0u,1u);}
          if cell==5u{cacheReference(cell,1u,5u);}
          // Display classification of newly accepted points does not publish a
          // complete cell signature. Only the full cell pass can make it known.
          cacheBindPoint(cacheBase(cell),true);rescueClassifyOne(cacheBase(cell));
        }
        if parameters.stage==3u{
          if cell==0u{cacheReference(cell,1u,5u);}
          if cell==3u{cacheReference(cell,0u,5u);cacheSetCounts(cell,vec3u(1,0,0));}
          cacheBindPoint(cacheBase(cell),true);rescueClassifyOne(cacheBase(cell));
        }
        snapshot(cell);
      }`,
    });
    const compilation = await module.getCompilationInfo();
    expect(
      compilation.messages
        .filter((message) => message.type === 'error')
        .map((m) => m.message)
    ).toEqual([]);
    const pipeline = await device.createComputePipelineAsync({
      layout: 'auto',
      compute: { module, entryPoint: 'main' },
    });
    const group = device.createBindGroup({
      layout: pipeline.getBindGroupLayout(0),
      entries: [input, pool, main, aux, output, parameters].map(
        (buffer, binding) => ({ binding, resource: { buffer } })
      ),
    });
    for (let stage = 0; stage <= 4; stage++) {
      device.queue.writeBuffer(
        parameters,
        0,
        new Uint32Array([stage, 0, 0, 0])
      );
      const encoder = device.createCommandEncoder(),
        pass = encoder.beginComputePass();
      pass.setPipeline(pipeline);
      pass.setBindGroup(0, group);
      pass.dispatchWorkgroups(Math.ceil((stage ? cells : helperCases) / 64));
      pass.end();
      device.queue.submit([encoder.finish()]);
    }
    const encoder = device.createCommandEncoder();
    encoder.copyBufferToBuffer(output, 0, readback, 0, outputWords * 4);
    encoder.copyBufferToBuffer(
      input,
      0,
      readback,
      outputWords * 4,
      packedCounts.byteLength
    );
    device.queue.submit([encoder.finish()]);
    await readback.mapAsync(GPUMapMode.READ);
    const actual = new Uint32Array(readback.getMappedRange().slice(0));
    readback.unmap();
    for (let i = 0; i < helperCases; i++) {
      const signature = Math.floor(i / 24),
        low = [0, 0x010203, 0xffffff][Math.floor(i / 8) % 3],
        bit = 1 << i % 8;
      expect(Array.from(actual.subarray(i * 4, i * 4 + 4))).toEqual([
        (low | (signature << 24)) >>> 0,
        (low & 255) + ((low >>> 8) & 255) + ((low >>> 16) & 255),
        Number(signature === 0 || !!(signature & bit)),
        low,
      ]);
    }
    const signatures = [
      [a.bit | b.bit, a.bit, c.bit, 0, a.bit | e.bit, a.bit | b.bit, 0],
      [0, 0, c.bit, 0, a.bit | e.bit, 0, 0],
      [0, 0, c.bit, 0, a.bit | e.bit, 0, 0],
      [c.bit | d.bit, a.bit, c.bit, d.bit, a.bit | e.bit, a.bit | d.bit, 0],
    ];
    const firstHandles = [
      [1, 3, 4, 0, 1, 1, 0],
      [4, 1, 4, 0, 1, 1, 0],
      [4, 1, 4, 5, 1, 1, 0],
      [4, 1, 4, 5, 1, 1, 0],
    ];
    for (let stage = 1; stage <= 4; stage++)
      for (let cell = 0; cell < cells; cell++) {
        const at = helperCases * 4 + (stage - 1) * snapshotWords + cell * 8,
          low = stage >= 3 && cell === 3 ? 1 : lowCounts[cell],
          signature = signatures[stage - 1][cell];
        expect(actual[at], `stage ${stage}, cell ${cell}`).toBe(
          (low | (signature << 24)) >>> 0
        );
        expect(actual[at + 1]).toBe(
          (low & 255) + ((low >>> 8) & 255) + ((low >>> 16) & 255)
        );
        expect(actual[at + 2]).toBe(signature || 255);
        expect(actual[at + 4]).toBe(firstHandles[stage - 1][cell]);
        expect(actual[at + 5]).toBe((low | 0xa5000000) >>> 0);
        expect(actual[at + 6]).toBe(1);
        expect(actual[at + 7]).toBe(low);
      }
    // Rejected immature/unmarked observations still contribute their identities.
    expect(actual[helperCases * 4 + 2 * 8 + 3]).toBe(0);
    expect(actual[helperCases * 4 + 4 * 8 + 3]).toBe(1);
    // Signatures are supersets: the absent A query passes collision's one bit.
    expect(actual[helperCases * 4 + 1 * 8 + 2] & a.bit).not.toBe(0);
    expect(actual[helperCases * 4 + 3 * snapshotWords + 2] & a.bit).toBe(0);
    expect(
      Array.from(actual.subarray(outputWords, outputWords + cells))
    ).toEqual(Array.from(packedCounts.subarray(0, cells)));
    const validation = await device.popErrorScope();
    scopeOpen = false;
    expect(validation).toBeNull();
  } finally {
    if (scopeOpen) await device.popErrorScope();
    buffers.forEach((buffer) => buffer.destroy());
    device.destroy();
    setCacheCellSignatures(previousEnabled);
  }
});
