import { linkComputeModule } from './shaderModule';
import type { PointPool } from './pointPool';
import { pointPoolAccessWGSL } from './pointPoolPaging';
import { isPatch, patchLayout, patchCodec } from './gaussian';
import { OPTICAL_PATH_WORDS } from './shaders/opticalPath';
import {
  createMemo,
  createSignal,
  onCleanup,
  untrack,
  type Accessor,
} from 'solid-js';
import type { GPUContext } from './gpu';
import type { MemoryCategory } from './gpuMemory';

export type SparseGrid = {
  width: number;
  height: number;
  layers: number;
  layerScale?: number;
  key?: string;
};

/** Layer sizes are rounded from the base grid, so CPU and shader descriptors
 * agree even for odd resolutions or layers that have reached a single cell. */
export function sparseGridLevels(grid: SparseGrid) {
  let first = 0,
    tile = 0;
  return Array.from({ length: grid.layers }, (_, layer) => {
    const scale = Math.pow(Math.fround(grid.layerScale ?? 1), layer),
      width = Math.max(1, Math.round(Math.fround(grid.width * scale))),
      height = Math.max(1, Math.round(Math.fround(grid.height * scale))),
      result = { width, height, first, tile };
    first += width * height;
    if (layer) tile += Math.ceil(width / 8) * Math.ceil(height / 8);
    return result;
  });
}
export const sparseGridCells = (grid: SparseGrid) =>
  sparseGridLevels(grid).reduce(
    (sum, level) => sum + level.width * level.height,
    0
  );

/** Dense layer zero, tiled deep-layer directory, and a compact payload arena.
 * Directory entries are handles, not sample identities. Empty tiles need no
 * payload. Immutable raw lookups can reject empty tile bits; normal shader
 * readers use the plain directory mirror to keep atomics out of payload reads.
 */
export function sparseHistoryLayout(
  grids: SparseGrid[],
  capacity: number,
  recordWords = 10,
  shared = false
) {
  let cells = 0,
    dense = 0,
    tiles = 0;
  const planes = grids.map((grid) => {
    const levels = sparseGridLevels(grid).map((level) => ({
      ...level,
      first: cells + level.first,
      tile: tiles + level.tile,
    }));
    const count = levels.reduce(
      (sum, level) => sum + level.width * level.height,
      0
    );
    const plane = {
      ...grid,
      first: cells,
      dense,
      tile: tiles,
      levels,
      cells: count,
    };
    cells += count;
    dense += grid.width * grid.height;
    tiles += levels
      .slice(1)
      .reduce(
        (sum, level) =>
          sum + Math.ceil(level.width / 8) * Math.ceil(level.height / 8),
        0
      );
    return plane;
  });
  const extended =
    grids.length > 4 ||
    grids.some(
      (g) =>
        g.height !== grids[0].height ||
        g.layers !== grids[0].layers ||
        (g.layerScale ?? 1) !== 1
    );
  const directory = extended ? 16 + grids.length * 4 : 16,
    masks = directory + cells - dense;
  const lookup = masks + tiles * 2;
  // A runtime-sized storage array requires at least one word after the header.
  const payload = lookup + cells - dense + Number(cells === 0);
  return {
    planes,
    cells,
    dense,
    tiles,
    capacity,
    directory,
    masks,
    lookup,
    payload,
    recordWords,
    shared,
  };
}
export type SparseHistoryLayout = ReturnType<typeof sparseHistoryLayout>;
export function validateSparseHistoryAllocation(
  grids: SparseGrid[],
  capacity: number,
  limits: Pick<
    GPUSupportedLimits,
    'maxBufferSize' | 'maxStorageBufferBindingSize'
  >,
  recordWords = 10,
  shared = false
) {
  const layout = sparseHistoryLayout(grids, capacity, recordWords, shared);
  const limitWords =
    Math.min(limits.maxBufferSize, limits.maxStorageBufferBindingSize) / 4;
  const sampleReserve = Math.min(
    65536,
    Math.max(256, Math.ceil(layout.dense / 8))
  );
  const maxRecords = Math.min(
    layout.cells - layout.dense,
    Math.floor(
      (limitWords -
        layout.payload -
        layout.dense * capacity -
        (shared ? 0 : sampleReserve * recordWords)) /
        capacity
    )
  );
  if (maxRecords < 0)
    throw Error(
      'Sparse cache metadata and layer zero exceed this GPU’s buffer limit. Reduce resolution or sample capacity.'
    );
  const reserve = Math.min(
    maxRecords,
    Math.max(
      1,
      Math.ceil(
        grids.reduce(
          (sum, g) =>
            sum +
            sparseGridLevels(g)
              .slice(1)
              .reduce(
                (n, level, layer) =>
                  n + level.width * level.height * Math.pow(0.5, layer + 1),
                0
              ),
          0
        )
      )
    )
  );
  return {
    layout,
    reserve,
    maxRecords,
    sampleReserve,
    bytes:
      (layout.payload +
        (layout.dense + reserve) * capacity +
        (shared ? 0 : sampleReserve * recordWords)) *
      4,
  };
}
export const SPARSE_HISTORY_MAGIC = 0x53505254;
export const sparseSamplePayload = (
  layout: SparseHistoryLayout,
  cells: number
) => layout.payload + (layout.dense + cells) * layout.capacity;
export function sparseHistoryLayoutFromHeader(words: Uint32Array) {
  if (words[3] !== SPARSE_HISTORY_MAGIC) return undefined;
  if (words[12] === 1 || words[12] === 3) {
    if (words.length < 16 + words[5] * 4)
      throw Error('Sparse history descriptor header is truncated');
    return sparseHistoryLayout(
      Array.from({ length: words[5] }, (_, i) => ({
        width: words[16 + i * 4],
        height: words[17 + i * 4],
        layers: words[18 + i * 4],
        layerScale: words[19 + i * 4]
          ? new Float32Array(
              words.buffer,
              words.byteOffset + (19 + i * 4) * 4,
              1
            )[0]
          : 1,
      })),
      words[4],
      words[13] || 10,
      words[12] === 3
    );
  }
  return sparseHistoryLayout(
    Array.from({ length: words[5] }, (_, i) => ({
      width: words[8 + i],
      height: words[7],
      layers: words[6],
    })),
    words[4],
    words[13] || 10,
    words[12] === 2
  );
}

export function sparseHistoryAddress(
  layout: SparseHistoryLayout,
  words: Uint32Array,
  slot: number
) {
  const cell = Math.floor(slot / layout.capacity);
  const p = layout.planes.find(
    (p) => cell >= p.first && cell < p.first + p.cells
  );
  if (!p) return -1;
  const layer = p.levels.findIndex(
    (level) =>
      cell >= level.first && cell < level.first + level.width * level.height
  );
  const pixel = cell - p.levels[layer].first;
  let record = p.dense + pixel;
  if (layer) {
    const handle =
      words[layout.directory + cell - p.dense - p.width * p.height];
    if (!handle || handle === 0xffffffff) return -1;
    record = layout.dense + handle - 1;
  }
  const point =
    words[layout.payload + record * layout.capacity + (slot % layout.capacity)];
  if (!point) return -1;
  return (
    (layout.shared ? 0 : sparseSamplePayload(layout, words[2])) +
    (point - 1) * layout.recordWords
  );
}

const inspectionPipelines = new WeakMap<GPUDevice, GPUComputePipeline>();
/** Gather a requested bucket on the GPU. Inspecting one pixel must not download
 * its entire sparse arena or add a separate pointer-readback round trip. */
export function gatherSparseSamples(
  gpu: GPUContext,
  encoder: GPUCommandEncoder,
  source: GPUBuffer,
  layout: SparseHistoryLayout,
  first: number,
  count: number,
  destination: GPUBuffer,
  pool?: GPUBuffer | PointPool
) {
  const output = gpu.device.createBuffer({
    label: 'Sparse sample inspection',
    size: count * layout.recordWords * 4,
    usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC,
  });
  const parameters = gpu.device.createBuffer({
    size: 16,
    usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
  });
  try {
    gpu.device.queue.writeBuffer(
      parameters,
      0,
      new Uint32Array([first, count, 0, 0])
    );
    const pipeline = gpu.computePipeline(
      {
        shader: (x) => /*wgsl*/ `
      struct Words{values:array<u32>}
      ${x.bindVarBuffer('read-only-storage', 'source:Words', source)}
      ${pool ? ('shader' in pool ? pool.shader(x) : `struct Pool{header:vec4u,values:array<u32>} ${x.bindVarBuffer('read-only-storage', 'pointPool:Pool', pool)}${pointPoolAccessWGSL()}`) : ''}
      ${x.bindVarBuffer('storage', 'output:array<u32>', output)}
      ${x.bindVarBuffer('uniform', 'query:vec4u', parameters)}
      ${sparseHistoryWGSL('inspection', layout, 'source', 'source', false)}
      @compute @workgroup_size(64) fn main(@builtin(global_invocation_id) id:vec3u){
        if id.x>=query.y{return;}let at=inspectionCurrentAddress(query.x+id.x);
        for(var k=0u;k<${layout.recordWords}u;k++){output[id.x*${layout.recordWords}u+k]=inspectionCurrentAt(at,k);}
      }
    `,
      },
      inspectionPipelines.get(gpu.device)
    );
    inspectionPipelines.set(gpu.device, pipeline.pipeline);
    gpu.computePass(encoder, {}, (pass) => {
      pass.setPipeline(pipeline.pipeline);
      pipeline.bindGroups.forEach((b, i) => pass.setBindGroup(i, b));
      pass.dispatchWorkgroups(Math.ceil(count / 64));
    });
    encoder.copyBufferToBuffer(
      output,
      0,
      destination,
      0,
      count * layout.recordWords * 4
    );
    return () => {
      output.destroy();
      parameters.destroy();
    };
  } catch (error) {
    output.destroy();
    parameters.destroy();
    throw error;
  }
}

export function sparseRecordFields(words: number) {
  if (isPatch(words)) {
    const f = patchLayout(words);
    return {
      ...f,
      flags: f.state + 2,
      error: f.state + 3,
      gradients: false,
      hessians: false,
      derivatives: false,
      gradient: words,
      hessian: words,
      directional: true,
      physical: true,
      optical: 0,
      connection: 0,
      dimensions: 10,
      gaussian: true,
    };
  }
  const isPhysical = (n: number) =>
    [40, 41, 52, 53, 70, 71, 82, 83].includes(n);
  const isDiffuse = (n: number) => [17, 18, 29, 30, 47, 48, 59, 60].includes(n);
  const optical =
    isPhysical(words - OPTICAL_PATH_WORDS) ||
    isPhysical(words - OPTICAL_PATH_WORDS - 4);
  const stride = words - (optical ? OPTICAL_PATH_WORDS : 0);
  const physical = isPhysical(stride) || isPhysical(stride - 4);
  if (physical || isDiffuse(stride) || isDiffuse(stride - 3)) {
    // Diffuse GI shares the directional update counter. Optical packets
    // maintain an independent observation count for their path reservoir.
    const sharedGI = physical ? isPhysical(stride - 4) : isDiffuse(stride - 3);
    const extra = sharedGI ? (physical ? 4 : 3) : 0;
    const size = stride - (physical ? 23 : 0) - extra;
    const priority = [18, 30, 48, 60].includes(size),
      gradients = [29, 30, 59, 60].includes(size),
      hessians = size >= 47;
    const direction = 9 + Number(priority),
      base =
        direction +
        (physical ? 31 : 8) +
        extra +
        (optical ? OPTICAL_PATH_WORDS : 0);
    return {
      gi: sharedGI,
      priority,
      state: direction + (physical ? 31 : 7),
      flags: direction + (physical ? 33 : 9),
      error: direction + (physical ? 34 : 10),
      gradients,
      gradient: base,
      hessians,
      hessian: base + (gradients ? 12 : 0),
      derivatives: gradients || hessians,
      directional: true,
      physical,
      direction,
      connection: physical ? direction + 14 : 0,
      optical: optical ? direction + 31 + extra : 0,
      dimensions: 4,
    };
  }
  const gradients = [15, 16, 19, 20, 27, 28, 31, 32].includes(words),
    hessians = [21, 22, 25, 26, 27, 28, 31, 32].includes(words),
    base = words - (gradients ? 6 : 0) - (hessians ? 12 : 0),
    gi = base === 13 || base === 14,
    priority = base === 10 || base === 14,
    state = 9 + Number(priority);
  if (![9, 10, 13, 14].includes(base))
    throw Error('Unsupported sparse sample record size: ' + words);
  return {
    gi,
    priority,
    state,
    flags: state + 2,
    error: state + 3,
    gradients,
    gradient: base,
    hessians,
    hessian: base + (gradients ? 6 : 0),
    derivatives: gradients || hessians,
    directional: false,
    physical: false,
    direction: 0,
    connection: 0,
    optical: 0,
    dimensions: 2,
  };
}
export const sparseSampleCodec = (prefix: string, words = 10) => {
  const f = sparseRecordFields(words);
  if (isPatch(words)) return patchCodec(prefix, words);
  if (f.directional) return directionalSampleCodec(prefix, words);
  return /*wgsl*/ `
  fn ${prefix}Decode(w:array<u32,${words}>)->HistorySample {
    var s:HistorySample;s.position=bitcast<vec3f>(vec3u(w[0],w[1],w[2]));s.faceIdx=w[3];
    s.contribution=bitcast<vec3f>(vec3u(w[4],w[5],w[6]));s.objectIdx=select(w[7]&0x7fffffffu,0xffffffffu,w[7]==0xffffffffu);
    s.frontFace=select(w[7]>>31u,0u,w[7]==0xffffffffu);s.birth=w[8];s.priority=${f.priority ? 'w[9]' : '0u'};s.weight=1.;
    ${f.gi ? `s.gi=GIState(w[${f.state}],w[${f.state + 1}],0u,w[${f.flags}]);s.giError=bitcast<f32>(w[${f.error}]);` : ''}
    ${f.gradients ? `s.radianceGradientU=bitcast<vec3f>(vec3u(w[${f.gradient}],w[${f.gradient + 1}],w[${f.gradient + 2}]));s.radianceGradientV=bitcast<vec3f>(vec3u(w[${f.gradient + 3}],w[${f.gradient + 4}],w[${f.gradient + 5}]));` : ''}
    ${f.hessians ? ['UU', 'UV', 'VU', 'VV'].map((name, i) => `s.radianceHessian${name}=bitcast<vec3f>(vec3u(w[${f.hessian + i * 3}],w[${f.hessian + i * 3 + 1}],w[${f.hessian + i * 3 + 2}]));`).join('') : ''}return s;
  }
  fn ${prefix}Encode(s:HistorySample)->array<u32,${words}>{
    let p=bitcast<vec3u>(s.position);let c=bitcast<vec3u>(s.contribution);
    ${f.gradients ? 'let gu=bitcast<vec3u>(s.radianceGradientU);let gv=bitcast<vec3u>(s.radianceGradientV);' : ''}
    ${f.hessians ? 'let huu=bitcast<vec3u>(s.radianceHessianUU);let huv=bitcast<vec3u>(s.radianceHessianUV);let hvu=bitcast<vec3u>(s.radianceHessianVU);let hvv=bitcast<vec3u>(s.radianceHessianVV);' : ''}
    return array<u32,${words}>(p.x,p.y,p.z,s.faceIdx,c.x,c.y,c.z,select(s.objectIdx|(s.frontFace<<31u),0xffffffffu,s.objectIdx==0xffffffffu),s.birth${f.priority ? ',s.priority' : ''}${f.gi ? ',s.gi.updates,s.gi.lastUpdate,s.gi.flags,bitcast<u32>(s.giError)' : ''}${f.gradients ? ',gu.x,gu.y,gu.z,gv.x,gv.y,gv.z' : ''}${f.hessians ? ',huu.x,huu.y,huu.z,huv.x,huv.y,huv.z,hvu.x,hvu.y,hvu.z,hvv.x,hvv.y,hvv.z' : ''});
  }
`;
};

export const directionalHessianPairs = Array.from({ length: 4 }, (_, i) =>
  Array.from({ length: 4 }, (_, j) => [i, j])
).flat();
/** The Taylor quadratic depends only on the symmetric part of the Hessian. */
export const directionalHessianStoragePairs = directionalHessianPairs.filter(
  ([i, j]) => i <= j
);
export const directionalHessianOffset = (i: number, j: number) =>
  3 *
  directionalHessianStoragePairs.findIndex(
    ([a, b]) => a === Math.min(i, j) && b === Math.max(i, j)
  );
export const directionalGradientField = (i: number) =>
  [
    'radianceGradientU',
    'radianceGradientV',
    'directionGradientU',
    'directionGradientV',
  ][i];
export const directionalHessianField = (i: number, j: number) =>
  i < 2 && j < 2
    ? 'radianceHessian' + ['U', 'V'][i] + ['U', 'V'][j]
    : `directionHessian[${directionalHessianPairs.filter(([a, b]) => a >= 2 || b >= 2).findIndex(([a, b]) => a === i && b === j)}]`;
function directionalSampleCodec(prefix: string, words: number) {
  const f = sparseRecordFields(words),
    d = f.direction;
  const vectors = [
    ...(f.physical
      ? [
          { name: 'directionOutgoing', at: d + 8 },
          { name: 'directionTransport', at: d + 11 },
        ]
      : []),
    ...(f.gradients
      ? Array.from({ length: 4 }, (_, i) => ({
          name: directionalGradientField(i),
          at: f.gradient + i * 3,
        }))
      : []),
    ...(f.hessians
      ? directionalHessianStoragePairs.map(([i, j], k) => ({
          name: directionalHessianField(i, j),
          at: f.hessian + k * 3,
          mirror: i === j ? undefined : directionalHessianField(j, i),
        }))
      : []),
  ];
  const values = [
    'p.x',
    'p.y',
    'p.z',
    's.faceIdx',
    'c.x',
    'c.y',
    'c.z',
    'select(s.objectIdx|(s.frontFace<<31u),0xffffffffu,s.objectIdx==0xffffffffu)',
    's.birth',
    ...(f.priority ? ['s.priority'] : []),
    'bitcast<u32>(s.direction.x)',
    'bitcast<u32>(s.direction.y)',
    'bitcast<u32>(s.direction.z)',
    'bitcast<u32>(s.directionPDF)',
    'bitcast<u32>(s.directionDirect.x)',
    'bitcast<u32>(s.directionDirect.y)',
    'bitcast<u32>(s.directionDirect.z)',
    f.gi && !f.physical ? 's.gi.updates' : 's.directionUpdates',
    ...(f.physical
      ? [
          ...['directionOutgoing', 'directionTransport'].flatMap((name) =>
            ['x', 'y', 'z'].map((c) => `bitcast<u32>(s.${name}.${c})`)
          ),
          ...['origin', 'direction', 'weight', 'direct'].flatMap((name) =>
            ['x', 'y', 'z'].map(
              (c) => `bitcast<u32>(s.connection.${name}.${c})`
            )
          ),
          's.connection.face',
          's.connection.object',
          's.connection.state',
          's.connection.frame',
          's.directionObservations',
        ]
      : []),
    ...(f.gi
      ? [
          ...(f.physical ? ['s.gi.updates'] : []),
          's.gi.lastUpdate',
          's.gi.flags',
          'bitcast<u32>(s.giError)',
        ]
      : []),
    ...(f.optical
      ? [
          's.optical.signature',
          'bitcast<u32>(s.optical.radius)',
          's.optical.event',
          ...Array.from({ length: 84 }, (_, i) => `s.optical.data[${i}]`),
        ]
      : []),
    ...vectors
      .filter((v) => !f.physical || v.at >= f.gradient)
      .flatMap((v) =>
        ['x', 'y', 'z'].map(
          (c) =>
            `bitcast<u32>(${'mirror' in v && v.mirror ? `s.${v.name}.${c}*.5+s.${v.mirror}.${c}*.5` : `s.${v.name}.${c}`})`
        )
      ),
  ];
  return `fn ${prefix}Decode(w:array<u32,${words}>)->HistorySample{
    var s:HistorySample;s.position=bitcast<vec3f>(vec3u(w[0],w[1],w[2]));s.faceIdx=w[3];s.contribution=bitcast<vec3f>(vec3u(w[4],w[5],w[6]));s.objectIdx=select(w[7]&0x7fffffffu,0xffffffffu,w[7]==0xffffffffu);s.frontFace=select(w[7]>>31u,0u,w[7]==0xffffffffu);s.birth=w[8];s.weight=1.;s.priority=${f.priority ? 'w[9]' : '0u'};
    ${f.gi ? `s.gi=GIState(w[${f.state}],w[${f.state + 1}],0u,w[${f.flags}]);s.giError=bitcast<f32>(w[${f.error}]);` : ''}
    s.direction=bitcast<vec3f>(vec3u(w[${d}],w[${d + 1}],w[${d + 2}]));s.directionPDF=bitcast<f32>(w[${d + 3}]);s.directionDirect=bitcast<vec3f>(vec3u(w[${d + 4}],w[${d + 5}],w[${d + 6}]));s.directionUpdates=w[${d + 7}];
    ${f.physical ? `s.directionObservations=w[${f.connection + 16}];s.connection=SpecularConnection(bitcast<vec3f>(vec3u(w[${f.connection}],w[${f.connection + 1}],w[${f.connection + 2}])),bitcast<vec3f>(vec3u(w[${f.connection + 3}],w[${f.connection + 4}],w[${f.connection + 5}])),bitcast<vec3f>(vec3u(w[${f.connection + 6}],w[${f.connection + 7}],w[${f.connection + 8}])),bitcast<vec3f>(vec3u(w[${f.connection + 9}],w[${f.connection + 10}],w[${f.connection + 11}])),w[${f.connection + 12}],w[${f.connection + 13}],w[${f.connection + 14}],w[${f.connection + 15}]);` : ''}
    ${f.optical ? `s.optical.signature=w[${f.optical}];s.optical.radius=bitcast<f32>(w[${f.optical + 1}]);s.optical.event=w[${f.optical + 2}]&0xffu;for(var k=0u;k<84u;k++){s.optical.data[k]=w[${f.optical + 3}u+k];}` : ''}
    ${vectors.map((v) => `s.${v.name}=bitcast<vec3f>(vec3u(w[${v.at}],w[${v.at + 1}],w[${v.at + 2}]));${'mirror' in v && v.mirror ? `s.${v.mirror}=s.${v.name};` : ''}`).join('')}return s;}
    fn ${prefix}Encode(s:HistorySample)->array<u32,${words}>{let p=bitcast<vec3u>(s.position);let c=bitcast<vec3u>(s.contribution);return array<u32,${words}>(${values.join(',')});}`;
}

export function sparseSampleAccessors(
  layout: SparseHistoryLayout,
  writable: boolean
) {
  return (
    sparseHistoryWGSL(
      'primarySparse',
      layout,
      'currentHistory',
      'previousHistory',
      writable,
      writable,
      [true, true]
    ) +
    sparseSampleCodec('primarySparse', layout.recordWords) +
    ['Current', 'Previous']
      .map(
        (name) => `
      fn ${name.toLowerCase()}SampleBirth(slot:u32)->u32{return primarySparse${name}Word(slot,8u);}
      fn load${name}Sample(slot:u32)->HistorySample{let at=primarySparse${name}Address(slot);var w:array<u32,${layout.recordWords}>;for(var k=0u;k<${layout.recordWords}u;k++){w[k]=primarySparse${name}At(at,k);}return primarySparseDecode(w);}
      fn load${name}Geometry(slot:u32)->HistorySample{let at=primarySparse${name}Address(slot);var w:array<u32,${layout.recordWords}>;for(var k=0u;k<4u;k++){w[k]=primarySparse${name}At(at,k);}w[7]=primarySparse${name}At(at,7u);w[8]=primarySparse${name}At(at,8u);${sparseRecordFields(layout.recordWords).priority || sparseRecordFields(layout.recordWords).gi ? `w[9]=primarySparse${name}At(at,9u);` : ''}return primarySparseDecode(w);}
      fn loadRaw${name}Radiance(slot:u32)->vec3f{let at=primarySparse${name}Address(slot);return vec3f(bitcast<f32>(primarySparse${name}At(at,4u)),bitcast<f32>(primarySparse${name}At(at,5u)),bitcast<f32>(primarySparse${name}At(at,6u)));}
      fn load${name}Radiance(slot:u32)->vec3f{return loadRaw${name}Radiance(slot);}
    `
      )
      .join('\n') +
    (writable
      ? `
      fn storeCurrentSample(slot:u32,s:HistorySample){primarySparseStore(slot,primarySparseEncode(s));}
      fn storeCurrentRadiance(slot:u32,value:vec3f){var s=loadCurrentSample(slot);s.contribution=value;storeCurrentSample(slot,s);}
    `
      : '')
  );
}

export function sparseHistoryWGSL(
  name: string,
  layout: SparseHistoryLayout,
  current: string,
  previous: string,
  writable = true,
  previousAtomic = writable,
  split: readonly [boolean, boolean] = [false, false]
) {
  const read = (
    source: string,
    at: string,
    atomic: boolean,
    split: boolean
  ) => {
    const field = split ? 'allocation' : 'values';
    return atomic
      ? `atomicLoad(&${source}.${field}[${at}])`
      : `${source}.${field}[${at}]`;
  };
  const metadata = split[0] ? `${current}.allocation` : `${current}.values`;
  let firstLevel = 0;
  const levelStarts = layout.planes.map((p) => {
    const result = firstLevel;
    firstLevel += p.layers;
    return result;
  });
  const uniform = layout.planes.every((p) => (p.layerScale ?? 1) === 1);
  // In a primary-only cache both auxiliary banks retain just their binding
  // headers. No auxiliary plane or layer can be addressed.
  const geometry = !layout.planes.length
    ? `
  fn ${name}LayerSize(plane:u32,layer:u32)->vec2u{return vec2u(0);}
  fn ${name}LayerFirst(plane:u32,layer:u32)->u32{return 0xffffffffu;}
  fn ${name}LayerCell(plane:u32,xy:vec2u,layer:u32)->u32{return 0xffffffffu;}
  fn ${name}CellInfo(cell:u32)->vec4u{return vec4u(0xffffffffu);}
  `
    : `
  const ${name}Layers=array<vec4u,${firstLevel}>(${layout.planes.flatMap((p) => p.levels.map((l) => `vec4u(${l.width}u,${l.height}u,${l.first}u,${l.tile}u)`)).join(',')});
  const ${name}PlaneLayers=array<vec2u,${layout.planes.length}>(${layout.planes.map((p, i) => `vec2u(${levelStarts[i]}u,${p.layers}u)`).join(',')});
  const ${name}PlaneCells=array<vec4u,${layout.planes.length}>(${layout.planes.map((p) => `vec4u(${p.first}u,${p.dense}u,${p.width * p.height}u,0u)`).join(',')});
  ${uniform ? '' : `const ${name}LayerOwners=array<vec2u,${firstLevel}>(${layout.planes.flatMap((p, plane) => p.levels.map((_, layer) => `vec2u(${plane}u,${layer}u)`)).join(',')});`}
  fn ${name}LayerSize(plane:u32,layer:u32)->vec2u{if plane>=${layout.planes.length}u{return vec2u(0);}let p=${name}PlaneLayers[plane];if layer>=p.y{return vec2u(0);}return ${name}Layers[p.x+layer].xy;}
  fn ${name}LayerFirst(plane:u32,layer:u32)->u32{if plane>=${layout.planes.length}u{return 0xffffffffu;}let p=${name}PlaneLayers[plane];if layer>=p.y{return 0xffffffffu;}return ${name}Layers[p.x+layer].z;}
  fn ${name}LayerCell(plane:u32,xy:vec2u,layer:u32)->u32{let size=${name}LayerSize(plane,layer);if any(xy>=size){return 0xffffffffu;}return ${name}LayerFirst(plane,layer)+xy.x+xy.y*size.x;}
  fn ${name}CellInfo(cell:u32)->vec4u{
    if cell>=${layout.cells}u{return vec4u(0xffffffffu);}
    ${
      uniform
        ? `var plane=0u;${layout.planes.length > 1 ? `var hi=${layout.planes.length}u;while plane+1u<hi{let mid=(plane+hi)/2u;if ${name}PlaneCells[mid].x<=cell{plane=mid;}else{hi=mid;}}` : ''}
    let p=${name}PlaneCells[plane];let size=${name}Layers[${name}PlaneLayers[plane].x].xy;
    let local=cell-p.x;let pixel=local%p.z;return vec4u(plane,pixel%size.x,pixel/size.x,local/p.z);`
        : `var lo=0u;var hi=${firstLevel}u;
    while lo+1u<hi{let mid=(lo+hi)/2u;if ${name}Layers[mid].z<=cell{lo=mid;}else{hi=mid;}}
    let level=${name}Layers[lo];let owner=${name}LayerOwners[lo];let pixel=cell-level.z;
    return vec4u(owner.x,pixel%level.x,pixel/level.x,owner.y);`
    }
  }
  `;
  const planes = uniform
    ? layout.planes
        .map(
          (p) => `if cell>=${p.first}u&&cell<${p.first + p.cells}u {
    let local=cell-${p.first}u;let layer=local/${p.width * p.height}u;
    let pixel=local%${p.width * p.height}u;
    if layer==0u{return vec4u(${p.dense}u+pixel,0u,0u,1u);}
    let x=pixel%${p.width}u;let y=pixel/${p.width}u;
    let tile=${p.tile}u+(layer-1u)*${Math.ceil(p.width / 8) * Math.ceil(p.height / 8)}u+x/8u+(y/8u)*${Math.ceil(p.width / 8)}u;
    return vec4u(cell-${p.dense + p.width * p.height}u,${layout.masks}u+tile*2u+((y%8u)*8u+x%8u)/32u,1u<<(((y%8u)*8u+x%8u)%32u),0u);
  }`
        )
        .join('\n') + 'return vec4u(0);'
    : `
    let info=${name}CellInfo(cell);if info.x==0xffffffffu{return vec4u(0);}
    let p=${name}PlaneCells[info.x];
    if info.w==0u{return vec4u(p.y+cell-p.x,0u,0u,1u);}
    let level=${name}Layers[${name}PlaneLayers[info.x].x+info.w];
    let x=info.y;let y=info.z;let tile=level.w+x/8u+(y/8u)*((level.x+7u)/8u);
    let bit=(y%8u)*8u+x%8u;
    return vec4u(cell-p.y-p.z,${layout.masks}u+tile*2u+bit/32u,1u<<(bit%32u),0u);
  `;
  return /*wgsl*/ `
  ${geometry}
  fn ${name}Cell(cell:u32)->vec4u{${planes}}
  ${['Current', 'Previous']
    .map((which) => {
      const source = which === 'Current' ? current : previous;
      const atomic = which === 'Current' ? writable : previousAtomic;
      const isSplit = split[which === 'Current' ? 0 : 1];
      const load = (at: string) => read(source, at, atomic, isSplit);
      const payloadRead = layout.shared
        ? `pointPoolLoad(at+word)`
        : isSplit
          ? `${source}.values[at-${layout.lookup}u+word]`
          : atomic
            ? `atomicLoad(&${source}.values[at+word])`
            : `${source}.values[at+word]`;
      return `fn ${name}${which}Address(slot:u32)->u32 {
      let cell=slot/${layout.capacity}u;let info=${name}Cell(cell);var record=info.x;
      if info.w==0u {
        ${
          isSplit
            ? `let handle=${source}.values[info.x];`
            : `
        if (${load('info.y')}&info.z)==0u{return 0xffffffffu;}
        let handle=${load(`${layout.directory}u+info.x`)};
        `
        }
        if handle==0u||handle==0xffffffffu{return 0xffffffffu;}record=${layout.dense}u+handle-1u;
      }
      let point=${isSplit ? `${source}.values[${layout.payload - layout.lookup}u+record*${layout.capacity}u+slot%${layout.capacity}u]` : load(`${layout.payload}u+record*${layout.capacity}u+slot%${layout.capacity}u`)};
      if point==0u{return 0xffffffffu;}
      return ${layout.shared ? '(point-1u)*' + layout.recordWords + 'u' : `${layout.payload}u+(${layout.dense}u+${load('2u')})*${layout.capacity}u+(point-1u)*${layout.recordWords}u`};
    }
    fn ${name}${which}At(at:u32,word:u32)->u32 {
      if at==0xffffffffu{return 0u;}return ${payloadRead};
    }
    fn ${name}${which}Word(slot:u32,word:u32)->u32 {return ${name}${which}At(${name}${which}Address(slot),word);}`;
    })
    .join('\n')}
  ${
    writable
      ? `
  fn ${name}Reserve(count:u32)->u32{if count==0u{return 0u;}return atomicAdd(&${metadata}[0],count);}
  fn ${name}Publish(cell:u32,handle:u32){
    let info=${name}Cell(cell);if info.w!=0u{return;}
    let directory=${layout.directory}u+info.x;
    if handle>atomicLoad(&${metadata}[2]){atomicStore(&${metadata}[directory],0xffffffffu);atomicAdd(&${metadata}[1],1u);return;}
    atomicStore(&${metadata}[directory],handle);
    ${split[0] ? `${current}.values[info.x]=handle;` : `atomicStore(&${current}.values[${layout.lookup}u+info.x],handle);`}
    atomicOr(&${metadata}[info.y],info.z);
  }
  fn ${name}EnsureCell(cell:u32)->u32 {
    let info=${name}Cell(cell);var record=info.x;
    if info.w==0u {
      let directory=${layout.directory}u+info.x;
      var handle=atomicLoad(&${metadata}[directory]);
      if handle==0xffffffffu{return 0xffffffffu;}
      if handle==0u {
        // Allocate before publishing. Contending writers never wait for another
        // invocation to publish a record (WebGPU offers no such progress rule).
        let candidate=atomicAdd(&${metadata}[0],1u)+1u;
        if candidate>atomicLoad(&${metadata}[2]){let failed=atomicCompareExchangeWeak(&${metadata}[directory],0u,0xffffffffu);atomicAdd(&${metadata}[1],1u);return 0xffffffffu;}
        let result=atomicCompareExchangeWeak(&${metadata}[directory],0u,candidate);
        handle=select(result.old_value,candidate,result.exchanged);
        if handle==0u||handle==0xffffffffu{atomicAdd(&${metadata}[1],1u);return 0xffffffffu;}
        if result.exchanged{${split[0] ? `${current}.values[info.x]=candidate;` : `atomicStore(&${current}.values[${layout.lookup}u+info.x],candidate);`}}
        atomicOr(&${metadata}[info.y],info.z);
      }
      record=${layout.dense}u+handle-1u;
    }
    return record;
  }
  // A reconstruction cell has one commit writer. Optional admission leaves
  // the directory untouched when full and reports only a recoverable request.
  fn ${name}TryEnsureCell(cell:u32)->u32 {
    if cell>=${layout.cells}u{return 0xffffffffu;}
    let info=${name}Cell(cell);if info.w!=0u{return info.x;}
    let directory=${layout.directory}u+info.x;
    let handle=atomicLoad(&${metadata}[directory]);
    if handle==0xffffffffu{return 0xffffffffu;}
    if handle!=0u{return ${layout.dense}u+handle-1u;}
    let capacity=atomicLoad(&${metadata}[2]);var count=atomicLoad(&${metadata}[0]);var candidate=0u;
    loop{let used=min(count,capacity);
      if used>=capacity{atomicOr(&${metadata}[1],0x80000000u);atomicMax(&${metadata}[0],capacity+1u);return 0xffffffffu;}
      let claim=atomicCompareExchangeWeak(&${metadata}[0],count,used+1u);
      if claim.exchanged{candidate=used+1u;break;}count=claim.old_value;
    }
    atomicStore(&${metadata}[directory],candidate);
    ${split[0] ? `${current}.values[info.x]=candidate;` : `atomicStore(&${current}.values[${layout.lookup}u+info.x],candidate);`}
    atomicOr(&${metadata}[info.y],info.z);
    return ${layout.dense}u+candidate-1u;
  }
  fn ${name}SetReference(slot:u32,point:u32){
    let record=${name}EnsureCell(slot/${layout.capacity}u);if record==0xffffffffu{return;}
    let index=${layout.payload}u+record*${layout.capacity}u+slot%${layout.capacity}u;
    ${split[0] ? `${current}.values[index-${layout.lookup}u]=point;` : `atomicStore(&${current}.values[index],point);`}
    ${layout.shared ? 'if point!=0u{pointPoolMark(point-1u);}' : ''}
  }
  fn ${name}Ensure(slot:u32)->u32 {
    let record=${name}EnsureCell(slot/${layout.capacity}u);if record==0xffffffffu{return record;}
    let index=${layout.payload}u+record*${layout.capacity}u+slot%${layout.capacity}u;
    let point=atomicAdd(&${metadata}[14],1u)+1u;
    if point>atomicLoad(&${metadata}[15]){atomicAdd(&${metadata}[1],1u);return 0xffffffffu;}
    ${split[0] ? `${current}.values[index-${layout.lookup}u]=point;` : `atomicStore(&${current}.values[index],point);`}
    return ${layout.payload}u+(${layout.dense}u+atomicLoad(&${metadata}[2]))*${layout.capacity}u+(point-1u)*${layout.recordWords}u;
  }
  fn ${name}Store(slot:u32,words:array<u32,${layout.recordWords}>) {
    // Each destination cell has one writer.
    ${layout.shared ? `if words[8]==0u{${name}SetReference(slot,0u);return;}let allocated=pointPoolAllocate();if allocated==0xffffffffu{atomicAdd(&${metadata}[1],1u);return;}${name}SetReference(slot,allocated+1u);let at=allocated*${layout.recordWords}u;` : `var at=${name}CurrentAddress(slot);`}
    ${layout.shared ? '' : `if at==0xffffffffu {if words[8]==0u{return;}at=${name}Ensure(slot);}`}
    if at==0xffffffffu{return;}
    for(var k=0u;k<${layout.recordWords}u;k++){${layout.shared ? `pointPoolStore(at+k,words[k]);` : split[0] ? `${current}.values[at-${layout.lookup}u+k]=words[k];` : `atomicStore(&${current}.values[at+k],words[k]);`}}
  }
  `
      : ''
  }`;
}

/** The scheduler guards publication capacity and observes allocation feedback
 * asynchronously. Compatibility rendering retries overflowing frames before
 * committing them. Payloads remain on the GPU in both paths.
 */
export function createSparseHistory(
  gpu: GPUContext,
  options: () =>
    | {
        grids: SparseGrid[];
        capacity: number;
        label: string;
        category?: MemoryCategory;
        recordWords?: number;
        /** Index-only tables; handles address the renderer's stable pool. */
        shared?: boolean;
      }
    | undefined
) {
  type Arena = {
    layout: SparseHistoryLayout;
    buffers: Accessor<GPUBuffer[]>;
    reservation: number;
    sampleReservation: number;
    ensure(samples: number): Promise<void>;
    repack(samples: number): Promise<void>;
    observe(index: number, status: Uint32Array, serial: number): void;
    /** Local payload allocation, not references into a shared point pool. */
    observations: { samples: number; cells: number; serial: number }[];
    begin(encoder: GPUCommandEncoder, index: number, reset: boolean): void;
    encodeStatus(encoder: GPUCommandEncoder, index: number): void;
    mapStatus(): void;
    finish(index: number): Promise<boolean>;
    dispose(): void;
  };
  const data = createMemo<Arena | undefined>((previous) => {
    const config = options();
    if (!config) {
      previous?.dispose();
      return;
    }
    const {
      layout,
      maxRecords,
      reserve: initialReserve,
      sampleReserve: initialSampleReserve,
    } = validateSparseHistoryAllocation(
      config.grids,
      config.capacity,
      gpu.device.limits,
      config.recordWords ?? 10,
      config.shared
    );
    const matches = config.grids.map((g, i) =>
      previous?.layout.planes.find(
        (p, j) =>
          (g.key !== undefined ? p.key === g.key : i === j) &&
          p.width === g.width &&
          p.height === g.height &&
          p.layers === g.layers &&
          (p.layerScale ?? 1) === (g.layerScale ?? 1)
      )
    );
    const compatible =
      previous &&
      previous.layout.recordWords === layout.recordWords &&
      previous.layout.shared === layout.shared &&
      matches.some(Boolean);
    let reserve = Math.min(
      Math.floor(maxRecords),
      Math.max(initialReserve, compatible ? previous.reservation : 0)
    );
    if (reserve < 0)
      throw Error(`${config.label} metadata exceeds this GPU's buffer limit.`);
    // A reduced layout may discard disabled layers, and unused reservation
    // space is not a retained population. Copy matching grids into its bounded
    // arena rather than demanding the old layout's slack also fit.
    let sampleReserve = Math.min(
      layout.cells * layout.capacity,
      Math.max(
        initialSampleReserve,
        compatible ? untrack(() => previous.sampleReservation) : 0
      )
    );
    const capacities = [reserve, reserve],
      sampleCapacities = [sampleReserve, sampleReserve];
    const maxSampleRecords = () =>
      Math.floor(
        (Math.min(
          gpu.device.limits.maxBufferSize,
          gpu.device.limits.maxStorageBufferBindingSize
        ) /
          4 -
          layout.payload -
          (layout.dense + reserve) * layout.capacity) /
          layout.recordWords
      );
    const make = (index: number) => {
      const buffer = gpu.tagResource(
        gpu.device.createBuffer({
          label: `${config.label} ${index}`,
          size:
            (layout.payload +
              (layout.dense + reserve) * layout.capacity +
              (layout.shared ? 0 : sampleReserve * layout.recordWords)) *
            4,
          usage:
            GPUBufferUsage.STORAGE |
            GPUBufferUsage.COPY_SRC |
            GPUBufferUsage.COPY_DST,
        }),
        config.category ?? 'history',
        [
          { name: 'Allocation header', offset: 0, bytes: layout.directory * 4 },
          {
            name: 'Atomic deep-cell directory',
            offset: layout.directory * 4,
            bytes: (layout.cells - layout.dense) * 4,
          },
          {
            name: '8×8 tile occupancy',
            offset: layout.masks * 4,
            bytes: layout.tiles * 8,
          },
          {
            name: 'Deep-cell read index',
            offset: layout.lookup * 4,
            bytes: (layout.cells - layout.dense) * 4,
          },
          {
            name: 'Cell sample handles',
            offset: layout.payload * 4,
            bytes: (layout.dense + reserve) * layout.capacity * 4,
            count: (layout.dense + reserve) * layout.capacity,
            stride: 4,
          },
          ...(layout.shared
            ? []
            : [
                {
                  name: 'Occupied sample arena',
                  offset: sparseSamplePayload(layout, reserve) * 4,
                  bytes: sampleReserve * layout.recordWords * 4,
                  count: sampleReserve,
                  stride: layout.recordWords * 4,
                },
              ]),
        ]
      );
      const header = new Uint32Array(layout.directory);
      header[12] = layout.shared ? 2 : 0;
      header[13] = layout.recordWords;
      // Word 14 counts local payload allocations. Shared index tables leave
      // it zero; the stable point pool owns their allocation accounting.
      header[15] = sampleReserve;
      header.set(
        [
          reserve,
          SPARSE_HISTORY_MAGIC,
          config.capacity,
          config.grids.length,
          config.grids[0]?.layers ?? 0,
          config.grids[0]?.height ?? 0,
        ],
        2
      );
      if (layout.directory > 16) {
        header[12] = layout.shared ? 3 : 1;
        config.grids.forEach((g, i) => {
          header.set([g.width, g.height, g.layers, 0], 16 + i * 4);
          new Float32Array(header.buffer)[19 + i * 4] = g.layerScale ?? 1;
        });
      } else
        header.set(
          config.grids.map((g) => g.width),
          8
        );
      gpu.device.queue.writeBuffer(buffer, 0, header);
      capacities[index] = reserve;
      sampleCapacities[index] = sampleReserve;
      return buffer;
    };
    const [buffers, setBuffers] = createSignal([make(0), make(1)]);
    const readback = gpu.device.createBuffer({
      label: `${config.label} allocation status`,
      size: 32,
      usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
    });
    let mapped: Promise<void> | undefined;
    const observations = [
      { samples: 0, cells: 0, serial: 0 },
      { samples: 0, cells: 0, serial: 0 },
    ];
    const repack = async (request: number, shrink = false) => {
      // A small allocator page avoids compiling new fixed buffer layouts for
      // every handful of observations. Large populations grow geometrically.
      const requested = shrink
        ? request
        : Math.pow(2, Math.ceil(Math.log2(Math.max(4096, request))));
      const samples = Math.min(
        layout.cells * layout.capacity,
        Math.max(1, Math.ceil(requested))
      );
      const cells = Math.min(
        layout.cells - layout.dense,
        Math.max(1, Math.ceil(requested * 2))
      );
      if (
        !shrink &&
        sampleCapacities.every((s) => s >= samples) &&
        capacities.every((c) => c >= cells)
      )
        return;
      const oldSamples = sampleCapacities.slice(),
        oldCells = capacities.slice();
      const nextSamples = shrink ? samples : Math.max(samples, ...oldSamples);
      const nextCells = shrink ? cells : Math.max(cells, ...oldCells);
      if (
        nextCells > maxRecords ||
        layout.payload +
          (layout.dense + nextCells) * layout.capacity +
          (layout.shared ? 0 : nextSamples * layout.recordWords) >
          Math.min(
            gpu.device.limits.maxStorageBufferBindingSize,
            gpu.device.limits.maxBufferSize
          ) /
            4
      )
        throw Error(
          config.label +
            ' cannot grow within the device buffer limit; the previous cache is retained.'
        );
      const old = buffers();
      const next: GPUBuffer[] = [];
      const oldReserve = reserve,
        oldSampleReserve = sampleReserve;
      gpu.device.pushErrorScope('out-of-memory');
      gpu.device.pushErrorScope('validation');
      let failure: unknown;
      reserve = nextCells;
      sampleReserve = nextSamples;
      try {
        next.push(make(0));
        next.push(make(1));
      } catch (error) {
        failure = error;
      }
      const validation = await gpu.device.popErrorScope();
      const allocation = await gpu.device.popErrorScope();
      if (failure || validation || allocation) {
        next.forEach((b) => b.destroy());
        reserve = oldReserve;
        sampleReserve = oldSampleReserve;
        capacities.splice(0, 2, ...oldCells);
        sampleCapacities.splice(0, 2, ...oldSamples);
        throw Error(
          `${config.label} resize failed; the previous cache is retained. ${failure ?? allocation ?? validation}`
        );
      }
      const encoder = gpu.device.createCommandEncoder();
      for (let i = 0; i < 2; i++) {
        // Handles remain stable; only the point arena's base moves. Copy live
        // prefixes using the bounded reservation, without downloading payloads.
        encoder.copyBufferToBuffer(old[i], 0, next[i], 0, 4);
        encoder.copyBufferToBuffer(old[i], 56, next[i], 56, 4);
        const handles = Math.min(oldCells[i], nextCells);
        const end = layout.payload + (layout.dense + handles) * layout.capacity;
        encoder.copyBufferToBuffer(
          old[i],
          layout.directory * 4,
          next[i],
          layout.directory * 4,
          (end - layout.directory) * 4
        );
        if (!layout.shared)
          encoder.copyBufferToBuffer(
            old[i],
            sparseSamplePayload(layout, oldCells[i]) * 4,
            next[i],
            sparseSamplePayload(layout, nextCells) * 4,
            Math.min(oldSamples[i], nextSamples) * layout.recordWords * 4
          );
      }
      gpu.device.queue.submit([encoder.finish()]);
      setBuffers(next);
      old.forEach((b) => b.destroy());
    };
    const arena: Arena = {
      layout,
      buffers,
      ensure: (samples) => repack(samples),
      repack: (samples) => repack(samples, true),
      observations,
      observe(index, status, serial) {
        if (serial < observations[index].serial) return;
        observations[index] = {
          cells: status[0],
          samples: layout.shared ? 0 : status[4],
          serial,
        };
      },
      get reservation() {
        return Math.max(...capacities);
      },
      get sampleReservation() {
        buffers();
        return Math.max(...sampleCapacities);
      },
      begin(encoder: GPUCommandEncoder, index: number, reset: boolean) {
        for (const i of reset ? [0, 1] : [index]) {
          const buffer = buffers()[i];
          encoder.clearBuffer(buffer, 0, 8);
          encoder.clearBuffer(buffer, 14 * 4, 4);
          encoder.clearBuffer(buffer, layout.directory * 4);
        }
      },
      encodeStatus(encoder: GPUCommandEncoder, index: number) {
        encoder.copyBufferToBuffer(buffers()[index], 0, readback, 0, 16);
        encoder.copyBufferToBuffer(buffers()[index], 14 * 4, readback, 16, 8);
      },
      mapStatus() {
        mapped = readback.mapAsync(GPUMapMode.READ);
        // Device loss may reject this before the renderer reaches finish().
        void mapped.catch(() => {});
      },
      async finish(index: number) {
        await mapped;
        const status = new Uint32Array(readback.getMappedRange()).slice();
        readback.unmap();
        mapped = undefined;
        if (!status[1]) return true;
        reserve = Math.min(
          Math.floor(maxRecords),
          Math.max(
            capacities[index],
            status[0] > capacities[index]
              ? Math.max(capacities[index] * 2, status[0] + 1)
              : 0
          )
        );
        sampleReserve = Math.max(
          sampleCapacities[index],
          status[4] > sampleCapacities[index]
            ? Math.max(sampleCapacities[index] * 2, status[4] + 1)
            : 0
        );
        if (status[0] > reserve || sampleReserve > maxSampleRecords())
          throw Error(
            config.label + ' occupied samples exceed the GPU buffer limit.'
          );
        const next = buffers().slice();
        const old = next[index];
        const oldCells = capacities[index],
          oldSamples = sampleCapacities[index];
        let candidate: GPUBuffer | undefined;
        let failure: unknown;
        gpu.device.pushErrorScope('out-of-memory');
        gpu.device.pushErrorScope('validation');
        try {
          candidate = make(index);
        } catch (error) {
          failure = error;
        }
        const validation = await gpu.device.popErrorScope();
        const allocation = await gpu.device.popErrorScope();
        if (failure || validation || allocation) {
          candidate?.destroy();
          reserve = capacities[index] = oldCells;
          sampleReserve = sampleCapacities[index] = oldSamples;
          const error = failure ?? allocation ?? validation;
          throw Error(
            `${config.label} growth failed; the previous cache is retained. ${error instanceof Error ? error.message : String(error)}`
          );
        }
        next[index] = candidate!;
        setBuffers(next);
        old.destroy();
        return false;
      },
      dispose() {
        buffers().forEach((b) => b.destroy());
        readback.destroy();
      },
    };
    if (compatible) {
      const from = previous.layout;
      const maxGroups = gpu.device.limits.maxComputeWorkgroupsPerDimension;
      const module = gpu.device.createShaderModule({
        label: 'Copy sparse history capacity',
        code: linkComputeModule(
          /*wgsl*/ `
        struct ReadWords{values:array<u32>}
        struct WriteWords{values:array<atomic<u32>>}
        @group(0) @binding(0) var<storage,read> old:ReadWords;
        @group(0) @binding(1) var<storage,read_write> next:WriteWords;
        ${layout.shared ? `fn pointPoolMark(p:u32){}` : ''}
        ${sparseHistoryWGSL('from', from, 'old', 'old', false)}
        ${sparseHistoryWGSL('to', layout, 'next', 'next')}
        @compute @workgroup_size(64) fn copy(@builtin(global_invocation_id) id:vec3u){
          let cell=id.x+id.y*${maxGroups}u*64u;if cell>=${layout.cells}u{return;}
          var sourceCell=0xffffffffu;
          ${matches.map((p, i) => (p ? `if cell>=${layout.planes[i].first}u&&cell<${layout.planes[i].first + layout.planes[i].cells}u{sourceCell=cell-${layout.planes[i].first}u+${p.first}u;}` : '')).join('\n')}
          if sourceCell==0xffffffffu{return;}
          for(var k=0u;k<${Math.min(from.capacity, layout.capacity)}u;k++){
            let slot=sourceCell*${from.capacity}u+k;let destination=cell*${layout.capacity}u+k;
            ${layout.shared ? `let point=fromCurrentAddress(slot);if point==0xffffffffu{continue;}toSetReference(destination,point/${layout.recordWords}u+1u);` : `if fromCurrentWord(slot,8u)==0u{continue;}`}
            ${layout.shared ? '' : `var words:array<u32,${layout.recordWords}>;for(var i=0u;i<${layout.recordWords}u;i++){words[i]=fromCurrentWord(slot,i);}toStore(destination,words);`}
          }
        }
      `,
          'copy'
        ).code,
      });
      const pipeline = gpu.device.createComputePipeline({
        layout: 'auto',
        compute: { module, entryPoint: 'copy' },
      });
      const encoder = gpu.device.createCommandEncoder();
      untrack(() => previous.buffers()).forEach((source, i) => {
        const group = gpu.device.createBindGroup({
          layout: pipeline.getBindGroupLayout(0),
          entries: [source, untrack(buffers)[i]].map((buffer, binding) => ({
            binding,
            resource: { buffer },
          })),
        });
        const pass = encoder.beginComputePass({
          label: 'Copy sparse history capacity',
        });
        pass.setPipeline(pipeline);
        pass.setBindGroup(0, group);
        const groups = Math.ceil(layout.cells / 64);
        pass.dispatchWorkgroups(
          Math.min(groups, maxGroups),
          Math.ceil(groups / maxGroups)
        );
        pass.end();
      });
      gpu.device.queue.submit([encoder.finish()]);
    }
    untrack(() => previous?.dispose());
    return arena;
  });
  onCleanup(() => data()?.dispose());
  return data;
}
