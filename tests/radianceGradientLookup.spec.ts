import { expect, it } from 'vitest';
import { createGPU } from '../src/gpu';
import { pointPoolWGSL } from '../src/pointPool';
import { radianceGradientShader } from '../src/shaders/radianceGradient';

function declaration(source: string, name: string) {
  const start = source.indexOf(`fn ${name}(`);
  if (start < 0) throw Error('Missing production gradient lookup');
  let end = source.indexOf('{', start) + 1,
    depth = 1;
  while (depth && end < source.length) {
    if (source[end] === '{') depth++;
    if (source[end] === '}') depth--;
    end++;
  }
  return source.slice(start, end);
}

it('stops gradient reconstruction at the first compatible point, searching center before overlaps and later layers/views only on a miss', async () => {
  const cases = 13,
    recordsPerCase = 4,
    points = cases * recordsPerCase,
    cellsPerCase = 3 * 2 * 3 * 3,
    data = new Uint32Array(4 + points * 21),
    values = new Float32Array(data.buffer),
    cells = new Uint32Array(cases * cellsPerCase);
  data.set([points, 0, points, 0]);
  for (let scenario = 0; scenario < cases; scenario++) {
    for (let record = 0; record < recordsPerCase; record++) {
      const point = scenario * recordsPerCase + record,
        at = 4 + point * 19;
      values.set([record === 0 ? 0.8 : record === 1 ? 0.2 : 0.01, 0, 4], at);
      data[at + 3] = 1;
      values.set(
        [10 * (record + 1), 10 * (record + 1) + 1, 10 * (record + 1) + 2],
        at + 4
      );
      data[at + 7] = (2 | 0x80000000) >>> 0;
      data[at + 8] = 1;
      data[at + 9] = 4;
      data[at + 10] = 4;
      data[4 + points * 19 + point] = 1;
    }
    const first = scenario * recordsPerCase,
      cell = scenario * cellsPerCase;
    if (scenario === 0) {
      cells[cell + 4] = first + 1;
      cells[cell + 13] = first + 4;
      cells[cell + 22] = first + 3;
    } else if (scenario <= 7 || scenario === 11) {
      cells[cell + 4] = first + 1;
      cells[cell] = first + 2;
      cells[cell + 13] = first + 4;
      cells[cell + 22] = first + 3;
    } else if (scenario === 8) {
      cells[cell + 22] = first + 3;
      cells[cell + 40] = first + 4;
    } else if (scenario === 9) {
      cells[cell + 13] = first + 4;
      cells[cell + 22] = first + 3;
    } else if (scenario === 10) {
      cells[cell] = first + 2;
      cells[cell + 22] = first + 3;
    }
    const at = 4 + first * 19;
    if (scenario === 1 || scenario === 11) data[at + 3] = 7;
    if (scenario === 2) data[at + 7] = 2;
    if (scenario === 3) data[at + 9] = 3;
    if (scenario === 4) values[at] = 5;
    if (scenario === 5) values[at + 4] = NaN;
    if (scenario === 6) data[at + 8] = 0;
    if (scenario === 7) data[4 + points * 19 + first] = 0;
  }
  const gpu = await createGPU(new OffscreenCanvas(1, 1).getContext('webgpu')!),
    pool = gpu.createStorageBuffer(
      data.byteLength,
      'Gradient early-exit point fixture',
      GPUBufferUsage.COPY_DST
    ),
    cellBuffer = gpu.createStorageBuffer(
      cells.byteLength,
      'Gradient early-exit cells',
      GPUBufferUsage.COPY_DST
    ),
    output = gpu.createStorageBuffer(
      cases * 48,
      'Gradient lookup visitation counters',
      GPUBufferUsage.COPY_SRC
    ),
    readback = gpu.device.createBuffer({
      size: output.size,
      usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
    });
  gpu.device.queue.writeBuffer(pool, 0, data);
  gpu.device.queue.writeBuffer(cellBuffer, 0, cells);
  gpu.device.pushErrorScope('validation');
  try {
    const source = radianceGradientShader(19, true, false),
      pipeline = gpu.computePipeline({
        shader: (x) => `
        struct HistorySample{position:vec3f,faceIdx:u32,objectIdx:u32,frontFace:u32}
        struct Config{bounds:vec4f,pad:vec4u}
        struct RadianceGradientLookup{found:bool,radiance:vec3f}
        struct Result{value:vec4f,counts:vec4u,visited:vec4u}
        const CACHE_NONE=0xffffffffu;const MISS_OBJECT=0xffffffffu;const viewport=vec2u(16);
        const viewMatrix=mat4x4f(vec4f(1,0,0,0),vec4f(0,1,0,0),vec4f(0,0,1,0),vec4f(0,0,0,1));
        var<private> rescueConfig:Config;var<private> scenario:u32;
        var<private> cellVisits:u32;var<private> recordVisits:u32;var<private> planeVisits:u32;
        var<private> maxPlane:u32;var<private> maxLayer:u32;var<private> gradientEvaluations:u32;
        ${pointPoolWGSL(19)}
        ${x.bindVarBuffer('storage', 'pointPool:PointPool', pool)}
        ${x.bindVarBuffer('read-only-storage', 'cells:array<u32>', cellBuffer)}
        ${x.bindVarBuffer('storage', 'output:array<Result>', output)}
        fn cacheInDomain(point:HistorySample)->bool{return true;}
        fn cacheCoordinates(point:HistorySample,plane:u32,previous:bool)->vec3f{planeVisits++;return vec3f(1.5,1.5,1);}
        fn cacheGIPlaneLayers(plane:u32)->u32{return 2u;}
        fn cacheLayerSize(plane:u32,layer:u32)->vec2u{return vec2u(3);}
        fn cacheLayerXY(uv:vec2f,plane:u32,layer:u32)->vec2f{return uv;}
        fn cacheCell(plane:u32,xy:vec2u,layer:u32)->u32{return plane*18u+layer*9u+xy.x+xy.y*3u;}
        fn cacheCount(cell:u32)->u32{cellVisits++;maxPlane=max(maxPlane,cell/18u);maxLayer=max(maxLayer,(cell%18u)/9u);return u32(cells[scenario*${cellsPerCase}u+cell]!=0u);}
        fn cacheCurrentCellPoints(cell:u32)->vec2u{return vec2u(cell,0);}
        fn cacheCurrentCellPoint(range:vec2u,k:u32)->u32{recordVisits++;return cells[scenario*${cellsPerCase}u+range.x];}
        fn radianceGradientPointAt(slot:u32,value:vec3f,position:vec3f,queryPosition:vec3f,face:u32,object:u32)->vec3f{gradientEvaluations++;return value;}
        ${declaration(source, 'radianceGradientLookup')}
        @compute @workgroup_size(1) fn main(@builtin(global_invocation_id) id:vec3u){
          scenario=id.x;rescueConfig.bounds=vec4f(1,1,.01,100);rescueConfig.pad.w=3u;
          let point=HistorySample(vec3f(0,0,4),1u,2u,1u);let result=radianceGradientLookup(point);
          output[id.x]=Result(vec4f(result.radiance,f32(result.found)),vec4u(cellVisits,recordVisits,planeVisits,0),vec4u(maxPlane,maxLayer,gradientEvaluations,0));
        }
      `,
      });
    const encoder = gpu.device.createCommandEncoder();
    gpu.computePass(encoder, {}, (pass) => {
      pass.setPipeline(pipeline.pipeline);
      pipeline.bindGroups.forEach((group, index) =>
        pass.setBindGroup(index, group)
      );
      pass.dispatchWorkgroups(cases);
    });
    encoder.copyBufferToBuffer(output, readback);
    gpu.device.queue.submit([encoder.finish()]);
    await readback.mapAsync(GPUMapMode.READ);
    expect((await gpu.device.popErrorScope())?.message ?? '').toBe('');
    const raw = new Uint32Array(readback.getMappedRange()),
      floats = new Float32Array(raw.buffer);
    const counts = (scenario: number) =>
      Array.from(raw.slice(scenario * 12 + 4, scenario * 12 + 7));
    const visited = (scenario: number) =>
      Array.from(raw.slice(scenario * 12 + 8, scenario * 12 + 11));
    const value = (scenario: number) =>
      Array.from(floats.slice(scenario * 12, scenario * 12 + 4));
    expect(value(0)).toEqual([10, 11, 12, 1]);
    expect(counts(0)).toEqual([1, 1, 1]);
    expect(visited(0)).toEqual([0, 0, 1]);
    for (const scenario of [1, 2, 3, 4, 5, 6, 7, 10, 11]) {
      expect(value(scenario)).toEqual([20, 21, 22, 1]);
      expect(counts(scenario)[0]).toBeGreaterThan(1);
      expect(counts(scenario)[0]).toBeLessThanOrEqual(9);
      expect(counts(scenario)[1]).toBe(scenario === 10 ? 1 : 2);
      expect(counts(scenario)[2]).toBe(1);
      expect(visited(scenario)).toEqual([0, 0, 1]);
    }
    expect(value(8)).toEqual([30, 31, 32, 1]);
    expect(counts(8)).toEqual([19, 1, 2]);
    expect(visited(8)).toEqual([1, 1, 1]);
    expect(value(9)).toEqual([40, 41, 42, 1]);
    expect(counts(9)).toEqual([10, 1, 1]);
    expect(visited(9)).toEqual([0, 1, 1]);
    expect(value(12)).toEqual([0, 0, 0, 0]);
    expect(counts(12)).toEqual([54, 0, 3]);
    expect(visited(12)).toEqual([2, 1, 0]);
    readback.unmap();
  } finally {
    readback.destroy();
    gpu.dispose();
  }
}, 60000);

it('widens only the primary gradient gap stencil at strides 2 and 4 without scanning the interior square', async () => {
  const size = 17,
    area = size * size,
    cases = 12,
    planes = 2,
    recordsPerCase = 4,
    points = cases * recordsPerCase,
    data = new Uint32Array(4 + points * 21),
    values = new Float32Array(data.buffer),
    cellsPerCase = planes * 2 * area,
    cells = new Uint32Array(cases * cellsPerCase);
  data.set([points, 0, points, 0]);
  const assign = (
    scenario: number,
    plane: number,
    x: number,
    y: number,
    record: number,
    layer = 0
  ) => {
    cells[
      scenario * cellsPerCase +
        plane * 2 * area +
        layer * area +
        (8 + x) +
        (8 + y) * size
    ] = scenario * recordsPerCase + record + 1;
  };
  const recordAt = (scenario: number, record: number) =>
    4 + (scenario * recordsPerCase + record) * 19;
  for (let scenario = 0; scenario < cases; scenario++) {
    for (let record = 0; record < recordsPerCase; record++) {
      const point = scenario * recordsPerCase + record,
        at = recordAt(scenario, record);
      values.set([0.1 + record * 0.01, 0, 4], at);
      data[at + 3] = 1;
      values.set(
        [10 * (record + 1), 10 * (record + 1) + 1, 10 * (record + 1) + 2],
        at + 4
      );
      data[at + 7] = (2 | 0x80000000) >>> 0;
      data[at + 8] = 1;
      data[at + 9] = 4;
      data[at + 10] = 4;
      data[4 + points * 19 + point] = 1;
    }
  }
  assign(0, 0, -2, 0, 0);
  assign(1, 0, -4, 0, 0);
  assign(2, 0, -8, 0, 0);
  // Scenario 2 lies beyond the bounded stencil. Scenario 3 is entirely empty:
  // both visit 25 primary taps and nine secondary taps.
  assign(4, 0, -2, 0, 0);
  assign(4, 0, -4, 0, 1);
  assign(4, 0, 4, 0, 2);
  assign(4, 0, 4, 4, 3);
  data[recordAt(4, 0) + 3] = 7;
  data[recordAt(4, 1) + 7] = 2;
  data[recordAt(4, 2) + 9] = 3;
  assign(5, 0, -2, 0, 0);
  assign(5, 0, -4, 0, 1);
  assign(5, 0, 4, 0, 2);
  assign(5, 1, 0, 0, 3);
  values[recordAt(5, 0)] = 5;
  values[recordAt(5, 1) + 4] = NaN;
  data[recordAt(5, 2) + 8] = 0;
  // Offset three is inside the square, but is not an à-trous stencil tap.
  assign(6, 0, 3, 0, 0);
  assign(6, 1, 0, 0, 1);
  assign(7, 1, -2, 0, 0);
  assign(8, 1, -1, 0, 0);
  // A wider primary hit still terminates before a closer secondary record.
  assign(9, 0, 4, 0, 0);
  assign(9, 1, 0, 0, 1);
  values[recordAt(9, 1)] = 0.001;
  assign(10, 0, 0, 0, 0);
  assign(10, 0, -2, 0, 1);
  // Prefer an immediate deeper-layer match over a wider front-layer tap.
  assign(11, 0, -2, 0, 0);
  assign(11, 0, 0, 0, 3, 1);

  const gpu = await createGPU(new OffscreenCanvas(1, 1).getContext('webgpu')!),
    pool = gpu.createStorageBuffer(
      data.byteLength,
      'Wide gradient point fixture',
      GPUBufferUsage.COPY_DST
    ),
    cellBuffer = gpu.createStorageBuffer(
      cells.byteLength,
      'Wide gradient cell fixture',
      GPUBufferUsage.COPY_DST
    ),
    output = gpu.createStorageBuffer(
      cases * 48,
      'Wide gradient stencil counters',
      GPUBufferUsage.COPY_SRC
    ),
    readback = gpu.device.createBuffer({
      size: output.size,
      usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
    });
  gpu.device.queue.writeBuffer(pool, 0, data);
  gpu.device.queue.writeBuffer(cellBuffer, 0, cells);
  gpu.device.pushErrorScope('validation');
  try {
    const source = radianceGradientShader(19, true, false),
      pipeline = gpu.computePipeline({
        shader: (x) => `
        struct HistorySample{position:vec3f,faceIdx:u32,objectIdx:u32,frontFace:u32}
        struct Config{bounds:vec4f,pad:vec4u}
        struct RadianceGradientLookup{found:bool,radiance:vec3f}
        struct Result{value:vec4f,counts:vec4u,visited:vec4u}
        const CACHE_NONE=0xffffffffu;const MISS_OBJECT=0xffffffffu;const viewport=vec2u(16);
        const viewMatrix=mat4x4f(vec4f(1,0,0,0),vec4f(0,1,0,0),vec4f(0,0,1,0),vec4f(0,0,0,1));
        var<private> rescueConfig:Config;var<private> scenario:u32;
        var<private> cellVisits:u32;var<private> recordVisits:u32;var<private> planeVisits:u32;
        var<private> maxPlane:u32;var<private> gradientEvaluations:u32;
        var<private> primaryVisited:array<u32,${Math.ceil(area / 32)}>;
        var<private> primaryUnique:u32;var<private> primaryDuplicates:u32;var<private> primaryCenterVisits:u32;
        ${pointPoolWGSL(19)}
        ${x.bindVarBuffer('storage', 'pointPool:PointPool', pool)}
        ${x.bindVarBuffer('read-only-storage', 'cells:array<u32>', cellBuffer)}
        ${x.bindVarBuffer('storage', 'output:array<Result>', output)}
        fn cacheInDomain(point:HistorySample)->bool{return true;}
        fn cacheCoordinates(point:HistorySample,plane:u32,previous:bool)->vec3f{planeVisits++;return vec3f(8.5,8.5,1);}
        fn cacheGIPlaneLayers(plane:u32)->u32{return select(1u,2u,scenario==11u&&plane==0u);}
        fn cacheLayerSize(plane:u32,layer:u32)->vec2u{return vec2u(${size});}
        fn cacheLayerXY(uv:vec2f,plane:u32,layer:u32)->vec2f{return uv;}
        fn cacheCell(plane:u32,xy:vec2u,layer:u32)->u32{return plane*${2 * area}u+layer*${area}u+xy.x+xy.y*${size}u;}
        fn cacheCount(cell:u32)->u32{
          cellVisits++;maxPlane=max(maxPlane,cell/${2 * area}u);
          if cell<${area}u{
            let word=cell/32u;let bit=1u<<(cell%32u);
            if (primaryVisited[word]&bit)!=0u{primaryDuplicates++;}else{primaryUnique++;}
            primaryVisited[word]|=bit;if cell==${8 + 8 * size}u{primaryCenterVisits++;}
          }
          return u32(cells[scenario*${cellsPerCase}u+cell]!=0u);
        }
        fn cacheCurrentCellPoints(cell:u32)->vec2u{return vec2u(cell,0);}
        fn cacheCurrentCellPoint(range:vec2u,k:u32)->u32{recordVisits++;return cells[scenario*${cellsPerCase}u+range.x];}
        fn radianceGradientPointAt(slot:u32,value:vec3f,position:vec3f,queryPosition:vec3f,face:u32,object:u32)->vec3f{gradientEvaluations++;return value;}
        ${declaration(source, 'radianceGradientLookup')}
        @compute @workgroup_size(1) fn main(@builtin(global_invocation_id) id:vec3u){
          scenario=id.x;rescueConfig.bounds=vec4f(1,1,.01,100);rescueConfig.pad.w=${planes}u;
          let point=HistorySample(vec3f(0,0,4),1u,2u,1u);let result=radianceGradientLookup(point);
          output[id.x]=Result(vec4f(result.radiance,f32(result.found)),vec4u(cellVisits,recordVisits,planeVisits,primaryCenterVisits),vec4u(maxPlane,primaryUnique,gradientEvaluations,primaryDuplicates));
        }
      `,
      });
    const encoder = gpu.device.createCommandEncoder();
    gpu.computePass(encoder, {}, (pass) => {
      pass.setPipeline(pipeline.pipeline);
      pipeline.bindGroups.forEach((group, index) =>
        pass.setBindGroup(index, group)
      );
      pass.dispatchWorkgroups(cases);
    });
    encoder.copyBufferToBuffer(output, readback);
    gpu.device.queue.submit([encoder.finish()]);
    await readback.mapAsync(GPUMapMode.READ);
    expect((await gpu.device.popErrorScope())?.message ?? '').toBe('');
    const raw = new Uint32Array(readback.getMappedRange()),
      floats = new Float32Array(raw.buffer);
    const counts = (scenario: number) =>
      Array.from(raw.slice(scenario * 12 + 4, scenario * 12 + 7));
    const value = (scenario: number) =>
      Array.from(floats.slice(scenario * 12, scenario * 12 + 4));
    for (let scenario = 0; scenario < cases; scenario++) {
      expect(raw[scenario * 12 + 7]).toBe(1);
      expect(raw[scenario * 12 + 11]).toBe(0);
      expect(raw[scenario * 12 + 9]).toBeLessThanOrEqual(25);
    }
    for (const [scenario, visits] of [
      [0, 10],
      [1, 18],
    ] as const) {
      expect(value(scenario)).toEqual([10, 11, 12, 1]);
      expect(counts(scenario)).toEqual([visits, 1, 1]);
      expect(raw[scenario * 12 + 8]).toBe(0);
    }
    expect(value(2)).toEqual([0, 0, 0, 0]);
    expect(counts(2)).toEqual([34, 0, 2]);
    expect(value(3)).toEqual([0, 0, 0, 0]);
    expect(counts(3)).toEqual([34, 0, 2]);
    expect(raw[3 * 12 + 9]).toBe(25);
    expect(counts(3)[0]).toBeLessThan(area);
    expect(value(4)).toEqual([40, 41, 42, 1]);
    expect(counts(4)).toEqual([25, 4, 1]);
    expect(value(5)).toEqual([40, 41, 42, 1]);
    expect(counts(5)).toEqual([26, 4, 2]);
    expect(value(6)).toEqual([20, 21, 22, 1]);
    expect(counts(6)).toEqual([26, 1, 2]);
    expect(value(7)).toEqual([0, 0, 0, 0]);
    expect(counts(7)).toEqual([34, 0, 2]);
    expect(value(8)).toEqual([10, 11, 12, 1]);
    expect(counts(8)).toEqual([27, 1, 2]);
    expect(value(9)).toEqual([10, 11, 12, 1]);
    expect(counts(9)).toEqual([19, 1, 1]);
    expect(value(10)).toEqual([10, 11, 12, 1]);
    expect(counts(10)).toEqual([1, 1, 1]);
    expect(value(11)).toEqual([40, 41, 42, 1]);
    expect(counts(11)).toEqual([10, 1, 1]);
    readback.unmap();
  } finally {
    readback.destroy();
    gpu.dispose();
  }
}, 60000);
