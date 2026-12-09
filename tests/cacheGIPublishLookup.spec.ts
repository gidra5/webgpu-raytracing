import { expect, it } from 'vitest';
import { createGPU } from '../src/gpu';
import { defaultSettings } from '../src/store';
import { rescueViewLayout } from '../src/cacheViews';
import { pointPoolWGSL } from '../src/pointPool';
import { sparseHistoryLayout, sparseRecordFields } from '../src/sparseHistory';
import secondaryCacheShader from '../src/shaders/secondaryCache';
import { stableCacheGIAddress } from '../src/shaders/cacheGIStable';
import { giPriorShader } from '../src/shaders/giPrior';
import { cacheGIPublishLookup } from '../src/shaders/cacheGIPublishLookup';
import {
  cacheGIShader,
  setCacheGILookupOwnerFirst,
} from '../src/shaders/cacheGI';
import { rayCacheWGSL } from '../src/rays/cache';
import { cacheLookupPlaneWGSL } from '../src/shaders/cacheViewProjection';
import { cacheCellSignatureWGSL } from '../src/shaders/cacheCellSignature';

function declaration(source: string, name: string) {
  const first = source.indexOf(`fn ${name}(`);
  if (first < 0) throw Error('Missing production lookup');
  let end = source.indexOf('{', first) + 1;
  let depth = 1;
  while (depth && end < source.length) {
    if (source[end] === '{') depth++;
    else if (source[end] === '}') depth--;
    end++;
  }
  return source.slice(first, end);
}

it.each([13, 14])(
  'matches separate production exact/prior queries across maturity and view seams (%i words)',
  async (recordWords) => {
    const gpu = await createGPU(
      new OffscreenCanvas(1, 1).getContext('webgpu')!
    );
    const errors: string[] = [];
    gpu.device.addEventListener('uncapturederror', (event) =>
      errors.push(event.error.message)
    );
    const fields = sparseRecordFields(recordWords);
    const cases = 13;
    const capacity = 32;
    const counts = new Uint32Array(8);
    const handles = new Uint32Array(8 * capacity);
    type Candidate = {
      query: number;
      dx: number;
      value: number;
      front?: number;
      face?: number;
      birth?: number;
      updates?: number;
      updated?: number;
      marked?: boolean;
    };
    const records: Candidate[] = [];
    const add = (
      query: number,
      plane: number,
      dx: number,
      value: number,
      extra: Partial<Candidate> = {}
    ) => {
      const index = records.length;
      records.push({ query, dx, value, ...extra });
      const cell = plane * 2;
      handles[cell * capacity + counts[cell]++] = index + 1;
      return (index | 0x80000000) >>> 0;
    };
    const none = 0xffffffff;
    const exact = Array<number>(cases).fill(none);
    const prior = Array<number | undefined>(cases).fill(undefined);
    // Exact ownership ignores maturity and reference marks.
    exact[0] = add(0, 2, 0, 1, {
      birth: 0,
      updates: 0,
      updated: 0,
      marked: false,
    });
    // A seam-crossing first plane wins over a closer prior in a later plane.
    add(1, 0, -0.3, 11);
    add(1, 2, 0.01, 12);
    prior[1] = 11;
    add(2, 0, -0.1, 20, { front: 0 });
    add(2, 0, -0.05, 21, { face: 99 });
    add(2, 2, 0.2, 22);
    prior[2] = 22;
    add(3, 0, 0.01, 30, { birth: 11 });
    add(3, 0, 0.02, 31, { updates: 3 });
    add(3, 0, 0.03, 32, { updated: 0 });
    add(3, 0, 0.04, NaN);
    add(3, 0, 0.05, 34, { marked: false });
    add(3, 1, 0.3, 35);
    prior[3] = 35;
    add(4, 0, 0.5, 40);
    exact[4] = add(4, 2, 0, 41, { updates: 1 });
    // Exact search obeys owner-view and signed-plane domains; priors cross both.
    add(5, 0, 0, 50);
    prior[5] = 50;
    add(6, 3, 0, 60);
    prior[6] = 60;
    add(7, 0, 2, 70); // Outside the unchanged prior radius.
    add(8, 0, 0.1, 80);
    add(8, 2, 0.2, 81);
    prior[8] = 81;
    // Non-frozen publication accepts a mature point updated this frame or later.
    add(10, 2, 0.1, 100, { updated: 11 });
    prior[10] = 100;
    // Exact binary distances test the original plane and then slot tie order.
    add(11, 0, -0.125, 110);
    add(11, 2, 0.125, 111);
    prior[11] = 110;
    add(12, 2, -0.125, 120);
    add(12, 2, 0.125, 121);
    prior[12] = 121; // Prior ties retain the existing last-match rule.
    const poolData = new Uint32Array(4 + records.length * (recordWords + 2));
    const floats = new Float32Array(poolData.buffer);
    poolData.set([records.length, 0, records.length, 0]);
    records.forEach((record, i) => {
      const base = 4 + i * recordWords;
      floats.set([(record.query >= 11 ? 0 : 0.1) + record.dx, 0.1, 4], base);
      poolData[base + 3] = record.face ?? record.query;
      floats.set([record.value, record.value * 2, record.value * 3], base + 4);
      poolData[base + 7] = (7 | ((record.front ?? 1) << 31)) >>> 0;
      poolData[base + 8] = record.birth ?? 1;
      poolData[base + fields.state] = record.updates ?? 4;
      poolData[base + fields.state + 1] = record.updated ?? 9;
      poolData[4 + records.length * recordWords + i] = Number(
        record.marked ?? true
      );
    });
    const queries = new Uint32Array(cases * 12);
    const queryFloats = new Float32Array(queries.buffer);
    for (let i = 0; i < cases; i++) {
      queryFloats.set([i >= 11 ? 0 : 0.1, 0.1, 4], i * 12);
      queries.set([i, 7, 1], i * 12 + 3);
    }
    const buffer = (data: Uint32Array) => {
      const result = gpu.createStorageBuffer(
        data.byteLength,
        'Publication lookup fixture',
        GPUBufferUsage.COPY_DST
      );
      gpu.device.queue.writeBuffer(result, 0, data);
      return result;
    };
    const pool = buffer(poolData),
      cellCounts = buffer(counts),
      cellHandles = buffer(handles),
      points = buffer(queries);
    const output = gpu.createStorageBuffer(
      cases * 3 * 128,
      'Publication lookup results',
      GPUBufferUsage.COPY_SRC
    );
    const readback = gpu.device.createBuffer({
      size: output.size,
      usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
    });
    const layout = sparseHistoryLayout(
      [{ width: 1, height: 1, layers: 2 }],
      3,
      recordWords,
      true
    );
    // Extract the unmodified production exact-query function, then give all
    // three production queries the same tiny spatial-index/projection fixture.
    const exactLookup = declaration(
      secondaryCacheShader(
        defaultSettings,
        {
          primaryLayout: layout,
          sparseLayout: layout,
          nativeLayout: rescueViewLayout(defaultSettings, 1, 1),
          slots: 0,
          sourceSlots: 0,
          offerPrimary: 0,
          offerSlots: 0,
          metadataPrimary: 0,
          metadataAuxiliary: 0,
          metadataSlots: 0,
          freshSlots: 0,
          primaryFresh: 0,
          queueSlots: 0,
          recordWords,
          cells: 0,
          primarySlots: 6,
          inverseSlots: 0,
          capacity: 3,
          retentionDiagnostics: false,
          diagnosticCapacity: 0,
          independentOwners: false,
          backwardOnly: false,
          neighborCapacity: 1,
          graceCapacity: 1,
          inlineVisibility: false,
        },
        65535
      ),
      'cacheFindExact'
    );
    const settings = {
      ...defaultSettings,
      gi: { ...defaultSettings.gi, enabled: true },
      reprojection: {
        layerResolutionScale: 1,
        ...defaultSettings.reprojection,
        secondaryViews: true,
      },
    };
    setCacheGILookupOwnerFirst(true);
    const lookupSource = cacheGIShader(settings, {
      primarySlots: 6,
      recordWords,
      primaryFresh: 0,
      queueSlots: 0,
    });
    const lookupStruct = lookupSource.match(/struct GILookup\{[^}]+\}/)![0];
    const nearestLookup = declaration(lookupSource, 'giLookupResult');
    let originalLookup: string;
    setCacheGILookupOwnerFirst(false);
    try {
      originalLookup = declaration(
        cacheGIShader(settings, {
          primarySlots: 6,
          recordWords,
          primaryFresh: 0,
          queueSlots: 0,
        }),
        'giLookupResult'
      );
    } finally {
      setCacheGILookupOwnerFirst(false);
    }
    expect(nearestLookup).toContain('cacheLookupPlane(visit,ownerView)');
    expect(originalLookup!).not.toContain('cacheLookupPlane(');
    originalLookup = originalLookup!.replace(
      'fn giLookupResult(',
      'fn giLookupOriginal('
    );
    const cachedRadiance = declaration(
      rayCacheWGSL(settings, 1, 2, true, 1),
      'rayCachedRadiance'
    );
    try {
      const pipeline = gpu.computePipeline({
        shader: (x) => `
        struct HistorySample{position:vec3f,faceIdx:u32,objectIdx:u32,frontFace:u32,contribution:vec3f}
        struct Ray{pos:vec3f,dir:vec3f}struct BVHIntersectionResult{hit:bool,barycentric:vec3f,faceIdx:u32,objectIdx:u32}
        struct Geometry{position:vec3f,depth:f32,faceIdx:u32,objectIdx:u32}struct RayCachedRadiance{found:bool,radiance:vec3f}
        struct Parameters{warmStart:u32}struct Frame{counter:u32}struct Config{bounds:vec4f,pad:vec4u}struct PlaneConfig{plane:u32}
        struct Result{metadata:vec4u,combined:vec4f,separate:vec4f,nearest:vec4u,radiance:vec4f,position:vec4f,incoming:vec4f,equivalent:vec4u}
        const CACHE_NONE=0xffffffffu;const MISS_OBJECT=0xffffffffu;const viewport=vec2u(16);const f32max=3.402823e38;
        const viewMatrix=mat4x4f(vec4f(1,0,0,0),vec4f(0,1,0,0),vec4f(0,0,1,0),vec4f(0,0,0,1));
        const cachePlaneKinds=array<vec4u,4>(vec4u(0),vec4u(0),vec4u(1,0,0,0),vec4u(1,0,0,0));
        const cacheViewPlaneRanges=array<vec2u,6>(vec2u(0,2),vec2u(2,2),vec2u(0),vec2u(0),vec2u(0),vec2u(0));
        ${cacheLookupPlaneWGSL}
        var<private> giParameters:Parameters;var<private> frame:Frame;var<private> rescueConfig:Config;var<private> selectedQuery:u32;var<private> giNodesReady:bool;var<private> nearestMode:bool;
        ${pointPoolWGSL(recordWords)}
        ${x.bindVarBuffer('storage', 'pointPool:PointPool', pool)}
        ${x.bindVarBuffer('read-only-storage', 'cellCounts:array<u32>', cellCounts)}
        ${x.bindVarBuffer('read-only-storage', 'handles:array<u32>', cellHandles)}
        ${x.bindVarBuffer('read-only-storage', 'queries:array<HistorySample>', points)}
        ${x.bindVarBuffer('storage', 'output:array<Result>', output)}
        fn rescueLocal(position:vec3f)->vec3f{return position;}
        fn cacheViewOwner(position:vec3f,extent:vec2f)->u32{return select(0u,1u,position.x>=0.);}
        fn cacheViewPoint(position:vec3f,view:u32)->vec3f{return position;}
        fn cachePlaneConfig(plane:u32,previous:bool)->PlaneConfig{return PlaneConfig(plane);}
        fn cachePlaneAcceptsView(plane:u32,view:u32)->bool{return cachePlaneKinds[plane].x==view;}
        fn cachePlaneAcceptsLocal(plane:u32,local:vec3f,config:PlaneConfig)->bool{return (plane%2u==0u)==(local.y>=0.);}
        fn cacheCoordinatesLocal(local:vec3f,plane:u32,config:PlaneConfig)->vec3f{return vec3f(.5,.5,1);}
        fn cachePlaneDistanceLowerBound(local:vec3f,plane:u32,config:PlaneConfig)->f32{return select(0.,1000.,!nearestMode&&(selectedQuery==0u||(selectedQuery==8u&&plane==0u)));}
        fn cachePlaneDistanceTolerance(local:vec3f,config:PlaneConfig)->f32{return 0.;}
        fn cacheKind(plane:u32)->u32{return plane;}
        fn cacheDepthInterval(cell:u32)->vec3f{return vec3f(0,1,1);}
        fn cacheCellDepthDistanceLowerBound(local:vec3f,kind:u32,range:vec3f)->f32{return select(0.,1000.,!nearestMode&&selectedQuery==0u);}
        fn cacheGIPlaneSize(plane:u32)->vec2u{return vec2u(1);}fn cacheGIPlaneLayers(plane:u32)->u32{return 2u;}
        fn cacheLayerSize(plane:u32,layer:u32)->vec2u{return vec2u(1);}fn cacheLayerXY(xy:vec2f,plane:u32,layer:u32)->vec2f{return xy;}
        fn cacheCell(plane:u32,xy:vec2u,layer:u32)->u32{return plane*2u+layer;}
        fn cacheBase(cell:u32)->u32{return cell*${capacity}u;}fn cacheCount(cell:u32)->u32{return cellCounts[cell];}
        fn cachePackedCounts(cell:u32)->u32{return cellCounts[cell];}
        ${cacheCellSignatureWGSL}
        fn cacheCurrentCellPoints(cell:u32)->vec2u{return vec2u(cacheBase(cell),0);}
        fn cacheCurrentCellPoint(range:vec2u,k:u32)->u32{return handles[range.x+k];}
        fn cacheCurrentPointHandle(slot:u32)->u32{return handles[slot];}
        fn cacheInDomain(point:HistorySample)->bool{return true;}
        fn worldNormalForGeometry(geometry:Geometry)->vec3f{return vec3f(0,0,1);}
        // Cached radiance is reconstructed at the query. A location-dependent
        // emitter verifies subtraction at that query, with matching identity.
        fn giEmission(point:HistorySample)->vec3f{return vec3f(point.position.xy+vec2f(f32(point.faceIdx),f32(point.objectIdx))*.01,f32(point.frontFace)*.01);}
        fn auxSparseDecode(words:array<u32,${recordWords}>)->HistorySample{return HistorySample(bitcast<vec3f>(vec3u(words[0],words[1],words[2])),words[3],words[7]&0x7fffffffu,words[7]>>31u,bitcast<vec3f>(vec3u(words[4],words[5],words[6])));}
        ${exactLookup}${stableCacheGIAddress(recordWords)}${giPriorShader(true, true)}${cacheGIPublishLookup(recordWords, true)}
        ${lookupStruct}${nearestLookup}${originalLookup!}${cachedRadiance}
        @compute @workgroup_size(1)fn main(@builtin(global_invocation_id) id:vec3u){
          selectedQuery=id.x%${cases}u;let mode=id.x/${cases}u;giParameters.warmStart=select(1u,0u,mode==2u);frame.counter=select(10u,0u,mode==1u);
          rescueConfig.bounds=vec4f(1,1,.01,100);rescueConfig.pad.w=4u;let point=queries[selectedQuery];
          nearestMode=false;let combined=giFindPublish(point);let exact=giFind(point);let separate=giRetainedPrior(point,false);
          let hit=BVHIntersectionResult(true,vec3f(0),point.faceIdx,point.objectIdx);let ray=Ray(point.position,vec3f(0,0,-1));
          nearestMode=true;let lookup=giLookupResult(hit,ray);let original=giLookupOriginal(hit,ray);let incoming=rayCachedRadiance(hit,ray);
          output[id.x]=Result(vec4u(combined.slot,exact,u32(combined.priorFound),u32(separate.found)),vec4f(combined.prior,0),vec4f(separate.radiance,0),
            vec4u(lookup.slot,lookup.reason,lookup.frontFace,u32(incoming.found)),vec4f(lookup.radiance,0),vec4f(lookup.position,0),vec4f(incoming.radiance,0),
            vec4u(u32(lookup.slot==original.slot),u32(all(lookup.radiance==original.radiance)),u32(all(lookup.position==original.position)),u32(lookup.frontFace==original.frontFace)));
        }
      `,
      });
      const encoder = gpu.device.createCommandEncoder();
      gpu.computePass(encoder, {}, (pass) => {
        pass.setPipeline(pipeline.pipeline);
        pipeline.bindGroups.forEach((group, i) => pass.setBindGroup(i, group));
        pass.dispatchWorkgroups(cases * 3);
      });
      encoder.copyBufferToBuffer(output, readback);
      gpu.device.queue.submit([encoder.finish()]);
      await readback.mapAsync(GPUMapMode.READ);
      const mapped = readback.getMappedRange();
      const integers = new Uint32Array(mapped);
      const values = new Float32Array(mapped);
      // Report initialization/dispatch validation before zero-filled results
      // can disguise a fixture failure as an exact-query mismatch.
      expect(errors).toEqual([]);
      for (let mode = 0; mode < 3; mode++)
        for (let i = 0; i < cases; i++) {
          const at = (mode * cases + i) * 32;
          expect(
            Array.from(integers.slice(at + 28, at + 32)),
            `visit-order equivalence case ${i}`
          ).toEqual([1, 1, 1, 1]);
          let best = none;
          let separation = Infinity;
          records.forEach((record, index) => {
            if (
              (record.face ?? record.query) !== i ||
              (record.front ?? 1) !== 1 ||
              !(record.marked ?? true) ||
              (record.birth ?? 1) === 0 ||
              (record.updated ?? 9) === 0 ||
              !Number.isFinite(record.value)
            )
              return;
            const distance = Math.abs(
              Math.fround(floats[4 + index * recordWords] - queryFloats[i * 12])
            );
            if (distance < separation) {
              separation = distance;
              best = index;
            }
          });
          expect(integers[at + 12], `nearest slot case ${i}`).toBe(
            best === none ? none : (best | 0x80000000) >>> 0
          );
          expect(integers[at + 15]).toBe(Number(best !== none));
          if (best !== none) {
            const base = 4 + best * recordWords;
            expect(integers[at + 14]).toBe(1);
            expect(Array.from(values.slice(at + 16, at + 19))).toEqual(
              Array.from(floats.slice(base + 4, base + 7))
            );
            expect(Array.from(values.slice(at + 20, at + 23))).toEqual(
              Array.from(floats.slice(base, base + 3))
            );
            const emission = [(i >= 11 ? 0 : 0.1) + i * 0.01, 0.1 + 0.07, 0.01];
            emission.forEach((value, c) =>
              expect(values[at + 24 + c]).toBeCloseTo(
                floats[base + 4 + c] - value,
                4
              )
            );
          }
          expect(integers[at], `fused exact case ${i}, mode ${mode}`).toBe(
            exact[i]
          );
          expect(integers[at + 1]).toBe(exact[i]);
          if (exact[i] !== none) continue;
          const expected = mode === 0 ? prior[i] : undefined;
          expect(integers[at + 2]).toBe(Number(expected !== undefined));
          expect(integers[at + 3]).toBe(integers[at + 2]);
          expect(Array.from(values.slice(at + 4, at + 7))).toEqual(
            Array.from(values.slice(at + 8, at + 11))
          );
          if (expected !== undefined)
            expect(Array.from(values.slice(at + 4, at + 7))).toEqual([
              expected,
              expected * 2,
              expected * 3,
            ]);
        }
      readback.unmap();
      expect(errors).toEqual([]);
    } finally {
      for (const resource of [
        pool,
        cellCounts,
        cellHandles,
        points,
        output,
        readback,
      ])
        resource.destroy();
      gpu.dispose();
    }
  },
  60000
);
