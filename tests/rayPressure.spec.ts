import { expect, it } from 'vitest';
import { createRoot } from 'solid-js';
import { createGPU, type PipelineBuilder } from '../src/gpu';
import { createPointPool } from '../src/pointPool';
import { rayPressureWGSL } from '../src/rays/pressure';
import { PATCH_WORDS } from '../src/gaussian';
import { removeSpecularSlotWGSL } from '../src/shaders/specularAdmission';
import { sampleOrderWGSL } from '../src/shaders/sampleHistory';
import { sparseRecordFields } from '../src/sparseHistory';
import { SampleRetention } from '../src/store';

it.each([
  { surplus: false, budget: 64 },
  { surplus: true, budget: 64 },
  { surplus: true, budget: 1 },
])(
  'recycles full-pool slots, preserving queries and single-coverage Gaussian cells (surplus=$surplus, budget=$budget)',
  async ({ surplus, budget }) => {
    const releasedCount = surplus ? Math.min(2, budget) : 2;
    const gpu = await createGPU(
      new OffscreenCanvas(1, 1).getContext('webgpu')!
    );
    let stop = () => {};
    const words = PATCH_WORDS,
      fields = sparseRecordFields(words),
      pool = createRoot((dispose) => {
        stop = dispose;
        return createPointPool(gpu, () => words, { initialCapacity: 5 });
      })()!;
    const errors: string[] = [];
    gpu.device.addEventListener('uncapturederror', (e) =>
      errors.push(e.error.message)
    );
    const cells = gpu.createStorageBuffer(
        20 * 4,
        'Pressure fixture cells',
        GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST
      ),
      input = gpu.createStorageBuffer(
        28,
        'Pressure fixture classification',
        GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST
      ),
      priorities = gpu.createStorageBuffer(
        20,
        'Pressure fixture control',
        GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST
      ),
      reused = gpu.createStorageBuffer(
        8,
        'Recycled handles',
        GPUBufferUsage.COPY_SRC
      );
    const raw = new Uint32Array(pool.byteLength / 4),
      f = new Float32Array(raw.buffer);
    raw.set([5, 0, 5, 0]);
    for (let p = 0; p < 5; p++) {
      const at = 4 + p * words;
      f[at] = !surplus && p < 2 ? 10 : 10 + p;
      f[at + 2] = -1;
      raw[at + 3] = !surplus && p < 2 ? 2 : 0;
      raw[at + 7] = 1;
      raw[at + 8] = p + 1;
      f[at + fields.direction + 10] = 1;
      raw[4 + 5 * words + p] = 1;
    }
    f[4 + 3 * words] = 0;
    // The fourth patch is the only sample covering pixel two.
    const state = new Uint32Array(20);
    if (surplus) {
      state.set([1, 0, 0, 2, 0, 0, 3, 0, 0, 4, 0, 0, 5, 0, 0]);
      state.set([1, 1, 1, 1, 1], 15);
    } else {
      state.set([1, 2, 0, 3, 0, 0, 4, 0, 0, 5, 0, 0, 0, 0, 0]);
      state.set([0x101, 1, 1, 1, 0], 15);
    }
    gpu.device.queue.writeBuffer(pool.buffer(), 0, raw);
    gpu.device.queue.writeBuffer(cells, 0, state);
    gpu.device.queue.writeBuffer(
      input,
      0,
      new Uint32Array([surplus ? 3 : 1, 1, 1, 0, 0, 0, 0])
    );
    const shader = (x: PipelineBuilder) => `
      ${pool.shader(x)}
      struct HistorySample{position:vec3f,faceIdx:u32,objectIdx:u32,frontFace:u32,directionOutgoing:vec3f,birth:u32,priority:u32}
      struct Control{initialCursor:atomic<u32>,initialDone:u32,reserved:array<u32,1>,pressureRemaining:atomic<u32>,plannedRefinements:u32}
      struct Priorities{control:Control}
      struct Input{inverse:array<atomic<u32>,3>,transientControl:array<u32,4>}
      ${x.bindVarBuffer('storage', 'rayPriorities:Priorities', priorities)}
      ${x.bindVarBuffer('storage', 'rescueInput:Input', input)}
      ${x.bindVarBuffer('storage', 'cells:array<u32,20>', cells)}
      ${x.bindVarBuffer('storage', 'reused:array<u32,2>', reused)}
      const CACHE_NONE=0xffffffffu;const CACHE_PRIMARY_CELLS=5u;const CACHE_AUX_CELLS=0u;
      const CONNECTION_CLOSED=0x40000000u;const CONNECTION_RESOLVED=0x80000000u;
      const pressureBudget=vec4u(${budget},0,0,0);
      const viewportf=vec2f(3,1);const SAMPLE_CAPACITY=3u;
      fn rescueInvocation(id:vec3u)->u32{return id.x+id.y*256u*64u;}
      fn cacheQuerySample(slot:u32)->HistorySample{return cacheCurrent(slot);}
      fn rayCoverageTotal()->f32{return select(${surplus ? 4 : 1}.,0.,rayPriorities.control.initialDone==1u);}
      fn rayRefinementTotal()->f32{return select(0.,1.,rayPriorities.control.initialDone==2u);}
      fn directionalSameView(s:HistorySample)->bool{return all(s.directionOutgoing==vec3f(0,0,1));}
      fn projectHistorySample(s:HistorySample)->vec3f{
        if s.birth==4u{return vec3f(2.5,.5,1);}
        if s.birth==5u{return vec3f(1.5,.5,1);}
        return vec3f(.5,.5,1);
      }
      fn displayPeel(pixel:vec2u)->u32{return 1u;}
      struct Surface{face:u32,object:u32}
      fn primaryRasterSurface(pixel:vec2u,layer:u32)->Surface{return Surface(select(0u,3u,layer==0u),1u);}
      fn cacheBase(cell:u32)->u32{return cell*3u;}
      fn cacheCounts(cell:u32)->vec3u{let n=cells[15u+cell];return vec3u(n&255u,(n>>8u)&255u,n>>16u);}
      fn cacheCount(cell:u32)->u32{let n=cacheCounts(cell);return n.x+n.y+n.z;}
      fn cacheSetCounts(cell:u32,n:vec3u){cells[15u+cell]=n.x|(n.y<<8u)|(n.z<<16u);}
      fn cachePointHandle(slot:u32,current:bool)->u32{return cells[slot];}
      fn cacheReference(cell:u32,k:u32,point:u32){cells[cell*3u+k]=point;if point!=0u{pointPoolMark(point-1u);}}
      fn cacheCurrent(slot:u32)->HistorySample{
        let at=(cells[slot]-1u)*${words}u;var s:HistorySample;
        s.position=bitcast<vec3f>(vec3u(pointPoolLoad(at),pointPoolLoad(at+1u),pointPoolLoad(at+2u)));
        s.faceIdx=pointPoolLoad(at+3u);s.objectIdx=pointPoolLoad(at+7u);s.frontFace=1u;
        s.birth=pointPoolLoad(at+8u);s.directionOutgoing=vec3f(0,0,1);return s;
      }
      fn patchSurface(a:HistorySample,b:HistorySample)->bool{return a.objectIdx==b.objectIdx&&a.faceIdx==b.faceIdx&&a.frontFace==b.frontFace;}
      ${sampleOrderWGSL(SampleRetention.ReplaceOldest)}${removeSpecularSlotWGSL}
      ${rayPressureWGSL(words, 64, 1, true)}
      @compute @workgroup_size(64) fn allocate(@builtin(global_invocation_id) id:vec3u){if id.x<${releasedCount}u{reused[id.x]=pointPoolAllocate();}}
    `;
    async function dispatch(entryPoint: string) {
      const p = await gpu.computePipelineAsync({ shader, entryPoint });
      const e = gpu.device.createCommandEncoder();
      gpu.computePass(e, {}, (pass) => {
        pass.setPipeline(p.pipeline);
        p.bindGroups.forEach((g, i) => pass.setBindGroup(i, g));
        pass.dispatchWorkgroups(1);
      });
      gpu.device.queue.submit([e.finish()]);
      await gpu.device.queue.onSubmittedWorkDone();
    }
    async function read(buffer: GPUBuffer) {
      const result = gpu.device.createBuffer({
        size: buffer.size,
        usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
      });
      try {
        const e = gpu.device.createCommandEncoder();
        e.copyBufferToBuffer(buffer, 0, result, 0, buffer.size);
        gpu.device.queue.submit([e.finish()]);
        await result.mapAsync(GPUMapMode.READ);
        return new Uint32Array(result.getMappedRange()).slice();
      } finally {
        result.destroy();
      }
    }
    try {
      // A positive refinement tree reserves three of four jobs. A single
      // available job still gets a chance to cover a hole.
      gpu.device.queue.writeBuffer(priorities, 4, new Uint32Array([2]));
      await dispatch('rayPreparePressure');
      expect(Array.from((await read(priorities)).slice(3))).toEqual([
        1,
        surplus && budget > 1 ? 3 : 0,
      ]);
      gpu.device.queue.writeBuffer(priorities, 4, new Uint32Array([1]));
      await dispatch('rayPreparePressure');
      expect((await read(priorities))[4]).toBe(0);
      await dispatch('rayReleasePressure');
      expect(new Uint32Array(await pool.readBytes(0, 16))[1]).toBe(0);
      expect((await read(input))[0]).toBe(surplus ? 3 : 1);
      // Start without classified destinations and build approximate counts
      // from the selected raster peel. A sole covering patch is never a donor.
      gpu.device.queue.writeBuffer(input, 0, new Uint32Array(3));
      gpu.device.queue.writeBuffer(priorities, 4, new Uint32Array([0]));
      await dispatch('rayPreparePressure');
      await dispatch('rayCountPressure');
      expect((await read(input))[0]).toBe(surplus ? 3 : 1);
      await dispatch('rayReleasePressure');
      if (surplus)
        expect(new Uint32Array(await pool.readBytes(0, 16))[1]).toBe(0);
      await dispatch('rayReleaseSurplus');
      const released = new Uint32Array(await pool.readBytes());
      expect(released[1]).toBe(releasedCount);
      expect(released[0]).toBe(5);
      expect(released[4 + 5 * words + 3] & 1).toBe(1); // Last observation of pixel two.
      expect(released[4 + 5 * words + 4] & 1).toBe(1); // Last observation of pixel one.
      const classification = await read(input);
      expect(classification[0]).toBe(surplus ? 3 - releasedCount : 1); // Concurrent writers preserve N.
      expect(classification[1]).toBe(1);
      expect(classification[2]).toBe(1);
      const after = await read(cells);
      const handles = Array.from(after.slice(0, 15)).filter(Boolean);
      expect(handles).toHaveLength(5 - releasedCount);
      expect(new Set(handles).size).toBe(5 - releasedCount);
      if (!surplus) {
        expect(released[4 + 5 * words] & 1).toBe(0);
        expect(released[4 + 5 * words + 1] & 1).toBe(0);
      }
      await dispatch('allocate');
      const ids = Array.from((await read(reused)).slice(0, releasedCount));
      expect(new Set(ids).size).toBe(releasedCount);
      for (const id of ids) expect(handles).not.toContain(id + 1);
      expect(new Uint32Array(await pool.readBytes(0, 16)).slice(0, 3)).toEqual(
        new Uint32Array([5, 0, 5])
      );
      expect(errors).toEqual([]);
    } finally {
      stop();
      cells.destroy();
      input.destroy();
      priorities.destroy();
      reused.destroy();
      gpu.dispose();
    }
  },
  60000
);
