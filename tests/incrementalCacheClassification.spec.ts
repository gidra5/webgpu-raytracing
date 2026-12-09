import { expect, it } from 'vitest';
import { vec3 } from 'gl-matrix';
import { createGPU, type GPUContext, type PipelineBuilder } from '../src/gpu';
import { createRenderer } from '../src/render';
import { defaultSettings, SampleRetention } from '../src/store';
import { setIncrementalCacheClassification } from '../src/secondaryCache';
import { setRayCacheAdmissionFrozen } from '../src/rays/settings';
import { pointPoolWGSL } from '../src/pointPool';
import {
  sparseHistoryLayout,
  sparseRecordFields,
  sparseSampleCodec,
} from '../src/sparseHistory';
import secondaryCacheShader from '../src/shaders/secondaryCache';
import { cacheGIShader } from '../src/shaders/cacheGI';
import { cacheCellSignatureWGSL } from '../src/shaders/cacheCellSignature';
import { samplingHash } from '../src/sampling/types';
import {
  cachePresentationLayout,
  cachePresentationShader,
} from '../src/shaders/cachePresentation';
import { createTestState } from './support/appState';
import { wall } from './support/secondaryScene';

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

function storage(gpu: GPUContext, bytes: number) {
  return gpu.device.createBuffer({
    size: bytes,
    usage:
      GPUBufferUsage.STORAGE |
      GPUBufferUsage.COPY_DST |
      GPUBufferUsage.COPY_SRC,
  });
}

it.each([false, true])(
  'matches full classification after incremental batches, slot shifts and camera movement (GI=%s)',
  async (gi) => {
    const gpu = await createGPU(
      new OffscreenCanvas(1, 1).getContext('webgpu')!
    );
    const errors: string[] = [];
    gpu.device.addEventListener('uncapturederror', (event) =>
      errors.push(event.error.message)
    );
    const settings = structuredClone(defaultSettings);
    settings.gi.enabled = gi;
    settings.gBuffer = {
      ...settings.gBuffer,
      samples: 1,
      neighborSamples: 1,
      graceSamples: 1,
      layers: 2,
      policy: SampleRetention.KeepFirst,
    };
    settings.reprojection.secondaryViews = false;
    const words = gi ? 13 : 9,
      fields = sparseRecordFields(words);
    const pixels = 4,
      outputs = 2,
      destinations = pixels * outputs,
      poolCapacity = 12,
      freshSlots = 8,
      slots = destinations * 3;
    const metadata = 1 + poolCapacity + freshSlots;
    const inverseWord = 4,
      destinationWord = inverseWord + destinations * 2,
      ownerWord = destinationWord + metadata;
    const cellCountsWord = ownerWord + metadata + slots + 16;
    const inputWords = Math.ceil((cellCountsWord + destinations * 2) / 4) * 4;
    const presentation = cachePresentationLayout(destinations);
    const layout = sparseHistoryLayout(
      [{ width: pixels, height: 1, layers: outputs }],
      3,
      words,
      true
    );
    const generated = secondaryCacheShader(
      settings,
      {
        primaryLayout: layout,
        sparseLayout: layout,
        slots: 0,
        sourceSlots: slots + freshSlots,
        offerPrimary: 0,
        offerSlots: slots,
        metadataPrimary: poolCapacity,
        metadataAuxiliary: 0,
        metadataSlots: metadata,
        freshSlots,
        primaryFresh: freshSlots,
        queueSlots: 0,
        recordWords: words,
        cells: 0,
        primarySlots: slots,
        inverseSlots: destinations,
        capacity: 3,
        retentionDiagnostics: false,
        diagnosticCapacity: 0,
        independentOwners: false,
        backwardOnly: false,
        neighborCapacity: 1,
        graceCapacity: 1,
        inlineVisibility: false,
        presentation,
      },
      65535
    );
    const helpers = [
      'rescueClassifySample',
      'rescueClassifyOne',
      'rescueClassifyCoverage',
      'rescueClassifyNewPoints',
    ]
      .map((name) =>
        declaration(generated, name).replace(
          `fn ${name}(`,
          `fn production_${name}(`
        )
      )
      .join('\n')
      .replaceAll(
        /\brescueClassifySample\(/g,
        'production_rescueClassifySample('
      )
      .replaceAll(/\brescueClassifyOne\(/g, 'production_rescueClassifyOne(');
    const giSource = cacheGIShader(settings, {
      primarySlots: slots,
      recordWords: words,
      primaryFresh: freshSlots,
      queueSlots: 0,
    });
    const displayFlags = ['giDisplayLayer', 'giDisplayFlags']
      .map((name) => declaration(giSource, name))
      .join('\n');
    const pool = storage(gpu, 16 + poolCapacity * (words + 2) * 4);
    const handles = storage(gpu, slots * 4);
    const parameters = gpu.createUniformBuffer(
      16,
      'Classification fixture camera'
    );
    const readback = gpu.device.createBuffer({
      size: 2 * (inputWords * 4 + destinations * 16),
      usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
    });
    const banks = Array.from({ length: 2 }, () => ({
      input: storage(gpu, inputWords * 4),
      output: storage(gpu, destinations * 16),
      scratch: storage(gpu, Math.max(4, presentation.words * 4)),
      savedCounts: storage(gpu, destinations * 4),
    }));
    const packedCellCounts = banks.map(() => new Uint32Array(destinations));
    let indexedCells: number[][] = Array.from(
      { length: destinations },
      () => []
    );
    type Point = {
      x: number;
      z: number;
      face: number;
      front: number;
      value: number;
      pending?: boolean;
    };
    const points: Point[] = [
      { x: 0.25, z: 1, face: 0, front: 1, value: 1 },
      { x: 1.25, z: 1, face: 1, front: 1, value: 2 },
      { x: 0.35, z: 1, face: 0, front: 1, value: 3 },
      { x: 2.25, z: 1, face: 1, front: 0, value: 4 },
      { x: 3.25, z: 1, face: 0, front: 1, value: 5 },
      { x: -1, z: 1, face: 1, front: 1, value: 6 },
      { x: 2.5, z: -1, face: 0, front: 1, value: 7 },
      { x: 1.5, z: 1, face: 1, front: 1, value: 8, pending: true },
      { x: 1.75, z: 1, face: 0, front: 1, value: 9 },
    ];
    const active = new Set<number>();
    let camera = { shift: 0, flip: 0, counter: 4, motion: 0 };
    const writeCamera = () => {
      const values = new Uint32Array([
        0,
        camera.flip,
        camera.counter,
        camera.motion,
      ]);
      new Float32Array(values.buffer)[0] = camera.shift;
      gpu.device.queue.writeBuffer(parameters, 0, values);
    };
    const admit = (index: number, marked = true) => {
      const point = points[index],
        record = new Uint32Array(words),
        values = new Float32Array(record.buffer);
      values.set([point.x, 0.5, point.z]);
      record[3] = point.face;
      values.set([point.value, point.value * 2, point.value * 3], 4);
      record[7] = (1 | (point.front << 31)) >>> 0;
      record[8] = 1;
      if (gi) {
        record[fields.state] = 1;
        record[fields.state + 1] = point.pending ? 0 : 1;
        record[fields.flags] = point.pending ? 1 : 0;
      }
      gpu.device.queue.writeBuffer(pool, 16 + index * words * 4, record);
      gpu.device.queue.writeBuffer(
        pool,
        16 + poolCapacity * words * 4 + index * 4,
        new Uint32Array([Number(marked)])
      );
      if (marked) active.add(index);
    };
    const colors = (index: number, value: number) => {
      points[index].value = value;
      gpu.device.queue.writeBuffer(
        pool,
        16 + (index * words + 4) * 4,
        new Float32Array([value, value * 2, value * 3])
      );
    };
    const indexCells = (lists: number[][]) => {
      const ids = new Uint32Array(slots);
      lists.forEach((list, cell) => {
        list.forEach((point, k) => (ids[cell * 3 + k] = point + 1));
      });
      banks.forEach((bank, bankIndex) => {
        const packed = packedCellCounts[bankIndex];
        for (let cell = 0; cell < destinations; cell++) {
          const list = lists[cell] ?? [],
            before = indexedCells[cell],
            changed =
              list.length !== before.length ||
              list.some((point, k) => point !== before[k]),
            own = Math.min(1, list.length),
            neighbors = Math.min(1, Math.max(0, list.length - 1)),
            grace = Math.max(0, list.length - 2);
          // Rewriting a cell's references invalidates its signature even when
          // its own/neighbor/grace counts have not changed.
          packed[cell] =
            (changed ? 0 : packed[cell] & 0xff000000) |
            own |
            (neighbors << 8) |
            (grace << 16);
        }
        gpu.device.queue.writeBuffer(
          bank.input,
          (cellCountsWord + destinations) * 4,
          packed
        );
      });
      indexedCells = Array.from({ length: destinations }, (_, cell) => [
        ...(lists[cell] ?? []),
      ]);
      gpu.device.queue.writeBuffer(handles, 0, ids);
    };
    const creators = (values: number[]) => {
      const states = new Uint32Array(freshSlots);
      states.set(values);
      for (const bank of banks)
        gpu.device.queue.writeBuffer(
          bank.input,
          (ownerWord + 1 + poolCapacity) * 4,
          states
        );
    };
    const build = (bank: (typeof banks)[number]) => (x: PipelineBuilder) => `
    struct GIState{updates:u32,lastUpdate:u32,owner:u32,flags:u32}
    struct HistorySample{position:vec3f,contribution:vec3f,faceIdx:u32,objectIdx:u32,birth:u32,priority:u32,weight:f32,frontFace:u32,gi:GIState,giError:f32}
    struct Input{metadata:vec4u,inverse:array<atomic<u32>,${destinations}>,offerCounts:array<atomic<u32>,${destinations}>,destinations:array<u32,${metadata}>,ownerStates:array<u32,${metadata}>,transient:array<atomic<u32>,${slots}>,stats:array<atomic<u32>,16>,cellCounts:array<u32,${destinations * 2}>}
    struct Frame{counter:u32,motion:u32}struct Camera{shift:f32,flip:u32,counter:u32,motion:u32}
    struct RescueConfig{pad:vec4u}
    const CACHE_NONE=0xffffffffu;const MISS_OBJECT=0xffffffffu;const GI_SECONDARY=1u;const CACHE_PRIMARY_CELLS=${destinations}u;const CACHE_AUX_CELLS=0u;const CACHE_SOURCE_COUNT=${slots}u;const CACHE_INPUT_COUNT=${slots + freshSlots}u;
    const viewport=vec2u(${pixels},1);const viewportf=vec2f(viewport);
    var<private> frame:Frame;var<private> counter:u32;var<private> cacheBoundPoint:u32;var<private> rescueConfig:RescueConfig;
    var<private> cacheDisplay:bool;var<private> cacheBackgroundReady:bool;var<private> cacheDisplayPixel:vec2u;var<private> cacheDisplayLayer:u32;
    var<private> cacheSum:vec3f;var<private> cacheWeight:f32;var<private> cacheRepresentative:u32;var<private> cacheExpected:u32;
    ${pointPoolWGSL(words)}${sparseSampleCodec('fixture', words)}${cacheCellSignatureWGSL}
    ${x.bindVarBuffer('storage', 'pointPool:PointPool', pool)}
    ${x.bindVarBuffer('storage', 'rescueInput:Input', bank.input)}
    ${x.bindVarBuffer('read-only-storage', 'handles:array<u32>', handles)}
    ${x.bindVarBuffer('storage', 'presented:array<vec4f>', bank.output)}
    ${x.bindVarBuffer('storage', 'presentationScratch:array<u32>', bank.scratch)}
    ${x.bindVarBuffer('uniform', 'camera:Camera', parameters)}
    fn init(){frame=Frame(camera.counter,camera.motion);}
    // This synthetic camera shifts projected coordinates, not a real pinhole
    // pose. The separate real-BVH rotation fixture tests segment-proof reuse.
    fn reuseRotationLayerZero(sample:HistorySample)->bool{return false;}
    fn rescueInvocation(id:vec3u)->u32{return id.x;}
    fn cacheBase(cell:u32)->u32{return cell*3u;}
    fn cachePackedCounts(cell:u32)->u32{return rescueInput.cellCounts[${destinations}u+cell];}
    fn cacheCount(cell:u32)->u32{return cacheCountFromPacked(cachePackedCounts(cell));}
    fn cacheMetadata(source:u32,current:bool)->u32{if source<CACHE_SOURCE_COUNT{return handles[source];}return 1u+${poolCapacity}u+source-CACHE_SOURCE_COUNT;}
    fn cacheBindPoint(source:u32,current:bool){cacheBoundPoint=cacheMetadata(source,current);}
    fn cacheBoundSample()->HistorySample{var record:array<u32,${words}>;let base=(cacheBoundPoint-1u)*${words}u;for(var k=0u;k<${words}u;k++){record[k]=pointPool.values[base+k];}return fixtureDecode(record);}
    fn cacheCurrent(source:u32)->HistorySample{cacheBindPoint(source,true);return cacheBoundSample();}
    fn cacheBirth(source:u32,current:bool)->u32{let handle=cacheMetadata(source,current);if handle==0u{return 0u;}return pointPool.values[(handle-1u)*${words}u+8u];}
    fn cacheOwnerPacked(metadata:u32)->u32{return rescueInput.ownerStates[metadata];}fn cacheOwnerState(metadata:u32)->u32{return cacheOwnerPacked(metadata)&3u;}
    fn rescueValue(index:u32)->u32{return rescueInput.destinations[index-4u];}fn rescueSetValue(index:u32,value:u32){rescueInput.destinations[index-4u]=value;}
    fn rescueOfferIndex(index:u32)->u32{return index;}
    fn rescueObservationValid(sample:HistorySample)->bool{return sample.birth!=0u&&all(abs(sample.position)<vec3f(3.402823e38))&&all(abs(sample.contribution)<vec3f(3.402823e38));}
    fn projectHistorySample(sample:HistorySample)->vec3f{return vec3f(sample.position.x-camera.shift,.5,1);}
    fn visibleSampleLayer(sample:HistorySample,old:u32)->u32{if sample.position.z<0.||(camera.flip==1u&&sample.frontFace==0u){return CACHE_NONE;}return (sample.faceIdx+camera.flip)%2u;}
    fn giSetFlags(slot:u32,flags:u32){var point=slot&0x7fffffffu;if (slot&0x80000000u)==0u{point=handles[slot]-1u;}pointPool.values[point*${words}u+${fields.flags}u]=flags;}
    ${displayFlags}${helpers}
    @compute @workgroup_size(64)fn full(@builtin(global_invocation_id) id:vec3u){init();production_rescueClassifyCoverage(id);}
    @compute @workgroup_size(64)fn incremental(@builtin(global_invocation_id) id:vec3u){init();production_rescueClassifyNewPoints(id);}
    fn cachePresent(cell:u32){presented[cell]=vec4f(cacheSum,cacheWeight);atomicStore(&rescueInput.inverse[cell],cacheRepresentative);}
    ${cachePresentationShader(presentation.levels, 65535, '2u', false)}
  `;
    const run = (
      encoder: GPUCommandEncoder,
      bank: (typeof banks)[number],
      entryPoint: string,
      groups = 1
    ) => {
      const pipeline = gpu.computePipeline({ shader: build(bank), entryPoint });
      gpu.computePass(encoder, {}, (pass) => {
        pass.setPipeline(pipeline.pipeline);
        pipeline.bindGroups.forEach((group, i) => pass.setBindGroup(i, group));
        pass.dispatchWorkgroups(groups);
      });
    };
    const compare = async (name: string, fullBefore = false) => {
      writeCamera();
      const encoder = gpu.device.createCommandEncoder();
      if (fullBefore) {
        encoder.clearBuffer(banks[0].input, inverseWord * 4, destinations * 4);
        run(encoder, banks[0], 'full');
      } else run(encoder, banks[0], 'incremental');
      encoder.clearBuffer(banks[1].input, inverseWord * 4, destinations * 4);
      run(encoder, banks[1], 'full');
      let offset = 0;
      for (const bank of banks) {
        encoder.copyBufferToBuffer(
          bank.input,
          inverseWord * 4,
          bank.savedCounts,
          0,
          destinations * 4
        );
        run(encoder, bank, 'rescuePresentationScan0');
        run(encoder, bank, 'rescuePresentationScatter');
        run(encoder, bank, 'rescueComposeClassified');
        encoder.copyBufferToBuffer(
          bank.savedCounts,
          0,
          bank.input,
          inverseWord * 4,
          destinations * 4
        );
        encoder.copyBufferToBuffer(
          bank.input,
          0,
          readback,
          offset,
          bank.input.size
        );
        offset += bank.input.size;
        encoder.copyBufferToBuffer(
          bank.output,
          0,
          readback,
          offset,
          bank.output.size
        );
        offset += bank.output.size;
      }
      gpu.device.queue.submit([encoder.finish()]);
      await readback.mapAsync(GPUMapMode.READ);
      const mapped = readback.getMappedRange();
      try {
        expect(errors, name).toEqual([]);
        const stride = inputWords + destinations * 4;
        const integers = new Uint32Array(mapped),
          sums = new Float32Array(mapped);
        for (let cell = 0; cell < destinations; cell++) {
          const first = integers[cellCountsWord + destinations + cell],
            second = integers[stride + cellCountsWord + destinations + cell];
          packedCellCounts[0][cell] = first;
          packedCellCounts[1][cell] = second;
          expect(first & 0xffffff, `${name}, cell ${cell} counts`).toBe(
            second & 0xffffff
          );
          for (const packed of [first, second]) {
            const signature = packed >>> 24;
            // A full pass knows the complete set. Incremental display updates
            // may leave changed cells unknown; neither may reject a member.
            if (!signature) continue;
            for (const point of indexedCells[cell]) {
              const bit =
                1 <<
                (samplingHash(
                  points[point].face ^ samplingHash(1 ^ 0x68bc21eb)
                ) &
                  7);
              expect(
                signature & bit,
                `${name}, cell ${cell}, referenced point ${point}`
              ).not.toBe(0);
            }
          }
        }
        expect(
          Array.from(integers.slice(inverseWord, inverseWord + destinations)),
          name
        ).toEqual(
          Array.from(
            integers.slice(
              stride + inverseWord,
              stride + inverseWord + destinations
            )
          )
        );
        expect(
          Array.from(
            integers.slice(destinationWord, destinationWord + metadata)
          ),
          name
        ).toEqual(
          Array.from(
            integers.slice(
              stride + destinationWord,
              stride + destinationWord + metadata
            )
          )
        );
        expect(
          Array.from(sums.slice(inputWords, inputWords + destinations * 4)),
          name
        ).toEqual(
          Array.from(
            sums.slice(
              stride + inputWords,
              stride + inputWords + destinations * 4
            )
          )
        );
        const expected = new Float32Array(destinations * 4);
        for (const index of active) {
          const point = points[index],
            pixel = Math.floor(point.x - camera.shift);
          if (
            pixel < 0 ||
            pixel >= pixels ||
            point.z < 0 ||
            (camera.flip === 1 && point.front === 0) ||
            (gi && point.pending)
          )
            continue;
          const cell = pixel + ((point.face + camera.flip) % 2) * pixels;
          expected[cell * 4] += point.value;
          expected[cell * 4 + 1] += point.value * 2;
          expected[cell * 4 + 2] += point.value * 3;
          expected[cell * 4 + 3]++;
        }
        expect(
          Array.from(sums.slice(inputWords, inputWords + destinations * 4)),
          name
        ).toEqual(Array.from(expected));
      } finally {
        readback.unmap();
      }
    };
    try {
      const initial = new Uint32Array(inputWords);
      initial.set([poolCapacity, 0, metadata, 0]);
      initial.fill(0xffffffff, destinationWord, destinationWord + metadata);
      for (const bank of banks)
        gpu.device.queue.writeBuffer(bank.input, 0, initial);
      gpu.device.queue.writeBuffer(
        pool,
        0,
        new Uint32Array([poolCapacity, 0, poolCapacity, 0])
      );
      admit(0);
      admit(1);
      admit(8, false);
      indexCells([[0], [1]]);
      creators([]);
      await compare('initial inherited frame', true);
      admit(2);
      admit(3);
      indexCells([[2, 0], [1], [3]]);
      creators([(3 << 2) | 1, (4 << 2) | 1, 1, 1, (9 << 2) | 1, (3 << 2) | 2]);
      colors(0, 10);
      await compare('first batch and own/neighbor slot shift');
      for (const point of [4, 5, 6, 7]) admit(point);
      indexCells([
        [2, 0],
        [7, 1],
        [6, 3],
        [4, 5],
      ]);
      creators([
        (5 << 2) | 1,
        (6 << 2) | 1,
        (7 << 2) | 1,
        (8 << 2) | 1,
        1,
        1,
        (9 << 2) | 1,
      ]);
      colors(1, 20);
      await compare(
        'second batch, accepted aliases, hidden and offscreen points'
      );
      creators([]);
      colors(2, 30);
      await compare('empty batch keeps counts and reads current RGB');
      camera = { shift: 0.4, flip: 1, counter: 5, motion: 1 };
      creators([]);
      await compare('moving-camera full refresh before zero-job frame', true);
      await compare('zero-job incremental pass is a no-op');
      camera = { ...camera, counter: 6, motion: 0 };
      await compare('stationary visibility reuse with no jobs', true);
    } finally {
      for (const bank of banks)
        for (const resource of Object.values(bank)) resource.destroy();
      for (const resource of [pool, handles, parameters, readback])
        resource.destroy();
      gpu.dispose();
    }
  },
  60000
);

it.each([false, true])(
  'switches post-batch classification after renderer creation without recompiling (GI=%s)',
  async (gi) => {
    const originalURL = location.href,
      url = new URL(originalURL);
    url.searchParams.set('ray-batch', '4096');
    history.replaceState(null, '', url);
    const canvas = document.createElement('canvas');
    canvas.style.cssText = 'width:16px;height:16px';
    document.body.append(canvas);
    const state = createTestState();
    state.setSettings({
      randomSeed: 23,
      camera: { jitterStrength: 0, near: 0.01, far: 30 },
      reprojection: {
        secondaryPlanes: true,
        secondaryViews: false,
        secondaryDepthResolution: 32,
      },
      gBuffer: {
        layers: 2,
        samples: 1,
        neighborSamples: 1,
        graceSamples: 1,
        policy: SampleRetention.KeepFirst,
      },
      rayBudget: {
        enabled: true,
        unit: 'samples',
        scaling: 'fixed',
        fixed: 8192,
      },
      gi: {
        enabled: gi,
        bouncesDepth: 1,
        coherentSampling: false,
        warmStart: false,
      },
      bloom: { enabled: false },
      motionBlur: { enabled: false },
    });
    setIncrementalCacheClassification(true);
    setRayCacheAdmissionFrozen(true);
    const renderer = await createRenderer(canvas, state),
      device = renderer.debugGPU!.device;
    const errors: string[] = [],
      entries: string[] = [],
      names = new WeakMap<GPUComputePipeline, string>();
    device.addEventListener('uncapturederror', (event) =>
      errors.push(event.error.message)
    );
    const originalCompute = device.createComputePipeline,
      originalComputeAsync = device.createComputePipelineAsync,
      originalEncoder = device.createCommandEncoder;
    let compilations = 0,
      frame = 0;
    device.createComputePipeline = (descriptor) => {
      compilations++;
      const pipeline = originalCompute.call(device, descriptor);
      names.set(pipeline, descriptor.compute.entryPoint ?? 'main');
      return pipeline;
    };
    device.createComputePipelineAsync = async (descriptor) => {
      compilations++;
      const pipeline = await originalComputeAsync.call(device, descriptor);
      names.set(pipeline, descriptor.compute.entryPoint ?? 'main');
      return pipeline;
    };
    device.createCommandEncoder = (descriptor) => {
      const encoder = originalEncoder.call(device, descriptor),
        begin = encoder.beginComputePass.bind(encoder);
      encoder.beginComputePass = (
        descriptor: GPUComputePassDescriptor = {}
      ) => {
        const pass = begin(descriptor),
          setPipeline = pass.setPipeline.bind(pass);
        pass.setPipeline = (pipeline) => {
          entries.push(names.get(pipeline) ?? descriptor.label ?? 'unknown');
          setPipeline(pipeline);
        };
        return pass;
      };
      return encoder;
    };
    const render = async () => {
      entries.length = 0;
      await renderer.renderFrame(frame++);
      await device.queue.onSubmittedWorkDone();
      expect(state.runtime.error).toBe('');
      expect(errors).toEqual([]);
      return {
        full: entries.filter((name) => name === 'rescueClassifyCoverage')
          .length,
        incremental: entries.filter(
          (name) => name === 'rescueClassifyNewPoints'
        ).length,
        jobs: entries.filter((name) => name === 'jobRun').length,
      };
    };
    try {
      const model = wall([
        [-8, -8, 0],
        [8, -8, 0],
        [8, 8, 0],
        [-8, 8, 0],
      ]);
      // The shared wall helper selects material1 for cube+wall scenes. This
      // fixture has one material, so give both triangles its explicit index.
      for (const face of model.faces) face.materialIdx = 0;
      await renderer.loadScene({
        name: 'Classification routing',
        models: [model],
        materials: [
          {
            name: 'Emissive wall',
            color: vec3.create(),
            emission: vec3.fromValues(1, 2, 3),
          },
        ],
      });
      state.setCamera([0, 0, 5], [0, 0, 0, 1]);
      // Freeze admission, rather than lighting, so buffer-layout growth cannot
      // masquerade as recompilation caused by the runtime classifier switch.
      let stable = 0;
      for (let attempt = 0; attempt < 10 && stable < 2; attempt++) {
        const before = compilations;
        await render();
        stable = before === compilations ? stable + 1 : 0;
      }
      expect(stable).toBe(2);
      const readyCompilations = compilations;
      setIncrementalCacheClassification(false);
      const full = await render();
      expect(full.jobs).toBe(2);
      expect(full.full).toBe(3);
      expect(full.incremental).toBe(0);
      expect(compilations).toBe(readyCompilations);
      setIncrementalCacheClassification(true);
      const incremental = await render();
      expect(incremental.jobs).toBe(2);
      expect(incremental.full).toBe(1);
      expect(incremental.incremental).toBe(2);
      expect(compilations).toBe(readyCompilations);
      state.setRuntime('position', vec3.fromValues(0.01, 0, 5));
      state.cameraMoved();
      const moved = await render();
      expect(moved.full).toBe(1);
      expect(moved.incremental).toBe(2);
      expect(compilations).toBe(readyCompilations);
      const image = await renderer.captureLinear();
      let visible = 0;
      for (let i = 0; i < image.pixels.length; i += 4)
        if (image.pixels[i + 3] > 0) {
          visible++;
          expect(Array.from(image.pixels.slice(i, i + 3))).toEqual([1, 2, 3]);
        }
      expect(visible).toBeGreaterThan(0);
      state.setSettings({ rayBudget: { fixed: 0 } });
      const idle = await render();
      expect(idle.jobs).toBe(0);
      expect(idle.incremental).toBe(0);
      expect(idle.full).toBe(1);
    } finally {
      device.createComputePipeline = originalCompute;
      device.createComputePipelineAsync = originalComputeAsync;
      device.createCommandEncoder = originalEncoder;
      setIncrementalCacheClassification(true);
      setRayCacheAdmissionFrozen(false);
      await renderer.dispose();
      state.disposeState();
      canvas.remove();
      history.replaceState(null, '', originalURL);
    }
  },
  180000
);
