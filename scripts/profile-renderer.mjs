import { mkdir, writeFile } from 'node:fs/promises';
import { chromium } from 'playwright';
import { createServer } from 'vite';
import { cpus, platform, release, totalmem } from 'node:os';

const options = {
  batch: Number(process.env.PROFILE_BATCH ?? 65536),
  width: Number(process.env.PROFILE_WIDTH ?? 160),
  height: Number(process.env.PROFILE_HEIGHT ?? 90),
  warmup: Number(process.env.PROFILE_WARMUP ?? 12),
  frames: Number(process.env.PROFILE_FRAMES ?? 8),
  cpuFrames: Number(process.env.PROFILE_CPU_FRAMES ?? 6),
  gpuFrames: Number(process.env.PROFILE_GPU_FRAMES ?? 3),
  probability: Number(process.env.PROFILE_PROBABILITY ?? 0.25),
  rays: process.env.PROFILE_RAYS === '1',
  queriesPerPixel: Number(process.env.PROFILE_QUERIES ?? 1),
  samples: Number(process.env.PROFILE_SAMPLES ?? 1),
  grace: Number(process.env.PROFILE_GRACE ?? 2),
  method: Number(process.env.PROFILE_SAMPLER ?? 0),
  scopes: process.env.PROFILE_SCOPES !== '0',
  statistics: process.env.PROFILE_STATISTICS === '1',
  acceptance: process.env.PROFILE_ACCEPTANCE === '1',
};
for (const [key, value] of Object.entries(options)) {
  if (typeof value === 'boolean') continue;
  if (!Number.isFinite(value) || value < 0) throw Error('Invalid ' + key);
}
for (const key of [
  'width',
  'height',
  'warmup',
  'frames',
  'cpuFrames',
  'gpuFrames',
  'samples',
]) {
  if (!Number.isInteger(options[key]) || options[key] < 1)
    throw Error('Invalid ' + key);
}
if (options.probability > 1) throw Error('Probability must be at most 1');
if (!Number.isInteger(options.grace) || options.grace < 0 || options.grace > 64)
  throw Error('Grace sample quota must be an integer from 0 to 64');
const directory = process.env.PROFILE_OUTPUT ?? '.cache/renderer-profile';
const selected = (process.env.PROFILE_CASES ?? '').split(',').filter(Boolean);
const cases = [
  { name: 'single', enabled: false },
  { name: 'forward-five', enabled: true, forwardOnly: true },
  { name: 'six-cell', enabled: true },
  { name: 'six-keep', enabled: true, policy: 2 },
  { name: 'six-frozen', enabled: true, frozen: true },
  { name: 'single-gi', enabled: false, gi: true },
].filter((c) => !selected.length || selected.includes(c.name));
if (!cases.length) throw Error('No matching PROFILE_CASES');
await mkdir(directory, { recursive: true });
const server = await createServer({
  server: { host: '127.0.0.1', port: 3109, strictPort: true, hmr: false },
});
let browser;
const results = [],
  errors = [];
const machine = {
  platform: platform(),
  release: release(),
  cpu: cpus()[0]?.model,
  logicalCores: cpus().length,
  systemMemoryBytes: totalmem(),
};
const mean = (xs) => xs.reduce((sum, value) => sum + value, 0) / xs.length;
function summarizeFrames(frames) {
  const sorted = frames.map((frame) => frame.wallMs).sort((a, b) => a - b);
  const spans = {},
    counters = {},
    stages = {};
  for (const frame of frames) {
    for (const span of frame.cpu?.spans ?? []) {
      const target = (spans[span.name] ??= { calls: 0, wallMs: 0, selfMs: 0 });
      for (const key of Object.keys(target))
        target[key] += span[key] / frames.length;
    }
    for (const [key, value] of Object.entries(frame.counters))
      counters[key] = (counters[key] ?? 0) + value / frames.length;
    for (const [name, stage] of Object.entries(frame.stages)) {
      const target = (stages[name] ??= { passes: 0, gpuMs: 0 });
      target.passes += stage.passes / frames.length;
      target.gpuMs += stage.gpuMs / frames.length;
    }
  }
  return {
    frames: frames.length,
    meanWallMs: mean(frames.map((f) => f.wallMs)),
    medianWallMs:
      (sorted[Math.floor((sorted.length - 1) / 2)] +
        sorted[Math.floor(sorted.length / 2)]) /
      2,
    p95WallMs: sorted[Math.ceil(sorted.length * 0.95) - 1],
    spans,
    counters,
    stages,
    lastCache: frames.at(-1).cache,
  };
}
try {
  await server.listen();
  browser = await chromium.launch({
    channel: process.env.CHROME_CHANNEL ?? 'chrome',
    headless: true,
    args: ['--enable-unsafe-webgpu'],
  });
  const page = await browser.newPage({
    viewport: { width: options.width, height: options.height },
  });
  page.on('pageerror', (e) => errors.push(e.message));
  await page.goto(
    'http://127.0.0.1:3109/webgpu-raytracing/?capture&manual=1' +
      (options.scopes ? '&profile' : '') +
      ('&ray-batch=' + options.batch)
  );
  await page.waitForFunction(() => window.rendererTest, undefined, {
    timeout: 120000,
  });
  await page.evaluate((options) => {
    const t = window.rendererTest,
      device = t.renderer.debugGPU.device;
    if (!device.features.has('timestamp-query'))
      throw Error('GPU pass profiling requires timestamp-query support');
    device.addEventListener('uncapturederror', (event) => {
      window.profileValidation.push(event.error.message);
    });
    window.profileValidation = [];
    const names = new WeakMap();
    let stats,
      recording = false,
      records = [],
      index = 0;
    const queries = device.createQuerySet({ type: 'timestamp', count: 4096 });
    const resolved = device.createBuffer({
      size: 4096 * 8,
      usage: GPUBufferUsage.QUERY_RESOLVE | GPUBufferUsage.COPY_SRC,
    });
    const readback = device.createBuffer({
      size: resolved.size,
      usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
    });
    const createPipeline = device.createComputePipeline.bind(device);
    device.createComputePipeline = (d) => {
      const p = createPipeline(d);
      names.set(p, d.compute.entryPoint ?? 'main');
      if (stats) stats.pipelineCreations++;
      return p;
    };
    const createPipelineAsync = device.createComputePipelineAsync.bind(device);
    device.createComputePipelineAsync = async (d) => {
      const current = stats;
      if (current) current.pipelineCreations++;
      const p = await createPipelineAsync(d);
      names.set(p, d.compute.entryPoint ?? 'main');
      return p;
    };
    const createRenderPipeline = device.createRenderPipeline.bind(device);
    device.createRenderPipeline = (d) => {
      const p = createRenderPipeline(d);
      names.set(p, d.label || 'presentation');
      if (stats) stats.pipelineCreations++;
      return p;
    };
    const mapped = new WeakSet();
    const trackMapping = (b) => {
      if (mapped.has(b)) return b;
      mapped.add(b);
      const map = b.mapAsync.bind(b);
      b.mapAsync = async (...args) => {
        const current = stats,
          start = performance.now();
        if (current) current.maps++;
        try {
          return await map(...args);
        } finally {
          if (current) current.mapWaitMs += performance.now() - start;
        }
      };
      return b;
    };
    // Include the renderer's pre-existing aggregate timestamp readback too.
    for (const resource of t.renderer.debugGPU.resources) {
      if (resource instanceof GPUBuffer) trackMapping(resource);
    }
    const createBuffer = device.createBuffer.bind(device);
    device.createBuffer = (d) => {
      if (stats) {
        stats.bufferCreations++;
        stats.createdBytes += d.size;
      }
      return trackMapping(createBuffer(d));
    };
    const submit = device.queue.submit.bind(device.queue);
    device.queue.submit = (buffers) => {
      if (stats) stats.submissions++;
      submit(buffers);
    };
    const write = device.queue.writeBuffer.bind(device.queue);
    device.queue.writeBuffer = (buffer, offset, data, dataOffset, size) => {
      if (stats) {
        stats.writes++;
        const element = data.BYTES_PER_ELEMENT ?? 1;
        stats.uploadBytes +=
          size === undefined
            ? data.byteLength - (dataOffset ?? 0) * element
            : size * element;
      }
      write(buffer, offset, data, dataOffset, size);
    };
    const createEncoder = device.createCommandEncoder.bind(device);
    device.createCommandEncoder = (d) => {
      const encoder = createEncoder(d);
      for (const [method, kind] of [
        ['beginComputePass', 'compute'],
        ['beginRenderPass', 'render'],
      ]) {
        const begin = encoder[method].bind(encoder);
        encoder[method] = (descriptor = {}) => {
          let record;
          if (recording) {
            if (index + 2 > 4096)
              throw Error(
                'GPU profiling query capacity exceeded; reduce profiling resolution or increase query capacity'
              );
            record = {
              index,
              name: kind + ':' + (descriptor.label ?? 'unlabelled'),
            };
            index += 2;
            records.push(record);
            // This diagnostic frame replaces the ordinary aggregate timer writes.
            // Its runtime.timings.render.gpu value is therefore not used.
            descriptor = {
              ...descriptor,
              timestampWrites: {
                querySet: queries,
                beginningOfPassWriteIndex: record.index,
                endOfPassWriteIndex: record.index + 1,
              },
            };
          }
          const pass = begin(descriptor),
            set = pass.setPipeline.bind(pass);
          pass.setPipeline = (pipeline) => {
            if (record)
              record.name =
                kind +
                ':' +
                (names.get(pipeline) ?? descriptor.label ?? 'cached-pipeline');
            set(pipeline);
          };
          return pass;
        };
      }
      return encoder;
    };
    const pose = {
      p: [...t.state.runtime.position],
      q: [...t.state.runtime.orientation],
    };
    const defaults = JSON.parse(JSON.stringify(t.state.store.multiview));
    let step = 0;
    async function frame(moving, gpu = false) {
      if (moving) {
        const tick = ++step;
        const a = options.acceptance
            ? 0.04 * (1 - Math.cos((tick * Math.PI) / 32))
            : tick * 0.01,
          s = Math.sin(a / 2),
          c = Math.cos(a / 2),
          q = pose.q;
        t.state.setRuntime(
          'position',
          new Float32Array([
            pose.p[0] + (options.acceptance ? 0 : 0.01 * Math.sin(a)),
            pose.p[1],
            pose.p[2],
          ])
        );
        t.state.setRuntime(
          'orientation',
          new Float32Array([
            q[0] * c - q[2] * s,
            q[1] * c + q[3] * s,
            q[2] * c + q[0] * s,
            q[3] * c - q[1] * s,
          ])
        );
        t.state.cameraMoved();
      }
      stats = {
        submissions: 0,
        maps: 0,
        mapWaitMs: 0,
        writes: 0,
        uploadBytes: 0,
        pipelineCreations: 0,
        bufferCreations: 0,
        createdBytes: 0,
      };
      recording = gpu;
      records = [];
      index = 0;
      const start = performance.now();
      t.state.setTime(start);
      await t.renderer.renderFrame(start);
      const wallMs = performance.now() - start,
        counters = stats;
      recording = false;
      stats = undefined;
      if (t.state.runtime.error) throw Error(t.state.runtime.error);
      const cpu = t.renderer.debugGPU.profiling.lastFrame;
      const stages = {};
      if (gpu && index) {
        const encoder = createEncoder();
        encoder.resolveQuerySet(queries, 0, index, resolved, 0);
        encoder.copyBufferToBuffer(resolved, 0, readback, 0, index * 8);
        submit([encoder.finish()]);
        await readback.mapAsync(GPUMapMode.READ);
        try {
          const times = new BigUint64Array(readback.getMappedRange());
          for (const record of records) {
            const stage = (stages[record.name] ??= { passes: 0, gpuMs: 0 });
            const begin = times[record.index],
              end = times[record.index + 1];
            if (!begin || end < begin)
              throw Error('Invalid GPU timestamp for ' + record.name);
            stage.passes++;
            stage.gpuMs += Number(end - begin) / 1e6;
          }
        } finally {
          readback.unmap();
        }
      }
      if (options.statistics) await t.renderer.cacheSnapshot();
      const mv = t.state.runtime.multiview;
      return {
        wallMs,
        cpu,
        counters,
        stages,
        cache: {
          retained: options.statistics ? mv.retained : null,
          bytes: mv.bytes,
        },
      };
    }
    window.rendererProfile = {
      frame,
      async setup(variant) {
        step = 0;
        t.state.setCamera(pose.p, pose.q);
        t.state.setSettings({
          resolutionScale: 1,
          ...(options.acceptance
            ? {
                bloom: { enabled: false },
                motionBlur: { enabled: false },
                reconstructionOptions: { emaEnabled: true, fillHoles: true },
              }
            : {}),
          debugCacheStatistics: options.statistics,
          randomSeed: 20250802,
          pixelRenderProbability: options.probability,
          rayBudget: {
            enabled: options.rays,
            unit: 'queries',
            scaling: 'per-pixel',
            perPixel: options.queriesPerPixel,
          },
          sampling: { method: options.method },
          gBuffer: {
            samples: options.samples,
            graceSamples: options.grace,
            layers: 2,
            policy: variant.policy ?? 0,
          },
          gi: {
            enabled: !!variant.gi,

            bouncesDepth: variant.gi ? 1 : 2,
            samplesPerBounce: 1,

            paused: false,
          },
          reprojection: {
            secondaryViews: !!variant.enabled && !variant.forwardOnly,
            secondaryPlanes: !!variant.enabled,
          },
          multiview: {
            ...defaults,
            views: defaults.views.map((v, i) => ({
              ...v,
              enabled: variant.forwardOnly ? i === 0 : true,
            })),
          },
        });
        await t.renderer.restartSampling();
        const initialFrame = options.acceptance
          ? await frame(false)
          : undefined;
        if (!options.acceptance)
          for (let i = 0; i < options.warmup; i++) await frame(false);
        if (variant.frozen) {
          t.state.setSettings({
            pixelRenderProbability: 0,
            rayBudget: { perPixel: 0, fixed: 0 },
          });
          // Flush the previous frame's dirty upload before measuring cache reuse.
          await frame(false);
          await frame(false);
        }
        return {
          settings: JSON.parse(JSON.stringify(t.state.store)),
          gpu: t.renderer.debugGPU.info,
          memory: t.renderer.memoryReport,
          initialFrame,
        };
      },
      async warmup(moving) {
        step = 0;
        t.state.setRuntime('position', new Float32Array(pose.p));
        t.state.setRuntime('orientation', new Float32Array(pose.q));
        t.state.cameraMoved();
        for (let i = 0; i < options.warmup; i++) await frame(moving);
      },
      dispose() {
        queries.destroy();
        resolved.destroy();
        readback.destroy();
      },
    };
  }, options);
  const cdp = await page.context().newCDPSession(page);
  await cdp.send('Profiler.enable');
  await cdp.send('Profiler.setSamplingInterval', { interval: 1000 });
  for (const variant of cases) {
    console.log('Profiling ' + variant.name);
    const setup = await page.evaluate(
      (v) => window.rendererProfile.setup(v),
      variant
    );
    for (const motion of [false, true]) {
      const phase = motion ? 'moving' : 'stationary';
      if (options.acceptance)
        await page.evaluate(
          (moving) => window.rendererProfile.warmup(moving),
          motion
        );
      // Ordinary scopes/throughput, GPU timestamp sampling, and CPU sampling are
      // separate runs. Never add their measurements as if taken simultaneously.
      const frames = await page.evaluate(
        async ({ count, motion }) => {
          const frames = [];
          for (let i = 0; i < count; i++)
            frames.push(await window.rendererProfile.frame(motion));
          return frames;
        },
        { count: options.frames, motion }
      );
      let capture;
      if (options.acceptance) {
        // Inspection is outside the timed frames and does not launch lighting.
        const raw = await page.evaluate(async () => {
          const image = await window.rendererTest.renderer.captureLinear();
          return {
            width: image.width,
            height: image.height,
            pixels: Array.from(image.pixels),
          };
        });
        const values = new Float32Array(raw.pixels);
        const file = `${variant.name}-${phase}.rgba32f`;
        await writeFile(`${directory}/${file}`, new Uint8Array(values.buffer));
        const hidden = await page.addStyleTag({
          content: '.settings-panel{visibility:hidden}',
        });
        const png = `${variant.name}-${phase}.png`;
        try {
          await page
            .locator('#canvas')
            .screenshot({ path: `${directory}/${png}` });
        } finally {
          await hidden.evaluate((node) => node.remove());
        }
        let empty = 0,
          nonfinite = 0;
        for (let i = 0; i < values.length; i += 4) {
          if (values[i + 3] === 0) empty++;
          for (let c = 0; c < 4; c++)
            if (!Number.isFinite(values[i + c])) nonfinite++;
        }
        capture = {
          width: raw.width,
          height: raw.height,
          linearFile: file,
          displayFile: png,
          format:
            'RGBA float32 little-endian; RGB linear radiance, alpha sample weight',
          emptyPixels: empty,
          nonfiniteValues: nonfinite,
        };
      }
      const gpuFrames = await page.evaluate(
        async ({ count, motion }) => {
          const frames = [];
          for (let i = 0; i < count; i++)
            frames.push(await window.rendererProfile.frame(motion, true));
          return frames;
        },
        { count: options.gpuFrames, motion }
      );
      await cdp.send('Profiler.start');
      const cpuFrames = await page.evaluate(
        async ({ count, motion }) => {
          const frames = [];
          for (let i = 0; i < count; i++)
            frames.push(await window.rendererProfile.frame(motion));
          return frames;
        },
        { count: options.cpuFrames, motion }
      );
      const { profile } = await cdp.send('Profiler.stop');
      const file = `${variant.name}-${phase}.cpuprofile`;
      await writeFile(`${directory}/${file}`, JSON.stringify(profile));
      const nodes = new Map(profile.nodes.map((node) => [node.id, node]));
      const sampled = new Map();
      for (let i = 0; i < (profile.samples?.length ?? 0); i++) {
        const node = nodes.get(profile.samples[i]),
          c = node.callFrame;
        const key = `${c.functionName}|${c.url}|${c.lineNumber}`;
        const entry = sampled.get(key) ?? {
          function: c.functionName || '(anonymous)',
          url: c.url,
          generatedLine: c.lineNumber + 1,
          selfMs: 0,
        };
        entry.selfMs += (profile.timeDeltas[i] ?? 0) / 1000;
        sampled.set(key, entry);
      }
      const mean = (xs) => xs.reduce((a, b) => a + b, 0) / xs.length;
      const entry = {
        name: variant.name,
        phase,
        setup,
        frames,
        gpuFrames,
        cpuFrames,
        cpuProfile: file,
        capture,
        cpuHotspots: [...sampled.values()]
          .sort((a, b) => b.selfMs - a.selfMs)
          .slice(0, 40),
      };
      results.push(entry);
      await writeFile(
        `${directory}/results.json`,
        JSON.stringify(
          {
            date: new Date().toISOString(),
            machine,
            browser: browser.version(),
            options,
            results,
            errors,
          },
          null,
          2
        )
      );
      console.log(
        `${variant.name} ${phase}: ${mean(frames.map((f) => f.wallMs)).toFixed(1)} ms/frame; GPU passes ${mean(gpuFrames.map((f) => Object.values(f.stages).reduce((s, v) => s + v.gpuMs, 0))).toFixed(2)} ms; ${frames.at(-1).cache.retained} retained`
      );
    }
  }
  errors.push(...(await page.evaluate(() => window.profileValidation)));
  await writeFile(
    `${directory}/results.json`,
    JSON.stringify(
      {
        date: new Date().toISOString(),
        machine,
        browser: browser.version(),
        options,
        results,
        errors,
      },
      null,
      2
    )
  );
  const summary = results.map((r) => ({
    name: r.name,
    phase: r.phase,
    normal: summarizeFrames(r.frames),
    gpu: summarizeFrames(r.gpuFrames),
    cpuProfile: r.cpuProfile,
    cpuHotspots: r.cpuHotspots,
  }));
  await writeFile(
    `${directory}/summary.json`,
    JSON.stringify({ options, summary, errors }, null, 2)
  );
  if (errors.length) throw Error(errors.join('\n'));
  await page.evaluate(() => window.rendererProfile.dispose());
} finally {
  await browser?.close();
  await server.close();
}
