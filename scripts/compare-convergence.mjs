import { existsSync, readFileSync, mkdirSync, writeFileSync } from 'node:fs';
import { parseArgs } from 'node:util';
import { PNG } from 'pngjs';

const {
  values: { publish },
  positionals: [name, a, b, ...variants],
} = parseArgs({
  options: { publish: { type: 'string' } },
  allowPositionals: true,
});
if (!name || !a || !b)
  throw Error(
    'Usage: compare-convergence.mjs [--publish camera-frame] scene-profile-WxH seedA seedB [checkpoints...]'
  );
const dir = '.cache/convergence/' + name + '/';
const out = (process.env.OUT ?? 'docs/convergence/' + name) + '/';
const read = (id) => JSON.parse(readFileSync(dir + id + '.json', 'utf8'));
const { scene, width, height, profile, settings, frames, seed } = read(a);
const exposure = settings.exposure;
if (
  publish !== undefined &&
  ![scene, publish].every((id) => /^[a-z0-9][a-z0-9_-]*$/i.test(id))
)
  throw Error('Expected a scene and camera frame name');
let cameraPose = read(a).cameraPose;
const cameraFrame = read(a).cameraFrame ?? 'overview';
if (publish && publish !== cameraFrame)
  throw Error('Publication name does not match the captured camera frame');
function data(id) {
  const meta = read(id);
  if ((meta.cameraFrame ?? 'overview') !== cameraFrame)
    throw Error('Camera frame mismatch for ' + id);
  cameraPose ??= meta.cameraPose;
  if (meta.cameraPose && meta.cameraPose !== cameraPose)
    throw Error('Camera pose mismatch for ' + id);
  if (
    meta.settings.gi.bouncesDepth !== settings.gi.bouncesDepth ||
    (meta.adaptive &&
      !meta.mode.endsWith('-raw') &&
      meta.settings.residuals.imagePercent > 0 &&
      meta.settings.residuals.bounces !== settings.gi.bouncesDepth)
  )
    throw Error('Lighting depth mismatch for ' + id);
  for (const k of ['width', 'height', 'scene', 'profile'])
    if (meta[k] !== read(a)[k]) throw Error('Incompatible capture ' + k);
  for (const k of [
    'camera',
    'skybox',
    'environmentIntensity',
    'sunIntensity',
    'sunDirection',
    'exposure',
  ])
    if (JSON.stringify(settings[k]) !== JSON.stringify(meta.settings[k]))
      throw Error('Mismatch ' + k);
  // Older capture files encode diffuse as 0 and metallic/roughness as 1.
  if ((settings.shadingModel ?? 1) !== (meta.settings.shadingModel ?? 1)) throw Error('Mismatch shading model');
  const bytes = readFileSync(dir + id + '.f32');
  if (bytes.length !== width * height * 12) throw Error('Incorrect data size');
  return new Float32Array(bytes.buffer, bytes.byteOffset, width * height * 3);
}
mkdirSync(out, { recursive: true });
if (
  read(a).mode !== read(b).mode ||
  read(a).adaptive ||
  read(b).adaptive ||
  read(b).seed === seed ||
  read(b).frames !== frames
)
  throw Error('Use equal, independently seeded reference runs');
const first = data(a),
  second = data(b),
  ref = first.map((x, i) => (x + second[i]) / 2);
function display(x) {
  x = Math.max(0, x * exposure);
  const c = Math.min(
    1,
    (x * (2.51 * x + 0.03)) / (x * (2.43 * x + 0.59) + 0.14)
  );
  return c <= 0.0031308 ? 12.92 * c : 1.055 * c ** (1 / 2.4) - 0.055;
}
function luminance(x, k) {
  return 0.2126 * x[k] + 0.7152 * x[k + 1] + 0.0722 * x[k + 2];
}
function publishReference(frame) {
  const png = new PNG({ width, height });
  for (let i = 0; i < width * height; i++) {
    const j = 4 * ((height - 1 - Math.floor(i / width)) * width + (i % width));
    for (let c = 0; c < 3; c++) {
      const k = 3 * i + c;
      png.data[j + c] = Math.round(255 * display(ref[k]));
    }
    png.data[j + 3] = 255;
  }
  // Every benchmark and sampling method shares the same offline target.
  const directory = 'docs/convergence/references/' + scene;
  mkdirSync(directory, { recursive: true });
  writeFileSync(directory + '/' + frame + '.png', PNG.sync.write(png));
}
function compare(x, target) {
  let energy = 0,
    sse = 0,
    peakPixel = 0,
    peakError = 0,
    displaySSE = 0,
    lum = 0,
    bias = 0,
    excess = 0,
    peak = 0,
    specks = 0,
    displayMean = 0;
  const errors = [];
  for (let i = 0; i < x.length; i += 3) {
    const y = luminance(x, i),
      t = luminance(target, i);
    lum += t;
    bias += y - t;
    peak = Math.max(peak, y * exposure);
    if (y > 4 * t && exposure * (y - t) > 1) excess++;
    if (display(y) - display(t) > 0.25) specks++;
    displayMean += display(y) - display(t);
    let e = 0,
      pixelError = 0;
    for (let k = i; k < i + 3; k++) {
      energy += target[k] ** 2;
      pixelError += (x[k] - target[k]) ** 2;
      e += (display(x[k]) - display(target[k])) ** 2;
    }
    if (pixelError > peakError) {
      peakError = pixelError;
      peakPixel = i;
    }
    sse += pixelError;
    errors.push(Math.sqrt(e / 3));
    displaySSE += e;
  }
  errors.sort((a, b) => a - b);
  return {
    linearRelativeRMSE: Math.sqrt(sse / energy),
    worstPixel: {
      x: (peakPixel / 3) % width,
      y: height - 1 - Math.floor(peakPixel / (3 * width)),
      shareOfSquaredError: sse ? peakError / sse : 0,
      linearRGB: Array.from(x.slice(peakPixel, peakPixel + 3)),
      targetRGB: Array.from(target.slice(peakPixel, peakPixel + 3)),
    },
    displayRMSE: Math.sqrt(displaySSE / x.length),
    displayP99: errors[Math.floor(0.99 * errors.length)],
    relativeMeanLuminanceDifference: bias / lum,
    brightOutliers: excess,
    visibleExcess: specks,
    displayLuminanceDelta: displayMean / errors.length,
    peakExposedLuminance: peak,
  };
}
// A self-inclusive average suppresses outliers. Compare independent seeds
// directly in both directions, then compare both averages for systematic shifts.
const samplerComparisons = [];
for (let spp = 4; !process.env.OUT && spp <= frames; spp *= 2) {
  const pairs = ['reference', 'ris'].map((mode) =>
    [seed, read(b).seed].map((s) => mode + '-' + s + '-' + spp)
  );
  if (!pairs.flat().every((id) => existsSync(dir + id + '.json'))) continue;
  const summarize = (ids) => {
    const [x, y] = ids.map(data);
    const mean = x.map((v, i) => (v + y[i]) / 2);
    const difference = compare(x, y),
      reverse = compare(y, x);
    return {
      mean,
      stats: {
        ids,
        ms: ids.map((id) => read(id).ms),
        ...difference,
        reverseBrightOutliers: reverse.brightOutliers,
        reverseVisibleExcess: reverse.visibleExcess,
        reversePeak: reverse.peakExposedLuminance,
      },
    };
  };
  const [baseline, improved] = pairs.map(summarize);
  const controls = {};
  for (const technique of ['area-sobol', 'ris-white']) {
    const ids = [seed, read(b).seed].map(
      (s) => technique + '-' + s + '-' + spp
    );
    if (ids.every((id) => existsSync(dir + id + '.json'))) {
      const row = summarize(ids);
      controls[technique] = row.stats;
    }
  }
  samplerComparisons.push({
    controls,
    spp,
    baseline: baseline.stats,
    improved: improved.stats,
    betweenMeans: compare(improved.mean, baseline.mean),
  });
}
const stats = {
  samplerComparisons,
  referenceMethod: read(a).mode,
  scene,
  profile,
  width,
  height,
  exposure,
  environmentIntensity: settings.environmentIntensity,
  shadingModel: settings.shadingModel ?? 1,
  depth: settings.gi.bouncesDepth,
  seeds: [seed, read(b).seed],
  referenceSPP: frames * 2,
  referenceDisagreement: compare(first, second),
  checkpoints: {},
};
for (const id of variants) {
  const x = data(id);
  const { settings: config, adaptive, mode } = read(id);
  stats.checkpoints[id] = {
    ...compare(x, ref),
    adaptive,
    meshLightSampling: config.meshLightSampling,
    sampling: config.sampling.method,
    jobs: adaptive ? config.rayBudget.fixed : undefined,
    connections: read(id).connections,
    cameraFootprints: adaptive ? !!config.rayBudget.integrateFilm : undefined,
    pathPercent: adaptive ? config.pathCache.percent : undefined,
    pathRetention: adaptive ? config.pathCache.retention : undefined,
    residuals: adaptive ? config.residuals : undefined,
    corrected:
      adaptive && !mode.endsWith('-raw') && config.residuals.imagePercent > 0,
    zeroWeight: read(id).holes,
    ms: read(id).ms,
  };
}
stats.cameraPose = cameraPose ? JSON.parse(cameraPose) : undefined;
const connectionHistory = {};
for (const id of variants) {
  const meta = read(id);
  if (!meta.connections) continue;
  const key = meta.mode + '-' + meta.seed;
  const checkpoints = [];
  for (let n = 4; n <= meta.frames; n *= 2) {
    const checkpoint = key + '-' + n;
    if (!existsSync(dir + checkpoint + '.json')) continue;
    const event = read(checkpoint);
    if (
      event.connections &&
      event.cameraPose === meta.cameraPose &&
      JSON.stringify(event.settings.pathCache) ===
        JSON.stringify(meta.settings.pathCache)
    ) {
      checkpoints.push({ frame: n, ...event.connections });
    }
  }
  if (meta.frames & (meta.frames - 1))
    checkpoints.push({ frame: meta.frames, ...meta.connections });
  if ((connectionHistory[key]?.at(-1)?.frame ?? 0) < meta.frames)
    connectionHistory[key] = checkpoints;
}
if (Object.keys(connectionHistory).length)
  writeFileSync(
    out + 'connection-counts.json',
    JSON.stringify(connectionHistory, null, 2) + '\n'
  );
const text = JSON.stringify(stats, null, 2) + '\n';
writeFileSync(out + 'metrics.json', text);
if (publish) publishReference(publish);
console.log(text);
