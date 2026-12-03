import { readFile, mkdir, writeFile } from 'node:fs/promises';
import { resolve } from 'node:path';
import { gunzipSync } from 'node:zlib';
import { PNG } from 'pngjs';
import {
  createRSequenceSteps,
  rSequenceSteps,
} from '../src/sampling/rsequence.ts';
import { samplingHash } from '../src/sampling/types.ts';

// Offline diagnostics only. No optimizer or FFT code is shipped to the renderer.
const output = resolve(
  process.env.SAMPLING_OUTPUT ?? '.cache/sampling-analysis'
);
await mkdir(output, { recursive: true });
const manifest = JSON.parse(
  await readFile('assets/sampling/manifest.json', 'utf8')
);
const size = 128;
function fft(real, imag) {
  const n = real.length;
  for (let i = 1, j = 0; i < n; i++) {
    let bit = n >> 1;
    for (; j & bit; bit >>= 1) j ^= bit;
    j ^= bit;
    if (i < j) {
      [real[i], real[j]] = [real[j], real[i]];
      [imag[i], imag[j]] = [imag[j], imag[i]];
    }
  }
  for (let width = 2; width <= n; width *= 2) {
    const angle = (-2 * Math.PI) / width;
    for (let start = 0; start < n; start += width)
      for (let k = 0; k < width / 2; k++) {
        const a = start + k,
          b = a + width / 2,
          c = Math.cos(k * angle),
          s = Math.sin(k * angle);
        const tr = real[b] * c - imag[b] * s,
          ti = real[b] * s + imag[b] * c;
        real[b] = real[a] - tr;
        imag[b] = imag[a] - ti;
        real[a] += tr;
        imag[a] += ti;
      }
  }
}
function power2D(values) {
  const mean = values.reduce((s, x) => s + x, 0) / values.length;
  const real = Float64Array.from(values, (v) => v - mean),
    imag = new Float64Array(values.length);
  for (let y = 0; y < size; y++)
    fft(
      real.subarray(y * size, (y + 1) * size),
      imag.subarray(y * size, (y + 1) * size)
    );
  for (let x = 0; x < size; x++) {
    const r = Float64Array.from({ length: size }, (_, y) => real[y * size + x]),
      i = Float64Array.from({ length: size }, (_, y) => imag[y * size + x]);
    fft(r, i);
    for (let y = 0; y < size; y++) {
      real[y * size + x] = r[y];
      imag[y * size + x] = i[y];
    }
  }
  return Float64Array.from(
    real,
    (r, i) => (r * r + imag[i] * imag[i]) / (size * size)
  );
}
async function spectrumPNG(name, power) {
  const png = new PNG({ width: size, height: size });
  const scale = Math.max(...power.map((x) => Math.log1p(x)));
  for (let y = 0; y < size; y++)
    for (let x = 0; x < size; x++) {
      const v = Math.round(
          (255 *
            Math.log1p(
              power[((y + size / 2) % size) * size + ((x + size / 2) % size)]
            )) /
            Math.max(scale, 1e-12)
        ),
        at = (y * size + x) * 4;
      png.data.set([v, v, v, 255], at);
    }
  await writeFile(resolve(output, name + '.png'), PNG.sync.write(png));
}
const results = [];
for (const id of ['fast', 'stbn', 'white', 'r1', 'r2', 'r256']) {
  const p = manifest.packs[id],
    depth = p?.depth ?? 64;
  const raw = p
    ? gunzipSync(await readFile('assets/sampling/' + id + '.bin.gz'))
    : null;
  let bits = 831976;
  const steps = id.startsWith('r')
    ? id === 'r256'
      ? rSequenceSteps
      : createRSequenceSteps(Number(id.slice(1)))
    : null;
  const random = () => {
    bits = Math.imul(bits ^ (bits >>> 16), 0x7feb352d) >>> 0;
    bits = Math.imul(bits ^ (bits >>> 15), 0x846ca68b) >>> 0;
    bits = (bits ^ (bits >>> 16)) >>> 0;
    return (bits >>> 8) / 16777216;
  };
  const scalar = Array.from({ length: depth }, (_, frame) =>
    Float64Array.from({ length: size * size }, (_, pixel) => {
      if (steps) {
        const d = id === 'r256' ? 224 : 0;
        return (
          (((Math.imul(frame, steps[d]) +
            samplingHash(pixel ^ 831976) +
            0x80000000) >>>
            0) >>>
            8) /
          16777216
        );
      }
      if (!raw) return random();
      const x = pixel % size,
        y = Math.floor(pixel / size),
        at = ((frame * size + y) * size * 4 + x) * 4;
      return (raw[at] + random()) / 256;
    })
  );
  const histogram = Array(16).fill(0);
  let mean = 0,
    cosineZ = 0,
    diskR2 = 0;
  for (let f = 0; f < depth; f++)
    for (let pixel = 0; pixel < size * size; pixel++) {
      const s = scalar[f][pixel];
      mean += s;
      histogram[Math.floor(s * 16)]++;
      if (raw) {
        const x = pixel % size,
          y = Math.floor(pixel / size),
          at = ((f * size + y) * size * 4 + size * 2 + x) * 4;
        const v = [raw[at], raw[at + 1], raw[at + 2]].map(
            (c) => (c / 255) * 2 - 1
          ),
          len = Math.hypot(...v);
        cosineZ += v[2] / len;
        const lens = at + size * 4;
        diskR2 +=
          id === 'fast'
            ? Math.min(
                1,
                ((raw[lens] / 255) * 2 - 1) ** 2 +
                  ((raw[lens + 1] / 255) * 2 - 1) ** 2
              )
            : (v[0] * v[0] + v[1] * v[1]) / (len * len);
      }
    }
  const thresholds = [];
  for (const threshold of [0.01, 0.5]) {
    let selected = 0;
    const spatial = new Float64Array(size * size),
      temporal = new Float64Array(depth);
    for (let f = 0; f < depth; f++) {
      const field = scalar[f].map((v) => Number(v < threshold));
      selected += field.reduce((s, v) => s + v, 0);
      const power = power2D(field);
      for (let i = 0; i < power.length; i++) spatial[i] += power[i] / depth;
    }
    for (let pixel = 0; pixel < 256; pixel++) {
      const real = Float64Array.from(scalar, (f) =>
          Number(f[pixel] < threshold)
        ),
        imag = new Float64Array(depth);
      const m = real.reduce((s, v) => s + v, 0) / depth;
      for (let f = 0; f < depth; f++) real[f] -= m;
      fft(real, imag);
      for (let f = 0; f < depth; f++)
        temporal[f] += (real[f] ** 2 + imag[f] ** 2) / (depth * 256);
    }
    const radial = Array.from({ length: 64 }, () => ({ sum: 0, count: 0 }));
    for (let y = 0; y < size; y++)
      for (let x = 0; x < size; x++) {
        const r = Math.floor(
          Math.hypot(Math.min(x, size - x), Math.min(y, size - y))
        );
        if (r < 64) {
          radial[r].sum += spatial[y * size + x];
          radial[r].count++;
        }
      }
    const radialPower = radial.map((r) => r.sum / Math.max(1, r.count));
    const lowBand = radialPower.slice(1, 9).reduce((s, v) => s + v, 0) / 8;
    const highBand = radialPower.slice(32, 64).reduce((s, v) => s + v, 0) / 32;
    await spectrumPNG(id + '-threshold-' + threshold, spatial);
    thresholds.push({
      threshold,
      selectedFraction: selected / (depth * size * size),
      lowToHighSpatialPower: lowBand / highBand,
      radialPower,
      temporalPower: Array.from(temporal),
    });
  }
  results.push({
    id,
    source:
      p ??
      (steps
        ? 'Roberts ' + id.toUpperCase() + ' (indexed fixed-point)'
        : 'Seeded white hash baseline'),
    mean: mean / (depth * size * size),
    histogram,
    cosineMeanZ: raw ? cosineZ / (depth * size * size) : null,
    lensMeanR2: raw ? diskR2 / (depth * size * size) : null,
    thresholds,
  });
}
// R1/R2 diagnostic sequences: fixed-point indexing avoids large-index f32 drift.
const r2 = [0xc13fa9a9, 0x91e10da5],
  r1 = 0x9e3779b9;
const lds = {
  r1: Array.from(
    { length: 16 },
    (_, i) => ((Math.imul(i, r1) >>> 0) + 0.5) / 4294967296
  ),
  r2: Array.from({ length: 16 }, (_, i) =>
    r2.map((a) => ((Math.imul(i, a) >>> 0) + 0.5) / 4294967296)
  ),
};
await writeFile(
  resolve(output, 'analysis.json'),
  JSON.stringify({ results, lds }, null, 2) + '\n'
);
console.log(
  JSON.stringify(
    results.map(({ id, mean, cosineMeanZ, lensMeanR2, thresholds }) => ({
      id,
      mean,
      cosineMeanZ,
      lensMeanR2,
      thresholds: thresholds.map(
        ({ threshold, selectedFraction, lowToHighSpatialPower }) => ({
          threshold,
          selectedFraction,
          lowToHighSpatialPower,
        })
      ),
    })),
    null,
    2
  )
);
