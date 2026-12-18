import { readFileSync, existsSync } from 'node:fs';
const [scene, mode, seed = '137', spp = '2048'] = process.argv.slice(2);
const dir = '.cache/convergence/' + scene + '/';
const bytes = (path) => {
  const b = readFileSync(path);
  return b.buffer.slice(b.byteOffset, b.byteOffset + b.byteLength);
};
const get = (id) => new Float32Array(bytes(dir + id + '.f32'));
let a = get('ris-42-' + spp),
  b = get('ris-31337-' + spp);
const ref = a.map((x, i) => (x + b[i]) * 0.5);
const targetEnergy = ref.reduce((s, x) => s + x * x, 0);
const quantiles = (x) => {
  x.sort((a, b) => a - b);
  return [0.1, 0.5, 0.9, 0.99].map((f) => x[Math.floor(x.length * f)]);
};
const results = [];
let prev;
for (let n = 4; n <= 65536; n *= 2) {
  const id = mode + '-' + seed + '-' + n;
  if (!existsSync(dir + id + '.f32')) break;
  const data = get(id);
  const probes = dir + id + '.patches';
  const raw = existsSync(probes) ? new Uint32Array(bytes(probes)) : null;
  const floats = raw && new Float32Array(raw.buffer);
  const pixels = data.length / 3;
  if (
    data.length !== a.length ||
    a.length !== b.length ||
    (raw && raw.length !== 12 * pixels)
  )
    throw Error('Capture dimensions changed');
  let sse = 0,
    lum = 0,
    target = 0,
    displayErr = 0,
    stationary = 0,
    same = 0;
  const byGroup = {},
    evidence = [],
    updates = [],
    errors = [];
  const exposure = JSON.parse(readFileSync(dir + id + '.json')).settings
    .exposure;
  const display = (x) => {
    x = Math.max(x, 0) * exposure;
    const c = Math.min(
      1,
      (x * (2.51 * x + 0.03)) / (x * (2.43 * x + 0.59) + 0.14)
    );
    return c <= 0.0031308 ? 12.92 * c : 1.055 * c ** (1 / 2.4) - 0.055;
  };
  for (let i = 0; i < pixels; i++) {
    let e = 0,
      v = 0,
      d = 0,
      baseError = 0,
      eq = 0;
    const p = i * 12,
      has = raw && raw[p] < 0xfffffffe;
    for (let k = 0; k < 3; k++) {
      const a = data[i * 3 + k],
        b = ref[i * 3 + k];
      e += (a - b) ** 2;
      v += b ** 2;
      d += (display(a) - display(b)) ** 2;
      if (has) baseError += (floats[p + 4 + k] + floats[p + 7 + k] - b) ** 2;
      const weight = [0.2126, 0.7152, 0.0722][k];
      lum += weight * a;
      target += weight * b;
      if (prev && a === prev.data[i * 3 + k]) eq++;
    }
    if (eq === 3) stationary++;
    if (
      has &&
      prev?.raw &&
      raw[p] === prev.raw[p] &&
      raw[p + 1] === prev.raw[p + 1]
    )
      same++;
    sse += e;
    displayErr += d;
    let group = 'all';
    if (raw) {
      const obs = floats[p + 2];
      group = !has
        ? raw[p] === 0xffffffff
          ? 'noAnchor'
          : 'fresh'
        : obs < 2
          ? 'under2'
          : obs < 8
            ? '2-8'
            : obs < 32
              ? '8-32'
              : obs < 128
                ? '32-128'
                : '128+';
      if (has) {
        evidence.push(obs);
        updates.push(raw[p + 3]);
      }
    }
    const t = (byGroup[group] ??= {
      count: 0,
      error: 0,
      target: 0,
      display: 0,
      baseError: 0,
    });
    t.count++;
    t.error += e;
    t.target += v;
    t.display += d;
    t.baseError += baseError;
    errors.push({ i, e, group, v });
  }
  errors.sort((a, b) => b.e - a.e);
  results.push({
    n,
    rmse: Math.sqrt(sse / targetEnergy),
    luminance: lum / target - 1,
    display: Math.sqrt(displayErr / data.length),
    unchangedSinceLast: stationary,
    sameRepresentative: same,
    evidence: quantiles(evidence),
    updates: quantiles(updates),
    byGroup,
    top100Fraction: errors.slice(0, 100).reduce((s, x) => s + x.e, 0) / sse,
    top: errors.slice(0, 4).map((o) => ({
      ...o,
      reference: Array.from(ref.subarray(3 * o.i, 3 * o.i + 3)),
      estimate: Array.from(data.subarray(3 * o.i, 3 * o.i + 3)),
      evidence: floats?.[o.i * 12 + 2],
    })),
  });
  prev = { raw, data };
}
console.log(
  JSON.stringify({ scene, mode, seed, targetEnergy, results }, null, 2)
);
