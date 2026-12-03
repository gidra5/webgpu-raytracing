import { readFile, mkdir, writeFile } from 'node:fs/promises';
import { resolve } from 'node:path';
import { download, sha256 } from './download.mjs';
import { readZip } from './sampling/zip.mjs';
import { PNG } from 'pngjs';
import { gzipSync, gunzipSync } from 'node:zlib';
import { createHash } from 'node:crypto';

export const sources = {
  fast: {
    revision: '2cf53e4bb510d07511fe63a312556d2a2e108c70',
    url: 'https://media.githubusercontent.com/media/electronicarts/fastnoise/2cf53e4bb510d07511fe63a312556d2a2e108c70/noise.zip',
    sha256: '35fe2ce496a837186931acc5afedcdf53ef22d1aaf6d01ad1dcd416c5ff68cea',
  },
  stbn: {
    revision: '48b2839e4d8b7f0202ac72c6b0ae720d235a5b8b',
    url: 'https://raw.githubusercontent.com/NVIDIA-RTX/STBN/48b2839e4d8b7f0202ac72c6b0ae720d235a5b8b/Assets/STBN.zip',
    sha256: 'f262aaa79704b913ad1ac22b11674931c5c16a788688f8ce49ec43d59eb5c747',
  },
  sobol: {
    revision: '20e41fd83789f12550e2c31b2047898c9e20e46c',
    url: 'https://raw.githubusercontent.com/mmp/pbrt-v4/20e41fd83789f12550e2c31b2047898c9e20e46c/src/pbrt/util/sobolmatrices.cpp',
    sha256: '98be104d68f0a90b4043e457b4288d7fb5b3650aae4ec60d72edc07a8435fef6',
  },
};
const output = resolve('assets/sampling');
const pinned = JSON.parse(
  await readFile(resolve(output, 'manifest.json'), 'utf8')
);
if (process.argv.includes('--verify')) {
  for (const [id, p] of Object.entries(pinned.packs)) {
    const path = resolve(output, id + '.bin.gz'),
      raw = gunzipSync(await readFile(path));
    if (
      (await sha256(path)) !== p.sha256 ||
      createHash('sha256').update(raw).digest('hex') !== p.rawSha256 ||
      raw.length !== p.width * p.banks.length * p.height * p.depth * 4
    )
      throw Error('Invalid prepared sampling pack: ' + id);
    console.log('Verified', id, raw.length, 'GPU bytes');
  }
  const table = JSON.parse(await readFile('src/sampling/sobol.json', 'utf8'));
  if (
    table.length !== 256 * 32 ||
    !table.every((x) => Number.isInteger(x) && x >= 0 && x <= 0xffffffff)
  )
    throw Error('Invalid Sobol table');
  process.exit(0);
}
const cache = resolve('.cache/sampling');
await mkdir(cache, { recursive: true });
for (const [id, source] of Object.entries(sources)) {
  const path = resolve(cache, id + (id === 'sobol' ? '.cpp' : '.zip'));
  await download(source.url, path, source.sha256);
  console.log(id, await sha256(path));
  if (id !== 'sobol') {
    const archive = readZip(await readFile(path));
    await writeFile(
      resolve(cache, id + '-files.json'),
      JSON.stringify(archive.names, null, 2)
    );
  }
}
await mkdir(output, { recursive: true });
const manifest = { version: 1, packs: {} };
const importanceRevision = '1ed845ecaf0857ce26c296c11763f0a51994a91d';
const importanceFrames = await Promise.all(
  Array.from({ length: 32 }, async (_, i) => {
    const path = resolve(cache, `importance-circle-${i}.png`);
    await download(
      `https://raw.githubusercontent.com/electronicarts/importance-sampled-FAST-noise/${importanceRevision}/Demo/Gigi/Assets/NoiseTextures/UniformCircle/UniformCircle_${i}.png`,
      path,
      pinned.packs.fast.lensSource.sha256[i]
    );
    return { data: await readFile(path), sha256: await sha256(path) };
  })
);
for (const id of ['fast', 'stbn']) {
  const archive = readZip(await readFile(resolve(cache, id + '.zip')));
  const depth = id === 'fast' ? 32 : 64,
    width = 128,
    height = 128;
  const patterns =
    id === 'fast'
      ? [
          'noise/real/temporal/exp/real_uniform_gauss1_0_exp0101_separate05',
          'noise/vector2/temporal/exp/vector2_uniform_gauss1_0_exp0101_separate05',
          'noise/sphere/exp/sphere_coshemi_gauss1_0_exp0101_separate05',
        ]
      : [
          'STBN/stbn_scalar_2Dx1Dx1D_128x128x64x1',
          'STBN/stbn_vec2_2Dx1D_128x128x64',
          'STBN/stbn_unitvec3_cosine_2Dx1D_128x128x64',
        ];
  const atlas = Buffer.alloc(width * 4 * height * depth * 4);
  for (let bank = 0; bank < 4; bank++)
    for (let frame = 0; frame < depth; frame++) {
      const image = PNG.sync.read(
        bank === 3 && id === 'fast'
          ? importanceFrames[frame].data
          : archive.read(patterns[Math.min(bank, 2)] + '_' + frame + '.png')
      );
      if (image.width !== width || image.height !== height || image.depth !== 8)
        throw Error('Unexpected mask encoding');
      for (let y = 0; y < height; y++)
        image.data.copy(
          atlas,
          ((frame * height + y) * width * 4 + bank * width) * 4,
          y * width * 4,
          (y + 1) * width * 4
        );
    }
  const packed = gzipSync(atlas, { level: 9, mtime: 0 });
  await writeFile(resolve(output, id + '.bin.gz'), packed);
  manifest.packs[id] = {
    width,
    height,
    depth,
    banks: ['uniformScalar', 'uniformPair', 'cosineHemisphere', 'lensDisk'],
    encoding: 'rgba8uint',
    sourcePrecision: 8,
    revision: sources[id].revision,
    sourceSha256: await sha256(resolve(cache, id + '.zip')),
    sha256: createHash('sha256').update(packed).digest('hex'),
    rawSha256: createHash('sha256').update(atlas).digest('hex'),
    profile:
      id === 'fast'
        ? 'Gaussian sigma 1 / EMA alpha=0.1 beta=0.1 / separate 0.5; IS-FAST UniformCircle lens'
        : 'Published spatiotemporal blue noise',
    patterns,
    lensSource:
      id === 'fast'
        ? {
            revision: importanceRevision,
            distribution: 'UniformCircle',
            sha256: importanceFrames.map((x) => x.sha256),
          }
        : { distribution: 'Cosine hemisphere XY' },
  };
  const licenseUrl =
    id === 'fast'
      ? `https://raw.githubusercontent.com/electronicarts/fastnoise/${sources.fast.revision}/LICENSE.txt`
      : `https://raw.githubusercontent.com/NVIDIA-RTX/STBN/${sources.stbn.revision}/License.txt`;
  const response = await fetch(licenseUrl);
  if (!response.ok) throw Error('Cannot retrieve mask license');
  await writeFile(resolve(output, id + '-LICENSE.txt'), await response.text());
  console.log('Prepared', id, packed.length, 'bytes');
}
const importanceLicense = await fetch(
  `https://raw.githubusercontent.com/electronicarts/importance-sampled-FAST-noise/${importanceRevision}/LICENSE.txt`
);
if (!importanceLicense.ok)
  throw Error('Cannot retrieve importance-sampled FAST license');
await writeFile(
  resolve(output, 'importance-FAST-LICENSE.txt'),
  await importanceLicense.text()
);
const sobolSource = await readFile(resolve(cache, 'sobol.cpp'), 'utf8');
const body = sobolSource
  .split('SobolMatrices32')[1]
  .split('{')[1]
  .split('}')[0];
const words = [...body.matchAll(/0x([0-9a-f]+)(?:u|U)?/g)].map((m) =>
  parseInt(m[1], 16)
);
if (words.length !== 1024 * 52)
  throw Error('Unexpected Sobol matrix dimensions: ' + words.length);
const table = [];
for (let d = 0; d < 256; d++) table.push(...words.slice(d * 52, d * 52 + 32));
await mkdir(resolve('src/sampling'), { recursive: true });
await writeFile(
  resolve('src/sampling/sobol.json'),
  JSON.stringify(table) + '\n'
);
await writeFile(
  resolve(output, 'sobol-LICENSE.txt'),
  sobolSource.slice(0, sobolSource.indexOf('#include'))
);
manifest.sobol = {
  revision: sources.sobol.revision,
  sourceSha256: await sha256(resolve(cache, 'sobol.cpp')),
  dimensions: 256,
  bits: 32,
};
await writeFile(
  resolve(output, 'manifest.json'),
  JSON.stringify(manifest, null, 2) + '\n'
);
