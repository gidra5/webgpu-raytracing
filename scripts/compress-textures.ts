import { NodeIO } from '@gltf-transform/core';
import {
  KHRLightsPunctual,
  KHRMaterialsEmissiveStrength,
  KHRTextureTransform,
} from '@gltf-transform/extensions';
import { mkdir, readFile, writeFile, rename, rm } from 'node:fs/promises';
import { dirname, basename, join, resolve } from 'node:path';
import { createHash } from 'node:crypto';
import { spawnSync } from 'node:child_process';
import { cache, download, exists, sha256 } from './download.mjs';
import { parseBlockDDS } from '../src/scene/blockTexture';
import { prepareEnvironment } from '../src/scene/environmentData';
import { preprocess } from '../src/skybox';
import parseHDR from 'parse-hdr';
import parseEXR from 'parse-exr';

const [file] = process.argv.slice(2);
if (!file)
  throw Error(
    'Usage: node --import tsx scripts/compress-textures.ts prepared/scene.glb'
  );
const path = resolve(file),
  directory = dirname(path),
  output = join(directory, 'textures');
await mkdir(output, { recursive: true });
const lock = JSON.parse(await readFile('assets/sources.lock.json', 'utf8'));
const executable = join(cache, 'tools/texconv-may2026.exe');
if (process.platform !== 'win32')
  throw Error(
    'Native texture preparation requires the pinned Windows texconv. Prepared assets run on any platform.'
  );
await download(lock.tools.texconv.url, executable, lock.tools.texconv.sha256);
const cpu = process.env.TEXCONV_CPU === '1';
const fingerprint = `bc-native-v1/${lock.tools.texconv.sha256}/cubic/bcx/${cpu ? 'cpu' : 'gpu'}`;
const digest = (bytes: Uint8Array | string) =>
  createHash('sha256').update(bytes).digest('hex');
async function atomicFile(path: string, bytes: Uint8Array | string) {
  await writeFile(path + '.partial', bytes);
  await rename(path + '.partial', path);
}
function convert(
  input: string,
  destination: string,
  format: string,
  size?: number,
  mipmaps = true
) {
  const args = [
    '-nologo',
    '-y',
    '-f',
    format,
    '-m',
    mipmaps ? '0' : '1',
    '-if',
    'CUBIC',
    '-o',
    destination,
  ];
  if (cpu) args.push('-nogpu');
  if (format === 'BC7_UNORM') args.push('-bc', 'x');
  if (size) args.push('-w', String(size), '-h', String(size));
  args.push(input);
  const result = spawnSync(executable, args, {
    encoding: 'utf8',
    windowsHide: true,
    maxBuffer: 4 * 1048576,
  });
  if (result.status !== 0)
    throw Error('Texture compression failed: ' + result.stdout + result.stderr);
}
const io = new NodeIO().registerExtensions([
  KHRLightsPunctual,
  KHRMaterialsEmissiveStrength,
  KHRTextureTransform,
]);
const doc = await io.read(path),
  textures = doc.getRoot().listTextures();
const placeholder = Buffer.from(
  'iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR4AWP4z8DAAAAEAQEAtXZJLAAAAABJRU5ErkJggg==',
  'base64'
);
const entries: Record<string, unknown> = {};
for (const [index, texture] of textures.entries()) {
  const image = texture.getImage()!,
    dimensions = texture.getSize();
  if (!dimensions)
    throw Error('Unknown source image size: ' + texture.getName());
  const size = 2 ** Math.ceil(Math.log2(Math.max(...dimensions)));
  if (size < 4) continue;
  const key = digest(fingerprint + '/' + digest(image) + '/' + size),
    input = join(
      output,
      key + (texture.getMimeType() === 'image/jpeg' ? '.jpg' : '.png')
    ),
    dds = join(output, key + '.dds');
  let valid = false;
  if (await exists(dds)) {
    try {
      const p = parseBlockDDS(await readFile(dds));
      valid =
        p.format === 'bc7-rgba-unorm' &&
        p.width === size &&
        p.height === size &&
        p.mips.length === Math.log2(size) + 1;
    } catch {
      /* Rebuild interrupted/corrupt artifacts. */
    }
  }
  if (!valid) {
    console.log(
      `BC7 ${index + 1}/${textures.length}: ${texture.getName()} (${size})`
    );
    await atomicFile(input, image);
    convert(input, output, 'BC7_UNORM', size);
    await rm(input);
  }
  entries[index] = {
    uri: 'textures/' + basename(dds),
    sha256: await sha256(dds),
    width: size,
    height: size,
    format: 'bc7-rgba-unorm',
  };
  texture.setImage(placeholder).setMimeType('image/png');
}
doc.getRoot().setExtras({
  ...doc.getRoot().getExtras(),
  rendererTextures: { version: 1, entries },
});
const nativePath = join(directory, 'scene.gpu.glb');
await atomicFile(nativePath, await io.writeBinary(doc));

// Radiance uses BC6H; the sampling distribution remains original f32 data.
let environment: { uri: string; sha256: string } | undefined;
for (const extension of ['hdr', 'exr']) {
  const original = join(directory, 'environment.' + extension);
  if (!(await exists(original))) continue;
  const stamp = digest(fingerprint + '/' + (await sha256(original)));
  const metadataPath = join(directory, 'environment.gpu.json');
  let previous: any;
  try {
    previous = JSON.parse(await readFile(metadataPath, 'utf8'));
  } catch {
    /* First preparation. */
  }
  if (previous?.stamp !== stamp) {
    console.log('Preparing BC6H environment and lossless importance tables…');
    const source = await readFile(original),
      data = Uint8Array.from(source).buffer;
    const parsed = extension === 'hdr' ? parseHDR(data) : parseEXR(data, 1015);
    const decoded =
      'shape' in parsed
        ? { width: parsed.shape[0], height: parsed.shape[1], data: parsed.data }
        : parsed;
    const background = prepareEnvironment(decoded, extension === 'exr', 4096),
      lighting = prepareEnvironment(background);
    let peak = 0,
      signed = false;
    for (let i = 0; i < background.data.length; i += 4) {
      peak = Math.max(
        peak,
        Math.abs(background.data[i]),
        Math.abs(background.data[i + 1]),
        Math.abs(background.data[i + 2])
      );
      signed ||=
        background.data[i] < 0 ||
        background.data[i + 1] < 0 ||
        background.data[i + 2] < 0;
    }
    const scale = Math.max(1, peak / 60000);
    const hdrEntries: Record<string, unknown> = {};
    for (const [name, pixels] of [
      ['lighting', lighting],
      ['background', background],
    ] as const) {
      const inputDirectory = join(cache, 'converted/native-texture-inputs');
      await mkdir(inputDirectory, { recursive: true });
      const input = join(
          inputDirectory,
          `environment-${stamp}-${name}-source.dds`
        ),
        target = join(output, `environment-${stamp}-${name}.dds`);
      const header = new Uint32Array(37);
      header.set([
        0x20534444,
        124,
        0x100f,
        pixels.height,
        pixels.width,
        pixels.width * 16,
        0,
        1,
      ]);
      header[19] = 32;
      header[20] = 4;
      header[21] = 0x30315844;
      header[27] = 0x1000;
      header[32] = 2;
      header[33] = 3;
      header[35] = 1;
      const values = Float32Array.from(pixels.data, (v, i) =>
        i % 4 === 3 ? 1 : v / scale
      );
      await atomicFile(
        input,
        Buffer.concat([Buffer.from(header.buffer), Buffer.from(values.buffer)])
      );
      convert(
        input,
        output,
        signed ? 'BC6H_SF16' : 'BC6H_UF16',
        undefined,
        false
      );
      // texconv names output after its input; publish the compact final artifact.
      await rename(join(output, basename(input)), target);
      await rm(input);
      hdrEntries[name] = {
        uri: 'textures/' + basename(target),
        sha256: await sha256(target),
      };
    }
    const importance = await preprocess(lighting as any),
      importancePath = join(output, `environment-${stamp}-importance.bin`);
    await atomicFile(importancePath, new Uint8Array(importance.buffer));
    await atomicFile(
      metadataPath,
      JSON.stringify(
        {
          version: 1,
          stamp,
          scale,
          ...hdrEntries,
          importance: {
            uri: 'textures/' + basename(importancePath),
            sha256: await sha256(importancePath),
            width: lighting.width,
            height: lighting.height,
          },
        },
        null,
        2
      )
    );
  }
  environment = {
    uri: basename(metadataPath),
    sha256: await sha256(metadataPath),
  };
  break;
}
const provenancePath = join(directory, 'provenance.json');
const provenance = JSON.parse(await readFile(provenancePath, 'utf8'));
provenance.native = {
  uri: basename(nativePath),
  sha256: await sha256(nativePath),
  environment,
};
await atomicFile(provenancePath, JSON.stringify(provenance, null, 2));
console.log('Prepared native textures:', directory);
