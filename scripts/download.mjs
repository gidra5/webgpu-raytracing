import { createHash } from 'node:crypto';
import { createReadStream, createWriteStream } from 'node:fs';
import { access, mkdir, rename, rm } from 'node:fs/promises';
import { dirname, resolve } from 'node:path';
import { pipeline } from 'node:stream/promises';
import { Readable } from 'node:stream';

export const cache = resolve(
  process.env.RENDERER_ASSET_CACHE ?? '.cache/assets'
);
export async function exists(path) {
  try {
    await access(path);
    return true;
  } catch {
    return false;
  }
}
export async function sha256(path) {
  const hash = createHash('sha256');
  for await (const chunk of createReadStream(path)) hash.update(chunk);
  return hash.digest('hex');
}
export async function download(url, path, expected) {
  if (await exists(path)) {
    const actual = await sha256(path);
    if (!expected || actual === expected) return actual;
    throw new Error(
      `Checksum mismatch in cached file ${path}. Remove that file and retry.`
    );
  }
  await mkdir(dirname(path), { recursive: true });
  const temporary = path + '.partial';
  console.log('Downloading', url);
  try {
    const response = await fetch(url, {
      headers: { 'User-Agent': 'webgpu-raytracing/1.0 (asset preparation)' },
    });
    if (!response.ok) throw new Error(`HTTP ${response.status}: ${url}`);
    await pipeline(
      Readable.fromWeb(response.body),
      createWriteStream(temporary)
    );
    const actual = await sha256(temporary);
    if (expected && actual !== expected)
      throw new Error(`Checksum mismatch: ${url}`);
    await rename(temporary, path);
    return actual;
  } catch (error) {
    await rm(temporary, { force: true });
    throw error;
  }
}
