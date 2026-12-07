import type { GPUContext } from '../gpu';
import { prepareEnvironment, environmentWithPDF } from './environmentData';
import parseExr from 'parse-exr';
import parseHdr from 'parse-hdr';
import { preprocess as preprocessSkybox } from '../skybox';
import {
  fetchVerifiedBytes,
  parseBlockDDS,
  uploadBlockMip,
} from './blockTexture';
export async function loadSkybox(
  gpu: GPUContext,
  url = import.meta.env.VITE_ENVIRONMENT_URL ??
    new URL(
      '../environments/reference.exr',
      new URL(
        import.meta.env.VITE_SCENE_ASSET_BASE ??
          import.meta.env.BASE_URL + 'assets/scenes/',
        location.href
      )
    ).href
) {
  if (/\.gpu\.json(?:[?#]|$)/.test(url)) {
    if (!gpu.device.features.has('texture-compression-bc'))
      throw Error('Native environment requires texture-compression-bc.');
    const response = await fetch(url);
    if (!response.ok) throw Error('Cannot load native environment: ' + url);
    const manifest = await response.json();
    if (
      manifest.version !== 1 ||
      !(manifest.scale >= 1) ||
      !Number.isFinite(manifest.scale)
    )
      throw Error('Invalid native environment metadata.');
    const absolute = new URL(url, location.href);
    const bytes = await Promise.all(
      [manifest.lighting, manifest.background, manifest.importance].map(
        (entry) =>
          fetchVerifiedBytes(new URL(entry.uri, absolute).href, entry.sha256)
      )
    );
    const owned: GPUTexture[] = [];
    try {
      const radiance = bytes.slice(0, 2).map((data) => {
        const source = parseBlockDDS(data);
        if (!source.format.startsWith('bc6h-'))
          throw Error('Environment radiance must use BC6H.');
        const texture = gpu.tagResource(
          gpu.device.createTexture({
            label: 'BC6H environment radiance',
            format: source.format,
            size: [source.width, source.height],
            mipLevelCount: source.mips.length,
            usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST,
          }),
          'environment'
        );
        owned.push(texture);
        source.mips.forEach((mip, i) =>
          uploadBlockMip(gpu.device, texture, mip, i)
        );
        return texture;
      });
      const { width, height } = manifest.importance;
      if (
        !Number.isInteger(width) ||
        !Number.isInteger(height) ||
        width <= 0 ||
        height <= 0 ||
        bytes[2].byteLength !== width * height * 16
      )
        throw Error('Invalid lossless environment importance table.');
      const importanceSampleTexture = gpu.tagResource(
        gpu.createTexture(
          {
            data: new Float32Array(
              bytes[2].buffer,
              bytes[2].byteOffset,
              bytes[2].byteLength / 4
            ),
            width,
            height,
          },
          { format: 'rgba32float', dimension: '2d' }
        ),
        'environment'
      );
      owned.push(importanceSampleTexture);
      return {
        texture: radiance[0],
        backgroundTexture: radiance[1],
        importanceSampleTexture,
        scale: manifest.scale as number,
      };
    } catch (error) {
      owned.forEach((texture) => texture.destroy());
      throw error;
    }
  }
  const response = await fetch(url);
  if (!response.ok) throw new Error('Cannot load environment: ' + url);
  const bytes = await response.arrayBuffer();
  const isHDR =
    /\.hdr(?:[?#]|$)/i.test(url) ||
    response.headers.get('content-type')?.includes('radiance');
  const parsed = isHDR ? parseHdr(bytes) : parseExr(bytes, 1015);
  const decoded =
    'shape' in parsed
      ? { width: parsed.shape[0], height: parsed.shape[1], data: parsed.data }
      : parsed;
  // parse-exr follows Three's bottom-up convention; our spherical map has north at row zero.
  const background = prepareEnvironment(
    decoded,
    !isHDR,
    Math.min(4096, gpu.device.limits.maxTextureDimension2D)
  );
  const data = prepareEnvironment(background);
  // Environments are sampled explicitly in linear radiance; never apply sRGB decoding.
  const importance = await preprocessSkybox(data as any);
  let texture: GPUTexture | undefined,
    backgroundTexture: GPUTexture | undefined;
  try {
    texture = gpu.createTexture(
      {
        data: environmentWithPDF(data),
        width: data.width,
        height: data.height,
      },
      { format: 'rgba32float', dimension: '2d' }
    );
    backgroundTexture = gpu.createTexture(
      {
        data: Float32Array.from(background.data),
        width: background.width,
        height: background.height,
      },
      { format: 'rgba32float', dimension: '2d' }
    );
    const importanceSampleTexture = gpu.createTexture(
      { data: importance, width: data.width, height: data.height },
      { format: 'rgba32float', dimension: '2d' }
    );
    for (const resource of [
      texture,
      backgroundTexture,
      importanceSampleTexture,
    ])
      gpu.tagResource(resource, 'environment');
    return { texture, backgroundTexture, importanceSampleTexture, scale: 1 };
  } catch (error) {
    texture?.destroy();
    backgroundTexture?.destroy();
    throw error;
  }
}
