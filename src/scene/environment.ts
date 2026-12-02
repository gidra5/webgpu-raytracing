import type { GPUContext } from '../gpu';
import { prepareEnvironment, environmentWithPDF } from './environmentData';
import parseExr from 'parse-exr';
import parseHdr from 'parse-hdr';
import { preprocess as preprocessSkybox } from '../skybox';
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
    return { texture, backgroundTexture, importanceSampleTexture };
  } catch (error) {
    texture?.destroy();
    backgroundTexture?.destroy();
    throw error;
  }
}
