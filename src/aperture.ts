import { createEffect, createMemo, createSignal, onCleanup } from 'solid-js';
import { LensShape, type RendererSettings } from './store';
import type { GPUContext, PipelineBuilder } from './gpu';

export const APERTURE_SIZE = 32;
export const SPECTRUM_OVERSAMPLING = 8;

/** The texture contains intensity transmission T; diffraction uses amplitude sqrt(T). */
export function apertureDistribution(
  transmission: Float32Array,
  size: number,
  diffraction = true
) {
  if (transmission.length !== size * size)
    throw new Error('Invalid aperture dimensions');
  const amplitudes = Float32Array.from(transmission, (t) => Math.sqrt(t));
  const totalT = transmission.reduce((s, t) => s + t, 0);
  const totalA = amplitudes.reduce((s, a) => s + a, 0);
  if (
    !(totalT > 0) ||
    transmission.some((t) => !Number.isFinite(t) || t < 0 || t > 1)
  )
    throw new Error('Aperture texture must have finite, nonzero transmission');
  const cdf = new Float32Array(size * size * 2);
  let t = 0,
    a = 0;
  for (let i = 0; i < transmission.length; i++) {
    t += transmission[i];
    a += amplitudes[i];
    cdf[i * 2] = t / totalT;
    cdf[i * 2 + 1] = a / totalA;
  }
  const spectrumSize = size * SPECTRUM_OVERSAMPLING;
  const factor = (totalA / (size * size)) ** 2 / (totalT / (size * size));
  if (!diffraction)
    return { cdf, spectrumSize, factor, spectrum: new Float32Array(0) };
  const cosine = new Float64Array(spectrumSize * size);
  const sine = new Float64Array(cosine.length);
  for (let f = 0; f < spectrumSize; f++)
    for (let p = 0; p < size; p++) {
      const phase = (-2 * Math.PI * f * p) / spectrumSize;
      cosine[f * size + p] = Math.cos(phase);
      sine[f * size + p] = Math.sin(phase);
    }
  const horizontalR = new Float64Array(spectrumSize * size);
  const horizontalI = new Float64Array(horizontalR.length);
  for (let y = 0; y < size; y++)
    for (let fx = 0; fx < spectrumSize; fx++) {
      for (let x = 0; x < size; x++) {
        const value = amplitudes[y * size + x] / (size * size);
        horizontalR[y * spectrumSize + fx] += value * cosine[fx * size + x];
        horizontalI[y * spectrumSize + fx] += value * sine[fx * size + x];
      }
    }
  // Separable direct Fourier evaluation, only when the aperture changes.
  // The periodic texel-center spectrum is combined with the exact texel sinc
  // envelope in WGSL, so large offsets do not wrap into a bright diffraction core.
  const spectrum = new Float32Array(spectrumSize * spectrumSize * 4);
  const Z = totalT / (size * size);
  for (let fy = 0; fy < spectrumSize; fy++)
    for (let fx = 0; fx < spectrumSize; fx++) {
      let real = 0,
        imaginary = 0;
      for (let y = 0; y < size; y++) {
        const r = horizontalR[y * spectrumSize + fx],
          i = horizontalI[y * spectrumSize + fx];
        const c = cosine[fy * size + y],
          s = sine[fy * size + y];
        real += r * c - i * s;
        imaginary += r * s + i * c;
      }
      spectrum[(fy * spectrumSize + fx) * 4] =
        (real * real + imaginary * imaginary) / Z;
    }
  return {
    cdf,
    spectrum,
    spectrumSize,
    factor,
  };
}

function builtinMask(shape: LensShape) {
  return Float32Array.from({ length: APERTURE_SIZE ** 2 }, (_, i) => {
    const x = (((i % APERTURE_SIZE) + 0.5) / APERTURE_SIZE) * 2 - 1;
    const y = ((Math.floor(i / APERTURE_SIZE) + 0.5) / APERTURE_SIZE) * 2 - 1;
    return shape === LensShape.Square || x * x + y * y <= 1 ? 1 : 0;
  });
}

async function decodeMask(uri: string) {
  const response = await fetch(uri);
  if (!response.ok) throw new Error('Could not load aperture texture');
  const bitmap = await createImageBitmap(await response.blob());
  try {
    const canvas = new OffscreenCanvas(APERTURE_SIZE, APERTURE_SIZE);
    const context = canvas.getContext('2d', { willReadFrequently: true })!;
    // Keep the aperture's aspect ratio and pad unused space with closed pixels.
    const scale = APERTURE_SIZE / Math.max(bitmap.width, bitmap.height);
    const w = bitmap.width * scale,
      h = bitmap.height * scale;
    context.drawImage(
      bitmap,
      (APERTURE_SIZE - w) / 2,
      (APERTURE_SIZE - h) / 2,
      w,
      h
    );
    const { data } = context.getImageData(0, 0, APERTURE_SIZE, APERTURE_SIZE);
    return Float32Array.from(
      { length: APERTURE_SIZE ** 2 },
      (_, i) =>
        (((data[i * 4] * 0.2126 +
          data[i * 4 + 1] * 0.7152 +
          data[i * 4 + 2] * 0.0722) /
          255) *
          data[i * 4 + 3]) /
        255
    );
  } finally {
    bitmap.close();
  }
}

export function apertureSamplingShader(size: number) {
  return /* wgsl */ `
const APERTURE_SIZE=${size}u;
fn apertureCDFValue(index:u32,column:u32)->f32 {
  let v=textureLoad(apertureTexture,vec2i(vec2u(index%APERTURE_SIZE,index/APERTURE_SIZE)),0);
  return select(v.g,v.b,column==1u);
}
fn aperturePosition(u:vec2f,amplitude:bool)->vec2f {
  let column=select(0u,1u,amplitude);
  var low=0u;var high=APERTURE_SIZE*APERTURE_SIZE-1u;
  while low<high {
    let middle=(low+high)/2u;
    if apertureCDFValue(middle,column)<=u.x{low=middle+1u;}else{high=middle;}
  }
  var before=0.0;if low>0u{before=apertureCDFValue(low-1u,column);}
  let fraction=clamp((u.x-before)/max(apertureCDFValue(low,column)-before,1e-30),0.0,0.99999994);
  return (vec2f(vec2u(low%APERTURE_SIZE,low/APERTURE_SIZE))+vec2f(fraction,u.y))/f32(APERTURE_SIZE)-0.5;
}
`;
}

export function createAperture(
  gpu: GPUContext,
  settings: RendererSettings,
  changed = () => {}
) {
  const [loaded, setLoaded] = createSignal<{
    uri: string;
    mask: Float32Array;
  }>();
  let pending = Promise.resolve(),
    generation = 0,
    disposed = false;
  createEffect(() => {
    const uri = settings.camera.apertureTexture;
    const shape = settings.camera.lensShape;
    const token = ++generation;
    if (shape !== LensShape.Texture || !uri) {
      pending = Promise.resolve();
      return;
    }
    pending = decodeMask(uri).then((mask) => {
      apertureDistribution(mask, APERTURE_SIZE); // Validate before replacing the active aperture.
      if (!disposed && token === generation) {
        setLoaded({ uri, mask });
        changed();
      }
    });
    void pending.catch(() => {});
  });
  const data = createMemo(
    (
      previous:
        | {
            texture: GPUTexture;
            spectrum: GPUTexture | undefined;
            factor: number;
          }
        | undefined
    ) => {
      const shape = settings.camera.lensShape;
      const image = loaded();
      const mask =
        shape === LensShape.Texture &&
        image?.uri === settings.camera.apertureTexture
          ? image.mask
          : builtinMask(shape);
      const distribution = apertureDistribution(
        mask,
        APERTURE_SIZE,
        settings.bloom.enabled
      );
      const rgba = new Float32Array(mask.length * 4);
      mask.forEach((t, i) =>
        rgba.set(
          [
            t,
            distribution.cdf[i * 2],
            distribution.cdf[i * 2 + 1],
            Math.sqrt(t),
          ],
          i * 4
        )
      );
      const texture = gpu.tagResource(
        gpu.createTexture(
          { width: APERTURE_SIZE, height: APERTURE_SIZE, data: rgba },
          { label: 'Aperture transmission' }
        ),
        'frameImages'
      );
      const spectrum = settings.bloom.enabled
        ? gpu.tagResource(
            gpu.createTexture(
              {
                width: distribution.spectrumSize,
                height: distribution.spectrumSize,
                data: distribution.spectrum,
              },
              { label: 'Aperture diffraction spectrum' }
            ),
            'frameImages'
          )
        : undefined;
      previous?.texture.destroy();
      previous?.spectrum?.destroy();
      return { texture, spectrum, factor: distribution.factor };
    }
  );
  onCleanup(() => {
    disposed = true;
    generation++;
    const d = data();
    d.texture.destroy();
    d.spectrum?.destroy();
  });
  return {
    data,
    ready: () => pending,
    sampling: (x: PipelineBuilder) =>
      `${x.bindTexture('apertureTexture', 'unfilterable-float', data().texture)}\n${apertureSamplingShader(APERTURE_SIZE)}`,
  };
}
export type ApertureResources = ReturnType<typeof createAperture>;
