import { expect, it } from 'vitest';
import {
  referenceError,
  rasterCoverage,
} from '../scripts/support/profile-quality';

it('separates sky, raster interiors, instance boundaries and sampled black', () => {
  const ids = new Uint32Array([0xffffffff, 1, 1, 1, 2, 2, 2]);
  const pixels = new Float32Array(28);
  pixels[3] = 1; // A sampled black miss.
  pixels[4 * 2 + 3] = 1; // A sampled black interior.
  expect(rasterCoverage({ width: 7, height: 1, pixels }, ids)).toEqual({
    hits: 6,
    emptyHits: 5,
    misses: 1,
    emptySky: 0,
    edges: 3,
    emptyEdges: 3,
  });
});

it('averages linear footprints before tone mapping and counts native coverage', () => {
  const width = 640,
    height = 360;
  const pixels = new Float32Array(width * height * 4);
  const rgb = new Array<number>(320 * 180 * 3);
  for (let y = 0; y < 180; y++) {
    for (let x = 0; x < 320; x++) {
      const i = x + y * 320;
      // A single bright pixel is the entire signal in each 2x2 footprint.
      const v = (i % 13) + 1;
      pixels.set([4 * v, 8 * v, 12 * v, 1], 4 * (2 * x + 2 * y * width));
      rgb[3 * i] = v;
      rgb[3 * i + 1] = 2 * v;
      rgb[3 * i + 2] = 3 * v;
    }
  }
  const image = { width, height, pixels };
  const reference = { rgb, exposure: 0.05 };
  expect(referenceError(image, reference)).toEqual({
    relativeLinearRMSE: 0,
    displayRMSE: 0,
    meanRGBRatio: 1,
    coverage: 0.25,
    emptyFraction: 0.75,
    mostlyEmptyFraction: 1,
    mostlyEmptyErrorShare: 0,
    worstOnePercentShare: 0,
    worstThousandthShare: 0,
  });
  const corrected = pixels.slice();
  corrected[0] += 10;
  corrected[7] = 1;
  expect(
    referenceError({ ...image, pixels: corrected }, reference, pixels)
  ).toMatchObject({
    coverage: 0.25,
    mostlyEmptyErrorShare: 1,
    worstOnePercentShare: 1,
    worstThousandthShare: 1,
  });
  pixels.fill(0);
  expect(referenceError(image, reference).relativeLinearRMSE).toBe(1);
  pixels[0] = NaN;
  expect(() => referenceError(image, reference)).toThrow('Invalid');
  expect(() => referenceError({ ...image, width: 641 }, reference)).toThrow(
    'dimensions'
  );
});
