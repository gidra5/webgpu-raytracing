import { mat4, vec3 } from 'gl-matrix';
import { expect, it } from 'vitest';
import { createRenderer } from '../src/render';
import { setRasterCullingEnabled } from '../src/rasterCulling';
import { CacheResolution } from '../src/multiview/types';
import { SampleRetention } from '../src/store';
import { createTestState } from './support/appState';
import { cube, wall } from './support/secondaryScene';

const geometryLabels = [
  'Layer geometry normals and depth',
  'Layer geometry triangle and instance IDs',
  'Auxiliary geometry normals and depth',
  'Auxiliary geometry triangle and instance IDs',
  ...Array.from(
    { length: 5 },
    (_, i) => `View ${i + 1} raster depth and identities`
  ),
];

type GeometrySnapshot = {
  label: string;
  width: number;
  height: number;
  layers: number;
  format: GPUTextureFormat;
  components: number;
  words: Uint32Array;
};

async function readGeometryTextures(device: GPUDevice, textures: GPUTexture[]) {
  let size = 0;
  const copies = textures.map((texture) => {
    const components = texture.format === 'rg32uint' ? 2 : 4;
    expect(['rg32uint', 'rgba32float', 'rgba32uint']).toContain(texture.format);
    expect(texture.usage & GPUTextureUsage.COPY_SRC).not.toBe(0);
    const stride = Math.ceil((texture.width * components * 4) / 256) * 256;
    const offset = size;
    size += stride * texture.height * texture.depthOrArrayLayers;
    return { texture, components, stride, offset };
  });
  const readback = device.createBuffer({
    label: 'Geometry culling equality readback',
    size,
    usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
  });
  try {
    const encoder = device.createCommandEncoder();
    for (const { texture, stride, offset } of copies)
      encoder.copyTextureToBuffer(
        { texture },
        {
          buffer: readback,
          offset,
          bytesPerRow: stride,
          rowsPerImage: texture.height,
        },
        [texture.width, texture.height, texture.depthOrArrayLayers]
      );
    device.queue.submit([encoder.finish()]);
    await readback.mapAsync(GPUMapMode.READ);
    const padded = new Uint32Array(readback.getMappedRange());
    const result: GeometrySnapshot[] = copies.map(
      ({ texture, components, stride, offset }) => {
        const rowWords = texture.width * components;
        const rows = texture.height * texture.depthOrArrayLayers;
        const words = new Uint32Array(rowWords * rows);
        // Compare texture payloads, excluding implementation-owned row padding.
        for (let row = 0; row < rows; row++) {
          const start = offset / 4 + (row * stride) / 4;
          words.set(padded.subarray(start, start + rowWords), row * rowWords);
        }
        return {
          label: texture.label,
          width: texture.width,
          height: texture.height,
          layers: texture.depthOrArrayLayers,
          format: texture.format,
          components,
          words,
        };
      }
    );
    readback.unmap();
    return result;
  } finally {
    readback.destroy();
  }
}

function staticScene() {
  const mesh = cube();
  const background = wall([
    [-8, -8, -2],
    [8, -8, -2],
    [8, 8, -2],
    [-8, 8, -2],
  ]);
  const cutout = wall([
    [-8, -8, 2],
    [8, -8, 2],
    [8, 8, 2],
    [-8, 8, 2],
  ]);
  cutout.faces.forEach((face) => (face.materialIdx = 2));
  // These shared-mesh instances populate back/side/up/down cache views. The
  // final instance lies beyond every view's far plane and must be harmless.
  const instances = [
    [0, 0, 10],
    [6, 0, 5],
    [-6, 0, 5],
    [0, 6, 5],
    [0, -6, 5],
    [200, 200, 200],
  ].map((position, i) => ({
    ...mesh,
    name: `Geometry culling instance ${i}`,
    source: mesh,
    matrix: mat4.fromTranslation(
      mat4.create(),
      vec3.fromValues(position[0], position[1], position[2])
    ),
  }));
  return {
    name: 'Raster culling exact geometry fixture',
    models: [mesh, background, cutout, ...instances],
    materials: [
      {
        name: 'Opaque cube',
        color: vec3.fromValues(0.5, 0.7, 0.3),
        emission: vec3.create(),
      },
      {
        name: 'Opaque background',
        color: vec3.fromValues(0.7, 0.3, 0.2),
        emission: vec3.create(),
      },
      {
        name: 'Alpha-discarded foreground',
        color: vec3.fromValues(1, 1, 1),
        emission: vec3.create(),
        opacity: 0,
        alphaCutoff: 0.5,
      },
    ],
  };
}

async function captureGeometry(culling: boolean) {
  const canvas = document.createElement('canvas');
  canvas.style.cssText = 'width:16px;height:16px';
  document.body.append(canvas);
  const state = createTestState();
  const views = state.store.multiview.views.map((view) => ({
    ...view,
    resolution: { ...view.resolution },
  }));
  for (const view of views) {
    view.enabled = true;
    view.resolutionMode = CacheResolution.Absolute;
    view.resolution = { u: 16, v: 16, w: 32 };
    view.layers = 3;
  }
  state.setSettings({
    randomSeed: 42,
    camera: { jitterStrength: 0, near: 0.01, far: 50 },
    multiview: { views, depthResolution: 32, limitDepthResolution: false },
    reprojection: {
      secondaryViews: true,
      secondaryPlanes: true,
      secondaryDepthResolution: 32,
    },
    gBuffer: { layers: 3, samples: 1, policy: SampleRetention.KeepFirst },
    gi: { enabled: true, bouncesDepth: 1, samplesPerBounce: 1 },
    rayBudget: { enabled: true, scaling: 'per-pixel', perPixel: 0 },
    bloom: { enabled: false },
    motionBlur: { enabled: false },
  });
  let renderer: Awaited<ReturnType<typeof createRenderer>> | undefined;
  try {
    // The switch affects bundle creation, so each mode gets a fresh renderer.
    setRasterCullingEnabled(culling);
    renderer = await createRenderer(canvas, state);
    const gpu = renderer.debugGPU!;
    const errors: string[] = [];
    gpu.device.addEventListener('uncapturederror', (event) =>
      errors.push(event.error.message)
    );
    await renderer.loadScene(staticScene());
    state.setCamera([0, 0, 5], [0, 0, 0, 1]);
    await renderer.renderFrame(0);
    expect(state.runtime.error).toBe('');

    const argumentLabels = [...gpu.resources]
      .map((resource) => resource.label)
      .filter((label) => label.endsWith(' culled draw arguments'))
      .sort();
    expect(argumentLabels).toEqual(
      culling && gpu.device.features.has('indirect-first-instance')
        ? [
            'Additional geometry culled draw arguments',
            'Forward geometry culled draw arguments',
          ]
        : []
    );
    const textures = geometryLabels.map((label) => {
      const found = [...gpu.resources].filter(
        (resource) => resource.label === label
      );
      expect(found, label).toHaveLength(1);
      return found[0] as GPUTexture;
    });
    const snapshots = await readGeometryTextures(gpu.device, textures);
    await gpu.device.queue.onSubmittedWorkDone();
    expect(state.runtime.error).toBe('');
    expect(errors).toEqual([]);
    return snapshots;
  } finally {
    setRasterCullingEnabled(true);
    try {
      await renderer?.dispose();
    } finally {
      state.disposeState();
      canvas.remove();
    }
  }
}

it('preserves every geometry-map bit through culling, signed auxiliary peels, and alpha discard', async () => {
  const baseline = await captureGeometry(false);
  const culled = await captureGeometry(true);
  expect(culled.map((image) => image.label)).toEqual(geometryLabels);
  for (let i = 0; i < baseline.length; i++) {
    const expected = baseline[i];
    const actual = culled[i];
    expect(
      [
        actual.width,
        actual.height,
        actual.layers,
        actual.format,
        actual.words.length,
      ],
      actual.label
    ).toEqual([
      expected.width,
      expected.height,
      expected.layers,
      expected.format,
      expected.words.length,
    ]);
    const firstDifference = actual.words.findIndex(
      (word, index) => word !== expected.words[index]
    );
    expect(
      firstDifference,
      `First different payload word in ${actual.label}`
    ).toBe(-1);
  }

  const primary = baseline.find(
    (image) => image.label === 'Layer geometry triangle and instance IDs'
  )!;
  expect([primary.width, primary.height, primary.layers]).toEqual([16, 16, 3]);
  const center = 8 + 8 * primary.width;
  const layerPixels = primary.width * primary.height;
  expect(
    [0, 1, 2].map(
      (layer) => primary.words[(layer * layerPixels + center) * 2 + 1]
    )
  ).toEqual([0, 0, 1]);

  for (const image of baseline.filter(
    (snapshot) => snapshot.format !== 'rgba32float'
  )) {
    const objectComponent = image.components === 2 ? 1 : 2;
    let occupied = 0;
    const objects = new Set<number>();
    for (
      let i = objectComponent;
      i < image.words.length;
      i += image.components
    ) {
      const object = image.words[i];
      objects.add(object);
      occupied += Number(object !== 0xffffffff);
    }
    expect(objects.has(2), `Alpha cutout leaked into ${image.label}`).toBe(
      false
    );
    expect(objects.has(8), `Distant instance leaked into ${image.label}`).toBe(
      false
    );
    expect(occupied, `Empty identity map: ${image.label}`).toBeGreaterThan(0);
  }
}, 120000);
