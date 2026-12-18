import { it, expect } from 'vitest';
import { vec3 } from 'gl-matrix';
import { createRenderer } from '../src/render';
import { createTestState as createAppState } from './support/appState';
import { SkyboxType, Tonemapping } from '../src/store';
import {
  createFace,
  type Model,
  type Material,
  type TextureData,
} from '../src/scene/geometry';
import { facesBVH } from '../src/bv';
function triangle(z: number, materialIdx = 0): Model {
  const vertices = [
    vec3.fromValues(-3, -3, z),
    vec3.fromValues(3, -3, z),
    vec3.fromValues(0, 3, z),
  ];
  const faces = [
    createFace({
      idx: 0,
      materialIdx,
      p0: vertices[0],
      p1: vertices[1],
      p2: vertices[2],
      points: [0, 1, 2].map((i) => ({
        position: i,
        normal: i,
        texture: i,
      })) as any,
    }),
  ];
  return {
    name: 'Triangle',
    vertices,
    faces,
    normals: vertices.map(() => vec3.fromValues(0, 0, 1)),
    uvs: [
      vec3.fromValues(0, 0, 0),
      vec3.fromValues(1, 0, 0),
      vec3.fromValues(0.5, 1, 0),
    ],
    bvh: facesBVH(faces, vertices),
  };
}
async function pixelTexture(rgba: number[]): Promise<TextureData> {
  const canvas = new OffscreenCanvas(1, 1),
    ctx = canvas.getContext('2d')!;
  ctx.putImageData(new ImageData(new Uint8ClampedArray(rgba), 1, 1), 0, 0);
  return {
    name: 'Fixture',
    mimeType: 'image/png',
    bytes: new Uint8Array(
      await (await canvas.convertToBlob({ type: 'image/png' })).arrayBuffer()
    ),
  };
}
const material = (patch: Partial<Material> = {}): Material => ({
  name: 'Fixture',
  color: vec3.fromValues(1, 1, 1),
  emission: vec3.create(),
  ...patch,
});
it('keeps environment energy consistent when combining light and BSDF sampling', async () => {
  const header = new TextEncoder().encode(
    '#?RADIANCE\nFORMAT=32-bit_rle_rgbe\n\n-Y 2 +X 4\n'
  );
  const bytes = new Uint8Array(header.length + 8 * 4);
  bytes.set(header);
  for (let i = header.length; i < bytes.length; i += 4)
    bytes.set([128, 128, 128, 129], i);
  const url = URL.createObjectURL(
    new Blob([bytes], { type: 'image/vnd.radiance' })
  );
  const canvas = document.createElement('canvas');
  canvas.style.cssText = 'width:16px;height:16px';
  document.body.append(canvas);
  const state = createAppState();
  state.setSettings({
    skybox: SkyboxType.Exr,
    tonemapping: Tonemapping.None,
    randomSeed: 42,
    gBuffer: { layers: 1, samples: 64 },
    gi: {},
  });
  const renderer = await createRenderer(canvas, state);
  try {
    await renderer.loadScene({
      name: 'Uniform environment',
      models: [triangle(-2)],
      materials: [material({ color: vec3.fromValues(0.5, 0.25, 0.125) })],
      environmentURL: url,
    });
    for (const [bouncesDepth, enabled] of [
      [1, false],
      [2, false],
      [1, true],
    ] as const) {
      state.setSettings({
        gi: {
          enabled,

          bouncesDepth,
        },
      });
      renderer.debugGPU!.device.pushErrorScope('validation');
      for (let i = 0; i < state.store.gBuffer.samples; i++)
        await renderer.renderFrame(performance.now());
      const frame = await renderer.renderFrame(performance.now(), true);
      const validation = await renderer.debugGPU!.device.popErrorScope();
      expect(validation?.message).toBeUndefined();
      expect(state.runtime.error).toBe('');
      if (!frame) throw new Error('Missing capture');
      // The interior is a uniform Lambertian receiver under a constant sky.
      // Measure linear energy across its central footprint before tone mapping.
      const linear = (await renderer.captureLinear()).pixels;
      const mean = [0, 0, 0];
      for (let y = 6; y < 10; y++)
        for (let x = 6; x < 10; x++)
          for (let c = 0; c < 3; c++)
            mean[c] += linear[(x + y * 16) * 4 + c] / 16;

      [0.5, 0.25, 0.125].forEach((expected, c) =>
        expect(Math.abs(mean[c] / expected - 1)).toBeLessThan(0.12)
      );
    }
    expect(state.runtime.error).toBe('');
  } finally {
    await renderer.dispose();
    state.disposeState();
    canvas.remove();
    URL.revokeObjectURL(url);
  }
}, 120000);
it('renders texture color, cutout visibility/shadows, normal mapping and metallic roughness', async () => {
  const canvas = document.createElement('canvas');
  canvas.style.cssText = 'width:32px;height:32px';
  document.body.append(canvas);
  const state = createAppState();
  state.setSettings({
    skybox: SkyboxType.None,
    tonemapping: Tonemapping.None,
    gBuffer: { layers: 1 },
    reprojection: { enabled: false },
    randomSeed: 42,
    camera: {
      jitterStrength: 0,
    },
    gi: {
      bouncesDepth: 1,
    },
  });
  const renderer = await createRenderer(canvas, state);
  const center = (frame: Awaited<ReturnType<typeof renderer.renderFrame>>) => {
    if (!frame) throw new Error('Capture was not returned');
    const i = (16 + 16 * frame.width) * 4;
    return [...frame.pixels.slice(i, i + 4)];
  };
  try {
    const image = await pixelTexture([128, 64, 192, 255]);
    await renderer.loadScene({
      name: 'Texture',
      models: [triangle(-2)],
      materials: [
        material({
          emission: vec3.fromValues(1, 1, 1),
          emissiveTexture: { index: 0 },
        }),
      ],
      textures: [image],
    });
    const encoded = center(await renderer.renderFrame(performance.now(), true));
    [128, 64, 192].forEach((value, i) =>
      expect(encoded[i]).toBeCloseTo(value, -1)
    );
    await renderer.loadScene({
      name: 'RGB data with unused alpha',
      models: [triangle(-2)],
      materials: [
        material({
          emission: vec3.fromValues(1, 1, 1),
          emissiveTexture: { index: 0 },
        }),
      ],
      textures: [
        {
          name: 'Transparent red',
          mimeType: 'image/png',
          bytes: Uint8Array.from(
            atob(
              'iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR4AWP4z8DAAAAEAQEAtXZJLAAAAABJRU5ErkJggg=='
            ),
            (c) => c.charCodeAt(0)
          ),
        },
      ],
    });
    expect(center(await renderer.renderFrame(performance.now(), true))).toEqual(
      [255, 0, 0, 255]
    );
    const transparent = await pixelTexture([255, 255, 255, 0]);
    await renderer.loadScene({
      name: 'Cutout',
      models: [triangle(-1), triangle(-2, 1)],
      materials: [
        material({
          emission: vec3.fromValues(1000, 0, 0),
          baseColorTexture: { index: 0 },
          alphaCutoff: 0.5,
          doubleSided: true,
        }),
        material({ emission: vec3.fromValues(0, 1, 0) }),
      ],
      textures: [transparent],
    });
    expect(center(await renderer.renderFrame(performance.now(), true))).toEqual(
      [0, 255, 0, 255]
    );
    state.setSettings({
      skybox: SkyboxType.Plain,
      sunIntensity: 0.25,
      sunDirection: [0, 0, 1],
      environmentIntensity: 0,
    });
    await renderer.loadScene({
      name: 'Cutout shadow',
      models: [triangle(-1), triangle(-2, 1)],
      materials: [
        material({
          baseColorTexture: { index: 0 },
          alphaCutoff: 0.5,
          doubleSided: true,
        }),
        material({ color: vec3.fromValues(1, 0, 0) }),
      ],
      textures: [transparent],
    });
    const lit = center(await renderer.renderFrame(performance.now(), true));
    expect(lit[0]).toBeGreaterThan(120);
    expect(lit[1]).toBe(0);
    async function normalValue(rgba: number[]) {
      await renderer.loadScene({
        name: 'Normal',
        models: [triangle(-2)],
        materials: [material({ normalTexture: { index: 0 } })],
        textures: [await pixelTexture(rgba)],
      });
      return center(await renderer.renderFrame(performance.now(), true))[0];
    }
    expect(await normalValue([128, 128, 255, 255])).toBeGreaterThan(
      (await normalValue([255, 128, 128, 255])) + 60
    );
    async function roughness(value: number) {
      await renderer.loadScene({
        name: 'Metal',
        models: [triangle(-2)],
        materials: [material({ metallic: 1, roughness: value })],
      });
      return center(await renderer.renderFrame(performance.now(), true))[0];
    }
    expect(await roughness(0.1)).toBeGreaterThan((await roughness(1)) + 60);
  } finally {
    renderer.dispose();
    state.disposeState();
    canvas.remove();
  }
}, 60000);
it('covers partial edge tiles and preserves distant textures on large surfaces', async () => {
  const canvas = document.createElement('canvas');
  canvas.style.cssText = 'width:257px;height:129px';
  document.body.append(canvas);
  const state = createAppState();
  state.setSettings({
    skybox: SkyboxType.None,
    tonemapping: Tonemapping.None,
    gBuffer: { layers: 1 },
    randomSeed: 42,
    camera: {
      jitterStrength: 0,
    },
    gi: {
      bouncesDepth: 1,
    },
  });
  const renderer = await createRenderer(canvas, state);
  const model = triangle(-100);
  model.vertices.forEach((v) => {
    v[0] *= 100;
    v[1] *= 100;
  });
  model.faces = [
    createFace({
      idx: 0,
      materialIdx: 0,
      p0: model.vertices[0],
      p1: model.vertices[1],
      p2: model.vertices[2],
      points: model.faces[0].points,
    }),
  ];
  model.bvh = facesBVH(model.faces, model.vertices);
  try {
    await renderer.loadScene({
      name: 'Tile coverage',
      models: [model],
      materials: [material({ emission: vec3.fromValues(0, 1, 0) })],
    });
    const frame = await renderer.renderFrame(performance.now(), true);
    if (!frame) throw new Error('Missing capture');
    for (let i = 0; i < frame.pixels.length; i += 4)
      expect([...frame.pixels.slice(i, i + 4)]).toEqual([0, 255, 0, 255]);
    const image = new OffscreenCanvas(128, 128),
      context = image.getContext('2d')!;
    for (let x = 0; x < 128; x += 4) {
      context.fillStyle = (x / 4) % 2 ? '#0000ff' : '#ff0000';
      context.fillRect(x, 0, 4, 128);
    }
    const bytes = new Uint8Array(
      await (await image.convertToBlob({ type: 'image/png' })).arrayBuffer()
    );
    await renderer.loadScene({
      name: 'Distant texture density',
      models: [model],
      materials: [
        material({
          emission: vec3.fromValues(1, 1, 1),
          emissiveTexture: { index: 0 },
        }),
      ],
      textures: [
        {
          name: 'Stripes',
          mimeType: 'image/png',
          bytes,
          width: 128,
          height: 128,
        },
      ],
    });
    const textured = await renderer.renderFrame(performance.now(), true);
    if (!textured) throw new Error('Missing capture');
    let distinct = 0;
    for (let x = 10; x < textured.width - 10; x++) {
      const offset = (Math.floor(textured.height / 2) * textured.width + x) * 4;
      if (Math.abs(textured.pixels[offset] - textured.pixels[offset + 2]) > 180)
        distinct++;
    }
    expect(distinct).toBeGreaterThan(40);
    expect(state.runtime.error).toBe('');
  } finally {
    await renderer.dispose();
    state.disposeState();
    canvas.remove();
  }
}, 30000);
it('lights double-sided surfaces without self-shadowing at positive and negative coordinates', async () => {
  const canvas = document.createElement('canvas');
  canvas.style.cssText = 'width:16px;height:16px';
  document.body.append(canvas);
  const state = createAppState();
  state.setSettings({
    skybox: SkyboxType.Plain,
    environmentIntensity: 0,
    sunIntensity: 0.25,
    sunDirection: [0, 0, 1],
    tonemapping: Tonemapping.None,
    gBuffer: { layers: 1 },
    randomSeed: 42,
    gi: {
      bouncesDepth: 2,
    },
  });
  const renderer = await createRenderer(canvas, state);
  try {
    for (const z of [-2, 2]) {
      const model = triangle(z);
      if (z === 2) model.normals.forEach((n) => vec3.zero(n));
      await renderer.loadScene({
        name: 'Double-sided offset',
        models: [model],
        materials: [material({ doubleSided: true })],
      });
      state.setCamera([0, 0, z + 2]);
      const frame = await renderer.renderFrame(performance.now(), true);
      if (!frame) throw new Error('Missing capture');
      const offset = (8 * frame.width + 8) * 4;
      for (let c = 0; c < 3; c++)
        expect(frame.pixels[offset + c]).toBeCloseTo(137, -1);
    }
    expect(state.runtime.error).toBe('');
  } finally {
    await renderer.dispose();
    state.disposeState();
    canvas.remove();
  }
}, 30000);
it('filters the visible HDR background independently of the lighting proposal', async () => {
  const header = new TextEncoder().encode(
      '#?RADIANCE\nFORMAT=32-bit_rle_rgbe\n\n-Y 2 +X 4\n'
    ),
    bytes = new Uint8Array(header.length + 32);
  bytes.set(header);
  for (let i = 0; i < 8; i++)
    bytes.set(
      i % 2 ? [0, 0, 128, 129] : [128, 0, 0, 129],
      header.length + i * 4
    );
  const url = URL.createObjectURL(
    new Blob([bytes], { type: 'image/vnd.radiance' })
  );
  const canvas = document.createElement('canvas');
  canvas.style.cssText = 'width:16px;height:16px';
  document.body.append(canvas);
  const state = createAppState();
  state.setSettings({
    skybox: SkyboxType.Exr,
    tonemapping: Tonemapping.None,
    gBuffer: { layers: 1 },
    gi: {
      bouncesDepth: 1,
    },
  });
  const renderer = await createRenderer(canvas, state);
  try {
    await renderer.loadScene({
      name: 'Background',
      models: [triangle(2)],
      materials: [material()],
      environmentURL: url,
    });
    const frame = await renderer.renderFrame(performance.now(), true);
    if (!frame) throw new Error('Missing capture');
    const offset = (8 * frame.width + 8) * 4;
    expect(frame.pixels[offset]).toBeGreaterThan(150);
    expect(frame.pixels[offset + 2]).toBeGreaterThan(150);
    expect(frame.pixels[offset + 1]).toBe(0);
    expect(state.runtime.error).toBe('');
  } finally {
    await renderer.dispose();
    state.disposeState();
    canvas.remove();
    URL.revokeObjectURL(url);
  }
}, 30000);
