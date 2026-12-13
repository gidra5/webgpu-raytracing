import { encodeAcceleration } from '../src/scene/accelerationCache';
import { MESH_BVH_BUILDER } from '../src/bv';
import { NodeIO } from '@gltf-transform/core';
import { glMatrix } from 'gl-matrix';
glMatrix.setMatrixArrayType(Array);
import {
  KHRLightsPunctual,
  KHRMaterialsEmissiveStrength,
  KHRTextureTransform,
} from '@gltf-transform/extensions';
import { sceneFromDocument } from '../src/scene/gltf';
import { writeFile } from 'node:fs/promises';
import { createHash } from 'node:crypto';
import { validatePNG } from './png-integrity.mjs';

const [input, output, name, profile, source] = process.argv.slice(2);
if (!input || !output)
  throw new Error('Usage: prepare-scene.ts input.gltf output.glb name');
const io = new NodeIO().registerExtensions([
  KHRLightsPunctual,
  KHRMaterialsEmissiveStrength,
  KHRTextureTransform,
]);
const doc = await io.read(input);
if (source === 'taubench') {
  for (const node of doc.getRoot().listNodes())
    if (node.getCamera()) node.setName('Benchmark camera');
  for (const clip of doc.getRoot().listAnimations()) {
    if (clip.getName() === 'AllAnimationsCombined')
      clip.setName('Eternal Valley');
    // 27 FPS hide keys have zero X scale but retain tiny Y/Z export residue.
    // Make these fully collapsed, as in the other hide keys and the VR clip.
    for (const channel of clip.listChannels()) {
      if (channel.getTargetPath() !== 'scale') continue;
      const scales = channel.getSampler()!.getOutput()!;
      for (let i = 0; i < scales.getCount(); i++) {
        const [x, y, z] = scales.getElement(i, [0, 0, 0]);
        if (x === 0 && Math.max(Math.abs(y), Math.abs(z)) < 1e-4)
          scales.setElement(i, [0, 0, 0]);
      }
    }
  }
}
for (const texture of doc.getRoot().listTextures())
  if (texture.getMimeType() === 'image/png')
    texture.setImage(
      validatePNG(texture.getImage()!, texture.getName(), {
        dropInvalidICC: source === 'taubench',
      })
    );
if (source === 'taubench' && profile === 'preview') {
  // Only the static ground cover is instanced at the scene root. Keep the
  // complete animation hierarchy, including camera parents, skins and lights.
  const root = doc.getRoot();
  const animated = new Set(
    root
      .listAnimations()
      .flatMap((clip) =>
        clip.listChannels().map((channel) => channel.getTargetNode())
      )
  );
  for (const node of root.getDefaultScene()!.listChildren()) {
    if (
      !animated.has(node) &&
      !node.listChildren().length &&
      /^(Clover_|GEO-pebble)/.test(node.getMesh()?.getName() ?? '')
    )
      node.dispose();
  }
  const { default: sharp } = await import('sharp');
  for (const texture of root.listTextures()) {
    if (Math.max(...texture.getSize()!) <= 512) continue;
    const image = await sharp(texture.getImage()!)
      .resize(512, 512, { fit: 'inside' })
      .png()
      .toBuffer();
    texture.setImage(image).setMimeType('image/png');
  }
}
const imageHashes = doc
  .getRoot()
  .listTextures()
  .map((texture) =>
    createHash('sha256').update(texture.getImage()!).digest('hex')
  );
for (const material of doc.getRoot().listMaterials()) {
  if (material.getExtras().renderer_alpha_mask)
    material.setAlphaMode('MASK').setAlphaCutoff(0.5);
  if (material.getAlphaMode() === 'BLEND') {
    material.setAlphaMode('MASK').setAlphaCutoff(0.1);
    material.setExtras({
      ...material.getExtras(),
      rendererApproximation:
        'Alpha blending is represented as cutout; transmission is outside this renderer version.',
    });
  }
}
// FBX includes constant per-object actions. Do not offer clips that cannot change a pose.
if (name?.startsWith('Bistro') || name?.startsWith('Emerald')) {
  for (const animation of doc.getRoot().listAnimations()) {
    for (const channel of animation.listChannels()) {
      const sampler = channel.getSampler()!,
        output = sampler.getOutput()!;
      if (sampler.getInterpolation() === 'CUBICSPLINE') continue;
      const values = output.getArray()!,
        size = output.getElementSize();
      let constant = true;
      for (let i = size; i < values.length; i++) {
        if (
          Math.abs(values[i] - values[i % size]) >
          1e-5 * Math.max(1, Math.abs(values[i % size]))
        ) {
          constant = false;
          break;
        }
      }
      if (constant) {
        animation.removeChannel(channel);
        channel.dispose();
      }
    }
    if (!animation.listChannels().length) animation.dispose();
    else if (
      animation.listChannels().some((c) => !!c.getTargetNode()?.getCamera())
    )
      animation.setName('Camera tour');
  }
  const motion = doc
    .getRoot()
    .listAnimations()
    .filter((a) => a.getName() !== 'Camera tour');
  if (motion.length > 1) {
    const ambient = doc.createAnimation('Ambient motion');
    for (const animation of motion) {
      for (const channel of animation.listChannels()) {
        ambient.addSampler(channel.getSampler()!);
        ambient.addChannel(channel);
      }
      animation.dispose();
    }
  }
}
const scene = sceneFromDocument(doc, name);
// Store mesh-local acceleration topology with the asset; instance bounds are inexpensive at runtime.
let model = 0;
const cached = new Set();
const acceleration: Uint8Array[] = [];
let accelerationBytes = 0;
doc
  .getRoot()
  .getDefaultScene()
  ?.traverse((node) => {
    for (const primitive of node.getMesh()?.listPrimitives() ?? []) {
      const instance = scene.models[model++];
      if (
        !instance ||
        cached.has(primitive) ||
        node.getSkin() ||
        primitive.listTargets().length
      )
        continue;
      cached.add(primitive);
      const nodes = (instance.source ?? instance).bvh,
        bytes = encodeAcceleration(nodes);
      primitive.setExtras({
        ...primitive.getExtras(),
        rendererBVH: {
          encoding: 'bvh-v1',
          builder: MESH_BVH_BUILDER,
          offset: accelerationBytes,
          nodes: nodes.length,
          bytes: bytes.byteLength,
        },
      });
      acceleration.push(bytes);
      accelerationBytes += bytes.byteLength;
    }
  });
const accelerationData = Buffer.concat(acceleration);
const accelerationHash = createHash('sha256')
  .update(accelerationData)
  .digest('hex');
doc.getRoot().setExtras({
  ...doc.getRoot().getExtras(),
  rendererAcceleration: {
    uri: 'scene.bvh.bin',
    sha256: accelerationHash,
    bytes: accelerationBytes,
  },
});
await writeFile(output.replace(/\.glb$/, '.bvh.bin'), accelerationData);
await io.write(output, doc);
const prepared = await io.read(output);
for (const [index, texture] of prepared.getRoot().listTextures().entries()) {
  const digest = createHash('sha256').update(texture.getImage()!).digest('hex');
  if (digest !== imageHashes[index])
    throw new Error('Texture changed during preparation: ' + texture.getName());
}
for (const animation of prepared.getRoot().listAnimations())
  for (const channel of animation.listChannels()) {
    if (!channel.getSampler()?.getInput() || !channel.getSampler()?.getOutput())
      throw new Error(
        'Prepared animation has an invalid sampler: ' + animation.getName()
      );
  }
await writeFile(
  output.replace(/\.glb$/, '.summary.json'),
  JSON.stringify(
    {
      name,
      instances: scene.models.length,
      meshes: new Set(scene.models.map((m) => m.source ?? m)).size,
      triangles: scene.models.reduce((sum, m) => sum + m.faces.length, 0),
      materials: scene.materials.length,
      textures: scene.textures?.length ?? 0,
      clips: scene.clips?.map((c) => ({ name: c.name, duration: c.duration })),
      cameras: scene.cameras,
      lights: scene.lights?.length ?? 0,
    },
    null,
    2
  )
);
console.log('Saved prepared scene and acceleration data:', output);
