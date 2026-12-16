import {
  decodeAcceleration,
  type AccelerationCache,
} from './accelerationCache';
import {
  WebIO,
  type Document,
  type Node,
  type Primitive,
  type TextureInfo,
} from '@gltf-transform/core';
import {
  KHRLightsPunctual,
  KHRMaterialsEmissiveStrength,
  KHRTextureTransform,
} from '@gltf-transform/extensions';
import { mat3, mat4, vec3 } from 'gl-matrix';
import { facesBVH, MESH_BVH_BUILDER } from '../bv';
import {
  createFace,
  type Material,
  type Model,
  type TextureData,
  type TextureRef,
  type PunctualLight,
} from './geometry';
import { evaluateClip, type AnimationClip } from './animation';
import { instanceBounds, refitMesh } from './acceleration';

export type SceneCamera = {
  name: string;
  position: number[];
  orientation: number[];
  yfov?: number;
  movementSpeed?: number;
  focusDistance?: number;
};
export type SceneAsset = {
  profile?: 'full' | 'preview';
  name: string;
  models: Model[];
  materials: Material[];
  textures?: TextureData[];
  lights?: PunctualLight[];
  cameras?: SceneCamera[];
  environmentURL?: string;
  environmentIntensity?: number;
  clips?: AnimationClip[];
  /** World-space bounds before and after the most recent geometry update. */
  visibilityBounds?: Float32Array;
  /** One old and one new world AABB per moved instance, in six-float rows. */
  connectionBounds?: Float32Array;
  evaluate?: (
    clip: number,
    time: number,
    loop: boolean
  ) => false | 'geometry' | 'transforms' | 'lights' | 'camera';
};

function textureRef(
  texture: object | null,
  info: TextureInfo | null,
  textures: object[]
): TextureRef | undefined {
  if (!texture) return;
  if (info?.getTexCoord() && info.getTexCoord() !== 0)
    throw new Error(
      'Prepare this scene with texture coordinates baked to TEXCOORD_0.'
    );
  const transform = info?.getExtension<
    import('@gltf-transform/extensions').Transform
  >('KHR_texture_transform');
  return {
    index: textures.indexOf(texture),
    offset: transform?.getOffset(),
    scale: transform?.getScale(),
    rotation: transform?.getRotation(),
    wrapS: info?.getWrapS(),
    wrapT: info?.getWrapT(),
  };
}
export async function loadGLTF(
  url: string,
  name: string,
  progress?: (message: string) => void,
  expectedSha?: string,
  signal?: AbortSignal
): Promise<SceneAsset> {
  const io = new WebIO().registerExtensions([
    KHRLightsPunctual,
    KHRMaterialsEmissiveStrength,
    KHRTextureTransform,
  ]);
  progress?.('Reading glTF data…');
  signal?.throwIfAborted();
  const response = await fetch(url, { signal });
  if (!response.ok)
    throw new Error('HTTP ' + response.status + ' loading ' + url);
  const bytes = new Uint8Array(await response.arrayBuffer());
  if (expectedSha) {
    progress?.('Verifying scene checksum…');
    const hash = Array.from(
      new Uint8Array(await crypto.subtle.digest('SHA-256', bytes)),
      (b) => b.toString(16).padStart(2, '0')
    ).join('');
    if (hash !== expectedSha)
      throw new Error(
        'Prepared scene checksum mismatch. Prepare this scene again.'
      );
  }
  progress?.(
    'Parsing ' + (bytes.byteLength / 1048576).toFixed(0) + ' MiB of glTF data…'
  );
  await new Promise((resolve) => setTimeout(resolve, 0));
  const document = await io.readBinary(bytes);
  signal?.throwIfAborted();
  progress?.('Creating meshes and animation data…');
  await new Promise((resolve) => setTimeout(resolve, 0));
  const cache = document.getRoot().getExtras().rendererAcceleration as
    | { uri: string; sha256: string; bytes: number }
    | undefined;
  let acceleration: Uint8Array | undefined;
  if (cache) {
    progress?.('Reading acceleration cache…');
    const response = await fetch(
      new URL(cache.uri, new URL(url, globalThis.location?.href)),
      { signal }
    );
    if (!response.ok)
      throw new Error('Missing acceleration cache. Prepare this scene again.');
    acceleration = new Uint8Array(await response.arrayBuffer());
    const hash = Array.from(
      new Uint8Array(await crypto.subtle.digest('SHA-256', acceleration)),
      (b) => b.toString(16).padStart(2, '0')
    ).join('');
    if (acceleration.byteLength !== cache.bytes || hash !== cache.sha256)
      throw new Error(
        'Acceleration cache checksum mismatch. Prepare this scene again.'
      );
  }
  signal?.throwIfAborted();
  const result = sceneFromDocument(document, name, acceleration);
  const native = document.getRoot().getExtras().rendererTextures as
    | {
        version: number;
        entries: Record<string, import('./blockTexture').BlockTextureSource>;
      }
    | undefined;
  if (native) {
    if (native.version !== 1)
      throw Error('Unsupported native-texture manifest version.');
    for (const [key, entry] of Object.entries(native.entries)) {
      const texture = result.textures?.[Number(key)];
      if (!texture)
        throw Error('Native texture manifest references an absent image.');
      texture.native = {
        ...entry,
        uri: new URL(entry.uri, new URL(url, globalThis.location?.href)).href,
      };
      texture.width = entry.width;
      texture.height = entry.height;
    }
  }
  return result;
}
export function sceneFromDocument(
  doc: Document,
  name = 'glTF scene',
  acceleration?: Uint8Array
): SceneAsset {
  const root = doc.getRoot(),
    textures = root.listTextures(),
    materials = root.listMaterials();
  const scene = root.getDefaultScene() ?? root.listScenes()[0];
  if (!scene) throw new Error('The asset contains no scene.');
  const nodes: Node[] = [];
  scene.traverse((node) => nodes.push(node));
  const models: Model[] = [],
    cache = new Map<Primitive, Model>();
  const animatedNodes = new Set(
    root
      .listAnimations()
      .flatMap((clip) =>
        clip.listChannels().map((channel) => channel.getTargetNode())
      )
  );
  const rest = nodes
    .filter((node) => animatedNodes.has(node))
    .map((node) => ({
      node,
      translation: [...node.getTranslation()],
      rotation: [...node.getRotation()],
      scale: [...node.getScale()],
      weights: [...node.getWeights()],
    }));
  const deformers: { node: Node; primitive: Primitive; model: Model }[] = [];
  const instances: { node: Node; model: Model }[] = [];
  const makeMesh = (primitive: Primitive): Model => {
    if (primitive.getMode() !== 4)
      throw new Error(
        'Only triangle primitives are supported. Triangulate this asset during preparation.'
      );
    const position = primitive.getAttribute('POSITION');
    if (!position) throw new Error('Mesh has no positions.');
    const vertices = Array.from({ length: position.getCount() }, (_, i) =>
      vec3.fromValues(
        ...(position.getElement(i, []) as unknown as [number, number, number])
      )
    );
    const normal = primitive.getAttribute('NORMAL'),
      uv = primitive.getAttribute('TEXCOORD_0');
    const normals = vertices.map((_, i) =>
      normal
        ? vec3.fromValues(
            ...(normal.getElement(i, []) as unknown as [number, number, number])
          )
        : vec3.create()
    );
    const uvs = vertices.map((_, i) =>
      uv
        ? vec3.fromValues(
            ...(uv.getElement(i, []) as unknown as [number, number]),
            0
          )
        : vec3.create()
    );
    const indices =
      primitive.getIndices()?.getArray() ??
      Uint32Array.from(vertices.map((_, i) => i));
    const materialIdx = Math.max(0, materials.indexOf(primitive.getMaterial()));
    const points = vertices.map((_, id) => ({
      position: id,
      normal: id,
      texture: id,
    }));
    const faces = Array.from({ length: indices.length / 3 }, (_, i) => {
      const ids = [indices[i * 3], indices[i * 3 + 1], indices[i * 3 + 2]];
      const face = createFace({
        idx: i,
        materialIdx,
        p0: vertices[ids[0]],
        p1: vertices[ids[1]],
        p2: vertices[ids[2]],
        points: ids.map((id) => points[id]) as any,
      });
      if (!normal)
        for (const id of ids)
          vec3.add(normals[id], normals[id], face.plane.slice(0, 3) as vec3);
      return face;
    });
    for (const n of normals) vec3.normalize(n, n);
    const cached = primitive.getExtras().rendererBVH as
      | Model['bvh']
      | AccelerationCache
      | undefined;
    if (cached && !Array.isArray(cached) && !acceleration)
      throw new Error('Missing prepared acceleration data.');
    const cachedNodes = cached
      ? Array.isArray(cached)
        ? cached
        : decodeAcceleration(acceleration!, cached, faces.length)
      : undefined;
    // Old caches remain loadable and validated; upgrade their median splits once
    // per load. Re-preparing assets stores the new tree and avoids this CPU work.
    const hierarchy =
      cached && !Array.isArray(cached) && cached.builder === MESH_BVH_BUILDER
        ? cachedNodes!
        : facesBVH(faces, vertices);
    return {
      name: primitive.getName() || 'Mesh',
      vertices,
      normals,
      uvs,
      faces,
      bvh: hierarchy,
    };
  };
  for (const node of nodes)
    for (const primitive of node.getMesh()?.listPrimitives() ?? []) {
      const deform = !!node.getSkin() || primitive.listTargets().length > 0;
      let mesh = !deform ? cache.get(primitive) : undefined;
      if (!mesh) {
        mesh = makeMesh(primitive);
        if (!deform) cache.set(primitive, mesh);
      }
      const model: Model = {
        ...mesh,
        name: node.getName() || mesh.name,
        source: mesh,
        matrix: node.getWorldMatrix(),
      };
      models.push(model);
      instances.push({ node, model });
      if (deform) deformers.push({ node, primitive, model: mesh });
    }
  const clips: AnimationClip[] = root
    .listAnimations()
    .toSorted(
      (a, b) =>
        Number(b.getName() === 'Ambient motion') -
        Number(a.getName() === 'Ambient motion')
    )
    .map((animation, index) => ({
      camera: animation.listChannels().some((c) => {
        let camera = false;
        c.getTargetNode()?.traverse((node) => {
          camera ||= !!node.getCamera();
        });
        return camera;
      }),
      name: animation.getName() || `Clip ${index + 1}`,
      duration: 0,
      tracks: animation.listChannels().map((channel) => {
        const sampler = channel.getSampler()!,
          node = channel.getTargetNode()!,
          path = channel.getTargetPath();
        const input = sampler.getInput()!,
          output = sampler.getOutput()!;
        const times = input.getArray()!,
          values = output.getArray()!;
        const cubic = sampler.getInterpolation() === 'CUBICSPLINE';
        const size = values.length / times.length / (cubic ? 3 : 1);
        return {
          times,
          values,
          size,
          rotation: path === 'rotation',
          interpolation: sampler.getInterpolation(),
          apply(value: number[]) {
            if (path === 'translation') node.setTranslation(value as any);
            else if (path === 'rotation') node.setRotation(value as any);
            else if (path === 'scale') node.setScale(value as any);
            else if (path === 'weights') node.setWeights(value);
          },
        };
      }),
    }));
  for (const clip of clips)
    clip.duration = Math.max(
      0,
      ...clip.tracks.map((t) => t.times[t.times.length - 1] ?? 0)
    );
  const lightNodes = nodes.filter((n) => n.getExtension('KHR_lights_punctual'));
  const lights: PunctualLight[] = lightNodes.map(() => ({
    type: 'point',
    color: [1, 1, 1],
    intensity: 1,
    position: [0, 0, 0],
    direction: [0, 0, -1],
  }));
  function updateLights() {
    lightNodes.forEach((node, i) => {
      const extension = node.getExtension<
        import('@gltf-transform/extensions').Light
      >('KHR_lights_punctual')!;
      const world = node.getWorldMatrix();
      Object.assign(lights[i], {
        type: extension.getType(),
        color: extension.getColor(),
        intensity: extension.getIntensity(),
        position: node.getWorldTranslation(),
        direction: Array.from(
          vec3.normalize(
            vec3.create(),
            vec3.transformMat3(
              vec3.create(),
              [0, 0, -1],
              mat3.fromMat4(mat3.create(), world)
            )
          )
        ),
        range: extension.getRange(),
        innerCone: extension.getInnerConeAngle(),
        outerCone: extension.getOuterConeAngle(),
      });
    });
  }
  function deform() {
    for (const { node, primitive, model } of deformers) {
      const position = primitive.getAttribute('POSITION')!,
        normal = primitive.getAttribute('NORMAL'),
        targets = primitive.listTargets();
      const weights = node.getWeights().length
        ? node.getWeights()
        : node.getMesh()!.getWeights();
      const skin = node.getSkin(),
        joints = primitive.getAttribute('JOINTS_0'),
        jointWeights = primitive.getAttribute('WEIGHTS_0');
      const inverseMesh = mat4.invert(mat4.create(), node.getWorldMatrix())!;
      const jointMatrices = skin?.listJoints().map((joint, i) => {
        const bind =
          skin.getInverseBindMatrices()?.getElement(i, []) ??
          Array.from(mat4.create());
        return mat4.multiply(
          mat4.create(),
          inverseMesh,
          mat4.multiply(mat4.create(), joint.getWorldMatrix(), bind as mat4)
        );
      });
      for (let i = 0; i < model.vertices.length; i++) {
        const p = position.getElement(i, []),
          n = normal?.getElement(i, []) ?? [0, 0, 0];
        targets.forEach((target, t) => {
          const w = weights[t] ?? 0;
          if (w === 0) return;
          const dp = target.getAttribute('POSITION')?.getElement(i, []),
            dn = target.getAttribute('NORMAL')?.getElement(i, []);
          for (let k = 0; k < 3; k++) {
            if (dp) p[k] += dp[k] * w;
            if (dn) n[k] += dn[k] * w;
          }
        });
        if (jointMatrices && joints && jointWeights) {
          const ids = joints.getElement(i, []),
            ws = jointWeights.getElement(i, []),
            sum = ws.reduce((a, b) => a + b, 0);
          const blended = new Float32Array(16) as mat4;
          if (sum > 0)
            for (let j = 0; j < ids.length; j++)
              for (let k = 0; k < 16; k++)
                blended[k] += (jointMatrices[ids[j]][k] * ws[j]) / sum;
          else mat4.identity(blended);
          vec3.transformMat4(model.vertices[i], p as vec3, blended);
          vec3.transformMat3(
            model.normals[i],
            n as vec3,
            mat3.normalFromMat4(mat3.create(), blended)
          );
        } else {
          vec3.copy(model.vertices[i], p as vec3);
          vec3.copy(model.normals[i], n as vec3);
        }
        vec3.normalize(model.normals[i], model.normals[i]);
      }
      model.faces.forEach((face, i) => {
        const ids = face.points.map((p) => p.position);
        model.faces[i] = createFace({
          ...face,
          p0: model.vertices[ids[0]],
          p1: model.vertices[ids[1]],
          p2: model.vertices[ids[2]],
        });
      });
      if (!normal) {
        for (const n of model.normals) vec3.set(n, 0, 0, 0);
        for (const face of model.faces)
          for (const point of face.points)
            vec3.add(
              model.normals[point.normal],
              model.normals[point.normal],
              face.plane.slice(0, 3) as vec3
            );
        for (const n of model.normals) vec3.normalize(n, n);
      }
      refitMesh(model);
    }
    for (const { node, model } of instances)
      model.matrix = node.getWorldMatrix();
    updateLights();
  }
  const sceneMaterials: Material[] = materials.map((material) => {
    const base = material.getBaseColorFactor(),
      strength =
        material
          .getExtension<
            import('@gltf-transform/extensions').EmissiveStrength
          >('KHR_materials_emissive_strength')
          ?.getEmissiveStrength() ?? 1;
    return {
      name: material.getName(),
      color: vec3.fromValues(base[0], base[1], base[2]),
      emission: vec3.scale(
        vec3.create(),
        material.getEmissiveFactor(),
        strength
      ),
      metallic: material.getMetallicFactor(),
      roughness: material.getRoughnessFactor(),
      opacity: base[3],
      alphaCutoff:
        material.getAlphaMode() === 'MASK' ? material.getAlphaCutoff() : -1,
      doubleSided: material.getDoubleSided(),
      normalScale: material.getNormalScale(),
      baseColorTexture: textureRef(
        material.getBaseColorTexture(),
        material.getBaseColorTextureInfo(),
        textures
      ),
      normalTexture: textureRef(
        material.getNormalTexture(),
        material.getNormalTextureInfo(),
        textures
      ),
      metallicRoughnessTexture: textureRef(
        material.getMetallicRoughnessTexture(),
        material.getMetallicRoughnessTextureInfo(),
        textures
      ),
      emissiveTexture: textureRef(
        material.getEmissiveTexture(),
        material.getEmissiveTextureInfo(),
        textures
      ),
    };
  });
  if (!sceneMaterials.length)
    sceneMaterials.push({
      name: 'Default',
      color: vec3.fromValues(0.8, 0.8, 0.8),
      emission: vec3.create(),
    });
  deform();
  const cameraNodes = nodes.filter((n) => n.getCamera());
  const cameras = cameraNodes.map((n) => ({
    name: n.getName() || 'Camera',
    position: n.getWorldTranslation(),
    orientation: n.getWorldRotation(),
    yfov: n.getCamera()!.getYFov(),
  }));
  // A camera or its ancestors may animate without changing the radiance field.
  // Include parent transforms and skin joints so mixed clips remain invalidating.
  const GEOMETRY = 1,
    TRANSFORMS = 2,
    LIGHTS = 4,
    CAMERA = 8;
  const effects = new Map<Node, number>();
  const affect = (node: Node, kind: number) => {
    for (
      let ancestor: Node | null = node;
      ancestor;
      ancestor = ancestor.getParentNode()
    )
      effects.set(ancestor, (effects.get(ancestor) ?? 0) | kind);
  };
  for (const { node } of instances) affect(node, TRANSFORMS);
  for (const { node } of deformers) {
    if (node.getSkin()) {
      affect(node, GEOMETRY);
      for (const joint of node.getSkin()!.listJoints()) affect(joint, GEOMETRY);
    }
  }
  for (const node of lightNodes) affect(node, LIGHTS);
  for (const node of cameraNodes) affect(node, CAMERA);
  const morphNodes = new Set(deformers.map(({ node }) => node));
  const pose = (node: Node) => [
    ...node.getTranslation(),
    ...node.getRotation(),
    ...node.getScale(),
    ...node.getWeights(),
  ];
  let signature = '';
  const visibilityBounds = clips.length ? new Float32Array(12) : undefined;
  let connectionBounds = new Float32Array(0);
  const deforming = new Set(deformers.map((d) => d.model));
  function unionBounds(changed: Model[], offset: number) {
    const values = visibilityBounds!;
    values.fill(Infinity, offset, offset + 3);
    values.fill(-Infinity, offset + 3, offset + 6);
    if (offset === 0 && connectionBounds.length !== changed.length * 12)
      connectionBounds = new Float32Array(changed.length * 12);
    let at = offset;
    for (const model of changed) {
      const { min, max } = instanceBounds(model);
      connectionBounds.set(min, at);
      connectionBounds.set(max, at + 3);
      at += 12;
      for (let axis = 0; axis < 3; axis++) {
        values[offset + axis] = Math.min(values[offset + axis], min[axis]);
        values[offset + 3 + axis] = Math.max(
          values[offset + 3 + axis],
          max[axis]
        );
      }
    }
  }
  return {
    name,
    models,
    visibilityBounds,
    get connectionBounds() {
      return connectionBounds;
    },
    materials: sceneMaterials,
    textures: textures.map((t) => ({
      name: t.getName(),
      bytes: t.getImage()!,
      mimeType: t.getMimeType(),
      width: t.getSize()?.[0],
      height: t.getSize()?.[1],
    })),
    lights,
    clips,
    cameras,
    // Static assets must not retain the glTF node graph through an inert
    // evaluator closure. Models/materials/textures already own their data.
    evaluate: clips.length
      ? (clip, time, loop) => {
          const next = `${clip}:${time}:${loop}`;
          if (next === signature) return false;
          signature = next;
          const previousPoses = rest.map(({ node }) => pose(node));
          for (const r of rest) {
            r.node
              .setTranslation(r.translation as any)
              .setRotation(r.rotation as any)
              .setScale(r.scale as any)
              .setWeights(r.weights);
          }
          evaluateClip(clips[clip] ?? clips[0], time, loop);
          let changed = 0;
          rest.forEach(({ node }, i) => {
            const previous = previousPoses[i],
              current = pose(node);
            if (current.slice(0, 10).some((value, k) => value !== previous[k]))
              changed |= effects.get(node) ?? 0;
            if (
              morphNodes.has(node) &&
              (current.length !== previous.length ||
                current
                  .slice(10)
                  .some((value, k) => value !== previous[k + 10]))
            )
              changed |= GEOMETRY;
          });
          // Even a deformation that leaves its enclosing box unchanged can
          // change visibility inside it. Include every refitted mesh.
          const dirty: Model[] = [];
          if (changed & (GEOMETRY | TRANSFORMS)) {
            for (const { node, model } of instances) {
              const matrix = node.getWorldMatrix();
              if (
                (changed & GEOMETRY && deforming.has(model.source ?? model)) ||
                matrix.some((v, k) => v !== model.matrix?.[k])
              )
                dirty.push(model);
            }
            unionBounds(dirty, 0);
          }
          if (changed & GEOMETRY) deform();
          else {
            if (changed & TRANSFORMS)
              for (const { node, model } of instances)
                model.matrix = node.getWorldMatrix();
            if (changed & LIGHTS) updateLights();
          }
          if (changed & (GEOMETRY | TRANSFORMS)) unionBounds(dirty, 6);
          if (changed & CAMERA)
            cameraNodes.forEach((n, i) =>
              Object.assign(cameras[i], {
                position: n.getWorldTranslation(),
                orientation: n.getWorldRotation(),
              })
            );
          return changed & GEOMETRY
            ? 'geometry'
            : changed & TRANSFORMS
              ? 'transforms'
              : changed & LIGHTS
                ? 'lights'
                : changed & CAMERA
                  ? 'camera'
                  : false;
        }
      : undefined,
  };
}
