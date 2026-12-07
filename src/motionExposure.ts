import { mat4, quat, vec3 } from 'gl-matrix';
import type { SceneAsset } from './scene/gltf';
import { samplingHash, unitFloat } from './sampling/types';

export type CameraPose = { position: number[]; orientation: number[] };
export type MotionExposure = {
  at: (seconds: number) => mat4;
  restore: () => void;
  vectorScale: number;
};

/** Independent jitter within equal shutter strata; time never uses path RNG. */
export function shutterSamples(count: number, seed: number) {
  return Array.from(
    { length: count },
    (_, i) =>
      (i + unitFloat(samplingHash(seed ^ Math.imul(i + 1, 0x9e3779b9)))) / count
  );
}

/** Sample the actual animation evaluator, including skinning, morphs and lights.
 * Runtime timeline/camera/history remain at the exposure center throughout. */
export function createMotionExposure(
  scene: SceneAsset,
  animation: {
    clip: number;
    time: number;
    speed: number;
    loop: boolean;
    followCamera: boolean;
  },
  camera: CameraPose,
  previous: CameraPose | undefined,
  dt: number,
  frameRate: number,
  uploadGeometry: (deformed: boolean) => void,
  uploadLights: () => void
): MotionExposure {
  const interval = dt > 0 ? dt : 1 / frameRate;
  const evaluate = (time: number) => {
    const changed = scene.evaluate?.(animation.clip, time, animation.loop);
    if (changed && changed !== 'camera') {
      if (changed !== 'lights') uploadGeometry(changed === 'geometry');
      uploadLights();
    }
  };
  return {
    vectorScale: 1 / (frameRate * interval),
    at(seconds) {
      evaluate(animation.time + seconds * animation.speed);
      const animated = animation.followCamera ? scene.cameras?.[0] : undefined;
      if (animated)
        return mat4.fromRotationTranslation(
          mat4.create(),
          animated.orientation as quat,
          animated.position as vec3
        );
      const from = previous ?? camera;
      const t = 1 + seconds / interval;
      return mat4.fromRotationTranslation(
        mat4.create(),
        quat.slerp(
          quat.create(),
          from.orientation as quat,
          camera.orientation as quat,
          t
        ),
        vec3.lerp(
          vec3.create(),
          from.position as vec3,
          camera.position as vec3,
          t
        )
      );
    },
    restore: () => evaluate(animation.time),
  };
}
