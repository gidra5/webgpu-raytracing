import { mat4, quat, vec3 } from 'gl-matrix';
import type { SceneAsset } from './scene/gltf';
import { samplingHash, unitFloat } from './sampling/types';

export type CameraPose = { position: number[]; orientation: number[] };
export type ShutterSampling = {
  center?: number;
  duration?: number;
  stream: number;
  cohort: number;
  interval?: { segments: number; padding: number };
  strata: number;
  camera?: { from: CameraPose; to: CameraPose; span: number };
};
export type MotionExposure = {
  camera?: ShutterSampling['camera'];
  at: (seconds: number) => mat4;
  restore: () => void;
  vectorScale: number;
};

// Only camera-only exposures describe the entire shutter with two poses.
// An animated scene can change and return to the same pose during the interval.
export function stationaryShutter(exposure: MotionExposure | undefined, angle: number) {
  if (!exposure) return false;
  if (angle === 0) return true;
  if (!exposure.camera) return false;
  const {from, to} = exposure.camera;
  return from.position.every((v,i)=>v===to.position[i]) &&
    from.orientation.every((v,i)=>v===to.orientation[i]);
}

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
    camera:
      scene.evaluate || (animation.followCamera && scene.cameras?.length)
        ? undefined
        : {
            from: previous ?? camera,
            to: camera,
            span: 1 / (frameRate * interval),
          },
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
