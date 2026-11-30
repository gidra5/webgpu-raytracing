import { quat } from 'gl-matrix';

export type AnimationTrack = {
  times: ArrayLike<number>;
  values: ArrayLike<number>;
  size: number;
  interpolation: 'STEP' | 'LINEAR' | 'CUBICSPLINE';
  rotation?: boolean;
  apply: (value: number[]) => void;
};
export type AnimationClip = {
  name: string;
  duration: number;
  camera?: boolean;
  tracks: AnimationTrack[];
};

/** glTF cubic tangents are derivatives per second, so scale them by segment duration. */
export function sampleTrack(
  track: Omit<AnimationTrack, 'apply'>,
  time: number
): number[] {
  const { times, values, size, interpolation, rotation } = track;
  if (!times.length) return Array(size).fill(0);
  let low = 0,
    high = times.length - 1;
  while (low < high) {
    const mid = (low + high + 1) >> 1;
    if (times[mid] <= time) low = mid;
    else high = mid - 1;
  }
  const i = low,
    j = Math.min(i + 1, times.length - 1),
    span = times[j] - times[i];
  const u = span > 0 ? Math.min(1, Math.max(0, (time - times[i]) / span)) : 0;
  const stride = interpolation === 'CUBICSPLINE' ? size * 3 : size;
  const a = Array.from(
    { length: size },
    (_, k) =>
      values[i * stride + (interpolation === 'CUBICSPLINE' ? size : 0) + k]
  );
  const b = Array.from(
    { length: size },
    (_, k) =>
      values[j * stride + (interpolation === 'CUBICSPLINE' ? size : 0) + k]
  );
  let result: number[];
  if (interpolation === 'STEP' || i === j) result = a;
  else if (interpolation === 'CUBICSPLINE') {
    const u2 = u * u,
      u3 = u2 * u;
    result = a.map(
      (v, k) =>
        (2 * u3 - 3 * u2 + 1) * v +
        (u3 - 2 * u2 + u) * span * values[i * stride + 2 * size + k] +
        (-2 * u3 + 3 * u2) * b[k] +
        (u3 - u2) * span * values[j * stride + k]
    );
  } else if (rotation)
    result = Array.from(quat.slerp(quat.create(), a as quat, b as quat, u));
  else result = a.map((v, k) => v * (1 - u) + b[k] * u);
  if (rotation)
    result = Array.from(quat.normalize(quat.create(), result as quat));
  return result;
}
export function evaluateClip(clip: AnimationClip, time: number, loop: boolean) {
  const t =
    clip.duration > 0
      ? loop
        ? ((time % clip.duration) + clip.duration) % clip.duration
        : Math.max(0, Math.min(time, clip.duration))
      : 0;
  for (const track of clip.tracks) track.apply(sampleTrack(track, t));
}
