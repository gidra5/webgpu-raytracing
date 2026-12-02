import { quat, vec3 } from 'gl-matrix';
import { appState, type AppState } from './store';
/** Input listeners belong to the canvas lifecycle; form controls never capture movement. */
export function createControls(
  canvas: HTMLCanvasElement,
  state: AppState = appState
) {
  canvas.tabIndex = 0;
  const keys = new Set<string>();
  let inputTime = performance.now();
  let pending:
    | {
        position: vec3;
        orientation: quat;
        revision: number;
      }
    | undefined;
  const discardObsoleteInput = () => {
    if (pending && pending.revision !== state.runtime.cameraRevision)
      pending = undefined;
  };
  const camera = () => {
    discardObsoleteInput();
    return (pending ??= {
      position: vec3.clone(state.runtime.position),
      orientation: quat.clone(state.runtime.orientation),
      revision: state.runtime.cameraRevision,
    });
  };
  // Integrate transitions as they happen, then commit one pose between rendered frames.
  // A quick press/release must survive a slow source-detail GPU frame.
  const integrate = () => {
    const now = performance.now(),
      dt = Math.min(1, Math.max(0, (now - inputTime) / 1000));
    inputTime = now;
    if (!keys.size || !locked()) return;
    const d = vec3.fromValues(
      Number(keys.has('KeyD') || keys.has('ArrowRight')) -
        Number(keys.has('KeyA') || keys.has('ArrowLeft')),
      Number(keys.has('Space')) - Number(keys.has('ControlLeft')),
      Number(keys.has('KeyS') || keys.has('ArrowDown')) -
        Number(keys.has('KeyW') || keys.has('ArrowUp'))
    );
    if (!vec3.length(d)) return;
    const pose = camera();
    vec3.normalize(d, d);
    vec3.transformQuat(d, d, pose.orientation);
    vec3.scaleAndAdd(
      pose.position,
      pose.position,
      d,
      dt *
        state.store.camera.speed *
        (keys.has('ShiftLeft') ? state.store.camera.runSpeed : 1)
    );
  };
  const abort = new AbortController();
  const options = { signal: abort.signal };
  const locked = () => document.pointerLockElement === canvas;
  canvas.addEventListener(
    'pointerdown',
    (e) => {
      if (e.button === 0) {
        canvas.focus({ preventScroll: true });
        canvas
          .requestPointerLock()
          ?.catch((error) => state.setRuntime('error', String(error)));
      }
      if (e.button === 2 && locked()) document.exitPointerLock();
    },
    options
  );
  canvas.addEventListener(
    'contextmenu',
    (e) => {
      if (locked()) {
        e.preventDefault();
        document.exitPointerLock();
      }
    },
    options
  );
  document.addEventListener(
    'pointerlockchange',
    () => {
      keys.clear();
      inputTime = performance.now();
    },
    options
  );
  window.addEventListener(
    'blur',
    () => {
      keys.clear();
      if (locked()) document.exitPointerLock();
    },
    options
  );
  window.addEventListener(
    'keydown',
    (e) => {
      if (
        !locked() ||
        (e.target instanceof HTMLElement &&
          e.target.closest('input,select,textarea,button,[role=tab]'))
      )
        return;
      if (
        [
          'KeyW',
          'KeyA',
          'KeyS',
          'KeyD',
          'ArrowUp',
          'ArrowDown',
          'ArrowLeft',
          'ArrowRight',
          'Space',
          'ControlLeft',
          'ShiftLeft',
        ].includes(e.code)
      ) {
        integrate();
        keys.add(e.code);
        e.preventDefault();
      }
    },
    options
  );
  window.addEventListener(
    'keyup',
    (e) => {
      integrate();
      keys.delete(e.code);
    },
    options
  );
  canvas.addEventListener(
    'pointermove',
    (e) => {
      if (!locked()) return;
      integrate();
      const q = camera().orientation;
      quat.mul(
        q,
        quat.setAxisAngle(
          quat.create(),
          [0, 1, 0],
          -e.movementX * state.store.camera.sensitivity
        ),
        q
      );
      quat.rotateX(q, q, -e.movementY * state.store.camera.sensitivity);
      quat.normalize(q, q);
    },
    options
  );
  return {
    update() {
      discardObsoleteInput();
      integrate();
      if (!pending) return;
      state.setRuntime('position', pending.position);
      state.setRuntime('orientation', pending.orientation);
      pending = undefined;
      state.cameraMoved();
    },
    dispose() {
      abort.abort();
      keys.clear();
      pending = undefined;
      if (locked()) document.exitPointerLock();
    },
  };
}
