import type { AppState, RendererSettings } from '../store';
import type { RenderViewport } from '../renderSurface';
import type { SceneCamera } from '../scene/gltf';
import type { VisibilityQuery } from '../visibility/types';
export type SceneSummary = {
  id: string;
  name: string;
  profile: 'full' | 'preview';
  cameras: SceneCamera[];
  camera: SceneCamera;
  pose: { position: number[]; orientation: number[] };
  defaults: RendererSettings;
  settings: RendererSettings;
};
export type WorkerFrame = {
  viewport: RenderViewport;
  settings?: RendererSettings;
  settingsVersion: number;
  capture?: boolean;
  /** Absolute performance timestamp for repeatable manual animation stepping. */
  time?: number;
  pose: {
    position: number[];
    orientation: number[];
    revision: number;
    version: number;
  };
  animation?: Partial<AppState['runtime']['animation']>;
};
export type RendererCommand =
  | {
      method: 'init';
      canvas: OffscreenCanvas;
      viewport: RenderViewport;
      settings: RendererSettings;
    }
  | { method: 'frame'; frame: WorkerFrame }
  | { method: 'input'; frame: WorkerFrame }
  | {
      method: 'load';
      sceneId: string;
      profile: 'full' | 'preview';
      settings: RendererSettings;
    }
  | {
      method:
        | 'start'
        | 'stop'
        | 'restartSampling'
        | 'cacheSnapshot'
        | 'dispose';
    }
  | {
      method: 'updateLighting';
      change: import('../scene/lightingEdit').LightingEdit;
    }
  | { method: 'captureLinear'; layer: number }
  | { method: 'debugBlock'; milliseconds: number }
  | {
      method: 'queryVisibility';
      queries: VisibilityQuery[];
      reference: boolean;
    }
  | { method: 'visibilitySnapshot' };
export type WorkerRequest =
  | { id: number; command: RendererCommand }
  | { cancel: number };
export type WorkerMessage =
  | { id: number; ok: true; value: unknown }
  | { id: number; ok: false; error: string; aborted?: boolean }
  | {
      kind: 'scene';
      request: number;
      scene: SceneSummary;
      preserveCamera?: boolean;
    }
  | {
      kind: 'runtime';
      request: number;
      patch: Partial<AppState['runtime']>;
      pose?: { position: number[]; orientation: number[]; version: number };
    }
  | {
      kind: 'settingsRejected';
      request: number;
      version: number;
      settings: RendererSettings;
      error: string;
    };
