import { expect, it, vi } from 'vitest';
import { createWorkerRenderer } from '../src/renderer/client';
import { createLatestFrame } from '../src/renderer/latestFrame';
import { createRenderSurface } from '../src/renderSurface';
import { createTestState } from './support/appState';
import type {
  WorkerRequest,
  WorkerMessage,
  SceneSummary,
} from '../src/renderer/protocol';

it('stays stopped through input, resize and scene loading until explicitly resumed', async () => {
  let worker: PausingWorker;
  const state = createTestState();
  let holdInput = true;
  class PausingWorker {
    onmessage: ((event: MessageEvent<WorkerMessage>) => void) | null = null;
    onerror = null;
    onmessageerror = null;
    commands: Extract<WorkerRequest, { command: unknown }>[] = [];
    constructor() {
      worker = this;
    }
    send(message: WorkerMessage) {
      this.onmessage?.({ data: message } as MessageEvent<WorkerMessage>);
    }
    postMessage(message: WorkerRequest) {
      if (!('command' in message)) return;
      this.commands.push(message);
      if (message.command.method === 'input' && holdInput) return;
      queueMicrotask(() => {
        if (message.command.method === 'load') {
          const camera = {
            name: 'Reset',
            position: [0, 0, 2],
            orientation: [0, 0, 0, 1],
          };
          const settings = JSON.parse(JSON.stringify(state.store));
          this.send({
            kind: 'scene',
            request: message.id,
            scene: {
              id: message.command.sceneId,
              name: 'Reference',
              profile: 'full',
              camera,
              cameras: [camera],
              pose: camera,
              settings,
              defaults: settings,
            },
          });
        }
        this.send({ id: message.id, ok: true, value: undefined });
      });
    }
    terminate() {}
  }
  vi.stubGlobal('Worker', PausingWorker);
  const canvas = document.createElement('canvas');
  canvas.style.cssText = 'width:8px;height:8px';
  document.body.append(canvas);
  let client: Awaited<ReturnType<typeof createWorkerRenderer>> | undefined;
  try {
    client = await createWorkerRenderer(canvas, state);
    await client.loadCatalogScene('reference');
    state.setRuntime('counter', 42);
    client.tick();
    const inFlight = worker!.commands.find(
      (m) => m.command.method === 'input'
    )!;
    client.tick();
    await client.stop();
    const stoppedCount = worker!.commands.length;
    state.setSettings({ exposure: 2 });
    canvas.style.width = '12px';
    client.tick();
    client.resize();
    client.tick();
    worker!.send({ id: inFlight.id, ok: true, value: undefined });
    await Promise.resolve();
    await Promise.resolve();
    expect(worker!.commands).toHaveLength(stoppedCount);
    expect(state.runtime.counter).toBe(42);
    await client.loadCatalogScene('reference');
    const loadedCount = worker!.commands.length;
    client.tick();
    client.resize();
    expect(worker!.commands).toHaveLength(loadedCount);
    holdInput = false;
    client.resume();
    client.tick();
    await Promise.resolve();
    await Promise.resolve();
    expect(
      worker!.commands.filter((m) => m.command.method === 'start')
    ).toHaveLength(2);
    const latest = worker!.commands
      .filter((m) => m.command.method === 'input')
      .at(-1)!.command;
    if (latest.method !== 'input') throw Error('Expected input');
    expect(latest.frame.viewport.width).toBe(12);
    expect(latest.frame.settings?.exposure).toBe(2);
  } finally {
    await client?.dispose();
    vi.unstubAllGlobals();
    state.disposeState();
    canvas.remove();
  }
});

it('ignores retiring worker telemetry and shares one disposal acknowledgement', async () => {
  let worker: RetiringWorker;
  class RetiringWorker {
    onmessage: ((event: MessageEvent<WorkerMessage>) => void) | null = null;
    onerror: ((event: { message: string }) => void) | null = null;
    onmessageerror: (() => void) | null = null;
    commands: WorkerRequest[] = [];
    terminated = false;
    constructor() {
      worker = this;
    }
    postMessage(message: WorkerRequest) {
      this.commands.push(message);
      if ('command' in message && message.command.method === 'init')
        queueMicrotask(() =>
          this.send({ id: message.id, ok: true, value: undefined })
        );
    }
    send(message: WorkerMessage) {
      this.onmessage?.({ data: message } as MessageEvent<WorkerMessage>);
    }
    terminate() {
      this.terminated = true;
    }
  }
  vi.stubGlobal('Worker', RetiringWorker);
  const canvas = document.createElement('canvas');
  const state = createTestState();
  let client: Awaited<ReturnType<typeof createWorkerRenderer>> | undefined;
  try {
    client = await createWorkerRenderer(canvas, state);
    const loading = client.loadCatalogScene('reference');
    const rejectedLoad = expect(loading).rejects.toThrow('Renderer disposed');
    const first = client.dispose();
    expect(client.dispose()).toBe(first);
    await rejectedLoad;
    state.setRuntime({ error: 'Current renderer error', counter: 42 });
    worker!.send({
      kind: 'runtime',
      request: 0,
      patch: { error: 'Old device lost', counter: 0 },
    });
    expect(state.runtime.error).toBe('Current renderer error');
    expect(state.runtime.counter).toBe(42);
    const requests = worker!.commands.filter(
      (m) => 'command' in m && m.command.method === 'dispose'
    );
    expect(requests).toHaveLength(1);
    worker!.send({
      id: (requests[0] as { id: number }).id,
      ok: true,
      value: undefined,
    });
    await first;
    expect(worker!.terminated).toBe(true);
    expect(worker!.onmessage).toBeNull();
  } finally {
    vi.unstubAllGlobals();
    state.disposeState();
  }
});

it('supersedes scene loads immediately and ignores their late status and scene messages', async () => {
  let worker: LoadingWorker;
  class LoadingWorker {
    onmessage: ((event: MessageEvent<WorkerMessage>) => void) | null = null;
    onerror: ((event: { message: string }) => void) | null = null;
    onmessageerror: (() => void) | null = null;
    commands: WorkerRequest[] = [];
    constructor() {
      worker = this;
    }
    postMessage(message: WorkerRequest) {
      this.commands.push(message);
      if (
        'command' in message &&
        (message.command.method === 'init' ||
          message.command.method === 'dispose')
      )
        queueMicrotask(() =>
          this.send({ id: message.id, ok: true, value: undefined })
        );
    }
    send(message: WorkerMessage) {
      this.onmessage?.({ data: message } as MessageEvent<WorkerMessage>);
    }
    terminate() {}
  }
  vi.stubGlobal('Worker', LoadingWorker);
  const state = createTestState();
  let client: Awaited<ReturnType<typeof createWorkerRenderer>> | undefined;
  const loads = () =>
    worker!.commands.filter(
      (m): m is Extract<WorkerRequest, { command: unknown }> =>
        'command' in m && m.command.method === 'load'
    );
  const summary = (id: string, profile: 'full' | 'preview'): SceneSummary => {
    const camera = {
      name: 'Camera',
      position: [0, 0, 2],
      orientation: [0, 0, 0, 1],
    };
    const settings = JSON.parse(JSON.stringify(state.store));
    return {
      id,
      name: id,
      profile,
      camera,
      cameras: [camera],
      pose: camera,
      defaults: settings,
      settings,
    };
  };
  try {
    client = await createWorkerRenderer(
      document.createElement('canvas'),
      state
    );
    const first = client.loadCatalogScene('reference');
    const rejected = expect(first).rejects.toMatchObject({
      name: 'AbortError',
    });
    const old = loads()[0].id;
    const newest = client.loadCatalogScene('bistro', 'preview');
    const latest = loads()[1].id;
    await rejected;
    expect(worker!.commands).toContainEqual({ cancel: old });
    worker!.send({
      kind: 'runtime',
      request: latest,
      patch: { loadingTitle: 'Preparing new shaders…', error: '' },
    });
    worker!.send({
      kind: 'runtime',
      request: old,
      patch: {
        loadingTitle: null,
        error: 'Old preparation failed',
        sceneId: 'reference',
      },
    });
    worker!.send({
      kind: 'scene',
      request: old,
      scene: summary('reference', 'full'),
    });
    worker!.send({ id: old, ok: true, value: undefined });
    expect(state.runtime.loadingTitle).toBe('Preparing new shaders…');
    expect(state.runtime.error).toBe('');
    expect(client.scene()).toBeUndefined();
    worker!.send({
      kind: 'scene',
      request: latest,
      scene: summary('bistro', 'preview'),
    });
    worker!.send({
      kind: 'runtime',
      request: latest,
      patch: { sceneId: 'bistro', sceneProfile: 'preview', loadingTitle: null },
    });
    worker!.send({ id: latest, ok: true, value: undefined });
    await newest;
    worker!.send({
      kind: 'runtime',
      request: old,
      patch: { sceneId: 'reference', loadingTitle: 'Loading old environment…' },
    });
    expect(client.scene()?.id).toBe('bistro');
    expect(state.runtime.sceneId).toBe('bistro');
    expect(state.runtime.sceneProfile).toBe('preview');
    expect(state.runtime.loadingTitle).toBeNull();

    // Even a settings rejection with the current settings version belongs to
    // the scene that produced it. Delayed errors cannot roll back a new scene.
    const frame = client.renderFrame();
    const frameRequest = worker!.commands.at(-1)!;
    if (!('command' in frameRequest) || frameRequest.command.method !== 'frame')
      throw Error('Expected a frame request');
    const version = frameRequest.command.frame.settingsVersion;
    worker!.send({ id: frameRequest.id, ok: true, value: undefined });
    await frame;
    const currentSettings = JSON.parse(JSON.stringify(state.store));
    worker!.send({
      kind: 'settingsRejected',
      request: old,
      version,
      settings: { ...currentSettings, exposure: 0.5 },
      error: 'Old scene rejected its settings',
    });
    expect(state.runtime.error).toBe('');
    expect(state.store.exposure).toBe(currentSettings.exposure);
    worker!.send({
      kind: 'settingsRejected',
      request: latest,
      version,
      settings: { ...currentSettings, exposure: 0.25 },
      error: 'Current scene rejected its settings',
    });
    expect(state.runtime.error).toBe('Current scene rejected its settings');
    expect(state.store.exposure).toBe(0.25);

    const abort = new AbortController();
    const cancelled = client.loadCatalogScene('bistro', 'full', abort.signal);
    const rejectedCancellation = expect(cancelled).rejects.toMatchObject({
      name: 'AbortError',
    });
    abort.abort();
    await rejectedCancellation;
    expect(worker!.commands).toContainEqual({ cancel: loads()[2].id });
  } finally {
    await client?.dispose();
    vi.unstubAllGlobals();
    state.disposeState();
  }
});

it('keeps only the newest pending frame and drops work after disposal', async () => {
  const sent: number[] = [],
    release: (() => void)[] = [];
  const mailbox = createLatestFrame<number>(
    (value) => {
      sent.push(value);
      return new Promise<void>((resolve) => release.push(resolve));
    },
    (error) => {
      throw error;
    }
  );
  mailbox.offer(1);
  for (let i = 2; i <= 100; i++) mailbox.offer(i);
  expect(sent).toEqual([1]);
  release.shift()!();
  await Promise.resolve();
  await Promise.resolve();
  expect(sent).toEqual([1, 100]);
  mailbox.offer(101);
  mailbox.dispose();
  release.shift()!();
  await Promise.resolve();
  await Promise.resolve();
  expect(sent).toEqual([1, 100]);
});
it('keeps CSS sizing separate from OffscreenCanvas backing resolution', () => {
  const canvas = new OffscreenCanvas(1, 1);
  let viewport = { width: 80, height: 40, pixelRatio: 2 };
  const surface = createRenderSurface(canvas, () => viewport);
  surface.width = 160;
  surface.height = 80;
  expect(surface.clientWidth).toBe(80);
  expect(canvas.width).toBe(160);
  expect(surface.pixelRatio).toBe(2);
  viewport = { width: 40, height: 20, pixelRatio: 1 };
  expect(surface.clientWidth).toBe(40);
  expect(canvas.width).toBe(160);
});
it('renders in a worker while UI events remain responsive, and recovers from failed loads', async () => {
  const canvas = document.createElement('canvas');
  canvas.style.cssText = 'width:8px;height:8px';
  document.body.append(canvas);
  const button = document.createElement('button');
  document.body.append(button);
  let clicks = 0;
  button.onclick = () => clicks++;
  const state = createTestState();
  state.setSettings({
    reprojection: {
      layerResolutionScale: 1,
      secondaryPlanes: false,
      secondaryViews: false,
    },
    gBuffer: { layers: 1, samples: 1 },
    gi: { bouncesDepth: 1 },
  });
  const client = await createWorkerRenderer(canvas, state);
  let timer: ReturnType<typeof setInterval>;
  try {
    timer = setInterval(() => button.click(), 10);
    await client.debugBlock(350);
    expect(clicks).toBeGreaterThanOrEqual(8);
    const before = clicks;
    await client.loadCatalogScene('reference');
    expect(clicks).toBeGreaterThan(before);
    expect(client.scene()?.id).toBe('reference');
    expect(client.scene()?.cameras.length).toBeGreaterThan(0);
    state.setSettings({
      pixelRenderProbability: 1,
      exposure: 1,
      reprojection: {
        layerResolutionScale: 1,
        secondaryPlanes: false,
        secondaryViews: false,
      },
      gBuffer: { layers: 1, samples: 1 },
      gi: { bouncesDepth: 1 },
    });
    const capture = await client.renderFrame(0, true);
    expect(capture).toBeTruthy();
    if (!capture) throw Error('Worker returned no captured frame');
    expect(capture.width).toBe(8);
    expect(capture.height).toBe(8);
    expect(state.runtime.error).toBe('');
    expect(state.runtime.renderThread).toBe('worker');
    const energy = (pixels: Uint8Array) =>
      pixels.reduce((sum, value, i) => sum + (i % 4 === 3 ? 0 : value), 0);
    expect(energy(capture.pixels)).toBeGreaterThan(0);
    state.setSettings({ exposure: 0.00001, pixelRenderProbability: 0 });
    const dark = await client.renderFrame(0, true);
    if (!dark) throw Error('No dark capture');
    expect(energy(dark.pixels)).toBeLessThan(energy(capture.pixels) * 0.1);
    state.setSettings({ exposure: 1 });
    client.tick();
    await new Promise((resolve) => setTimeout(resolve, 150));
    const beforeBusy = state.runtime.counter,
      end = performance.now() + 300;
    while (performance.now() < end) {
      /* Deliberately stall the UI, not the worker. */
    }
    await client.stop();
    expect(state.runtime.counter).toBeGreaterThan(beforeBusy + 2);
    const pausedCounter = state.runtime.counter;
    client.tick();
    client.resize();
    await new Promise((resolve) => setTimeout(resolve, 150));
    expect(state.runtime.counter).toBe(pausedCounter);
    client.resume();
    client.tick();
    await new Promise((resolve) => setTimeout(resolve, 150));
    await client.stop();
    expect(state.runtime.counter).toBeGreaterThan(pausedCounter);
    canvas.style.width = '12px';
    await client.renderFrame(1, true);
    expect(state.runtime.view[0]).toBe(12);
    await expect(
      client.loadCatalogScene('missing-worker-test-scene')
    ).rejects.toThrow('Unknown scene');
    expect(client.scene()?.id).toBe('reference');
    state.setSettings({ exposure: 2 });
    await client.renderFrame(2, true);
    expect(state.store.exposure).toBe(2);
    expect(state.runtime.error).toBe('');
    // Validate in the GPU-owning worker; a rejected setting must restore the UI.
    canvas.style.width = '100000px';
    state.setSettings({ resolutionScale: 2 });
    await client.renderFrame(3, true);
    expect(state.store.resolutionScale).toBe(1);
    expect(state.runtime.error).toMatch(/GPU|texture|dimension|limit/i);
    canvas.style.width = '12px';
    state.setSettings({ exposure: 3 });
    await client.renderFrame(4, true);
    expect(state.runtime.error).toBe('');
    state.setSettings({
      reprojection: { layerResolutionScale: 1, enabled: false },
    });
    await client.renderFrame(5, true);
    const count = state.runtime.counter;
    await client.renderFrame(6, true);
    expect(state.runtime.counter).toBe(count + 1);
    // Exercise the six-view shader too: the primary-only fixture cannot catch
    // invalid native-view projection code or grazing presentation bounds.
    state.setSettings({
      reprojection: {
        layerResolutionScale: 1,
        enabled: true,
        secondaryPlanes: true,
        secondaryViews: true,
        secondaryDepthResolution: 4,
      },

      gBuffer: { layers: 2 },
      exposure: 1,
      pixelRenderProbability: 1,
    });
    state.setRuntime('position', [0, -2.28, 0]);
    state.cameraMoved();
    const native = await client.renderFrame(7, true);
    expect(native).toBeTruthy();
    expect(state.runtime.error).toBe('');
    const nativeCounter = state.runtime.counter;
    state.setRuntime('position', [0.001, -2.28, 0]);
    state.cameraMoved();
    await client.renderFrame(8, true);
    expect(state.runtime.counter).toBe(nativeCounter + 1);
    await client.renderFrame(9, true);
    expect(state.runtime.counter).toBe(nativeCounter + 2);
  } finally {
    clearInterval(timer);
    await client.dispose();
    state.disposeState();
    canvas.remove();
    button.remove();
  }
}, 180000);
