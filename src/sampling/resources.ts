import { batch, createEffect, createSignal, onCleanup } from 'solid-js';
import type { GPUContext } from '../gpu';
import { usesTransportHistory, type AppState } from '../store';
import { SamplingClock, SamplingMethod, SOBOL_DIMENSIONS } from './types';
import { rSequenceSteps, samplingUniformBytes } from './rsequence';
import sobol from './sobol.json';
import manifest from '../../assets/sampling/manifest.json';
import fastURL from '../../assets/sampling/fast.bin.gz?url';
import stbnURL from '../../assets/sampling/stbn.bin.gz?url';

type PackID = keyof typeof manifest.packs;
const decoded = new Map<PackID, Promise<Uint8Array>>();
async function loadPack(id: PackID) {
  if (!decoded.has(id))
    decoded.set(
      id,
      (async () => {
        const response = await fetch(id === 'fast' ? fastURL : stbnURL);
        if (!response.ok)
          throw Error(
            'Cannot load prepared ' +
              id +
              ' masks (HTTP ' +
              response.status +
              ').'
          );
        const compressed = await response.arrayBuffer();
        const hash = Array.from(
          new Uint8Array(await crypto.subtle.digest('SHA-256', compressed)),
          (b) => b.toString(16).padStart(2, '0')
        ).join('');
        const p = manifest.packs[id];
        // Static servers may apply Content-Encoding:gzip, which fetch decodes first.
        // Verify either representation against its pinned digest before using it.
        if (hash !== p.sha256 && hash !== p.rawSha256)
          throw Error('Sampling mask checksum mismatch: ' + id);
        const result =
          hash === p.rawSha256
            ? new Uint8Array(compressed)
            : new Uint8Array(
                await new Response(
                  new Blob([compressed])
                    .stream()
                    .pipeThrough(new DecompressionStream('gzip'))
                ).arrayBuffer()
              );
        if (
          result.byteLength !==
          p.width * p.banks.length * p.height * p.depth * 4
        )
          throw Error('Invalid mask atlas size');
        return result;
      })().catch((error) => {
        decoded.delete(id);
        throw error;
      })
    );
  return decoded.get(id)!;
}

export function createSamplingResources(gpu: GPUContext, state: AppState) {
  const clock = new SamplingClock();
  const uniform = gpu.tagResource(
    gpu.createUniformBuffer(
      samplingUniformBytes,
      'Sampling parameters, Sobol directions and Roberts increments'
    ),
    'sampling'
  );
  gpu.device.queue.writeBuffer(uniform, 32, new Uint32Array(sobol));
  gpu.device.queue.writeBuffer(
    uniform,
    32 + SOBOL_DIMENSIONS * 32 * 4,
    rSequenceSteps
  );
  const placeholder = gpu.tagResource(
    gpu.device.createTexture({
      label: 'Sampling mask fallback',
      size: [3, 1, 1],
      format: 'rgba8uint',
      usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST,
    }),
    'sampling'
  );
  const [texture, setTexture] = createSignal(placeholder);
  const [method, setMethod] = createSignal(
    usesTransportHistory(state.store)
      ? SamplingMethod.WhiteNoise
      : state.store.sampling.method
  );
  let active = SamplingMethod.Sobol,
    pack: PackID | undefined,
    fallback = '',
    disposed = false,
    generation = 0;
  let pending: Promise<void> = Promise.resolve();
  let staged:
    | {
        texture?: GPUTexture;
        pack?: PackID;
        active: SamplingMethod;
        fallback: string;
      }
    | undefined;
  createEffect(() => {
    const requested = state.store.sampling.method;
    const method = usesTransportHistory(state.store)
      ? SamplingMethod.WhiteNoise
      : requested;
    const token = ++generation;
    pending = (async () => {
      let next: GPUTexture | undefined;
      let nextPack: PackID | undefined;
      let nextActive = method;
      let reason =
        method !== requested
          ? 'Transport uses the independent compatibility sampler.'
          : '';
      try {
        if (method <= SamplingMethod.STBN) {
          nextPack = method === SamplingMethod.FAST ? 'fast' : 'stbn';
          const p = manifest.packs[nextPack],
            data = await loadPack(nextPack);
          if (disposed || token !== generation) return;
          const width = p.width * p.banks.length;
          if (
            width > gpu.device.limits.maxTextureDimension2D ||
            p.depth > gpu.device.limits.maxTextureArrayLayers
          )
            throw Error(
              'This GPU cannot allocate the prepared sampling atlas.'
            );
          gpu.device.pushErrorScope('out-of-memory');
          gpu.device.pushErrorScope('validation');
          next = gpu.tagResource(
            gpu.device.createTexture({
              label: nextPack.toUpperCase() + ' sampling masks (8-bit source)',
              size: [width, p.height, p.depth],
              format: 'rgba8uint',
              usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST,
            }),
            'sampling'
          );
          gpu.device.queue.writeTexture(
            { texture: next },
            data,
            { bytesPerRow: width * 4, rowsPerImage: p.height },
            [width, p.height, p.depth]
          );
          const validation = gpu.device.popErrorScope(),
            allocation = gpu.device.popErrorScope();
          const errors = await Promise.all([validation, allocation]);
          const failure = errors.find(Boolean);
          if (failure) throw Error(failure.message);
        }
      } catch (error) {
        next?.destroy();
        next = undefined;
        nextPack = undefined;
        nextActive = SamplingMethod.Sobol;
        reason = String(error) + ' Using Sobol.';
      }
      try {
        await gpu.device.queue.onSubmittedWorkDone();
      } catch (error) {
        next?.destroy();
        if (disposed || token !== generation) return;
        throw error;
      }
      if (disposed || token !== generation) {
        next?.destroy();
        return;
      }
      staged?.texture?.destroy();
      staged = {
        texture: next,
        pack: nextPack,
        active: nextActive,
        fallback: reason,
      };
    })();
  });
  onCleanup(() => {
    disposed = true;
    generation++;
    staged?.texture?.destroy();
    texture().destroy();
    if (texture() !== placeholder) placeholder.destroy();
    uniform.destroy();
  });
  return {
    texture,
    method,
    uniform,
    clock,
    async ready() {
      let observed: Promise<void>;
      do {
        observed = pending;
        await observed;
      } while (observed !== pending);
      // Called by the serialized renderer between frames. Never replace a
      // binding while another frame may still have unsubmitted encoded work.
      if (disposed || !staged) return;
      const next = staged,
        previous = texture();
      staged = undefined;
      active = next.active;
      pack = next.pack;
      fallback = next.fallback;
      batch(() => {
        setMethod(active);
        setTexture(next.texture ?? placeholder);
      });
      if (previous !== placeholder && previous !== next.texture)
        previous.destroy();
    },
    update() {
      clock.configure(state.store.randomSeed, state.store.sampling.method);
      const p = pack ? manifest.packs[pack] : undefined;
      gpu.device.queue.writeBuffer(
        uniform,
        0,
        new Uint32Array([
          clock.resolvedSeed,
          clock.frame,
          clock.observationBase,
          active,
          p?.width ?? 1,
          p?.height ?? 1,
          p?.depth ?? 1,
          Number(state.store.sampling.giBlueNoiseBase),
        ])
      );
      state.setRuntime('sampling', {
        requested: state.store.sampling.method,
        active,
        resolvedSeed: clock.resolvedSeed,
        frame: clock.frame,
        observationBase: clock.observationBase,
        profile:
          p?.profile ??
          (active === SamplingMethod.RSequence
            ? 'Roberts R256 · indexed fixed-point'
            : SamplingMethod[active]),
        revision:
          p?.revision ??
          (active === SamplingMethod.Sobol
            ? manifest.sobol.revision
            : active === SamplingMethod.RSequence
              ? 'roberts-r256-u32-v1'
              : 'procedural-v1'),
        atlasSha256: p?.sha256 ?? '',
        fallback,
        giBlueNoiseBase: state.store.sampling.giBlueNoiseBase,
      });
    },
  };
}
