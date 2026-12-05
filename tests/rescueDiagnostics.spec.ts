import { expect, it } from 'vitest';
import { vec3, quat } from 'gl-matrix';
import { createRenderer } from '../src/render';
import { SampleRetention } from '../src/store';
import { cube } from './support/secondaryScene';
import { createTestState } from './support/appState';
import { analyseRescuePlacement } from './support/rescuePlacement';

it('captures GPU assignment failures separately from excluded domains and overflow retention', async () => {
  const original = location.href,
    url = new URL(original);
  url.searchParams.set('rescueDiagnostics', '1');
  history.replaceState(null, '', url);
  const canvas = document.createElement('canvas');
  canvas.style.cssText = 'width:16px;height:16px';
  document.body.append(canvas);
  const state = createTestState();
  state.setSettings({
    multiview: { enabled: false, reprojectionCapacityScale: 1 },
    reprojection: { secondaryPlanes: true, secondaryDepthResolution: 16 },
    gBuffer: { layers: 2, samples: 1, policy: SampleRetention.KeepFirst },
    gi: { enabled: false, samplesPerBounce: 1 },
  });
  let renderer: Awaited<ReturnType<typeof createRenderer>> | undefined;
  try {
    renderer = await createRenderer(canvas, state);
    await renderer.loadScene({
      name: 'Diagnostic cube',
      models: [cube()],
      materials: [
        {
          name: 'Diffuse',
          color: vec3.create(),
          emission: vec3.fromValues(0, 1, 0),
          doubleSided: true,
        },
      ],
    });
    expect(await renderer.inspectSecondaryFailures()).toBeNull();
    state.setCamera([0, 0, 5], [0, 0, 0, 1]);
    await renderer.renderFrame(performance.now());
    state.setSettings({ pixelRenderProbability: 0 });
    state.setRuntime(
      'orientation',
      quat.fromValues(0, Math.sin(0.01), 0, Math.cos(0.01))
    );
    state.cameraMoved();
    await renderer.renderFrame(performance.now());
    expect(state.runtime.error).toBe('');
    const snapshot = (await renderer.inspectSecondaryFailures())!;
    expect(snapshot).not.toBeNull();
    const c = snapshot.counters;
    expect(c[4]).toBeGreaterThan(0);
    expect(c[15]).toBe(0);
    expect(snapshot.records.length / snapshot.recordWords).toBe(c[4]);
    expect(c[1] + c[2] + c[3] + c[4]).toBe(c[0]);
    expect(c[5] + c[6] + c[7] + c[8]).toBe(c[4]);
    const report = analyseRescuePlacement(
      snapshot,
      await renderer.readBuffer('Sample history 1')
    );
    const counts = report.counts;
    expect(counts.primary + counts.auxiliaryAssigned + counts.unassigned).toBe(
      counts.inDomain
    );
    expect(
      counts.unassignedWithLegalFreeCell +
        counts.unassignedWithSurfaceBlockedFreeCell +
        counts.unassignedAllEligibleFull +
        counts.noNormalEligibleAuxiliary +
        counts.noMatchingRasterLayer
    ).toBe(counts.unassigned);
    expect(
      counts.primarySourceOutsideSearch +
        counts.primarySourceInsideSearchButMissed +
        counts.secondaryProjectedGatherMiss
    ).toBe(counts.visibleMissingPrimaryWithSpace);
    for (const r of report.replays) {
      expect(r.primaryQueryMisses).toBe(0);
      expect(r.remainingVisible + r.remainingHidden).toBe(r.remaining);
      expect(r.totalAssigned + r.remaining).toBe(counts.inDomain);
      expect(r.auxiliaryAnchorMisses).toBeLessThanOrEqual(
        r.visibleQueryRecords
      );
    }
  } finally {
    await renderer?.dispose();
    state.disposeState();
    canvas.remove();
    history.replaceState(null, '', original);
  }
}, 60000);
