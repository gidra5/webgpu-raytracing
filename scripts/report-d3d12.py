"""Run with qrenderdoc --python scripts/report-d3d12.py, with RDC_FILE set."""
import json
import os
import sys
import traceback

import renderdoc as rd


def summarize(controller):
    names = {r.resourceId: r.name for r in controller.GetResources()}
    dispatches = {}

    def visit(actions):
        for action in actions:
            if action.flags & rd.ActionFlags.Dispatch:
                dispatches[action.eventId] = list(action.dispatchDimension)
            visit(action.children)

    visit(controller.GetRootActions())
    if not dispatches:
        raise RuntimeError("No compute dispatches in this capture")
    duration = rd.GPUCounter.EventGPUDuration
    threads = rd.GPUCounter.CSInvocations
    counters = controller.FetchCounters([duration, threads])
    times = {s.eventId: s.value.d * 1000 for s in counters if s.counter == duration}
    calls = {s.eventId: s.value.u64 for s in counters if s.counter == threads}
    if not (times.keys() & calls.keys() & dispatches.keys()):
        raise RuntimeError("Missing GPU duration or CS invocation counters")
    rows = []
    totals = {}
    # Seek forwards only. Rewinding the replay between events is expensive.
    for event, groups in sorted(dispatches.items()):
        controller.SetFrameEvent(event, False)
        pipeline = controller.GetPipelineState().GetComputePipelineObject()
        label = names.get(pipeline, str(pipeline))
        name = label.split("Dawn_ComputePipeline_")[-1]
        ms = times.get(event)
        count = calls.get(event)
        rows.append(dict(event=event, pipeline=name, groups=groups,
                         replayMs=ms, invocations=count))
        total = totals.setdefault(name, dict(dispatches=0, replayMs=0,
                                            invocations=0, missingCounters=0))
        total["dispatches"] += 1
        total["replayMs"] += ms or 0
        total["invocations"] += count or 0
        total["missingCounters"] += int(ms is None or count is None)

    return dict(dispatches=len(rows), pipelines=totals, events=rows)


def replay(path):
    capture = rd.OpenCaptureFile()
    try:
        status = capture.OpenFile(path, "", None)
        if status != rd.ResultCode.Succeeded:
            raise RuntimeError(str(status))
        status, controller = capture.OpenCapture(rd.ReplayOptions(), None)
        if status != rd.ResultCode.Succeeded:
            raise RuntimeError(str(status))
        try:
            return summarize(controller)
        finally:
            controller.Shutdown()
    finally:
        capture.Shutdown()


path = os.environ["RDC_FILE"]
try:
    result = replay(path)
except Exception:
    result = dict(error=traceback.format_exc())
with open(path + ".json", "w", encoding="utf-8") as output:
    json.dump(result, output, indent=2, allow_nan=False)
# Signal that the batch script is finished before qrenderdoc opens its editor.
sys.exit(int("error" in result))
