// Read a completed Nsight Graphics trace offline via its local stdio server.
// Use relative ranges. Raw trace timestamps exceed the JS safe integer range.
import { spawn } from 'node:child_process';
import { dirname, join, resolve } from 'node:path';
import { createInterface } from 'node:readline';

const [, , file, top = '10'] = process.argv;
if (!file || !process.env.NGFX || !Number.isSafeInteger(+top) || +top < 1)
  throw Error('Set NGFX and run node scripts/report-nsight-trace.mjs <file.ngfx-gputrace> [top]');
const child = spawn(join(dirname(process.env.NGFX), 'ngfx-mcp.exe'),
  ['--transport','stdio','--profile','native','--tool-discovery','flat-detailed','--log-level','error'],
  {windowsHide:true,stdio:['pipe','pipe','inherit']});
const lines = createInterface({input: child.stdout})[Symbol.asyncIterator]();
let id = 0;
async function rpc(method, params = {}) {
  const request = {
    jsonrpc: '2.0', id: ++id, method, params: {...params, _meta:{
      'io.modelcontextprotocol/clientCapabilities': {},
      'io.modelcontextprotocol/clientInfo': {name:'trace-report', version:'1'},
      'io.modelcontextprotocol/protocolVersion': '2026-07-28',
    }},
  };
  child.stdin.write(JSON.stringify(request)+'\n');
  for (;;) {
    const line = await lines.next();
    if (line.done) throw Error('Nsight stopped before responding to '+method);
    const reply = JSON.parse(line.value);
    if (reply.id !== id) continue;
    if (reply.error) throw Error(JSON.stringify(reply.error));
    return reply.result;
  }
}
let trace;
async function call(name, args = {}) {
  const result = await rpc('tools/call', {name:'gpu_trace.'+name,arguments: {trace_id:trace,...args}});
  if (result.isError) throw Error(JSON.stringify(result.content));
  return result.structuredContent;
}
async function records(name, args) {
  const rows = [];
  for (;;) {
    const page = await call('get_'+name, {...args,offset:rows.length,limit:500});
    rows.push(...page.records);
    if (rows.length >= page.total) return rows;
    if (!page.records.length) throw Error('Incomplete Nsight table '+name);
  }
}
try {
  await rpc('server/discover');
  const opened = await call('open_trace', {path:resolve(file)});
  trace = opened.trace_id;
  const device_index = opened.trace_info.main_device_index;
  const warnings = await records('trace_info',{query:'warnings'});
  const timings = await call('get_metric_data',{query:'sample_timings',limit:1});
  if(!timings.total) throw Error('No sampling intervals in this trace');
  const last = await call('get_metric_data',{query:'sample_timings',limit:1,offset:timings.total-1});
  const firstNs = timings.records[0].time_range.start_ns;
  const lastNs = last.records[0].time_range.end_ns;
  const queues = await records('timeline_structure',{query:'queues',device_index});
  const metrics = await records('metric_catalog',{query:'metrics'});
  const chosen = ['GPU Active','SM Throughput','Compute Warps','Active SM Unused Warp Slots',
    'Idle SM Unused Warp Slots','CS Register Allocation (Sync)','L1TEX Throughput','L2 Throughput',
    'VRAM Throughput','L1TEX Hit Rate','L2 Hit Rate','FE Stalled Sync'];
  const selected = metrics.filter(m=>chosen.includes(m.name) && m.sub_metrics[0]?.has_samples);
  if (!selected.length) throw Error('No supported counters in this trace');
  const actions = [];
  for (const {queue_index} of queues) {
    const rows = await records('timeline_events',{query:'queue_ranges',kind:'actions',device_index,queue_index});
    for (const row of rows)
      if(row.time_range.duration_ns > 0) actions.push({queue_index,...row});
  }
  actions.sort((a,b)=>b.time_range.duration_ns-a.time_range.duration_ns);
  const ranges = [];
  for (const {queue_index,action_index,name,batch_count,time_range} of actions.slice(0,+top)) {
    // Long submissions can outlast the hardware sample buffer. Report
    // overlap explicitly and never attribute those counters to the tail.
    const start_ns = Math.max(firstNs,time_range.start_ns);
    const end_ns = Math.min(lastNs,time_range.end_ns);
    const sampledMs = Math.max(0,end_ns-start_ns)/1e6;
    const range_selector = {type:'time_range',start_ns,end_ns};
    const countersPct = {};
    for(const {name,metric_index} of sampledMs ? selected : []) {
      const data = await call('get_metric_data',{query:'value',metric_index,sub_metric_index:0,range_selector});
      if(data.time_range.start_ns !== start_ns || data.time_range.end_ns !== end_ns)
        throw Error('Counter interval differs from action interval');
      if(['rate_percent','ratio_percent'].includes(data.value_type) && Number.isFinite(data.value))
        countersPct[name] = +data.value.toFixed(3);
    }
    ranges.push({queue_index,action_index,name,batch_count,startMs:time_range.start_ns/1e6,ms:time_range.duration_ns/1e6,sampledMs,countersPct});
  }
  console.log(JSON.stringify({durationMs:opened.trace_info.trace_time_range.duration_ns/1e6,warnings:warnings.map(w=>w.text),ranges},null,2));
} finally {
  try { if(trace) await call('close_trace'); } finally { child.stdin.end(); }
}
