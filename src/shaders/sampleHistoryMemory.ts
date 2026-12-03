import { makeShaderDataDefinitions } from 'webgpu-utils';
import { memoryLayout } from '../memoryLayout';
import { sampleHistoryTypes } from './sampleHistory';

export function sampleHistoryMemoryLayout(
  ...args: Parameters<typeof sampleHistoryTypes>
) {
  // Only reflect declarations; the remainder contains shader helper functions.
  const source = sampleHistoryTypes(...args).split('const SAMPLE_CAPACITY')[0];
  return memoryLayout(makeShaderDataDefinitions(source).structs.SampleHistory);
}
