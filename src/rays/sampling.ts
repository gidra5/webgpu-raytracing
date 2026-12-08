import { SamplingMethod } from '../sampling/types';
import { samplingModule } from '../shaders/sampling';

/** Complete jobs keep their sampling context and RNG in one invocation. */
export function jobSamplingModule(method: SamplingMethod) {
  return samplingModule(method);
}
