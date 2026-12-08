import { SamplingMethod } from '../sampling/types';
import { samplingModule } from '../shaders/sampling';

/** Preserve the sampling address while a complete job evaluates its light components. */
export function jobSamplingModule(method: SamplingMethod) {
  const source = samplingModule(method)
    .replaceAll('sampling.sequence.', 'raySamplingSequence().')
    .replaceAll('viewport.x', 'raySamplingWidth()');
  return /* wgsl */ `
    ${source}
    struct RaySampleAddress {
      sequence:vec4u,context:SampleContext,width:u32,rng:u32,
    }
    var<private> raySamplingResumed:bool;
    var<private> raySamplingAddress:RaySampleAddress;
    fn raySamplingSequence()->vec4u {
      if raySamplingResumed{return raySamplingAddress.sequence;}return sampling.sequence;
    }
    fn raySamplingWidth()->u32 {
      return select(viewport.x,raySamplingAddress.width,raySamplingResumed);
    }
    fn raySaveSampling()->RaySampleAddress {
      return RaySampleAddress(raySamplingSequence(),sampleContext,raySamplingWidth(),rng_state);
    }
    fn rayResumeSampling(address:RaySampleAddress){
      raySamplingAddress=address;raySamplingResumed=true;
      sampleContext=address.context;rng_state=address.rng;
    }
  `;
}
