import fast from '../../assets/sampling/fast-LICENSE.txt?url&no-inline';
import importance from '../../assets/sampling/importance-FAST-LICENSE.txt?url&no-inline';
import stbn from '../../assets/sampling/stbn-LICENSE.txt?url&no-inline';
import sobol from '../../assets/sampling/sobol-LICENSE.txt?url&no-inline';

// Referenced URLs keep redistribution notices in production builds too.
export const samplingNotices = [
  {
    name: 'FAST',
    license: fast,
    source: 'https://github.com/electronicarts/fastnoise',
  },
  {
    name: 'Importance-sampled FAST',
    license: importance,
    source: 'https://github.com/electronicarts/importance-sampled-FAST-noise',
  },
  { name: 'STBN', license: stbn, source: 'https://github.com/NVIDIA-RTX/STBN' },
  {
    name: 'PBRT Sobol directions',
    license: sobol,
    source: 'https://github.com/mmp/pbrt-v4',
  },
];
