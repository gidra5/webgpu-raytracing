// Two independent holdouts at a shared random pixel remove the sampling
// variance term from the squared error. Never use either trial to update
// the displayed image, even when an image residual pass is active.

// Randomized allocations estimate the marginal effect of doing more work
// without comparing a moving frame against an obsolete reference image.
export type Task = 'jobs' | 'patches' | 'image' | 'propagation';
export type Trial = { task: Task; reduced: boolean };
type Arm = { count: number; mean: number; scatter: number; cost: number };
const arm = (): Arm => ({ count: 0, mean: 0, scatter: 0, cost: 0 });
export class ReturnMeter {
  private arms = [arm(), arm()];
  observe(reduced: boolean, error: number, ms: number) {
    if (!Number.isFinite(error + ms) || ms < 0) return;
    const a = this.arms[Number(reduced)];
    // Exponential aging beyond the initial 32 observations per arm.
    const w = 1 / Math.min(32, ++a.count);
    const delta = error - a.mean;
    a.mean += delta * w;
    a.scatter = (1 - w) * (a.scatter + w * delta * delta);
    a.cost += (ms - a.cost) * w;
  }
  result() {
    const [full, less] = this.arms;
    const dt = full.cost - less.cost;
    if (Math.min(full.count, less.count) < 8 || dt < 0.005) return;
    const dm = less.mean - full.mean;
    const se = Math.sqrt(
      full.scatter / Math.min(32, full.count - 1) +
        less.scatter / Math.min(32, less.count - 1)
    );
    return { perMs: dm / dt, error: se / dt, ms: dt };
  }
}

export const holdoutCount = 256;
export const holdoutBytes = holdoutCount * 16;
export const errorShader = (
  jitter: number,
  normalized: boolean,
  corrected: boolean
) => /*wgsl*/ `
var<workgroup> holdout:array<vec3f,64>;
@compute @workgroup_size(64)
fn estimateError(@builtin(global_invocation_id) id:vec3u,@builtin(local_invocation_index) lane:u32){
 let i=id.x>>1u;
 let salt=residualHash(u32(budget.w)^0x84fb328du)^seed;
 let r=residualHash(i^salt);
 let offset=vec2f(vec2u(r&65535u,r>>16u))/65536.;
 let xy=min(viewport-1u,vec2u((vec2f(vec2u(i&15u,i>>4u))+offset)*viewportf/16.));
 rng_state=residualHash(id.x^residualHash(salt^0xc15d6b2bu));
 guidePoint=0xffffffffu;
 let ray=cameraRay(cameraSampleFilm(xy,random_2(),f32(${jitter})),viewMatrix);
 var hit:BVHIntersectionResult;
 holdout[lane]=tracePath(&hit,ray);
 workgroupBarrier();
 if (lane&1u)==1u{return;}
 let a=holdout[lane];let b=holdout[lane+1u];
 let raw=textureLoad(errorControl,xy,0);
 let base=raw.xyz${normalized ? '' : '/max(1.,raw.w)'};
 let outputRGB=${corrected ? 'textureLoad(errorResult,xy,0).xyz' : 'base'};
 errors[i]=vec4f(dot(base-a,base-b),dot(outputRGB-a,outputRGB-b),dot(a,b),.5*dot(a-b,a-b))/3.;
}`;
export type ErrorEstimate = {
  control: number;
  mse: number;
  energy: number;
  variance: number;
  standardError: number;
  count: number;
};
export function summarizeError(
  values: Float32Array
): ErrorEstimate | undefined {
  let count = 0,
    control = 0,
    mse = 0,
    energy = 0,
    variance = 0,
    m2 = 0;
  for (let i = 0; i < values.length; i += 4) {
    const x = values[i],
      y = values[i + 1],
      e = values[i + 2],
      v = values[i + 3];
    if (!Number.isFinite(x + y + e + v)) return;
    count++;
    control += (x - control) / count;
    const delta = y - mse;
    mse += delta / count;
    m2 += delta * (y - mse);
    energy += (e - energy) / count;
    variance += (v - variance) / count;
  }
  if (count < 2) return;
  return {
    control,
    mse,
    energy,
    variance,
    count,
    standardError: Math.sqrt(Math.max(0, m2) / (count * (count - 1))),
  };
}
