import type { RendererSettings } from '../store';
import reproject from './reprojection';

/** Piecewise-constant proxy over equal shutter bins. Its integral is exactly the
 * bin mean, including center fallbacks at missing geometry/depth/image borders. */
export function motionBlurCommon(
  options: RendererSettings['motionBlur'],
  normalized: boolean
) {
  return /* wgsl */ `
fn source(p:vec2i,layer:u32)->vec3f {
  let value=textureLoad(inputImage,p,layer);
  return value.rgb${normalized ? '' : '/max(value.a,1.0)'};
}
fn compatibleDepth(a:vec4f,b:vec4f)->bool {
  if a.w==0.0||b.w==0.0{return false;}
  if a.z<0.0||b.z<0.0{return a.z<0.0&&b.z<0.0;}
  return abs(a.z-b.z)<=max(1e-5,min(a.z,b.z)*${Number(options.depthThreshold).toExponential()});
}
fn proxyAt(p:vec2i,layer:u32,time:f32)->vec3f {
  let center=textureLoad(motionImage,p,layer);
  let span=center.xy*${Number(options.shutterAngle / 360).toExponential()}*motionFrame.vectorScale;
  let delta=span*min(1.0,${Number(options.maxRadius).toExponential()}/max(length(span)*0.5,1e-6));
  let bin=min(u32(clamp(time,0.0,1.0)*${options.samples}.0),${options.samples - 1}u);
  let t=(f32(bin)+0.5)/${options.samples}.0-0.5;
  // Backward lookup follows the same physical time as the true scene sample.
  let location=vec2f(p)-delta*t;
  if center.w==0.0||any(location<vec2f(0))||any(location>vec2f(viewport)-1.0){return source(p,layer);}
  let q=vec2i(round(location));
  if !compatibleDepth(center,textureLoad(motionImage,q,layer)){return source(p,layer);}
  return source(q,layer);
}
`;
}

export function motionBlurShader(
  options: RendererSettings['motionBlur'],
  normalized: boolean
) {
  return /* wgsl */ `
${motionBlurCommon(options, normalized)}
@compute @workgroup_size(8,8)
fn main(@builtin(global_invocation_id) id:vec3u) {
  if any(id.xy>=viewport){return;}
  let p=vec2i(id.xy);var color=vec3f(0);
  if motionFrame.vectorScale==0.0{
    textureStore(outputImage,p,id.z,vec4f(source(p,id.z),1));
    return;
  }
  for(var i=0u;i<${options.samples}u;i++) {color+=proxyAt(p,id.z,(f32(i)+0.5)/${options.samples}.0);}
  textureStore(outputImage,p,id.z,vec4f(color/${options.samples}.0,1));
}
`;
}

/** Conditional on the frozen proxy, E[beta*A + T(t)-beta*a(t)] = E[T(t)].
 * Never clamp signed residuals, including at silhouettes and disocclusions. */
export function motionCorrectionShader(
  options: RendererSettings['motionBlur'],
  normalized: boolean
) {
  return /* wgsl */ `
${motionBlurCommon(options, normalized)}
@compute @workgroup_size(8,8)
fn main(@builtin(global_invocation_id) id:vec3u) {
  if any(id.xy>=viewport){return;}
  let p=vec2i(id.xy);let layer=id.z;
  let observation=textureLoad(trueImage,p,layer);
  let truth=observation.rgb;
  let beta=${Number(options.controlVariate).toExponential()};
  var sum=vec3f(0);
  let index=(layer*viewport.y+id.y)*viewport.x+id.x;
  if motionFrame.index>0u{sum=motionResidual[index].rgb;}
  sum+=truth-beta*proxyAt(p,layer,observation.w);
  motionResidual[index]=vec4f(sum,1);
}
`;
}

export function motionResolveShader(options: RendererSettings['motionBlur']) {
  return /* wgsl */ `
@compute @workgroup_size(8,8)
fn main(@builtin(global_invocation_id) id:vec3u) {
  if any(id.xy>=viewport){return;}
  let p=vec2i(id.xy);let layer=id.z;
  let integral=textureLoad(proxyImage,p,layer).rgb;
  let sum=motionResidual[(layer*viewport.y+id.y)*viewport.x+id.x].rgb;
  textureStore(outputImage,p,layer,vec4f(${Number(options.controlVariate).toExponential()}*integral+sum/f32(motionFrame.index+1u),1));
}
`;
}

/** Pixel displacement from current retained geometry and previous camera/instances. */
export function motionVectorShader(settings: RendererSettings) {
  return /* wgsl */ `
      const viewportf=vec2f(viewport);const jitter=vec2f(0);
      ${reproject(settings)}
      fn motionVector(p:vec2i,layer:u32,hasPrevious:bool)->vec4f {
        let g=bloomCurrentSurface(p,layer);
        if g.valid==0u{return vec4f(0);}
        var s:HistorySample;s.position=g.position;s.objectIdx=g.object;
        ${settings.camera.circleOfConfusion > 0 ? 's.lens=g.lens;' : ''}
        let current=projectHistorySampleInView(s,viewInvMatrix);
        let depth=select(current.z,-1.0,g.object==MISS_OBJECT);
        if current.z<=0.0{return vec4f(0);}
        if !hasPrevious{return vec4f(0,0,depth,1);}
        // Rigid instance motion: carry the current local point into its previous world transform.
        if g.object!=MISS_OBJECT {
          let local=models[g.object].inverseWorld*vec4f(g.position,1);
          s.position=(motionPreviousModels[g.object].world*local).xyz;
        }
        let previous=projectHistorySampleInView(s,previousViewInvMatrix);
        if previous.z<=0.0{return vec4f(0,0,depth,1);}
        let velocity=current.xy-previous.xy;
        if any(velocity!=velocity)||any(abs(velocity)>vec2f(1e8)){return vec4f(0,0,depth,1);}
        return vec4f(velocity,depth,1);
      }
  `;
}
