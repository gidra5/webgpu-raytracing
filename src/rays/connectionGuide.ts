import { PATH_BYTES } from './pathCache';
import { guideKey, guideSlots } from './guiding';
import { packDirectionWGSL } from '../shaders/directionalSamples';

// Two rotating reservoirs per directed end. Keep the direction in the
// atomic ticket, so a collision can only change the proposal, never its PDF.
export const guideConnections =
  guideKey +
  packDirectionWGSL +
  /*wgsl*/ `
const STRIDE=${PATH_BYTES / 4}u;
fn guideRace(p:u32,d:vec3f,mass:f32,index:u32,side:u32){
 if p>=min(pointPoolHighWater(),pointPool.capacity)||!pointPoolReferenced(p)||pointPoolReconstructed(p){return;}
 let id=pointPoolRecordWord(p,7u);
 if id==0xffffffffu||!(mass>0.){return;}
 let key=guideHash(pointPoolRecordWord(p,3u),id&0x7fffffffu);
 var h=(index*0x9e3779b9u)^seed^(side*0xc9f1u);
 h=(h^(h>>16u))*0x7feb352du;h=(h^(h>>15u))*0x846ca68bu;h^=h>>16u;
 let u=(.5+f32(h>>9u))/8388608.;
 let score=u32(clamp(2048.+64.*log2(mass/(-log(u))),1.,4095.));
 let x=vec2u(round(clamp(.5+.5*directionalPack(d),vec2f(0),vec2f(1))*1023.));
 atomicMax(&guideIndex[${guideSlots}u+4u*key+side*2u+(h&1u)],(score<<20u)|(x.y<<10u)|x.x);
}
@compute @workgroup_size(64)
fn updateConnections(@builtin(global_invocation_id) id:vec3u){
 let i=id.x;let base=i*STRIDE;
 if base>=arrayLength(&paths)||paths[base+7u]==0u||(paths[base+51u]&3u)!=0u{return;}
 let level=paths[base+6u];let left=paths[base];let right=paths[base+1u];
 var a=left&0x7fffffffu;var b=right&0x7fffffffu;
 if level>1u{
   if (left&0x80000000u)==0u{a=paths[left*STRIDE+5u];}
   if (right&0x80000000u)==0u{b=paths[right*STRIDE+4u];}
 }
 let d=bitcast<vec3f>(vec3u(paths[base+20u],paths[base+21u],paths[base+22u]));
 let strength=exp(clamp(bitcast<f32>(paths[base+11u])/f32(paths[base+7u]),-10.,5.));
 let light=bitcast<vec3f>(vec3u(paths[base+44u],paths[base+45u],paths[base+46u]));
 let weight=strength*(.01+min(length(light),1e4));
 guideRace(b,d,weight,i,0u);
 guideRace(a,-d,weight,i,1u);
}
`;
