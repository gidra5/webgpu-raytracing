import { expect, it } from 'vitest';
import { createGPU } from '../src/gpu';
import { sampleHistoryTypes } from '../src/shaders/sampleHistory';
import { sparseHistoryLayout, sparseSampleCodec } from '../src/sparseHistory';
import { opticalCompactWGSL } from '../src/shaders/opticalCompact';
import { specularConnectionWGSL } from '../src/rays/connections';
import { rayOpticsWGSL } from '../src/rays/optics';

it('doubles a pending parallel-mirror prefix through composed Hessians beyond the inline path capacity', async () => {
  const gpu = await createGPU(new OffscreenCanvas(1, 1).getContext('webgpu')!);
  const output = gpu.createStorageBuffer(
    192 * 4,
    'Reconnected optics',
    GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST
  );
  const read = gpu.device.createBuffer({
    size: output.size,
    usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
  });
  const errors: string[] = [];
  gpu.device.addEventListener('uncapturederror', (e) =>
    errors.push(e.error.message)
  );
  try {
    const pipeline = await gpu.computePipelineAsync({
      shader: (x) => `
      ${sampleHistoryTypes(1, 1, false, 0, undefined, false, true, false, sparseHistoryLayout([{ width: 1, height: 1, layers: 1 }], 1, 127, true))}
      const f32max=3.402823e38;const PI=3.141592653589793;
      struct Face{p0:vec3f,e1:vec3f,e2:vec3f,plane:vec4f,materialIdx:u32}
      struct Model{world:mat4x4f,inverseWorld:mat4x4f}
      struct Material{color:vec3f,transmission:f32,ior:f32,metallic:f32,roughness:f32,textureLayers:vec4i}
      struct Geometry{point:vec3f,weight:f32,face:u32,object:u32}struct Lighting{shading:vec4f}
      var<private> lightingParameters:Lighting;
      var<private> viewMatrix:mat4x4f;var<private> visibilityChecks:u32;const viewportf=vec2f(4);
      var<private> faces:array<Face,4>;var<private> models:array<Model,1>;var<private> materials:array<Material,1>;
      fn faceVertexTexture(f:Face,i:u32)->vec2f{return select(select(vec2f(0),vec2f(1,0),i==1u),vec2f(0,1),i==2u);}
      fn faceVertexNormal(f:Face,i:u32)->vec3f{return f.plane.xyz;}
      fn worldNormalForGeometry(g:Geometry)->vec3f{return faces[g.face].plane.xyz;}
      struct Ray{pos:vec3f,dir:vec3f}
      struct Interval{min:f32,max:f32}struct ProbeHit{hit:bool,faceIdx:u32}
      fn offsetRay(p:vec3f,n:vec3f)->vec3f{return p+n*1e-5;}
      fn sceneAnyHit(ray:Ray,limit:f32)->bool{visibilityChecks++;return false;}
      fn projectHistorySample(sample:HistorySample)->vec3f{
        let p=sample.position-viewMatrix[3].xyz;let z=-p.z;if z<=0.{return vec3f(-1);}
        return vec3f(p.xy/z*viewportf+viewportf*.5,z);
      }
      fn traceObject(ray:Ray,object:u32,interval:Interval,anyHit:bool,mode:u32)->ProbeHit{
        var result:ProbeHit;var nearest=interval.max;
        for(var face=0u;face<4u;face++){
          let n=faces[face].plane.xyz;let den=dot(ray.dir,n);if abs(den)<1e-8{continue;}
          let travel=dot(faces[face].p0-ray.pos,n)/den;if travel<interval.min||travel>nearest{continue;}
          if all(planarBary(ray.pos+travel*ray.dir,face,object)>=vec3f(-1e-6)){result=ProbeHit(true,face);nearest=travel;}
        }return result;
      }
      ${specularConnectionWGSL}${opticalCompactWGSL}${sparseSampleCodec('codec', 127)}
      struct Fresh{fresh:array<u32,254>}struct Frame{counter:u32}struct Config{pad:vec4u}
      var<private> rescueInput:Fresh;var<private> frame:Frame;var<private> rescueConfig:Config;var<private> pool:array<u32,254>;var<private> mockCount:u32;
      fn writePool(index:u32,sample:HistorySample){let raw=codecEncode(sample);for(var k=0u;k<127u;k++){pool[index*127u+k]=raw[k];}}
      fn readPool(index:u32)->HistorySample{var raw:array<u32,127>;for(var k=0u;k<127u;k++){raw[k]=pool[index*127u+k];}return codecDecode(raw);}
      fn pointPoolLoad(at:u32)->u32{return pool[at];}
      fn pointPoolStore(at:u32,value:u32){pool[at]=value;}
      fn pointPoolRecordWord(point:u32,field:u32)->u32{return pointPoolLoad(point*127u+field);}
      fn pointPoolRecordStore(point:u32,field:u32,value:u32){pointPoolStore(point*127u+field,value);}
      fn pointPoolReadRecord(point:u32,count:u32)->array<u32,127>{var raw:array<u32,127>;for(var word=0u;word<count;word++){raw[word]=pointPoolRecordWord(point,word);}return raw;}
      fn pointPoolWrite(point:u32,raw:array<u32,127>){for(var word=0u;word<127u;word++){pointPoolRecordStore(point,word,raw[word]);}}
      fn pointPoolReferenced(at:u32)->bool{return at<mockCount;}
      fn pointPoolReconstructed(at:u32)->bool{return false;}
      fn auxSparseDecode(raw:array<u32,127>)->HistorySample{return codecDecode(raw);}
      fn auxSparseEncode(sample:HistorySample)->array<u32,127>{return codecEncode(sample);}
      fn rescueWriteFresh(index:u32,s:HistorySample){let raw=codecEncode(s);for(var k=0u;k<127u;k++){rescueInput.fresh[index*127u+k]=raw[k];}}
      fn rescueInvocation(id:vec3u)->u32{return id.x;}
      fn cacheCoordinates(s:HistorySample,plane:u32,previous:bool)->vec3f{return vec3f(.5,.5,1);}
      fn cacheGIPlaneLayers(plane:u32)->u32{return 1u;}
      fn cacheLayerSize(plane:u32,layer:u32)->vec2u{return vec2u(1);}
      fn cacheLayerXY(p:vec2f,plane:u32,layer:u32)->vec2f{return p;}
      fn cacheCell(plane:u32,p:vec2u,layer:u32)->u32{return 0u;}
      fn cacheCurrentCellPoints(cell:u32)->u32{return 0u;}
      fn cacheCount(cell:u32)->u32{return mockCount;}
      fn cacheCurrentCellPoint(range:u32,k:u32)->u32{return k+1u;}
      fn rayTargetUnit(value:u32)->f32{return .5;}
      ${rayOpticsWGSL(127, 1, 2)
        .replace(
          '@compute @workgroup_size(64) fn rayBuildOptics(@builtin(global_invocation_id) id:vec3u)',
          'fn testBuildOptics(id:vec3u)'
        )
        .replace(
          '@compute @workgroup_size(64) fn rayReprojectPlanar(@builtin(global_invocation_id) id:vec3u)',
          'fn testReprojectPlanar(id:vec3u)'
        )}
      ${x.bindVarBuffer('storage', 'result:array<f32>', output)}
      fn mirror()->HistorySample{
        var s:HistorySample;s.position=vec3f(.3,.2,0);s.frontFace=1u;s.directionOutgoing=vec3f(0,0,1);s.direction=vec3f(0,0,1);s.directionPDF=-1.;s.directionTransport=vec3f(1);s.optical.event=1u;s.directionObservations=7u;
        s.connection=SpecularConnection(vec3f(.3,.2,1),vec3f(0,0,-1),vec3f(1),vec3f(0),1u,0u,2u,1u);
        s.optical=planarAppend(planarRoot(s),1u,0u,1u,1u,-1.,vec3f(0));return s;
      }
      fn extendOnce(source:HistorySample,hit:HistorySample)->HistorySample{
        writePool(0u,source);var staged=source;staged.optical.signature=0u;staged.optical.event=0u;
        staged.directionObservations=SPECULAR_UPDATE|1u;staged.directionUpdates=0u;
        staged.connection.state=(source.connection.state&CONNECTION_DEPTH)+1u;staged.connection.origin=hit.position;staged.connection.direction=hit.direction;staged.connection.face=hit.faceIdx;staged.connection.object=hit.objectIdx;staged.connection.frame=frame.counter+1u;
        rescueWriteFresh(0u,staged);rescueWriteFresh(1u,hit);testBuildOptics(vec3u(0));
        var raw:array<u32,127>;for(var k=0u;k<127u;k++){raw[k]=rescueInput.fresh[k];}return codecDecode(raw);
      }
      fn comparePlanar(at:u32,source:HistorySample,suffix:HistorySample,hit:HistorySample,factor:vec3f,compare:bool){
        var cachedSuffix=suffix;
        if compare{let reference=planarWalk(suffix.optical,suffix.position,suffix.directionOutgoing,vec3f(0),vec3f(0),vec3f(0),vec3f(0),false);cachedSuffix.optical=planarCacheReference(suffix.optical,reference.weight);}
        let fast=opticalReconnectPlanar(source,cachedSuffix,hit,factor);
        if !compare{result[at]=f32(u32(fast.model.signature==0u));return;}
        opticalMode(0u);let jet=opticalReconnect(source,suffix,hit,factor);
        result[at]=f32(u32(fast.model.signature!=0u));result[at+1u]=distance(fast.origin,ovValue(jet.p));result[at+2u]=distance(fast.direction,normalize(ovValue(jet.d)));
        result[at+3u]=distance(fast.weight,ovValue(jet.w));result[at+4u]=distance(fast.direct,ovValue(jet.a));result[at+5u]=f32(fast.model.data[0]);result[at+6u]=f32(u32(jet.signature!=0u));
        let cacheAt=160u+select(select(0u,1u,at==135u),2u,at==142u);result[cacheAt]=f32(u32(planarHasReference(fast.model)));
        var combined=source;combined.optical=fast.model;result[cacheAt+3u]=length(planarReference(combined,true).weight-planarRay(fast.model,source.position,source.directionOutgoing).weight);
        if at==128u{let shifted=planarRay(suffix.optical,hit.position,hit.directionOutgoing);result[149]=distance(fast.origin,shifted.origin);}
      }
      @compute @workgroup_size(1)fn main(){
        let identity=mat4x4f(vec4f(1,0,0,0),vec4f(0,1,0,0),vec4f(0,0,1,0),vec4f(0,0,0,1));models[0]=Model(identity,identity);
        materials[0]=Material(vec3f(1),0.,1.5,1.,0.,vec4i(-1));
        faces[0]=Face(vec3f(-10,-10,0),vec3f(30,0,0),vec3f(0,30,0),vec4f(0,0,1,0),0u);
        faces[1]=Face(vec3f(-10,-10,1),vec3f(30,0,0),vec3f(0,30,0),vec4f(0,0,-1,0),0u);
        var s=mirror();let hit=s;
        for(var step=0u;step<7u;step++){
          var model:OpticalPath;var diagonal:array<vec4f,12>;var packet=s.connection;
          for(var mode=0u;mode<10u;mode++){
            opticalMode(mode);let t=opticalReconnect(s,s,hit,vec3f(1));opticalCollectConnection(t,&model,&diagonal,mode);
            if mode==0u{packet.origin=ovValue(t.p);packet.direction=ovValue(t.d);packet.weight=ovValue(t.w);packet.direct=ovValue(t.a);}
          }
          packet.state*=2u;s.connection=packet;s.optical=model;
          result[step*4u]=f32(packet.state);result[step*4u+1u]=f32(u32(model.signature!=0u));result[step*4u+2u]=model.radius;result[step*4u+3u]=f32(s.directionObservations);
        }
        let query=normalize(vec3f(.00002,-.00003,1));let delta=opticalDelta(s,s.position+vec3f(.001,.002,0),query);
        var jets:array<OpticalNumber,4>;for(var k=0u;k<4u;k++){jets[k]=oj(delta[k]);}let mapped=opticalPolynomial(s,jets);
        let expected=s.position+vec3f(.001,.002,1)+vec3f(-query.xy/query.z*255.,0);
        result[32]=distance(ovValue(mapped.p),expected);result[33]=distance(ovValue(mapped.d),-query);result[34]=distance(ovValue(mapped.w),vec3f(1));
        result[35]=f32(u32(opticalCanTransport(s,s.position,s.directionOutgoing)));result[36]=f32(u32(opticalCanReproject(s,s.position,s.directionOutgoing)));
        // Two slab prefixes: composition must retain both refraction events,
        // their proposal weights, and the complete root-inclusive suffix.
        materials[0]=Material(vec3f(.8,.9,1),1.,1.5,0.,0.,vec4i(-1));
        faces[1].p0.z=-1.;faces[2]=faces[0];faces[2].p0.z=-2.;faces[3]=faces[1];faces[3].p0.z=-3.;
        var a=mirror();a.position=vec3f(.3,.2,0);a.direction=vec3f(0,0,-1);a.optical.event=3u;a.directionPDF=-.96;a.directionTransport=materials[0].color/2.25;
        a.optical=planarAppend(planarRoot(a),1u,0u,0u,3u,-.96,vec3f(0));let ar=planarRay(a.optical,a.position,a.directionOutgoing);a.connection.origin=ar.origin;a.connection.direction=ar.direction;a.connection.weight=ar.weight;
        var b=a;b.faceIdx=2u;b.position.z=-2.;b.optical=planarAppend(planarRoot(b),3u,0u,0u,3u,-.96,vec3f(0));let br=planarRay(b.optical,b.position,b.directionOutgoing);b.connection.origin=br.origin;b.connection.direction=br.direction;b.connection.weight=br.weight;b.connection.face=3u;
        opticalMode(0u);let combined=opticalReconnect(a,b,b,vec3f(1));
        result[40]=f32(u32(combined.signature!=0u));result[41]=distance(ovValue(combined.p),vec3f(.3,.2,-3));result[42]=distance(ovValue(combined.w),pow(materials[0].color,vec3f(3))*2.25);
        // A is additive before W; root transport and roulette compensation
        // must each be applied exactly once when composing a Taylor suffix.
        a.connection.direct=vec3f(.1,.2,.3);b.connection.direct=vec3f(.4,.5,.6);b.directionDirect=vec3f(.7,.8,.9);
        var bm:OpticalPath;var bd:array<vec4f,12>;
        for(var mode=0u;mode<10u;mode++){opticalMode(mode);opticalCollect(planarTrace(b),&bm,&bd,mode);}b.optical=bm;
        opticalMode(0u);let withLocal=opticalReconnect(a,b,b,vec3f(2));
        let expectedA=a.connection.direct+a.connection.weight*(b.directionDirect+b.directionTransport*2.*b.connection.direct);
        result[44]=f32(u32(withLocal.signature!=0u));result[45]=distance(ovValue(withLocal.a),expectedA);result[46]=distance(ovValue(withLocal.w),a.connection.weight*b.directionTransport*2.*b.connection.weight);
        // One runtime-driven call site exercises the complete construction
        // kernel without inlining a separate copy for each regression case.
        materials[0]=Material(vec3f(1),0.,1.5,1.,0.,vec4i(-1));faces[1].p0.z=1.;
        var retained=mirror();retained.birth=1u;frame.counter=1u;rescueConfig.pad.w=1u;mockCount=1u;
        let cases=u32(result[127]);
        for(var test=0u;test<cases;test++){
          var reached=retained;reached.birth=frame.counter+1u;
          if test==7u{retained=mirror();retained.birth=1u;retained.connection.frame=frame.counter+1u;reached=retained;}
          if test==8u{
            retained=mirror();retained.birth=1u;retained.directionOutgoing=normalize(vec3f(.5,0,1));retained.direction=normalize(vec3f(-.5,0,1));retained.optical=planarAppend(planarRoot(retained),1u,0u,1u,1u,-1.,vec3f(0));
            let oblique=planarRay(retained.optical,retained.position,retained.directionOutgoing);retained.connection.origin=oblique.origin;retained.connection.direction=oblique.direction;
            reached=retained;reached.position.x-=1.;reached.birth=frame.counter+1u;result[97]=abs(opticalDelta(retained,reached.position,reached.directionOutgoing).x);
          }
          if test>=8u&&test<=10u{
            reached=retained;reached.position=retained.connection.origin+retained.connection.direction*(-retained.connection.origin.z/retained.connection.direction.z);reached.faceIdx=0u;reached.birth=frame.counter+1u;
            // The useful cached suffix is at the hit's location, but arrived
            // from a different camera direction. Its flat map transports that
            // direction exactly instead of applying a Taylor angular cutoff.
            var normal=retained;normal.position=reached.position;normal.directionOutgoing=vec3f(0,0,1);normal.direction=vec3f(0,0,1);normal.directionObservations=1000u;normal.connection.origin=vec3f(reached.position.xy,1);normal.connection.direction=vec3f(0,0,-1);normal.connection.frame=1u;
            writePool(1u,normal);mockCount=2u;rescueConfig.pad.w=3u;
            result[117]=abs(opticalDelta(normal,reached.position,reached.directionOutgoing).z);result[118]=distance(normal.position,reached.position);
          }
          if test==11u{
            retained=mirror();retained.birth=1u;var bad=retained;bad.optical.data[4]=0u;bad.directionObservations=1000u;writePool(1u,bad);mockCount=2u;rescueConfig.pad.w=3u;reached=retained;
          }
          if test==12u{
            faces[2]=Face(vec3f(20,20,0),vec3f(-30,0,0),vec3f(0,-30,0),vec4f(0,0,1,0),0u);
            faces[3]=faces[2];faces[3].p0.z=1.;faces[3].plane=vec4f(0,0,-1,0);
            retained=mirror();retained.birth=1u;retained.faceIdx=2u;retained.position=vec3f(9,5,0);retained.connection.origin=vec3f(9,5,1);retained.connection.face=3u;retained.optical=planarAppend(planarRoot(retained),3u,0u,1u,1u,-1.,vec3f(0));
            var neighbor=mirror();neighbor.birth=1u;neighbor.optical=planarAppend(neighbor.optical,0u,0u,1u,1u,-1.,vec3f(0));neighbor.optical=planarCacheReference(neighbor.optical,planarRay(neighbor.optical,neighbor.position,neighbor.directionOutgoing).weight);neighbor.connection.origin=neighbor.position;neighbor.connection.direction=neighbor.direction;neighbor.connection.face=0u;neighbor.connection.state=3u;neighbor.directionObservations=1000u;writePool(1u,neighbor);reached=retained;
          }
          if test==13u{
            retained=mirror();retained.birth=1u;reached=retained;
            var lit=retained;lit.connection.state|=CONNECTION_RESOLVED;lit.directionUpdates=1u;lit.directionObservations=1000u;lit.contribution=vec3f(2,3,4);lit.optical=planarAnchor(lit.optical,lit.position,0u,0u,1u,1u);writePool(1u,lit);
          }
          let next=extendOnce(retained,reached);
          if test<7u{
            result[64u+test]=f32(next.connection.state&CONNECTION_DEPTH);result[72u+test]=f32(u32(next.optical.signature!=0u));
            result[80u+test]=f32(readPool(0u).connection.state&CONNECTION_DEPTH);result[88u+test]=f32(next.directionObservations&0x7fffffffu);
          }
          if test==7u{result[96]=f32(next.connection.state&CONNECTION_DEPTH);result[158]=f32(u32(planarHasReference(next.optical)));}
          if test==8u{result[98]=f32(next.connection.state&CONNECTION_DEPTH);result[99]=distance(next.connection.origin,vec3f(-1.2,.2,1));}
          if test==9u{result[119]=f32(next.connection.state&CONNECTION_DEPTH);}
          if test==10u{result[120]=f32(next.connection.state&CONNECTION_DEPTH);result[121]=distance(next.connection.origin,vec3f(-7.2,.2,1));}
          if test==11u{result[100]=f32(next.connection.state&CONNECTION_DEPTH);}
          if test==12u{result[101]=f32(next.connection.state&CONNECTION_DEPTH);result[102]=f32(next.connection.face);result[103]=distance(next.connection.origin,retained.position);}
          if test==12u{result[156]=f32(u32(planarHasReference(next.optical)));result[157]=length(planarReference(next,true).weight-planarRay(next.optical,next.position,next.directionOutgoing).weight);}
          if test==13u{result[110]=f32(next.connection.state&CONNECTION_DEPTH);result[111]=f32(u32(specularComplete(next)));for(var c=0u;c<3u;c++){result[112u+c]=next.contribution[c];}result[115]=f32(next.directionUpdates);result[116]=f32(readPool(0u).directionObservations);}
          retained=next;retained.directionObservations=7u;frame.counter++;
        }
        // Completed finite paths may still supply their prefix when the new
        // terminal ray misses the old diffuse endpoint. Leave it pending for
        // an actual endpoint observation, rather than copying its old color.
        mockCount=1u;rescueConfig.pad.w=1u;var neighbor=mirror();neighbor.birth=1u;neighbor.connection.state|=CONNECTION_RESOLVED;neighbor.directionUpdates=1u;neighbor.optical=planarAnchor(neighbor.optical,vec3f(.3,.2,0),0u,0u,1u,1u);neighbor.contribution=vec3f(2,3,4);
        var terminalHit=neighbor;terminalHit.position.x+=1.;let transported=opticalTransportSuffix(neighbor,terminalHit);
        result[104]=f32(u32(transported.optical.signature!=0u));result[105]=f32(u32(connectionPending(transported.connection)));result[106]=f32(transported.directionUpdates);result[107]=f32(transported.optical.data[60]);
        let aligned=opticalTransportSuffix(neighbor,neighbor);result[108]=f32(u32(specularComplete(aligned)));result[109]=f32(aligned.optical.data[60]);
        // One runtime-driven comparison call site prevents the GPU compiler
        // from inlining the entire AD solver once for each regression case.
        for(var test=0u;test<min(cases,6u);test++){
          materials[0]=Material(vec3f(1),0.,1.5,1.,0.,vec4i(-1));
          faces[0]=Face(vec3f(-10,-10,0),vec3f(30,0,0),vec3f(0,30,0),vec4f(0,0,1,0),0u);
          faces[1]=Face(vec3f(-10,-10,1),vec3f(30,0,0),vec3f(0,30,0),vec4f(0,0,-1,0),0u);
          var parent=mirror();var cached=mirror();var bridge:HistorySample;var at=128u;var factor=vec3f(1.5);
          if test==1u{
            // Different retained/new root PDFs and independent RR factors
            // must be applied once each through a refractive slab pair.
            at=135u;materials[0]=Material(vec3f(.8,.9,1),1.,1.5,0.,0.,vec4i(-1));faces[1].p0.z=-1.;faces[2]=faces[0];faces[2].p0.z=-2.;faces[3]=faces[1];faces[3].p0.z=-3.;
            parent.directionOutgoing=normalize(vec3f(.3,.1,1));parent.optical.event=3u;parent.directionPDF=-.96;
            let root=opticalScatterValue(parent,parent.position,parent.directionOutgoing);parent.direction=root.direction;parent.directionTransport=root.weight;parent.optical=planarAppend(planarRoot(parent),1u,0u,0u,3u,-.8,vec3f(0));
            let ray=planarRay(parent.optical,parent.position,parent.directionOutgoing);parent.connection.origin=ray.origin;parent.connection.direction=ray.direction;parent.connection.weight=ray.weight*vec3f(2,3,4);parent.connection.direct=vec3f(.1,.2,.3);
            cached=parent;cached.faceIdx=2u;cached.position=ray.origin+ray.direction*((-2.-ray.origin.z)/ray.direction.z);cached.directionOutgoing=-ray.direction;
            let suffixRoot=opticalScatterValue(cached,cached.position,cached.directionOutgoing);cached.direction=suffixRoot.direction;cached.directionTransport=suffixRoot.weight;cached.optical=planarAppend(planarRoot(cached),3u,0u,0u,3u,-.7,vec3f(0));
            let suffixRay=planarRay(cached.optical,cached.position,cached.directionOutgoing);cached.connection.origin=suffixRay.origin;cached.connection.direction=suffixRay.direction;cached.connection.weight=suffixRay.weight*vec3f(3,4,5);cached.connection.direct=vec3f(0);
            bridge=cached;bridge.position+=vec3f(.0025,-.001,0);bridge.directionPDF=-.6;let newRoot=opticalScatterValue(bridge,bridge.position,bridge.directionOutgoing);bridge.directionTransport=newRoot.weight;
          }else if test==2u||test==5u{
            // Eighteen exact interfaces succeed; the nineteenth falls back.
            at=select(142u,152u,test==5u);factor=vec3f(1);parent.optical=planarRoot(parent);cached.faceIdx=1u;cached.position.z=1.;cached.directionOutgoing=vec3f(0,0,-1);cached.direction=vec3f(0,0,-1);cached.optical=planarRoot(cached);
            for(var k=1u;k<9u;k++){parent.optical=planarAppend(parent.optical,k%2u,0u,1u,1u,-1.,vec3f(0));cached.optical=planarAppend(cached.optical,1u-k%2u,0u,1u,1u,-1.,vec3f(0));}
            let ray=planarRay(parent.optical,parent.position,parent.directionOutgoing);parent.connection.origin=ray.origin;parent.connection.direction=ray.direction;parent.connection.weight=ray.weight;
            let suffixRay=planarRay(cached.optical,cached.position,cached.directionOutgoing);cached.connection.origin=suffixRay.origin;cached.connection.direction=suffixRay.direction;cached.connection.weight=suffixRay.weight;bridge=cached;
            if test==5u{cached.optical=planarAppend(cached.optical,0u,0u,1u,1u,-1.,vec3f(0));}
          }else{
            // Offset-ray tangential displacement must not move the prefix.
            parent.directionOutgoing=normalize(vec3f(.5,.2,1));parent.direction=reflect(-parent.directionOutgoing,vec3f(0,0,1));parent.optical=planarAppend(planarRoot(parent),1u,0u,1u,1u,-1.,vec3f(0));
            let ray=planarRay(parent.optical,parent.position,parent.directionOutgoing);parent.connection.origin=ray.origin;parent.connection.direction=ray.direction;parent.connection.weight=ray.weight*vec3f(2,3,4);parent.connection.direct=vec3f(.1,.2,.3);
            cached.position=ray.origin+ray.direction*(-ray.origin.z/ray.direction.z);cached.connection.weight=vec3f(3,4,5);cached.connection.direct=vec3f(0);
            bridge=cached;bridge.position+=vec3f(.0025,-.001,0);bridge.directionOutgoing=-ray.direction;bridge.direction=reflect(ray.direction,vec3f(0,0,1));
            if test==3u{at=150u;bridge.directionDirect=vec3f(.1);}
            if test==4u{at=151u;cached.optical.signature=1u;}
          }
          if test<3u{cached=opticalTransportSuffix(cached,bridge);}
          comparePlanar(at,parent,cached,bridge,factor,test<3u);
        }
        // Culling must inspect the solved root as well as the old one. With
        // camera x=3 a previously offscreen mirror sample maps into the view;
        // at x=10 both roots are offscreen and the entire packet stays intact.
        materials[0]=Material(vec3f(1),0.,1.5,1.,0.,vec4i(-1));
        faces[0]=Face(vec3f(-10,-10,0),vec3f(30,0,0),vec3f(0,30,0),vec4f(0,0,1,0),0u);
        faces[2]=Face(vec3f(-10,-10,2),vec3f(30,0,0),vec3f(0,30,0),vec4f(0,0,-1,0),0u);
        for(var test=0u;test<min(cases,2u);test++){
          var observation=mirror();observation.birth=1u;observation.position=vec3f(.6,.3,0);observation.directionOutgoing=normalize(vec3f(0,0,3)-observation.position);observation.direction=reflect(-observation.directionOutgoing,vec3f(0,0,1));
          observation.connection=SpecularConnection(observation.position,observation.direction,vec3f(2,3,4),vec3f(.1,.2,.3),0u,0u,CONNECTION_RESOLVED|1u,1u);observation.directionUpdates=1u;observation.contribution=vec3f(4,6,8);
          observation.optical=planarAnchor(planarRoot(observation),vec3f(1,.5,2),2u,0u,1u,1u);
          viewMatrix=identity;viewMatrix[3]=vec4f(select(3.,10.,test==1u),0,3,1);let mapped=planarSolve(observation,viewMatrix[3].xyz,false);var solvedSample=observation;solvedSample.position=mapped.position;
          let at=166u+test*6u;result[at]=f32(u32(opticalOutsideViewport(observation)));result[at+1u]=f32(u32(opticalOutsideViewport(solvedSample)));
          writePool(0u,observation);mockCount=1u;visibilityChecks=0u;testReprojectPlanar(vec3u(0));let actual=readPool(0u);
          result[at+2u]=distance(actual.position,select(mapped.position,observation.position,test==1u));result[at+3u]=f32(visibilityChecks);
          let before=codecEncode(observation);let after=codecEncode(actual);var changed=0u;for(var word=0u;word<127u;word++){changed+=u32(before[word]!=after[word]);}result[at+4u]=f32(changed);result[at+5u]=length(actual.connection.weight-observation.connection.weight);
        }
      }`,
    });
    gpu.device.queue.writeBuffer(output, 127 * 4, new Float32Array([14]));
    const encoder = gpu.device.createCommandEncoder();
    gpu.computePass(encoder, {}, (pass) => {
      pass.setPipeline(pipeline.pipeline);
      pipeline.bindGroups.forEach((g, i) => pass.setBindGroup(i, g));
      pass.dispatchWorkgroups(1);
    });
    encoder.copyBufferToBuffer(output, read);
    gpu.device.queue.submit([encoder.finish()]);
    await read.mapAsync(GPUMapMode.READ);
    const values = new Float32Array(read.getMappedRange());
    for (let step = 0; step < 7; step++) {
      expect(values[step * 4]).toBe(4 * 2 ** step);
      expect(values[step * 4 + 1]).toBe(1);
      expect(values[step * 4 + 2]).toBeGreaterThanOrEqual(0);
      expect(values[step * 4 + 3]).toBe(7);
    }
    // Repeated f16 coefficient packing accumulates a small error over 256
    // interfaces; the Taylor prediction must still resolve this .01 offset.
    expect(values[32]).toBeLessThan(2e-4);
    expect(values[33]).toBeLessThan(1e-6);
    expect(values[34]).toBeLessThan(1e-6);
    expect(values[35]).toBe(1);
    expect(values[36]).toBe(0);
    expect(values[40]).toBe(1);
    expect(values[41]).toBeLessThan(1e-5);
    expect(values[42]).toBeLessThan(1e-5);
    expect(values[44]).toBe(1);
    expect(values[45]).toBeLessThan(1e-5);
    expect(values[46]).toBeLessThan(1e-5);
    for (let step = 0; step < 7; step++) {
      expect(values[64 + step]).toBe(4 * 2 ** step);
      expect(values[72 + step]).toBe(1);
      expect(values[80 + step]).toBe(2 * 2 ** step);
      expect(values[88 + step]).toBe(1);
    }
    expect(values[96]).toBe(3);
    expect(values[97]).toBeGreaterThan(0.025);
    expect(values[98]).toBe(4);
    expect(values[99]).toBeLessThan(1e-5);
    expect(values[100]).toBe(4);
    expect(values[101]).toBe(5);
    expect(values[102]).toBe(2);
    expect(values[103]).toBeLessThan(1e-5);
    expect(values[104]).toBe(1);
    expect(values[105]).toBe(1);
    expect(values[106]).toBe(0);
    expect(values[107]).toBe(0);
    expect(values[108]).toBe(1);
    expect(values[109]).toBe(1);
    expect(values[110]).toBe(4);
    expect(values[111]).toBe(1);
    expect(Array.from(values.slice(112, 115))).toEqual([2, 3, 4]);
    expect(values[115]).toBe(1);
    expect(values[116]).toBe(7);
    expect(values[117]).toBeGreaterThan(0.025);
    expect(values[118]).toBe(0);
    expect(values[119]).toBe(8);
    expect(values[120]).toBe(16);
    expect(values[121]).toBeLessThan(1e-5);
    for (const [at, count] of [
      [128, 4],
      [135, 4],
      [142, 18],
    ]) {
      expect(values[at]).toBe(1);
      for (let component = 1; component <= 4; component++) {
        expect(values[at + component]).toBeLessThan(2e-5);
      }
      expect(values[at + 5]).toBe(count);
      expect(values[at + 6]).toBe(1);
    }
    expect(values[149]).toBeGreaterThan(0.002);
    expect(Array.from(values.slice(150, 153))).toEqual([1, 1, 1]);
    expect(values[156]).toBe(1);
    expect(values[157]).toBeLessThan(1e-5);
    expect(values[158]).toBe(1);
    expect(Array.from(values.slice(160, 163))).toEqual([1, 1, 1]);
    for (const index of [163, 164, 165])
      expect(values[index]).toBeLessThan(1e-5);
    expect(Array.from(values.slice(166, 168))).toEqual([1, 0]);
    expect(values[168]).toBeLessThan(1e-5);
    expect(values[169]).toBeGreaterThan(0);
    expect(values[170]).toBeGreaterThan(0);
    expect(values[171]).toBeLessThan(1e-5);
    expect(Array.from(values.slice(172, 174))).toEqual([1, 1]);
    expect(values[174]).toBeLessThan(1e-5);
    expect(values[175]).toBe(0);
    expect(values[176]).toBe(0);
    expect(values[177]).toBeLessThan(1e-5);
    expect(errors).toEqual([]);
    read.unmap();
  } finally {
    read.destroy();
    output.destroy();
    gpu.dispose();
  }
}, 180000);
