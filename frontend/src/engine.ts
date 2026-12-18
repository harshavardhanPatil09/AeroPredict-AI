import * as T from 'three';
import { GLTFLoader } from 'three/addons/loaders/GLTFLoader.js';

// Adapted from blenderbirb's turbofan. See public/models/credits.md.
export async function createEngine(canvas: HTMLCanvasElement, signal: AbortSignal) {
 const {scene:engine}=await new GLTFLoader().loadAsync('/models/turbofan.glb');
 const rotor=engine.getObjectByName('Rotor');
 if(signal.aborted || !rotor) throw Error('Engine unavailable');
 const renderer=new T.WebGLRenderer({canvas,alpha:true,antialias:true});
 renderer.setPixelRatio(Math.min(devicePixelRatio,1.75));
 renderer.toneMapping=T.ACESFilmicToneMapping;
 renderer.toneMappingExposure=.96;
 const scene=new T.Scene(), camera=new T.PerspectiveCamera(16,1,.04,80);
 const materials=new Set<T.Material>();
 const geometries=new Set<T.BufferGeometry>();
 engine.traverse(m=>{
   if(m instanceof T.Mesh){materials.add(m.material);geometries.add(m.geometry)}
 });
 let observer:ResizeObserver;
 signal.addEventListener('abort',()=>{
   observer?.disconnect();
   materials.forEach(m=>m.dispose());
   geometries.forEach(g=>g.dispose());
   renderer.dispose();
 },{once:true});
 // Rectangular studio reflectors give polished surfaces distinct light and dark bands.
 const studio=new T.Scene();
 studio.background=new T.Color(0x424d62);
 const plane=new T.PlaneGeometry();
 function panel(x:number,y:number,z:number,w:number,h:number,tint:number,power:number){
  const lamp=new T.Mesh(plane,new T.MeshBasicMaterial({color:new T.Color(tint).multiplyScalar(power),side:T.DoubleSide}));
  lamp.position.set(x,y,z);lamp.scale.set(w,h,1);lamp.lookAt(0,0,0);studio.add(lamp);
 }
 panel(1,5,-2,14,3.4,0xfff5e7,5);
 panel(0,2,5,13,1.4,0xc4dcff,7);
 panel(5,1,1,1.25,7,0xfff9ef,3);
 panel(-5,1,-1,2,6,0xaccaff,4);
 panel(0,-4,-3,12,1,0x93bfff,1.9);
 panel(1,0,-5,11,2,0xe7edff,.55);
 const gen=new T.PMREMGenerator(renderer);
 const environment=gen.fromScene(studio,.018); scene.environment=environment.texture;
 studio.children.forEach(m=>{if(m instanceof T.Mesh)m.material.dispose()});plane.dispose();gen.dispose();
 function light(x:number,y:number,z:number,color:number,intensity:number){
  const l=new T.DirectionalLight(color,intensity);l.position.set(x,y,z);scene.add(l);return l
 }
 const key=light(4,6,-3,0xfff3df,2.1);
 light(-3,2,4,0xbad6ff,2.2);light(5,0,-1,0xd9eaff,.75);
 renderer.shadowMap.enabled=true;renderer.shadowMap.type=T.PCFShadowMap;
 key.castShadow=true;key.shadow.mapSize.set(1024,1024);
 Object.assign(key.shadow.camera,{left:-2.5,right:2.5,top:2.5,bottom:-2.5,near:3,far:12});
 key.shadow.camera.updateProjectionMatrix();key.shadow.normalBias=.003;key.shadow.bias=-.00018;

 signal.addEventListener('abort',()=>{environment.dispose();key.shadow.dispose()},{once:true});
 scene.add(engine);
 const finishes:Record<string,[string,number,number]>={
  'metal-bright':['#bac4cf',.91,.245],
  'metal-mid':['#8996a6',.87,.325],
  'metal-dark':['#485362',.84,.42],
  'plastic-cone-black':['#171e29',.32,.24],
  'plastic-grey':['#586373',.26,.53],
  'accent-yellow':['#ff8531',.22,.38]
 };
 engine.traverse(m=>{
  if(!(m instanceof T.Mesh))return;
  m.castShadow=m.receiveShadow=true;
  const mat=m.material,finish=finishes[mat.name];
  if(finish){mat.color.set(finish[0]);mat.metalness=finish[1];mat.roughness=finish[2]}
  if(m.parent?.parent===rotor && mat.name==='metal-mid'){
   m.material=mat.clone();m.material.color.set('#899bb2');m.material.roughness=.36;
  }
 });

 const heat=new T.PointLight();
 const heatTarget=new T.Color();
 const faultLight=new T.PointLight(0xe5484d,0,1.7);
 scene.add(heat,faultLight);
 const stations:Record<string,number>={fan:2.1,lpc:1,hpc:0,core:-.8,lpt:-1.5};

 // Fit each view inside the card using model vertices in world coordinates.
 const target=new T.Vector3(.18,0,0);
 const dir=new T.Vector3(1.23,.14,-1).normalize();
 const right=new T.Vector3().crossVectors(camera.up,dir).normalize();
 const up=new T.Vector3().crossVectors(dir,right);
 const tan=Math.tan(T.MathUtils.degToRad(camera.fov/2));
 const points:number[]=[];
 const q=new T.Vector3();
 engine.updateMatrixWorld(true);
 engine.traverse(m=>{
   if(!(m instanceof T.Mesh))return;
   materials.add(m.material);
   const v=m.geometry.attributes.position;
   for(let i=0;i<v.count;i++){
     q.fromBufferAttribute(v,i).applyMatrix4(m.matrixWorld).sub(target);
     points.push(q.x,q.y,q.z);
   }
 });
 function resize(){
   const w=canvas.clientWidth,h=canvas.clientHeight;
   if(!w||!h)return;
   const size=renderer.getSize(new T.Vector2());
   if(size.x!==w || size.y!==h)renderer.setSize(w,h,false);
   camera.aspect=w/h;
   camera.updateProjectionMatrix();
   right.crossVectors(camera.up,dir).normalize();
   up.crossVectors(dir,right);
   let distance=0;
   for(let i=0;i<points.length;i+=3){
     q.fromArray(points,i);
     distance=Math.max(distance,q.dot(dir)+1.09*Math.max(Math.abs(q.dot(right))/camera.aspect,Math.abs(q.dot(up)))/tan);
   }
   camera.position.copy(target).addScaledVector(dir,distance);
   camera.lookAt(target);
 }
 let needsResize=true;
 const home=new T.Spherical().setFromVector3(dir);
 const orbit=home.clone();
 let drag:{id:number,x:number,y:number}|undefined;
 const options={signal};
 canvas.title="Drag to rotate · Double-click to reset";
 canvas.addEventListener("pointerdown",event=>{
   if(event.button!==0 || !event.isPrimary)return;
   canvas.setPointerCapture(event.pointerId);
   drag={id:event.pointerId,x:event.clientX,y:event.clientY};
 },options);
 canvas.addEventListener("pointermove",event=>{
   if(!drag || drag.id!==event.pointerId)return;
   orbit.theta-=(event.clientX-drag.x)*Math.PI/canvas.clientWidth;
   orbit.phi=T.MathUtils.clamp(orbit.phi-(event.clientY-drag.y)*Math.PI/canvas.clientHeight,.08,Math.PI-.08);
   dir.setFromSpherical(orbit);
   drag.x=event.clientX;
   drag.y=event.clientY;
   needsResize=true;
 },options);
 canvas.addEventListener("lostpointercapture",()=>{drag=undefined},options);
 canvas.addEventListener("dblclick",()=>{
   orbit.copy(home);
   dir.setFromSpherical(home);
   needsResize=true;
 },options);
 observer=new ResizeObserver(()=>{needsResize=true});
 observer.observe(canvas);
 heat.position.set(-1.15,0,-1);
 const draw = (angle:number,station:string,color:string,opacity:number,dt:number) => {
   // Resizing clears the drawing buffer. Always redraw in the same frame.
   if(needsResize){resize();needsResize=false}
   rotor.rotation.x=-T.MathUtils.degToRad(angle);
   // Ease temperature changes without delaying the fault indicator.
   heat.color.lerp(heatTarget.set(color),1-Math.exp(-dt*4));
   heat.intensity=T.MathUtils.damp(heat.intensity,opacity*4,4,dt);
   faultLight.position.set(stations[station]??0,.25,station==='fan'?-.65:-1.1);
   faultLight.intensity=station?4:0;
   renderer.render(scene,camera);
 }
 return {canvas,draw,attach(host:HTMLElement){
   host.appendChild(canvas);
   needsResize=true;
 }};
}
