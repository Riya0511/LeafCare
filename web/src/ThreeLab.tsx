import {useEffect,useRef,useState} from 'react'
import * as THREE from 'three'
import {OrbitControls} from 'three/addons/controls/OrbitControls.js'

type Props={mode:'leaf'|'tissue';condition?:string;quality?:string;layer?:string;transparent?:boolean;labels?:boolean;progress?:number;paused?:boolean}
const palette={cuticle:'#c3d88e',upper:'#94c76c',palisade:'#639440',spongy:'#397b54',lower:'#83b878',xylem:'#c8955e',phloem:'#b0d1a1'}
function leafSurface(u:number,v:number){let width=Math.pow(Math.max(0,Math.sin(Math.PI*(u+1)/2)),.82)*1.62*(1-.13*u);return new THREE.Vector3(v*width,u*2.7,.18*Math.sin(u*2.5)+.19*(1-v*v)*Math.cos(u*1.6)+.16*v*Math.sin(u*2.3))}
function buildLeaf(){
 const root=new THREE.Group(),positions:number[]=[],colors:number[]=[],indices:number[]=[],uvs:number[]=[]
 const W=68,H=94
 for(let j=0;j<=H;j++)for(let i=0;i<=W;i++){
  const u=-.999+1.998*j/H,v=-1+2*i/W,p=leafSurface(u,v);positions.push(p.x,p.y,p.z);uvs.push(i/W,j/H)
  const c=new THREE.Color().setHSL(.258+.025*Math.sin(v*4+u*5),.54+.22*Math.sin(u*5)**2,.135+.075*(1-Math.abs(v))+.013*Math.sin(i*7.1+j*2.9));colors.push(c.r,c.g,c.b)
  if(i<W&&j<H){const a=j*(W+1)+i;indices.push(a,a+1,a+W+1,a+1,a+W+2,a+W+1)}
 }
 const geo=new THREE.BufferGeometry();geo.setAttribute('position',new THREE.Float32BufferAttribute(positions,3));geo.setAttribute('color',new THREE.Float32BufferAttribute(colors,3));geo.setAttribute('uv',new THREE.Float32BufferAttribute(uvs,2));geo.setIndex(indices);geo.computeVertexNormals()
 const texSize=256,detail=new Uint8Array(texSize*texSize*4)
 for(let y=0;y<texSize;y++)for(let x=0;x<texSize;x++){const n=Math.sin(x*1.44+y*.91)*Math.cos(y*1.57-x*.33),m=Math.sin(x*.18+Math.sin(y*.13)*3)*Math.sin(y*.21);const k=(y*texSize+x)*4;detail[k]=detail[k+1]=detail[k+2]=Math.round(128+21*n+17*m);detail[k+3]=255}
 const bump=new THREE.DataTexture(detail,texSize,texSize);bump.needsUpdate=true;bump.magFilter=THREE.LinearFilter
 const mat=new THREE.MeshPhysicalMaterial({vertexColors:true,bumpMap:bump,bumpScale:.045,roughness:.64,metalness:0,clearcoat:.24,clearcoatRoughness:.44,side:THREE.DoubleSide,emissive:'#0b2612',emissiveIntensity:.10})
 root.add(new THREE.Mesh(geo,mat))
 const vein=(points:THREE.Vector3[],radius:number,color:string)=>{const curve=new THREE.CatmullRomCurve3(points.map(p=>p.clone().add(new THREE.Vector3(0,0,.018))));root.add(new THREE.Mesh(new THREE.TubeGeometry(curve,Math.max(8,points.length*4),radius,5,false),new THREE.MeshStandardMaterial({color,roughness:.74})))}
 vein(Array.from({length:25},(_,i)=>leafSurface(-.98+1.95*i/24,0)),.032,'#9fb86b')
 for(let j=0;j<13;j++)for(const side of [-1,1]){
  const u=-.84+j*.132,points=Array.from({length:12},(_,i)=>{const t=i/11;return leafSurface(Math.min(.985,u+.24*t+.08*Math.sin(t*Math.PI)),side*t*.95)})
  vein(points,.009,'#7d9f51')
  for(let b=1;b<4;b++){const t=b/4,sub=Array.from({length:6},(_,k)=>{let r=k/5;return leafSurface(Math.min(.985,u+.24*t+.08*Math.sin(t*Math.PI)+.11*r),side*(t*.95+.14*r))});vein(sub,.0032,'#527f46')}
 }
 const stem=new THREE.Mesh(new THREE.CylinderGeometry(.032,.07,.86,10),new THREE.MeshStandardMaterial({color:'#8a9460'}));stem.position.set(0,-3.05,-.03);stem.rotation.z=-.15;root.add(stem)
 const water=new THREE.MeshPhysicalMaterial({color:'#d9fff0',roughness:.10,metalness:.15,transparent:true,opacity:.62,clearcoat:1})
 for(let i=0;i<32;i++){let u=-.75+1.5*((i*13%31)/31),v=(-.8+1.6*((i*19%37)/37));const p=leafSurface(u,v);const r=.026+((i*7)%12)*.0045;const drop=new THREE.Mesh(new THREE.SphereGeometry(r,9,7),water);drop.position.copy(p).add(new THREE.Vector3(0,0,.04));drop.scale.set(1,1,.65);root.add(drop)}
 root.rotation.set(-.18,.1,-.55);return root
}
function buildTissue(){
 const root=new THREE.Group(),groups:Record<string,THREE.Group>={}
 const group=(n:string)=>{const g=new THREE.Group();g.name=n;root.add(g);groups[n]=g;return g}
 const moss=(c:string,transparent=false)=>new THREE.MeshPhysicalMaterial({color:c,roughness:.53,clearcoat:.18,transparent,opacity:transparent?.64:1})
 const sphere=new THREE.SphereGeometry(1,12,9),cell=(g:THREE.Group,p:number[],s:number[],c:string)=>{const mesh=new THREE.Mesh(sphere,moss(c));mesh.position.set(p[0],p[1],p[2]);mesh.scale.set(s[0],s[1],s[2]);g.add(mesh);return mesh}
 const slab=(g:THREE.Group,y:number,color:string)=>{let mesh=new THREE.Mesh(new THREE.BoxGeometry(7.7,.10,4.0),moss(color,true));mesh.position.y=y;g.add(mesh)}
 slab(group('cuticle'),2.04,palette.cuticle)
 const upper=group('upper'),palisade=group('palisade'),spongy=group('spongy'),lower=group('lower'),vascular=group('vascular'),stomata=group('stomata'),chloroplasts=group('chloroplasts')
 for(let x=0;x<10;x++)for(let z=0;z<5;z++){const xx=-3.42+x*.76,zz=-1.62+z*.81
  cell(upper,[xx,1.75,zz],[.39,.23,.42],palette.upper)
  cell(palisade,[xx,1.06,zz],[.31,.53,.32],palette.palisade)
  for(let k=0;k<3;k++){let angle=k*2.094;cell(chloroplasts,[xx+Math.cos(angle)*.29,1.06+(k-1)*.18,zz+Math.sin(angle)*.29],[.075,.12,.07],'#b6d45a')}
  if((x+z)%3!==0)cell(spongy,[xx+.07*Math.sin(x*z),.14+((x*7+z)%4)*.11,zz],[.37,.31,.36],palette.spongy)
  if((x+2*z)%7!==0)cell(lower,[xx,-.56,zz],[.39,.18,.43],palette.lower)
 }
 for(const xx of [-2.05,0,2.05]){
  const ring=new THREE.Mesh(new THREE.CylinderGeometry(.45,.45,3.8,16),moss('#bd9061',true));ring.rotation.x=Math.PI/2;ring.position.set(xx,.22,0);vascular.add(ring)
  for(let k=0;k<3;k++){const tube=new THREE.Mesh(new THREE.CylinderGeometry(.12,.12,3.85,10),moss(palette.xylem));tube.rotation.x=Math.PI/2;tube.position.set(xx-.2+k*.2,.42,0);vascular.add(tube)}
  const ph=new THREE.Mesh(new THREE.CylinderGeometry(.22,.22,3.8,12),moss(palette.phloem));ph.rotation.x=Math.PI/2;ph.position.set(xx,-.05,0);vascular.add(ph)
 }
 for(const [x,z] of [[-2,-1],[0,0],[2,1]])for(let side of [-1,1]){const m=cell(stomata,[x+side*.22,-.70,z],[.22,.14,.42],'#467d53');m.rotation.y=side*.3}
 const disease=group('disease')
 return {root,groups,disease,cell,sphere}
}
function populateDisease(data:ReturnType<typeof buildTissue>,condition:string){
 const {disease,cell}=data
 const dots:THREE.Mesh[]=[]
 if(condition==='Fungal'||condition==='Oomycete'){
  for(let i=0;i<12;i++){let x=-2.6+(i%6)*.8,z=-1.5+Math.floor(i/6)*1.1;let spiral=new THREE.CatmullRomCurve3(Array.from({length:11},(_,k)=>new THREE.Vector3(x+.18*Math.sin(k*.8),2.25-k*.12,z+k*.14)))
   const mesh=new THREE.Mesh(new THREE.TubeGeometry(spiral,18,.045,6,false),new THREE.MeshStandardMaterial({color:'#e8c18a'}));disease.add(mesh);dots.push(cell(disease,[x,2.30,z],[.13,.1,.13],'#cba574'))}
 }else if(condition==='Bacterial'||condition==='Viral'){
  for(let i=0;i<45;i++){let x=-2.9+(i*13%43)/7,z=-1.8+(i*7%37)/10,y=.15+((i*13)%15)/10;const d=cell(disease,[x,y,z],[.04,.04,condition==='Bacterial'?.11:.045],condition==='Bacterial'?'#dfb352':'#ce826e');dots.push(d)}
 }else if(condition==='Necrosis'||condition==='Nutrient'||condition==='Water stress'){
  for(let i=0;i<24;i++){let d=cell(disease,[-2.7+i%8*.7,1.03, -1.1+Math.floor(i/8)*.8],[.30,.45,.28],condition==='Necrosis'?'#6b4f3a':condition==='Nutrient'?'#c6b85b':'#a0a15e');dots.push(d)}
 }else{
  for(let i=0;i<14;i++){let d=cell(disease,[-3+(i%7),2.7+(i%3)*.12,-1+Math.floor(i/7)*1.7],[.035,.035,.035],'#c7f0c7');dots.push(d)}
 }
 return dots
}
export default function ThreeLab({mode,condition='Healthy',quality='Balanced',layer='All',transparent=false,labels=true,progress=.5,paused=false}:Props){
 const host=useRef<HTMLDivElement>(null),[failed,setFailed]=useState(false),current=useRef({progress,paused});current.current={progress,paused}
 useEffect(()=>{
  if(!host.current||quality==='Low Bandwidth'){setFailed(quality==='Low Bandwidth');return}
  let renderer:THREE.WebGLRenderer
  try{renderer=new THREE.WebGLRenderer({alpha:true,antialias:quality!=='Mobile Performance',powerPreference:'low-power'})}catch{setFailed(true);return}
  setFailed(false);const node=host.current;node.appendChild(renderer.domElement)
  renderer.setPixelRatio(Math.min(window.devicePixelRatio,quality==='Ultra Cinematic'?2:quality==='High Quality'?1.6:quality==='Mobile Performance'?1:1.35))
  renderer.outputColorSpace=THREE.SRGBColorSpace;renderer.toneMapping=THREE.ACESFilmicToneMapping;renderer.toneMappingExposure=1.1
  const scene=new THREE.Scene();scene.add(new THREE.HemisphereLight('#c7eec7','#16291f',mode==='leaf'?1.5:2.5))
  const key=new THREE.DirectionalLight('#fff7d3',mode==='leaf'?2.4:3.4);key.position.set(4,6,7);scene.add(key)
  const rim=new THREE.DirectionalLight('#67d9ad',2.4);rim.position.set(-5,2,-4);scene.add(rim)
  const camera=new THREE.PerspectiveCamera(mode==='leaf'?37:42,1,.10,100)
  camera.position.set(...(mode==='leaf'?[0,0,10.5]:[9,6,10]) as [number,number,number])
  const controls=new OrbitControls(camera,renderer.domElement);controls.enableDamping=true;controls.enablePan=false;controls.minDistance=mode==='leaf'?6:3;controls.maxDistance=mode==='leaf'?17:23;controls.target.set(0,mode==='leaf'?0:.6,0)
  if(mode==='leaf')controls.enableZoom=false
  let object:THREE.Group, dots:THREE.Mesh[]=[]
  if(mode==='leaf')object=buildLeaf();else{
   const data=buildTissue();object=data.root;dots=populateDisease(data,condition)
   for(const [name,g] of Object.entries(data.groups)){g.visible=layer==='All'||name===layer||name==='disease';if(transparent&&name!=='disease')g.traverse(o=>{if(o instanceof THREE.Mesh){const mat=o.material as THREE.Material;mat.transparent=true;mat.opacity=.35}})}
  }
  scene.add(object)
  let raf=0,pointer=[0,0],frame=0;let reduce=matchMedia('(prefers-reduced-motion: reduce)').matches
  const move=(e:PointerEvent)=>{const r=node.getBoundingClientRect();pointer=[(e.clientX-r.left)/r.width-.5,(e.clientY-r.top)/r.height-.5]}
  node.addEventListener('pointermove',move)
  const size=()=>{const w=node.clientWidth,h=node.clientHeight;renderer.setSize(w,h,false);camera.aspect=w/Math.max(1,h);camera.updateProjectionMatrix()}
  const observer=new ResizeObserver(size);observer.observe(node);size()
  const animate=()=>{raf=requestAnimationFrame(animate);frame+=.012
   if(!reduce&&!current.current.paused){
    if(mode==='leaf'){object.rotation.y+=(pointer[0]*.6-object.rotation.y)*.04;object.rotation.x+=(-pointer[1]*.28-.15-object.rotation.x)*.04;object.position.y=.10*Math.sin(frame*.8)}
    else{const p=current.current.progress;dots.forEach((d,i)=>{d.visible=i/dots.length<=p+.02; if(condition==='Healthy')d.position.y=2.45+((frame*.28+i*.16)%1.3)})}
   }
   controls.update();renderer.render(scene,camera)
  };animate()
  return()=>{cancelAnimationFrame(raf);observer.disconnect();node.removeEventListener('pointermove',move);controls.dispose();scene.traverse(o=>{if(o instanceof THREE.Mesh){o.geometry.dispose();(Array.isArray(o.material)?o.material:[o.material]).forEach(m=>{const b=(m as THREE.MeshPhysicalMaterial).bumpMap;if(b)b.dispose();m.dispose()})}});renderer.dispose();renderer.domElement.remove()}
 },[mode,condition,quality,layer,transparent])
 return <div className={'three-stage '+mode}><div ref={host} className="three-host" aria-label={mode==='leaf'?'Interactive three-dimensional illustrative leaf':'Interactive three-dimensional educational leaf anatomy'}/>{failed&&<div className="three-fallback">{mode==='leaf'?<img src="/botanical/hero.png" alt="Decorative botanical leaf"/>:<div><b>Low-bandwidth anatomy view</b><div className="fallback-layer">Cuticle / upper epidermis</div><div className="fallback-layer">Palisade mesophyll / chloroplasts</div><div className="fallback-layer">Spongy mesophyll / air spaces</div><div className="fallback-layer">Xylem & phloem</div><div className="fallback-layer">Lower epidermis / stomata</div></div>}</div>}{mode==='tissue'&&labels&&<div className="scene-labels"><span>01 Cuticle</span><span>02 Epidermis</span><span>03 Palisade</span><span>04 Spongy mesophyll</span><span>05 Vascular bundle</span><span>06 Stomatal complex</span></div>}<span className="scene-chip">{failed?'Fallback visual':mode==='leaf'?'Interactive leaf geometry':'Educational WebGL model'} · {mode==='tissue'?'drag / pinch':'drag to rotate'}</span></div>
}
