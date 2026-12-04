// A local Canvas 3D projection of schematic leaf cells. No detected tissue damage.
const canvas=document.getElementById("tissue"),ctx=canvas.getContext("2d");
const category=window.ILLUSTRATION_CATEGORY;
let yaw=-0.42,pitch=.65,scale=1,phase=0,playing=false,labels=true,cross=false,drag=false,last=[0,0],frame=null,prev=null;
function resize(){const d=Math.min(devicePixelRatio||1,2),r=canvas.getBoundingClientRect();canvas.width=r.width*d;canvas.height=r.height*d;ctx.setTransform(d,0,0,d,0,0);draw()}
function project(x,y,z){const a=x*Math.cos(yaw)-y*Math.sin(yaw),b=x*Math.sin(yaw)+y*Math.cos(yaw);const c=b*Math.cos(pitch)-z*Math.sin(pitch),depth=b*Math.sin(pitch)+z*Math.cos(pitch);return [canvas.clientWidth*.5+a*scale,canvas.clientHeight*.54+c*scale,depth]}
function polygon(points,fill,stroke){ctx.beginPath();points.forEach((p,i)=>i?ctx.lineTo(p[0],p[1]):ctx.moveTo(p[0],p[1]));ctx.closePath();ctx.fillStyle=fill;ctx.fill();if(stroke){ctx.strokeStyle=stroke;ctx.lineWidth=.8;ctx.stroke()}}
function affected(i,j){return category!=="Healthy" && Math.hypot(i-4.4,j-2.0)<.7+phase*3.0}
function color(i,j,t){if(!affected(i,j))return t===0?"#78b870":t===1?"#47945a":"#2a6b48";
if(category==='Viral')return "#cfbc59";if(category==='Bacterial')return "#b95d44";if(category==='Arthropod')return "#c1a16a";if(category==='Oomycete')return "#534940";return "#78604b"}
function draw(){
const w=canvas.clientWidth,h=canvas.clientHeight;ctx.clearRect(0,0,w,h);
const size=Math.min(w/14,42),nx=9,ny=5,faces=[];
for(let i=0;i<nx;i++)for(let j=0;j<ny;j++){let x=(i-nx/2)*size,y=(j-ny/2)*size;
 if(cross&&j>2)continue;
 for(let t=0;t<3;t++){let z=(1-t)*size*.38;
  const vertices=[[x,y,z],[x+size*.93,y,z],[x+size*.93,y+size*.93,z],[x,y+size*.93,z],[x,y,z-size*.35],[x+size*.93,y,z-size*.35],[x+size*.93,y+size*.93,z-size*.35],[x,y+size*.93,z-size*.35]].map(p=>project(...p));
  for(const f of [[0,1,2,3],[0,1,5,4],[1,2,6,5],[2,3,7,6],[3,0,4,7]]){const pts=f.map(k=>vertices[k]);faces.push({pts,depth:pts.reduce((a,p)=>a+p[2],0)/4,fill:color(i,j,t)})}
 }
}
faces.sort((a,b)=>a.depth-b.depth);for(const f of faces)polygon(f.pts,f.fill,"#173a30");
if(labels){ctx.font="12px system-ui";ctx.fillStyle="#e5f2df";ctx.fillText("Upper epidermis",14,24);ctx.fillStyle="#95d5b2";ctx.fillText("Palisade / spongy mesophyll (schematic)",14,44);ctx.fillStyle="#b7c9b2";ctx.fillText("Lower epidermis",14,64)}
if(category!=="Healthy"){ctx.fillStyle="#dda15e";ctx.font="12px system-ui";ctx.fillText("Illustrative change • not measured damage",14,h-16)}
}
function animate(t){if(!playing)return; if(prev===null)prev=t;phase=(phase+(t-prev)/5000)%1;prev=t;draw();frame=requestAnimationFrame(animate)}
canvas.addEventListener("pointerdown",e=>{drag=true;last=[e.clientX,e.clientY];canvas.setPointerCapture(e.pointerId)});
canvas.addEventListener("pointerup",()=>drag=false);canvas.addEventListener("pointercancel",()=>drag=false);
canvas.addEventListener("pointermove",e=>{if(!drag)return;yaw+=(e.clientX-last[0])*.009;pitch=Math.max(-.3,Math.min(1.3,pitch+(e.clientY-last[1])*.006));last=[e.clientX,e.clientY];draw()});
document.getElementById("play").onclick=e=>{playing=!playing;e.target.textContent=playing?"Pause":"Play development";if(playing){prev=null;frame=requestAnimationFrame(animate)}else cancelAnimationFrame(frame)};
document.getElementById("cross").onchange=e=>{cross=e.target.checked;draw()};
document.getElementById("labels").onchange=e=>{labels=e.target.checked;draw()};
document.getElementById("zoom").oninput=e=>{scale=Number(e.target.value);draw()};
document.getElementById("stage").oninput=e=>{phase=Number(e.target.value);draw()};
document.getElementById("reset").onclick=()=>{yaw=-.42;pitch=.65;scale=1;phase=0;document.getElementById("zoom").value=1;document.getElementById("stage").value=0;draw()};
window.addEventListener("resize",resize);resize();
