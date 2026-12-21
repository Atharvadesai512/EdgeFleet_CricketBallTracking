"use strict";
const $=id=>document.getElementById(id);
const token=location.pathname.split("/")[2];
const base=`/s/${encodeURIComponent(token)}`;
const canvas=$("frame"),ctx=canvas.getContext("2d");
let meta=null,frame=0,image=null,box=null,drag=null,busy=false,latestState=null;
function message(text,error=false){$("status").textContent=text;$("status").classList.toggle("error",error);}
async function request(path,body){
  const response=await fetch(base+path,body===undefined?{}:{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify(body)});
  if(!response.ok){let detail=await response.json().catch(()=>({}));throw Error(detail.detail||`HTTP ${response.status}`);}
  return response.json();
}
function point(event){const r=canvas.getBoundingClientRect();return [Math.max(0,Math.min(canvas.width,(event.clientX-r.left)*canvas.width/r.width)),Math.max(0,Math.min(canvas.height,(event.clientY-r.top)*canvas.height/r.height))];}
function redraw(){if(!image)return;ctx.drawImage(image,0,0);if(box){const [a,b,c,d]=box;ctx.strokeStyle="#ff48c4";ctx.lineWidth=Math.max(2,canvas.width/canvas.getBoundingClientRect().width);ctx.strokeRect(a,b,c-a,d-b);}}
function controls(){for(const id of ["prev","next","save","negative","clear","jump"]){$(id).disabled=busy||!image||(id==="prev"&&frame===0)||(id==="next"&&frame>=meta.frames-1)||(id==="save"&&!box);}}
async function show(target){
  target=Math.max(0,Math.min(meta.frames-1,target));
  const img=new Image();const loaded=new Promise((resolve,reject)=>{img.onload=resolve;img.onerror=()=>reject(Error("Could not load frame"));});
  img.src=`${base}/frame?frame=${target}`;
  const [state]=await Promise.all([request(`/state?frame=${target}`),loaded]);
  frame=target;latestState=state;image=img;canvas.width=img.naturalWidth;canvas.height=img.naturalHeight;
  box=state.label?.box_px||null;redraw();
  const clipTime=frame/meta.fps;
  const segment=latestState.segments.find(s=>clipTime>=s.clip_start_s&&clipTime<s.clip_end_s);
  const sourceTime=segment?` · original video ${(segment.source_start_s+clipTime-segment.clip_start_s).toFixed(2)} s`:"";
  $("where").textContent=`Frame ${frame+1}/${meta.frames} · clip ${clipTime.toFixed(2)} s${sourceTime}`;
  $("counts").textContent=`Saved: ${state.ball_count} ball, ${state.negative_count} empty`;
  $("time").value=(frame/meta.fps).toFixed(2);
  message(state.label?`Saved as ${state.label.kind==="ball"?"ball":"no ball visible"}. Editing this frame updates it.`:"This frame is unlabeled. Navigation does not save it.");
  controls();
}
async function guarded(fn){if(busy)return;busy=true;controls();try{await fn();}catch(error){message(error.message,true);}finally{busy=false;controls();}}
async function navigate(target){await show(target);await request("/position",{frame});}
async function save(kind){
  if(kind==="ball"&&!box)throw Error("Draw a tight box first.");
  if(kind==="no_ball"&&box)throw Error("Clear the box before marking no ball visible.");
  const result=await request("/save",{frame,kind,box:kind==="ball"?box:null});
  await show(result.next_frame);message("Annotation saved. Next frame is ready.");
}
canvas.addEventListener("pointerdown",e=>{if(busy||!image||e.button!==0)return;canvas.setPointerCapture(e.pointerId);drag=point(e);box=[...drag,...drag];redraw();});
canvas.addEventListener("pointermove",e=>{if(!drag)return;const p=point(e);box=[Math.min(drag[0],p[0]),Math.min(drag[1],p[1]),Math.max(drag[0],p[0]),Math.max(drag[1],p[1])];redraw();});
canvas.addEventListener("pointerup",()=>{if(!drag)return;drag=null;if(box[2]-box[0]<2||box[3]-box[1]<2){box=null;message("Draw a box at least 2 source pixels wide and tall.",true);}else message("Box ready. Press W to save.");redraw();controls();});
canvas.addEventListener("pointercancel",()=>{drag=null;box=null;redraw();controls();});
$("prev").onclick=()=>guarded(()=>navigate(frame-1));$("next").onclick=()=>guarded(()=>navigate(frame+1));
$("save").onclick=()=>guarded(()=>save("ball"));$("negative").onclick=()=>guarded(()=>save("no_ball"));
$("clear").onclick=()=>{box=null;redraw();controls();message("Box cleared.");};
$("jump").onclick=()=>guarded(()=>navigate(Math.round(Number($("time").value)*meta.fps)));
$("export").onclick=e=>{if(!latestState?.labeled_frames?.length){e.preventDefault();message("Save a label before downloading.",true);}};
document.addEventListener("keydown",e=>{if(e.altKey||e.ctrlKey||e.metaKey||e.repeat||e.isComposing||e.target.closest("input,select,textarea,[contenteditable]"))return;const id={w:"save",s:"negative",a:"prev",d:"next"}[e.key.toLowerCase()];if(id&&!$(id).disabled){e.preventDefault();$(id).click();}});
async function start(){try{const state=await request("/state");meta=state.meta;$("source").innerHTML="";$("source").append(document.createTextNode(state.title+" · "));if(state.source_url){const a=document.createElement("a");a.href=state.source_url;a.textContent="Original video";a.target="_blank";a.rel="noopener noreferrer";$("source").append(a);}$("export").href=base+"/export.zip";await show(state.position||0);}catch(error){message(error.message,true);}}
start();
