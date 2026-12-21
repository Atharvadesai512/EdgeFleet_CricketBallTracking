"use strict";
const $ = id => document.getElementById(id);
const base = "/api/umpire/";
const canvas = $("label-canvas"), ctx = canvas.getContext("2d");
let selected = null, meta = null, frame = 0, first = 0, last = 0;
let picture = null, box = null, dragStart = null, paused = false, busy = false;
let dataset = {}, checkpointAvailable = false, labeled = new Set(), jobId = null;
let progressQueue = Promise.resolve(), draftTimer = null, pollTimer = null;
let recordingSplit = null;

async function api(path, payload) {
  const options = payload === undefined ? {} : payload instanceof FormData
    ? {method:"POST", body:payload}
    : {method:"POST", headers:{"Content-Type":"application/json"}, body:JSON.stringify(payload)};
  const response = await fetch(base + path, options);
  if (!response.ok) {
    const error = await response.json().catch(() => ({}));
    const failure=Error(typeof error.detail === "string" ? error.detail : "Request failed (HTTP " + response.status + ").");
    failure.status=response.status;
    throw failure;
  }
  return response.json();
}
function status(message, error=false) {
  $("label-status").textContent=message; $("label-status").classList.toggle("error",error);
}
function failure(error) { status(error.message,true); }
function controls() {
  const ready=!!picture && !busy && !paused;
  for (const id of ["save-negative","stop","clear-box"]) $(id).disabled=!ready;
  $("save-ball").disabled=!ready || !box;
  $("clear-box").disabled=!ready || !box;
  $("prev-frame").disabled=!ready || frame<=first;
  $("next-frame").disabled=!ready || frame>=last;
  for (const id of ["upload","videos","load","range-start","range-end","jump-time","group"]) $(id).disabled=busy;
  for (const id of ["apply-range","jump"]) $(id).disabled=busy || !selected;
  $("resume").hidden=!paused; $("resume").disabled=busy;
  $("stop").hidden=paused;
  $("export").disabled=busy || !dataset.total || (dataset.mode==="locked_source_groups" && !dataset.ready);
  $("train").disabled=busy || !!jobId || !dataset.ready || !checkpointAvailable;
}
function counts(info) {
  dataset=info;
  $("positive-count").textContent=info.positives || 0;
  $("negative-count").textContent=info.negatives || 0;
  $("group-count").textContent=info.groups || 0;
  const pilot=info.mode==="temporal_pilot";
  const gap=pilot ? info.total-info.train-info.val : 0;
  $("split-counts").textContent=(info.train || 0)+" training frames · "+(info.val || 0)+" validation frames"+
    (gap>0 ? " · "+gap+" saved frames excluded from both sets" : "")+
    (info.mode==="locked_source_groups" ? " · Final-test labels reserved: "+(info.test || 0)+" · Unassigned: "+(info.unassigned || 0) : "");
  $("readiness").textContent=(info.ready ? (pilot ? "Pilot training available. " : "Training available. ") : "Not ready to train yet. ")+info.message;
  controls();
}
function redraw() {
  if (!picture) return;
  ctx.clearRect(0,0,canvas.width,canvas.height); ctx.drawImage(picture,0,0);
  if (box) {
    const [x1,y1,x2,y2]=box;
    ctx.strokeStyle="#ff48c4"; ctx.fillStyle="rgba(255,72,196,.08)";
    ctx.lineWidth=Math.max(1,canvas.width/canvas.getBoundingClientRect().width);
    ctx.fillRect(x1,y1,x2-x1,y2-y1);ctx.strokeRect(x1,y1,x2-x1,y2-y1);
  }
}
function cursor() {
  return {video_id:selected, frame, start_frame:first, end_frame:last, paused,
    draft:box ? [...box] : null, group:$("group").value.trim()};
}
function persist() {
  clearTimeout(draftTimer);
  if (!selected || !picture) return progressQueue;
  const payload=cursor();
  const write=progressQueue.catch(()=>{}).then(()=>api("annotation/progress",payload));
  progressQueue=write;
  return write;
}
function scheduleDraft() {
  clearTimeout(draftTimer);draftTimer=setTimeout(()=>persist().catch(failure),350);
}
function point(event) {
  const r=canvas.getBoundingClientRect();
  return [Math.max(0,Math.min(canvas.width,(event.clientX-r.left)*canvas.width/r.width)),
    Math.max(0,Math.min(canvas.height,(event.clientY-r.top)*canvas.height/r.height))];
}
canvas.addEventListener("pointerdown",event=>{
  if (!picture || busy || paused || event.button!==0) return;
  event.preventDefault();canvas.setPointerCapture(event.pointerId);
  dragStart=point(event);box=[...dragStart,...dragStart];redraw();
});
canvas.addEventListener("pointermove",event=>{
  if (!dragStart) return;
  const [x,y]=point(event);box=[Math.min(dragStart[0],x),Math.min(dragStart[1],y),Math.max(dragStart[0],x),Math.max(dragStart[1],y)];redraw();
});
canvas.addEventListener("pointerup",()=>{
  if (!dragStart) return;
  dragStart=null;
  if (box[2]-box[0]<2 || box[3]-box[1]<2) {box=null;status("Drag a box at least 2 source pixels wide and tall.",true);}
  else status("Box ready. Save annotation stores it and opens the next frame.");
  redraw();controls();scheduleDraft();
});
canvas.addEventListener("pointercancel",()=>{dragStart=null;box=null;redraw();controls();});
$("zoom").onchange=()=>{canvas.style.width=(Number($("zoom").value)*100)+"%";redraw();};
$("clear-box").onclick=()=>{box=null;redraw();controls();scheduleDraft();status("Box cleared. Draw a new box, or mark no ball visible.");};
$("group").onchange=()=>persist().catch(failure);

async function showFrame(target, draft=null) {
  const query="video_id="+encodeURIComponent(selected)+"&frame="+target;
  const image=new Image();
  const loaded=new Promise((resolve,reject)=>{
    image.onload=resolve;image.onerror=()=>reject(Error("Could not load this frame. Your saved annotations are safe; try again."));
  });
  image.src=base+"annotation/frame?"+query;
  const [state]=await Promise.all([api("annotation/state?"+query),loaded]);
  picture=image;frame=target;box=draft || state.label?.box_px || null;
  labeled=new Set(state.labeled_frames);canvas.width=image.naturalWidth;canvas.height=image.naturalHeight;
  canvas.hidden=false;$("empty").hidden=true;redraw();
  $("frame-time").textContent="Frame "+frame+" · "+(frame/meta.fps).toFixed(3)+" s · "+meta.width+" × "+meta.height;
  $("jump-time").value=(frame/meta.fps).toFixed(3);
  $("saved-label").textContent=state.label ? "This frame is already saved as "+(state.label.kind==="ball" ? "ball. Editing updates it." : "no ball visible.") : "This frame is not labeled yet.";
  const done=[...labeled].filter(f=>f>=first && f<=last).length;
  $("range-progress").textContent=done+" / "+(last-first+1)+" frames labeled in this range.";
  counts(state.dataset);
}
async function guarded(action) {
  if (busy) return;
  busy=true;controls();
  try { await action(); } catch(error) { failure(error); }
  finally { busy=false;controls(); }
}
async function loadVideo(id, initial={}) {
  if (!id) throw Error("Choose a recording first.");
  await persist();
  selected=id;picture=null;box=null;canvas.hidden=true;$("empty").hidden=false;
  $("empty").textContent="Loading source frame…";
  status("Loading frames directly from the recording…");
  const state=await api("annotation/state?video_id="+encodeURIComponent(id));
  meta=state.meta;checkpointAvailable=state.checkpoint_available;
  recordingSplit=state.recording_split || null;
  const saved=state.progress, hasProgress=Number.isInteger(saved.frame);
  const explicitRange=initial.start != null && initial.end != null;
  first=hasProgress && !explicitRange ? saved.start_frame : Math.max(0,Math.floor((Number(initial.start)||0)*meta.fps));
  last=hasProgress && !explicitRange ? saved.end_frame : Math.min(meta.frames-1,Math.ceil((Number(initial.end)||meta.duration_s)*meta.fps)-1);
  if (first>last || first>=meta.frames) {first=0;last=meta.frames-1;}
  let target=hasProgress && !explicitRange ? saved.frame : Number.isInteger(initial.frame) ? initial.frame :
    initial.time != null && initial.time !== "" && Number.isFinite(Number(initial.time)) ? Math.round(Number(initial.time)*meta.fps) : first;
  target=Math.max(first,Math.min(last,target));paused=hasProgress && !explicitRange && !!saved.paused;
  $("range-start").value=(first/meta.fps).toFixed(3);$("range-end").value=((last+1)/meta.fps).toFixed(3);
  $("group").value=recordingSplit?.locked ? recordingSplit.group : state.group===state.source_key ? "" : state.group || "";
  $("group").readOnly=!!recordingSplit?.locked;
  const role=recordingSplit?.role;
  $("recording-role").textContent=role==="train" ? "TRAINING — saved labels from this recording teach the next model." :
    role==="val" ? "VALIDATION — these labels check the model; they are not used for learning." :
    role==="test" ? "FINAL TEST — these labels stay out of training and model selection." :
    role==="unassigned" ? "UNASSIGNED — labels stay out of training until this recording has a role." : "";
  $("videos").value=id;
  $("video-info").textContent=state.name+" · "+meta.fps.toFixed(2)+" fps · "+meta.duration_s.toFixed(1)+" seconds. No video playback needed.";
  await showFrame(target,hasProgress && !explicitRange ? saved.draft : null);
  sessionStorage.setItem("annotationVideo",id);
  await persist();
  status(paused ? "Progress restored. Resume whenever you are ready, or use your saved labels below." : "Draw a tight box around the visible ball. Both save buttons advance one frame.");
  $("annotation-panel").scrollIntoView({block:"start"});
}
async function navigate(target) {
  await progressQueue;clearTimeout(draftTimer);
  await showFrame(Math.max(first,Math.min(last,target)));
  await persist();status("Frame loaded. Navigation alone does not label a frame.");
}
$("prev-frame").onclick=()=>guarded(()=>navigate(frame-1));
$("next-frame").onclick=()=>guarded(()=>navigate(frame+1));
$("load").onclick=()=>guarded(()=>loadVideo($("videos").value));
$("videos").onchange=()=>{if($("videos").value) guarded(()=>loadVideo($("videos").value));};
$("apply-range").onclick=()=>guarded(async()=>{
  const start=Number($("range-start").value),end=Number($("range-end").value);
  if (!Number.isFinite(start) || !Number.isFinite(end) || start<0 || end<=start || end>meta.duration_s+.001) throw Error("Use a start and end inside the recording, with end after start.");
  clearTimeout(draftTimer);await progressQueue;
  first=Math.floor(start*meta.fps);last=Math.min(meta.frames-1,Math.ceil(end*meta.fps)-1);paused=false;
  await navigate(first);
});
$("jump").onclick=()=>guarded(async()=>{
  const target=Math.round(Number($("jump-time").value)*meta.fps);
  if (!Number.isFinite(target) || target<first || target>last) throw Error("Choose a time inside your annotation range, or change the range above.");
  paused=false;await navigate(target);
});
$("upload").onchange=()=>guarded(async()=>{
  const file=$("upload").files[0];if(!file)return;
  status("Uploading recording… Frames will open when the upload finishes.");
  const body=new FormData();body.append("file",file);
  const result=await api("upload",body);await library();await loadVideo(result.id);$("upload").value="";
});
async function save(kind) {
  if (kind==="ball" && !box) throw Error("Draw the ball box first.");
  if (kind==="no_ball" && box) throw Error("Clear the box before marking no ball visible.");
  clearTimeout(draftTimer);await progressQueue;
  const payload={...cursor(),kind,box:kind==="ball" ? box : null,draft:null};
  status("Saving annotation…");
  const result=await api("annotation/save",payload);
  counts(result.dataset);box=null;
  if (result.range_complete) {
    paused=true;await showFrame(frame);status("Range finished. Your labels are saved. Check the training and validation counts below before exporting.");
    $("training-panel").classList.add("attention");
  } else {
    await showFrame(result.next_frame);status("Saved"+(recordingSplit?.role ? " for "+({train:"training",val:"validation",test:"final testing",unassigned:"later assignment"}[recordingSplit.role]) : "")+". Next frame is ready.");
  }
}
$("save-ball").onclick=()=>guarded(()=>save("ball"));
$("save-negative").onclick=()=>guarded(()=>save("no_ball"));
document.addEventListener("keydown",event=>{
  if (event.altKey || event.ctrlKey || event.metaKey || event.repeat || event.isComposing) return;
  if (event.target.closest("input, select, textarea, [contenteditable]")) return;
  const shortcut={w:"save-ball",s:"save-negative",a:"prev-frame",d:"next-frame"}[event.key.toLowerCase()];
  const button=shortcut && $(shortcut);
  if (!button || button.disabled) return;
  event.preventDefault();
  button.click();
});
async function pause() {
  paused=true;await persist();controls();
  status("Stopped. Saved labels and your position are stored. An unfinished box is kept as a draft, not a training label.");
  $("training-panel").classList.add("attention");
}
$("stop").onclick=()=>guarded(pause);
$("resume").onclick=()=>guarded(async()=>{paused=false;await persist();status("Resumed at your saved frame.");});
$("export").onclick=()=>guarded(async()=>{
  if (picture) await pause();
  const snapshot=await api("annotation/prepare",{});
  const link=document.createElement("a");link.href=base+"annotation/snapshot/"+snapshot.id+"/export.zip";link.download="";link.click();
  if (!jobId) {
    $("training-details").hidden=true;
    $("training-status").classList.remove("error");
    $("training-status").textContent="Download requested for "+snapshot.total+" saved frames, the training script and GPU notebooks. "+snapshot.message;
  }
});
async function pollTraining() {
  if (!jobId) return;
  try {
    const job=await api("annotation/train/"+jobId);
    const pilot=job.validation_mode==="temporal_pilot";
    const name=pilot ? "Single-recording pilot" : "Training";
    const counts=job.train_frames!=null ? " · "+job.train_frames+" train · "+job.val_frames+" validation" : "";
    const result=job.status==="finished" ? " · Candidate saved separately. "+(pilot ? "Accuracy on new recordings is still untested. " : "")+job.weights : "";
    $("training-status").textContent=name+" "+job.status+counts+result;
    $("training-log").textContent=job.log.replace(/\x1b\[[0-9;]*[a-zA-Z]/g,"");
    $("training-status").classList.toggle("error",["failed","interrupted"].includes(job.status));
    if (job.status!=="running") {jobId=null;localStorage.removeItem("ballTrainingJob");$("cancel-training").hidden=true;controls();return;}
  } catch(error) {
    $("training-status").textContent="Cannot read training status. "+error.message;
    if (error.status===404) {
      jobId=null;localStorage.removeItem("ballTrainingJob");
      $("cancel-training").hidden=true;$("training-details").hidden=true;
      controls();return;
    }
  }
  pollTimer=setTimeout(pollTraining,3000);
}
$("train").onclick=()=>guarded(async()=>{
  if (picture) await pause();
  $("training-details").hidden=true;
  $("training-status").textContent="";
  $("training-status").classList.remove("error");
  const snapshot=await api("annotation/prepare",{});
  const job=await api("annotation/train",{snapshot_id:snapshot.id,epochs:20,seed_model:$("training-seed").value});
  jobId=job.id;localStorage.setItem("ballTrainingJob",jobId);
  $("training-details").hidden=false;$("training-details").open=true;$("cancel-training").hidden=false;
  await pollTraining();
});
$("cancel-training").onclick=()=>guarded(async()=>{await api("annotation/train/"+jobId+"/cancel",{});$("training-status").textContent="Stopping training. Saved annotations are unaffected.";});
async function library() {
  const list=await api("videos");const menu=$("videos");menu.replaceChildren(new Option("Choose a recording",""));
  for (const item of list) menu.add(new Option(item.name,item.id));
  return list;
}
window.addEventListener("beforeunload",()=>{
  if (selected && picture && !busy) fetch(base+"annotation/progress",{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify(cursor()),keepalive:true});
});
async function start() {
  const [list,state]=await Promise.all([library(),api("annotation/state")]);
  checkpointAvailable=state.checkpoint_available;counts(state.dataset);
  $("device").textContent="This computer: "+state.device+". For GPU training, download the ZIP and import train_ball_on_kaggle.ipynb into Kaggle, or use the Colab notebook. Training waits until both training and validation have ball labels.";
  const params=new URLSearchParams(location.search);
  const id=params.get("video_id") || sessionStorage.getItem("annotationVideo") || sessionStorage.getItem("umpireVideo");
  if (list.some(item=>item.id===id)) await guarded(()=>loadVideo(id,{frame:params.has("frame") ? Number(params.get("frame")) : null,
    time:params.get("time"),start:params.get("start"),end:params.get("end")}));
  const requested=params.get("training") || "";
  jobId=state.active_training || (/^annotation_[a-f0-9]{32}$/.test(requested) ? requested : localStorage.getItem("ballTrainingJob"));
  if(jobId){
    $("training-details").hidden=false;$("cancel-training").hidden=false;
    await pollTraining();
    if(requested) $("training-panel").scrollIntoView({block:"center"});
  }
  controls();
}
start().catch(failure);
