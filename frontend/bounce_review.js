/* Exact-source-frame bounce inspection; estimates never replace source pixels. */
(() => {
  "use strict";
  const el = id => document.getElementById(id);
  let job = null, data = null, event = null, frame = 0, point = null, bounds = null;
  let loading = false, processing = false, sequence = 0, decisionSequence = 0, objectUrl = null;
  let pointEdited = false;
  const image = el("bounce-image"), video = el("tracking-video");
  const url = path => "/api/umpire/tracking/"+job.id+path+
    (job.reviewLine ? (path.includes("?") ? "&" : "?")+"line_revision="+encodeURIComponent(job.reviewLine) : "");
  const message = text => {el("bounce-message").textContent=text;};
  function showDecision() {
    const decision=data?.decision;
    const box=el("clip-decision");
    renderPrediction(el("clip-prediction"),pointEdited ? null : decision);
    if (pointEdited) {
      box.className="clip-decision review";
      el("clip-decision-label").textContent="UNSAVED CONTACT";
      el("clip-decision-reason").textContent="Save the adjusted contact point to recalculate this call.";
      el("clip-decision-detail").textContent="The previous decision used the earlier contact point.";
      return;
    }
    box.className="clip-decision "+(decision?.outcome==="LEGAL" ? "legal" :
      decision?.outcome==="NO_BALL" ? "no_ball" : "review");
    const close = decision?.evidence_level === "marginal" && decision?.status === "provisional";
    if (close) box.className = "clip-decision review";
    const prefix=decision?.preview ? "Preview · " : decision?.status==="provisional" ? "Provisional · " :
      decision?.status==="reviewed" ? "Reviewed contact · " : "";
    const estimate=decision?.prediction;
    const label=decision?.line_comparison ? "CHECK LINE · REVIEW NEEDED" :
      estimate ? predictionLabel(estimate) :
      decision?.outcome_label || "REVIEW NEEDED";
    el("clip-decision-label").textContent=estimate && !decision?.preview ? label : prefix+label;
    el("clip-decision-reason").textContent=decision?.reason || "Check the first bounce against the calibrated pitch.";
    const evidence=decision?.status==="excluded" ? "Excluded from delivery decisions." :
      decision?.source_frame != null ?
      "Source frame "+decision.source_frame+" · "+
      (Number.isFinite(decision.contact_uncertainty_px) ? "contact uncertainty ±"+decision.contact_uncertainty_px.toFixed(1)+" px · " : "")+
      (decision.status==="provisional" ? "Check adjacent frames before relying on this call." :
        decision.status==="reviewed" ? "Based on your saved contact point and pitch calibration." :
        decision.status==="location_only" ? "A confirmed no-ball line is needed for a decision." :
        "Check the automatic estimate against the source frames.") :
      "No fair or no-ball call is made without a confirmed delivery and usable first bounce.";
    const score=Number.isFinite(decision?.confidence_score) ?
      " · Geometry confidence "+decision.confidence_score.toFixed(1)+"% (clearance score, not model probability)." : "";
    const first=decision?.event_id && decision.status!=="excluded" && data?.events?.length>1 ?
      " Confirm this is the first real bounce of the delivery." : "";
    const raw=data?.automatic_decision;
    const automatic=decision?.status==="reviewed" && raw ?
      " Original detector estimate"+(raw.source_frame!=null ? " at frame "+raw.source_frame : "")+" · "+
      (raw.prediction?.outcome_label || raw.outcome_label)+(raw.prediction?.review_required ? " (provisional)" : "")+"." : "";
    el("clip-decision-detail").textContent=evidence+automatic+score+first;
  }
  function controls() {
    const ready = !!data && !!bounds && !loading && !processing;
    el("mark-contact-line").hidden=!event || event.status==="rejected" || pointEdited;
    el("mark-contact-line").disabled=!ready;
    el("review-bounce-prev").disabled=!ready || frame<=data.start_frame;
    el("review-bounce-next").disabled=!ready || frame>=data.end_frame;
    el("bounce-home").disabled=!ready || !event;
    el("bounce-confirm").disabled=!ready || !point || event?.status==="rejected";
    el("bounce-verdict-label").hidden=el("bounce-play-type").value!=="delivery" || event?.status==="rejected";
    el("bounce-reject").disabled=!ready || !event;
    el("bounce-reject").textContent=event?.status==="rejected" ? "Restore bounce candidate" : "Not a bounce / full toss";
    el("bounce-add").disabled=!data || loading || processing;
    el("bounce-update-video").disabled=!data || loading || processing || !data.events.length;
    el("bounce-event").disabled=loading || processing || !data?.events.length;
    el("bounce-zoom").disabled=loading || processing || !data;
    document.querySelectorAll("[data-bounce-nudge]").forEach(button=>{button.disabled=!ready || !point;});
  }
  async function response(path,options) {
    const r = await fetch(url(path),options);
    if (!r.ok) {const body=await r.json().catch(()=>({}));throw Error(body.detail || "Could not load bounce review.");}
    return r;
  }
  function paintPoint() {
    const marker=el("bounce-cross");
    el("bounce-point-coords").textContent=point ?
      "Source pixel: ("+Math.round(point[0])+", "+Math.round(point[1])+")" : "Select a contact point";
    marker.hidden=!pointEdited || !point || !bounds;
    if (marker.hidden) return;
    marker.style.left=((point[0]-bounds[0])/(bounds[2]-bounds[0])*100)+"%";
    marker.style.top=((point[1]-bounds[1])/(bounds[3]-bounds[1])*100)+"%";
  }
  function flightList(id,title,items) {
    const list=el(id);
    list.hidden=!items.length;
    list.replaceChildren();
    if (!items.length) return;
    const heading=document.createElement("strong");
    const outcomes = items.map(item=>item.outcome);
    const checks = items.filter(item=>item.prediction?.review_required).length;
    const tally = outcomes.some(Boolean) ? ["LEGAL","NO_BALL","REVIEW"].map((code,i)=>
      outcomes.filter(value=>value===code).length+" "+["fair","no-ball","review"][i]).join(" · ") : "";
    heading.textContent=title+" ("+items.length+")"+(tally ? " · "+tally : "")+(checks ? " · "+checks+" provisional estimates" : "");
    list.append(heading);
    for (const item of items) {
      const button=document.createElement("button"), verdict=document.createElement("b");
      button.type="button";
      button.dataset.call=item.outcome || "REVIEW";
      button.setAttribute("aria-current",String(!!item.id && item.id===event?.id));
      button.append("Frame "+item.frame+" · "+(item.frame/data.fps).toFixed(2)+" s");
      verdict.textContent=item.label;
      button.append(verdict);
      button.onclick=()=>guarded(async()=>{
        if (item.id) {
          el("bounce-event").value=item.id;
          el("bounce-zoom").value="2";
          el("bounce-event").dispatchEvent(new Event("change"));
          return;
        }
        ++decisionSequence;
        event=null;point=null;pointEdited=false;
        el("bounce-event").value="";el("bounce-zoom").value="full";
        el("bounce-play-type").value="unsure";el("bounce-verdict").value="";
        for (const other of document.querySelectorAll(".flight-list button"))
          other.setAttribute("aria-current",String(other===button));
        data.decision={outcome:"REVIEW",outcome_label:"NO BOUNCE CONFIRMED",
          reason:"The ball was still descending at frame "+item.frame+
          ". This marks its last sighting, which can also happen during fielding."};
        showDecision();showEvidence();
        await showFrame(item.frame);
        message("Last visible descent. Step forward to check for a bounce or bat contact.");
      });
      list.append(button);
    }
    const active=list.querySelector('[aria-current="true"]');
    if (active) {
      const top=active.offsetTop-heading.offsetHeight;
      const bottom=active.offsetTop+active.offsetHeight;
      if (top<list.scrollTop || bottom>list.scrollTop+list.clientHeight)
        list.scrollTop=Math.max(0,top-list.clientHeight/3);
    }
  }
  function menu(selected) {
    const gaps=data.missing_rebounds || [];
    const calls=data.delivery_calls || {};
    const names={fielding_return:"Possible return",possible_shot:"Possible shot",outside_play:"Outside play"};
    el("bounce-event").replaceChildren(...data.events.map((e,i)=>new Option((names[e.play_segment?.phase] || "Bounce "+(i+1))+" · frame "+e.frame+
      (e.status==="rejected" ? " · rejected" : e.status==="candidate" && e.likely_false ? " · check turn" :
        calls[e.id] ? " · "+calls[e.id] : ""),e.id)));
    if (selected) el("bounce-event").value=selected;
    event=data.events.find(e=>e.id===el("bounce-event").value) || null;
    flightList("delivery-calls","Predictions by delivery",data.events.filter(e=>calls[e.id])
      .map(e=>({id:e.id,frame:e.frame,label:calls[e.id],outcome:data.delivery_outcomes?.[e.id],
        prediction:data.delivery_predictions?.[e.id]})));
    flightList("missing-rebounds","Lost before contact",gaps.map(g=>({frame:g.last_frame,label:"Inspect last sighting"})));
    el("bounce-play-type").value=event?.play_type || "unsure";
    el("bounce-verdict").value=event?.verified_verdict || "";
    showEvidence();
  }
  function showEvidence() {
    const download=el("download-contact");
    download.hidden=!event || event.status==="rejected";
    if (!download.hidden) {
      download.href=url("/contact-frame?event_id="+encodeURIComponent(event.id));
      download.textContent="Download "+(event.status==="reviewed" ? "reviewed" : "estimated")+
        " contact frame "+event.frame+" · "+(event.frame/data.fps).toFixed(3)+" s · PNG";
    }
    el("bounce-kind").textContent=event?.status==="reviewed" ? "Reviewed" :
      event?.status==="rejected" ? "Rejected" : event ? "Candidate" : "No candidate";
    if (!event) el("bounce-evidence").textContent="No bounce was established from this track. Pause the video near contact, then add a bounce for review.";
    else if (event.status==="rejected") el("bounce-evidence").textContent="You marked this as a false bounce. It is excluded from delivery decisions; restore it if needed.";
    else if (event.status==="reviewed") el("bounce-evidence").textContent="Bounce frame and contact point selected by you.";
    else {
      const [first,last]=event.frame_interval;
      const location=event.pitch_position;
      const view={registered:"Pitch adjusted for camera motion. ",estimated:"Estimated pitch after camera motion. Verify the corners. ",
        moved:"Camera moved. Pitch overlay hidden. ",unverified:"Pitch alignment unverified. Overlay hidden. "}[event.alignment] || "";
      const ground=location && (location[1]<0 || location[1]>1) ? "Outside the calibrated pitch ends. Check camera alignment. " :
        location ? "Estimated contact "+Math.round(100*location[1])+"% from the bowler’s end · "+
        Math.round(100*location[0])+"% across the pitch. " : "";
      const edge=event.point_method==="visible-lower-edge" ? "Marker refined using the visible ball edge. " : "";
      const exposures=event.evidence_frames?.length ? event.evidence_frames.length+" measured positions. " : "";
      const anchors=event.detector_anchors?.length ?
        "Detector measurements at frames "+event.detector_anchors.join(", ")+". " : "";
      const support=event.gap_fit ? event.motion_samples.length+" positions recovered from local motion. " : "";
      const play=event.play_segment;
      const phase={fielding_return:"Possible fielding return. ",possible_shot:"Possible bat strike. ",
        delivery:"Incoming delivery. ",outside_play:"Outside play. "}[play?.phase] || "";
      const shot=play?.shot_frame>event.frame ? "Possible later shot at frame "+play.shot_frame+". " : "";
      const timing=event.sequence ? "Six-position motion check "+(event.sequence.score>=.9 ?
        "supports a rebound. " : "is inconclusive. ") : "";
      el("bounce-evidence").textContent=phase+shot+timing+view+ground+edge+exposures+anchors+support+(first!==last ? "Contact timing is uncertain across frames "+first+"–"+last+". " : "Estimated bounce at this sampled frame. ")+
        (Number.isFinite(event.fit_uncertainty_px) ? "Fit spread: "+event.fit_uncertainty_px.toFixed(1)+" source pixels. " : "")+
        (data.decision?.event_id===event.id && data.decision.contact_evidence ||
          event.note || "Review the adjacent source frames to check contact.");
    }
  }
  async function refreshDecision() {
    if (!event || !job || !data) return;
    const selected=event.id, playType=el("bounce-play-type").value, id=job.id;
    const token=++decisionSequence;
    const query=new URLSearchParams({selected_event_id:selected,play_type:playType});
    const r=await response("/bounces?"+query);
    const updated=await r.json();
    if (token!==decisionSequence || job?.id!==id || event?.id!==selected ||
        el("bounce-play-type").value!==playType) return;
    data.automatic_decision=updated.automatic_decision;
    data.decision={...updated.decision,preview:playType!==(event.play_type || "unsure")};
    showEvidence();
    showDecision();
  }
  async function showFrame(target,sync=true) {
    const token=++sequence;
    frame=Math.max(data.start_frame,Math.min(data.end_frame,target));
    loading=true;controls();message("Loading source frame "+frame+"…");
    const query=new URLSearchParams({frame:String(frame),zoom:el("bounce-zoom").value==="full" ? "2" : el("bounce-zoom").value});
    if (event) query.set("event_id",event.id);
    if (el("bounce-zoom").value==="full" || !event) query.set("full","true");
    try {
      const r=await response("/bounce-frame?"+query);
      const cropBounds=JSON.parse(r.headers.get("X-Crop-Bounds"));
      const nextUrl=URL.createObjectURL(await r.blob());
      if (token!==sequence) {URL.revokeObjectURL(nextUrl);return;}
      const previous=objectUrl;
      image.src=nextUrl;objectUrl=nextUrl;
      await image.decode();
      if (previous) URL.revokeObjectURL(previous);
      if (token!==sequence) return;
      bounds=cropBounds;image.hidden=false;el("bounce-image-empty").hidden=true;
      if (!point && event) point=[...event.point];
      paintPoint();
      const delta=event ? frame-event.frame : null;
      el("bounce-frame-label").textContent="Source frame "+frame+" · "+(frame/data.fps).toFixed(3)+" s"+
        (delta===0 ? " · bounce frame" : delta!==null ? " · "+(delta>0 ? "+" : "")+delta+(Math.abs(delta)===1 ? " frame" : " frames") : "");
      el("bounce-download").href=nextUrl;el("bounce-download").download="bounce_source_frame_"+frame+".jpg";el("bounce-download").hidden=false;
      if (sync) {video.pause();video.currentTime=(frame-data.start_frame+.5)/data.fps;}
      message("Exact source frame. The target marks a fixed ground location for comparison.");
    } catch (error) {if(token===sequence) message(error.message);}
    finally {if(token===sequence) {loading=false;controls();}}
  }
  function guarded(action) {if(!loading && !processing) action().catch(error=>{message(error.message);loading=false;controls();});}
  el("review-bounce-prev").onclick=()=>guarded(()=>showFrame(frame-1));
  el("review-bounce-next").onclick=()=>guarded(()=>showFrame(frame+1));
  el("bounce-home").onclick=()=>guarded(()=>showFrame(event.frame));
  el("mark-contact-line").onclick=()=>guarded(async()=>{
    if (event && !pointEdited) window.dispatchEvent(new CustomEvent("mark-contact-line",
      {detail:{job:job.id,frame:event.frame}}));
  });
  el("bounce-zoom").onchange=()=>guarded(()=>showFrame(frame,false));
  el("bounce-event").onchange=()=>guarded(async()=>{
    menu(el("bounce-event").value);point=null;pointEdited=false;
    data.decision={outcome:"REVIEW",outcome_label:"Checking delivery…",reason:"Loading the selected contact."};
    showDecision();
    await Promise.all([showFrame(event.frame),refreshDecision()]);
  });
  el("bounce-play-type").onchange=()=>{controls();guarded(refreshDecision);};
  image.onclick=click=>{
    if(loading || processing || !bounds) return;
    const rect=image.getBoundingClientRect();
    point=[Math.max(0,Math.min(data.width-1,bounds[0]+(click.clientX-rect.left)/rect.width*(bounds[2]-bounds[0]))),
      Math.max(0,Math.min(data.height-1,bounds[1]+(click.clientY-rect.top)/rect.height*(bounds[3]-bounds[1])))];
    pointEdited=true;paintPoint();showDecision();controls();message("Contact point selected. Save this bounce frame to recalculate the call.");
  };
  const offsets={left:[-1,0],right:[1,0],up:[0,-1],down:[0,1]};
  document.querySelectorAll("[data-bounce-nudge]").forEach(button=>{
    button.onclick=()=>{
      if(!point || loading || processing || !bounds) return;
      const [dx,dy]=offsets[button.dataset.bounceNudge];
      point=[Math.max(0,Math.min(data.width-1,Math.round(point[0])+dx)),
             Math.max(0,Math.min(data.height-1,Math.round(point[1])+dy))];
      pointEdited=true;paintPoint();showDecision();controls();
    };
  });
  el("bounce-add").onclick=()=>guarded(async()=>{
    const target=data.start_frame+Math.floor(video.currentTime*data.fps);
    event=null;point=null;pointEdited=false;el("bounce-event").value="";el("bounce-zoom").value="full";el("bounce-play-type").value="unsure";
    el("bounce-kind").textContent="Manual review";
    data.decision={outcome:"REVIEW",reason:"Select the first ground contact to check this delivery."};
    showDecision();
    el("bounce-verdict").value="";
    await showFrame(target);
    message("Click the ground contact point, step through nearby frames, then save the bounce.");
  });
  el("bounce-confirm").onclick=()=>guarded(async()=>{
    loading=true;controls();
    try {
      const r=await response("/bounces",{method:"POST",headers:{"Content-Type":"application/json"},
        body:JSON.stringify({event_id:event?.id || null,frame,point,play_type:el("bounce-play-type").value,
          verified_verdict:el("bounce-play-type").value==="delivery" ? el("bounce-verdict").value || null : null})});
      data=await r.json();menu(data.saved_id);point=[...event.point];pointEdited=false;showDecision();
      el("bounce-zoom").value="2";
      await showFrame(event.frame);
      message("Review saved. Continuous learning checks it when Studio is idle. Use Update video marker to redraw the recording.");
    } finally {loading=false;controls();}
  });
  el("bounce-reject").onclick=()=>guarded(async()=>{
    if (!event) return;
    loading=true;controls();
    try {
      const rejecting=event.status!=="rejected";
      const r=await response("/bounces",{method:"POST",headers:{"Content-Type":"application/json"},
        body:JSON.stringify({event_id:event.id,frame:event.frame,point:event.point,
          play_type:event.play_type || "unsure",rejected:rejecting,restore:!rejecting})});
      data=await r.json();pointEdited=false;menu(data.saved_id);point=[...event.point];showDecision();
      await showFrame(event.frame);
      message(rejecting ? "False bounce excluded from decisions. Select Update video marker to remove it from the saved playback." :
        "Bounce candidate restored. Review its source frames before using it for a delivery call.");
    } finally {loading=false;controls();}
  });
  el("bounce-update-video").onclick=()=>{if(!loading && !processing) el("redraw-trail").click();};
  window.addEventListener("ball-tracking-result",async ({detail})=>{
    processing=detail.processing;
    if(detail.job?.id===job?.id && detail.job?.reviewLine===job?.reviewLine) {controls();return;}
    ++sequence;++decisionSequence;job=detail.job;data=null;event=null;bounds=null;point=null;pointEdited=false;loading=false;
    image.hidden=true;el("bounce-cross").hidden=true;el("bounce-download").hidden=true;
    el("bounce-image-empty").hidden=false;el("bounce-image-empty").textContent="Finding bounce candidates…";
    const visible=!!job && job.status==="finished";
    el("bounce-review").hidden=!visible;el("tracking-review-layout").classList.toggle("with-review",visible);
    controls();
    if(!visible) return;
    // A previous clip's prediction must never appear while the new one loads.
    el("clip-decision").className="clip-decision review";
    el("clip-decision-label").textContent="Checking first bounce…";
    for(const name of ["clip-prediction","clip-decision-reason","clip-decision-detail","bounce-kind",
                       "bounce-evidence","bounce-event","bounce-frame-label","bounce-point-coords"])
      el(name).replaceChildren();
    el("delivery-calls").hidden=el("missing-rebounds").hidden=el("bounce-download").hidden=true;
    message("");
    const requestedJob=job;
    try {
      const r=await response("/bounces");const found=await r.json();
      if(job!==requestedJob) return;
      data=found;menu(data.decision?.event_id);showDecision();controls();
      if(event) {el("bounce-zoom").value="2";await showFrame(event.frame,false);}
      else {el("bounce-image-empty").textContent="Pause the video near a bounce and select Add bounce from video.";message(data.note);}
    } catch(error) {
      if(job===requestedJob) {
        el("clip-decision-label").textContent="Could not load first bounce";
        el("bounce-image-empty").textContent="No contact loaded.";
        message(error.message);
      }
    }
  });
})();
