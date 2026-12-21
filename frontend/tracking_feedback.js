/* Human reviews queue feedback. Training runs in an isolated worker. */
(() => {
  "use strict";
  const el = id => document.getElementById(id);
  const panel = el("tracking-feedback");
  let job = null;
  let pending = false;
  let sequence = 0;

  function show(record) {
    el("tracking-feedback-note").value = record.note || "";
    const gaps = el("tracking-gaps");
    gaps.replaceChildren();
    gaps.hidden = !record.gaps?.length;
    if (!gaps.hidden) {
      gaps.append("Frames to check");
      for (const gap of record.gaps) {
        const link = document.createElement("a");
        link.className = "studio-link";
        link.textContent = (gap.reason || "Tracking gap")+" · Frame "+gap.frame;
        link.href = "/app/annotate.html?" + new URLSearchParams({video_id:job.video_id,
          start:String(job.start_s), end:String(job.end_s), frame:String(gap.frame)});
        gaps.append(link);
      }
    }
    for (const [id, rating] of [["tracking-good", "good"], ["tracking-bad", "needs_correction"]]) {
      el(id).setAttribute("aria-pressed", String(record.rating === rating));
    }
    el("tracking-feedback-message").textContent = record.rating === "good"
      ? "Saved. Confirm the bounce separately. This rating creates no training boxes."
      : record.rating === "needs_correction"
        ? "Saved. Check the suggested frames or open the current frame to correct a miss."
        : "Check the full clip before choosing a rating.";
  }

  async function save(rating) {
    if (!job || pending) return;
    pending = true;
    el("tracking-good").disabled = el("tracking-bad").disabled = true;
    const id = job.id;
    try {
      const response = await fetch(`/api/umpire/tracking/${id}/feedback`, {
        method: "POST", headers: {"Content-Type": "application/json"},
        body: JSON.stringify({rating, note: el("tracking-feedback-note").value}),
      });
      const record = await response.json();
      if (!response.ok) throw Error(typeof record.detail === "string" ? record.detail : "Could not save tracking review.");
      if (job?.id === id) show(record);
    } catch (error) {
      if (job?.id === id) el("tracking-feedback-message").textContent = error.message;
    } finally {
      pending = false;
      el("tracking-good").disabled = el("tracking-bad").disabled = false;
    }
  }

  async function learningStatus() {
    try {
      const response = await fetch("/api/umpire/learning", {cache:"no-store"});
      if (!response.ok) throw Error();
      const data = await response.json(), n = data.counts || {};
      const stages = {held:"Current model retained", queued:"Queued for idle time", training:"Training candidate",
        fitting:"Learning from reviews", checking_detector:"Checking detector", validating:"Comparing models",
        promoted:"Update activated", unavailable:"Local models unavailable", failed:"Training interrupted"};
      el("learning-stage").textContent = stages[data.stage] || "Waiting for reviews";
      el("learning-counts").textContent = "Active version " + data.active.slice(0, 10) + " · Training " +
        (n.train_confirmed || 0) + " confirmed, " + (n.train_rejected || 0) + " rejected, " +
        (n.train_ball || 0) + " verified boxes, " + (n.train_empty || 0) + " empty frames. Validation " +
        (n.val_confirmed || 0) + " confirmed, " + (n.val_rejected || 0) + " rejected, " +
        (n.val_ball || 0) + " boxes, " + (n.val_empty || 0) + " empty frames.";
      el("learning-detail").textContent = data.stage === "held" ? data.reasons.join(". ") + "." :
        data.stage === "failed" ? "Previous version retained. Check results/continuous_learning/worker.log." : "";
    } catch { el("learning-stage").textContent = "Status unavailable"; }
  }
  learningStatus();
  setInterval(() => { if (!document.hidden) learningStatus(); }, 8000);
  el("tracking-good").onclick = () => save("good");
  el("tracking-bad").onclick = () => save("needs_correction");
  el("tracking-label-frames").onclick = () => {
    if (!job) return;
    const seconds = job.start_s + el("tracking-video").currentTime;
    el("tracking-label-frames").href = "/app/annotate.html?" + new URLSearchParams({
      video_id: job.video_id, start: String(job.start_s), end: String(job.end_s),
      time: seconds.toFixed(3),
    });
  };
  window.addEventListener("ball-tracking-result", async ({detail}) => {
    const next = detail.job?.status === "finished" ? detail.job : null;
    if (next?.id === job?.id) return;
    job = next;
    panel.hidden = !job;
    const token = ++sequence;
    if (!job) return;
    el("tracking-label-frames").href = "/app/annotate.html?" + new URLSearchParams({
      video_id: job.video_id, start: String(job.start_s), end: String(job.end_s),
    });
    show({});
    try {
      const response = await fetch(`/api/umpire/tracking/${job.id}/feedback`);
      const record = await response.json();
      if (!response.ok) throw Error("Could not load tracking review.");
      if (token === sequence) show(record);
    } catch (error) {
      if (token === sequence) el("tracking-feedback-message").textContent = error.message;
    }
  });
})();
