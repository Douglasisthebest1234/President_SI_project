import { extractPoses, loadModel, waitForMetadata } from "./pose.js";
import { SKILLS, autoDetect } from "./skills.js";

const $ = (id) => document.getElementById(id);
const fileInput = $("file"), drop = $("drop"), goBtn = $("go"), skillSel = $("skill");
const video = $("video"), overlay = $("overlay"), octx = overlay.getContext("2d");

const EDGES = [[11,12],[11,13],[13,15],[12,14],[14,16],[11,23],[12,24],[23,24],[23,25],[25,27],[24,26],[26,28],[27,29],[29,31],[27,31],[28,30],[30,32],[28,32]];
let frames = [];
let result = null;
let currentUrl = null;

// ---------- file selection ----------
function setFile(file) {
  if (!file) return;
  if (currentUrl) URL.revokeObjectURL(currentUrl);
  currentUrl = URL.createObjectURL(file);
  video.src = currentUrl;
  video.load();
  frames = []; result = null;
  drop.classList.add("has-file");
  drop.querySelector("strong").textContent = file.name;
  drop.querySelector(".drop-sub").textContent = "Click to choose a different video";
  $("workCard").classList.remove("hidden");
  $("results").classList.add("hidden");
  $("playerControls").classList.add("hidden");
  $("progress").classList.add("hidden");
  octx.clearRect(0, 0, overlay.width, overlay.height);
  goBtn.disabled = false;
  waitForMetadata(video).then(() => {
    overlay.width = video.videoWidth; overlay.height = video.videoHeight;
    video.currentTime = Math.min(0.1, video.duration / 2);
  }).catch((e) => showError(e.message));
  loadModel(); // start downloading the model early
}
fileInput.addEventListener("change", () => setFile(fileInput.files[0]));
["dragenter", "dragover"].forEach((ev) => drop.addEventListener(ev, (e) => { e.preventDefault(); drop.classList.add("over"); }));
["dragleave", "drop"].forEach((ev) => drop.addEventListener(ev, (e) => { e.preventDefault(); drop.classList.remove("over"); }));
drop.addEventListener("drop", (e) => setFile(e.dataTransfer.files[0]));

// Fill the skill list, grouped.
for (const group of [...new Set(SKILLS.map((s) => s.group))]) {
  const og = document.createElement("optgroup");
  og.label = group;
  for (const s of SKILLS.filter((k) => k.group === group)) og.append(new Option(s.name, s.id));
  skillSel.append(og);
}

// Skill chips: a fun, clickable version of the skill list. They drive the hidden <select>.
const EMOJI = {
  "front-split": "🤸", straddle: "🦵", pike: "📐", "v-sit": "✌️", "l-sit": "🪑", handstand: "🙌",
  candlestick: "🕯️", bridge: "🌉", hollow: "🍌", arch: "🦸", plank: "🪵", arabesque: "🩰",
};
const chipBox = $("skillChips");
function addChip(id, label, cls = "") {
  const b = document.createElement("button");
  b.type = "button"; b.className = "chip-btn " + cls; b.dataset.id = id;
  b.setAttribute("role", "radio"); b.textContent = label;
  b.addEventListener("click", () => {
    skillSel.value = id;
    skillSel.dispatchEvent(new Event("change"));
  });
  chipBox.append(b);
}
addChip("auto", "✨ Auto-detect", "auto");
for (const s of SKILLS) addChip(s.id, `${EMOJI[s.id] || "⭐"} ${s.name}`);
const syncChips = () => chipBox.querySelectorAll(".chip-btn").forEach((b) => b.setAttribute("aria-checked", String(b.dataset.id === skillSel.value)));
syncChips();

skillSel.addEventListener("change", () => {
  syncChips();
  const s = SKILLS.find((k) => k.id === skillSel.value);
  $("tip").textContent = "Tip: " + (s ? s.tip : "film from the side, with the whole body in frame and the phone held still.");
  if (frames.length) runAnalysis(); // re-score with the new skill without re-processing the video
});

// ---------- drawing ----------
function drawPose(ctx, lm, W, H, { highlight = new Set(), lineW = 4, offX = 0, offY = 0, sx = 1 } = {}) {
  const P = lm.map((p) => [(p.x * W - offX) * sx, (p.y * H - offY) * sx]);
  ctx.lineCap = "round";
  for (const [a, b] of EDGES) {
    ctx.strokeStyle = "rgba(255,255,255,.9)";
    ctx.lineWidth = lineW + 2;
    ctx.beginPath(); ctx.moveTo(...P[a]); ctx.lineTo(...P[b]); ctx.stroke();
    ctx.strokeStyle = a % 2 ? "#22d3ee" : "#a78bfa"; // left = cyan, right = violet
    ctx.lineWidth = lineW;
    ctx.beginPath(); ctx.moveTo(...P[a]); ctx.lineTo(...P[b]); ctx.stroke();
  }
  for (let i = 11; i < 33; i++) {
    const hot = highlight.has(i);
    ctx.fillStyle = hot ? "#ef4444" : "#ffffff";
    ctx.strokeStyle = hot ? "#fff" : "#1b1d2a";
    ctx.lineWidth = 2;
    ctx.beginPath(); ctx.arc(P[i][0], P[i][1], hot ? lineW * 2.6 : lineW * 1.1, 0, Math.PI * 2); ctx.fill(); ctx.stroke();
  }
}

function drawOverlayAt(t) {
  octx.clearRect(0, 0, overlay.width, overlay.height);
  if (!$("showSkel").checked || !frames.length) return;
  let best = null, bd = Infinity;
  for (const f of frames) { const d = Math.abs(f.t - t); if (d < bd) { bd = d; best = f; } }
  if (best && bd < 0.25) drawPose(octx, best.lm, overlay.width, overlay.height, { lineW: Math.max(3, overlay.width / 200) });
}

// ---------- analysis ----------
goBtn.addEventListener("click", async () => {
  goBtn.disabled = true;
  $("results").classList.add("hidden");
  $("playerControls").classList.add("hidden");
  $("progress").classList.remove("hidden");
  $("status").textContent = "Loading the pose model (first time takes a few seconds)…";
  $("barFill").style.width = "0%";
  video.pause();
  try {
    await loadModel();
    $("status").textContent = "Tracking body position…";
    frames = await extractPoses(video, {
      fps: 10,
      onProgress: (p, f) => {
        $("barFill").style.width = `${Math.round(p * 100)}%`;
        $("status").textContent = `Tracking body position… ${Math.round(p * 100)}%`;
        octx.clearRect(0, 0, overlay.width, overlay.height);
        if (f) drawPose(octx, f.lm, overlay.width, overlay.height, { lineW: Math.max(3, overlay.width / 200) });
      },
    });
    if (frames.length < 5) throw new Error("Couldn't find a person in this video. Make sure the whole body is visible and well lit.");
    await runAnalysis();
  } catch (e) {
    console.error(e);
    showError(e.message || String(e));
  } finally {
    goBtn.disabled = false;
    $("progress").classList.add("hidden");
  }
});

async function runAnalysis() {
  let skill = SKILLS.find((s) => s.id === skillSel.value);
  let autoNote = "";
  if (!skill) {
    const d = autoDetect(frames);
    if (!d) return showNotFound("Couldn't recognise one of the positions in this video. Try choosing the skill from the list, and make sure the whole body is in frame.");
    skill = d.skill;
    autoNote = " (auto-detected)";
  }
  result = skill.analyze(frames);
  $("playerControls").classList.remove("hidden");
  if (!result.found) return showNotFound(`Couldn't find a clear ${skill.name.toLowerCase()} in this video. ${skill.tip}`);
  await renderResult(result, autoNote);
}

function showError(msg) { showNotFound(msg, "Something went wrong"); }
function showNotFound(msg, title = "No skill found") {
  const r = $("results");
  r.classList.remove("hidden");
  r.querySelector(".summary").classList.add("hidden");
  r.querySelector(".grid").classList.add("hidden");
  let nf = r.querySelector(".notfound");
  if (!nf) { nf = document.createElement("div"); nf.className = "card notfound"; r.prepend(nf); }
  nf.innerHTML = `<h2>${escapeHtml(title)}</h2><p class="muted">${escapeHtml(msg)}</p>`;
}
const escapeHtml = (s) => String(s).replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]));

async function renderResult(r, autoNote) {
  const box = $("results");
  box.classList.remove("hidden");
  box.querySelector(".notfound")?.remove();
  box.querySelector(".summary").classList.remove("hidden");
  box.querySelector(".grid").classList.remove("hidden");

  $("skillName").textContent = `${EMOJI[r.skill] || ""} ${r.skillName}${autoNote}`.trim();
  countUp($("scoreNum"), r.score);
  const arc = $("ringArc");
  arc.style.stroke = r.score >= 80 ? "var(--good)" : r.score >= 55 ? "var(--minor)" : "var(--major)";
  arc.style.strokeDashoffset = "327";
  requestAnimationFrame(() => requestAnimationFrame(() => (arc.style.strokeDashoffset = String(327 * (1 - r.score / 100)))));
  const medal = $("medal");
  const [mc, mt] = r.score >= 90 ? ["gold", "🥇 Gold form!"] : r.score >= 75 ? ["silver", "🥈 Silver form"] : r.score >= 55 ? ["bronze", "🥉 Bronze form"] : ["go", "💪 Keep going!"];
  medal.className = "medal " + mc; medal.textContent = mt;
  $("headline").textContent =
    r.faults.length === 0 ? "Clean! Nothing to fix 🎉" :
    r.faults.length === 1 ? "1 thing to fix" : `${r.faults.length} things to fix`;
  if (r.score >= 90) confetti();
  $("segInfo").textContent = `Analysed the hold from ${r.start.toFixed(1)}s to ${r.end.toFixed(1)}s.` + (r.frontLeg ? ` ${cap(r.frontLeg)} leg in front.` : "");
  $("metrics").innerHTML = r.metrics.map((m) => `<tr><td>${m.label}</td><td>${m.value}</td><td>${m.target ? "target " + m.target : ""}</td></tr>`).join("");

  const all = new Set(r.faults.flatMap((f) => f.joints));
  const ol = $("faults");
  ol.innerHTML = r.faults.length
    ? r.faults.map((f, i) => `<li class="${f.severity}" data-i="${i}"><div class="t"><span class="chip ${f.severity}">${SEV_LABEL[f.severity] || f.severity}</span>${escapeHtml(f.title)}</div><p>${escapeHtml(f.detail)}</p></li>`).join("")
    : `<li class="none">Nothing to correct. Great job!</li>`;
  ol.querySelectorAll("li[data-i]").forEach((li) => {
    li.style.cursor = "pointer";
    li.title = "Show on the picture";
    li.addEventListener("click", () => drawKey(r, new Set(r.faults[+li.dataset.i].joints)));
  });
  $("goods").innerHTML = r.goods.length ? r.goods.map((g) => `<li>${escapeHtml(g)}</li>`).join("") : `<li>Keep training!</li>`;
  $("notes").innerHTML = (r.notes || []).map((n) => `<li>${escapeHtml(n)}</li>`).join("");
  await drawKey(r, all);
  box.scrollIntoView({ behavior: "smooth", block: "start" });
}
const cap = (s) => s[0].toUpperCase() + s.slice(1);
const SEV_LABEL = { major: "Big fix", medium: "Fix", minor: "Small tweak" };
const reducedMotion = matchMedia("(prefers-reduced-motion: reduce)").matches;

function countUp(el, target) {
  if (reducedMotion) { el.textContent = target; return; }
  const t0 = performance.now(), dur = 900;
  const step = (now) => {
    const p = Math.min(1, (now - t0) / dur);
    el.textContent = Math.round(target * (1 - Math.pow(1 - p, 3)));
    if (p < 1) requestAnimationFrame(step);
  };
  requestAnimationFrame(step);
}

function confetti() {
  if (reducedMotion) return;
  const box = document.createElement("div");
  box.className = "confetti";
  const colors = ["#ff3d8b", "#ffc93c", "#22d3ee", "#b8f23a", "#7c3aed"];
  for (let i = 0; i < 90; i++) {
    const c = document.createElement("i");
    c.style.left = Math.random() * 100 + "vw";
    c.style.background = colors[i % colors.length];
    c.style.animationDuration = 1.6 + Math.random() * 1.6 + "s";
    c.style.animationDelay = Math.random() * 0.4 + "s";
    c.style.transform = `rotate(${Math.random() * 360}deg)`;
    box.append(c);
  }
  document.body.append(box);
  setTimeout(() => box.remove(), 3800);
}

async function drawKey(r, highlight) {
  const f = r.keyFrame;
  await new Promise((res) => {
    if (Math.abs(video.currentTime - f.t) < 0.001) return res();
    video.addEventListener("seeked", res, { once: true });
    video.currentTime = f.t;
  });
  const W = video.videoWidth, H = video.videoHeight;
  const xs = f.lm.map((p) => p.x * W), ys = f.lm.map((p) => p.y * H);
  let x0 = Math.min(...xs), x1 = Math.max(...xs), y0 = Math.min(...ys), y1 = Math.max(...ys);
  const pad = Math.max(x1 - x0, y1 - y0) * 0.25;
  x0 = Math.max(0, x0 - pad); y0 = Math.max(0, y0 - pad); x1 = Math.min(W, x1 + pad); y1 = Math.min(H, y1 + pad);
  const cw = x1 - x0, ch = y1 - y0;
  const kc = $("keyCanvas"), kctx = kc.getContext("2d");
  const sx = Math.min(900 / cw, 2);
  kc.width = Math.round(cw * sx); kc.height = Math.round(ch * sx);
  kctx.drawImage(video, x0, y0, cw, ch, 0, 0, kc.width, kc.height);
  drawPose(kctx, f.lm, W, H, { highlight, lineW: Math.max(3, kc.width / 180), offX: x0, offY: y0, sx });
  drawOverlayAt(video.currentTime);
}

// ---------- playback with skeleton ----------
$("playBtn").addEventListener("click", () => {
  if (video.paused) { video.play(); } else { video.pause(); }
});
video.addEventListener("play", () => {
  $("playBtn").textContent = "❚❚ Pause";
  const loop = () => { if (video.paused || video.ended) return; drawOverlayAt(video.currentTime); requestAnimationFrame(loop); };
  requestAnimationFrame(loop);
});
video.addEventListener("pause", () => ($("playBtn").textContent = "▶ Play with skeleton"));
video.addEventListener("seeked", () => { if (frames.length && result) drawOverlayAt(video.currentTime); });
$("showSkel").addEventListener("change", () => drawOverlayAt(video.currentTime));
