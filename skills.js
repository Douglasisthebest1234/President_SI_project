// Present AI — skill rules.
// Each frame is { t, lm (33 image landmarks, 0..1), wl (33 world landmarks, metres), aspect }.
// Every skill has detectScore(frames) -> {conf} | null and analyze(frames) -> result.

export const L = {
  nose: 0, lEar: 7, rEar: 8, lSh: 11, rSh: 12, lEl: 13, rEl: 14, lWr: 15, rWr: 16,
  lHip: 23, rHip: 24, lKn: 25, rKn: 26, lAn: 27, rAn: 28, lHeel: 29, rHeel: 30, lToe: 31, rToe: 32,
};
const SH = [L.lSh, L.rSh], HP = [L.lHip, L.rHip], KN = [L.lKn, L.rKn], AN = [L.lAn, L.rAn];
const WR = [L.lWr, L.rWr], EL = [L.lEl, L.rEl], EAR = [L.lEar, L.rEar];
const LEFT = { hip: L.lHip, kn: L.lKn, an: L.lAn, toe: L.lToe, sh: L.lSh, el: L.lEl, wr: L.lWr };
const RIGHT = { hip: L.rHip, kn: L.rKn, an: L.rAn, toe: L.rToe, sh: L.rSh, el: L.rEl, wr: L.rWr };

// ---------- vector helpers ----------
const sub = (a, b) => ({ x: a.x - b.x, y: a.y - b.y, z: (a.z || 0) - (b.z || 0) });
const add = (a, b) => ({ x: a.x + b.x, y: a.y + b.y, z: (a.z || 0) + (b.z || 0) });
const mul = (a, k) => ({ x: a.x * k, y: a.y * k, z: (a.z || 0) * k });
const dot = (a, b) => a.x * b.x + a.y * b.y + (a.z || 0) * (b.z || 0);
const len = (a) => Math.sqrt(dot(a, a));
const mid = (a, b) => mul(add(a, b), 0.5);
const deg = (r) => (r * 180) / Math.PI;
const angleBetween = (u, v) => {
  const d = dot(u, v) / (len(u) * len(v) || 1);
  return deg(Math.acos(Math.max(-1, Math.min(1, d))));
};
const joint = (a, b, c) => angleBetween(sub(a, b), sub(c, b)); // angle at b
const img = (f, i) => ({ x: f.lm[i].x * f.aspect, y: f.lm[i].y, z: 0 }); // aspect-corrected image point
const vis = (f, i) => f.lm[i].visibility ?? 1;
const median = (arr) => {
  const a = arr.filter((v) => v != null && !Number.isNaN(v)).sort((x, y) => x - y);
  if (!a.length) return null;
  const m = Math.floor(a.length / 2);
  return a.length % 2 ? a[m] : (a[m - 1] + a[m]) / 2;
};
const round = (v) => Math.round(v);
const clamp = (v, a, b) => Math.max(a, Math.min(b, v));

// A point by index, or the midpoint of two indices; world (3D, metres) or image (2D).
const pt = (f, s, world) => {
  const get = (i) => (world ? f.wl[i] : img(f, i));
  return Array.isArray(s) ? mid(get(s[0]), get(s[1])) : get(s);
};

// Image units per metre: the least foreshortened body segments show their true length in the image.
function imgScale(f) {
  if (f._scale) return f._scale;
  const segs = [[SH, HP], [L.lHip, L.lKn], [L.rHip, L.rKn], [L.lKn, L.lAn], [L.rKn, L.rAn], [L.lSh, L.lEl], [L.rSh, L.rEl]];
  const r = segs.map(([a, b]) => len(sub(pt(f, a), pt(f, b))) / (len(sub(pt(f, a, 1), pt(f, b, 1))) || 1)).sort((x, y) => y - x);
  f._scale = r[1]; // second largest: robust to one bad landmark
  return f._scale;
}

// Joint angle at b. A straight limb always looks straight in a photo, but MediaPipe's 3D depth guess is
// noisy, so trust the 2D angle when the limb lies flat to the camera, and the 3D angle when it points
// toward / away from the camera (foreshortened in the picture).
function jointBlend(f, a, b, c, lo = 0.45, span = 0.3) {
  const a3 = joint(pt(f, a, 1), pt(f, b, 1), pt(f, c, 1));
  const a2 = joint(pt(f, a), pt(f, b), pt(f, c));
  const l2 = len(sub(pt(f, a), pt(f, b))) + len(sub(pt(f, c), pt(f, b)));
  const l3 = len(sub(pt(f, a, 1), pt(f, b, 1))) + len(sub(pt(f, c, 1), pt(f, b, 1)));
  const r = l2 / ((l3 * imgScale(f)) || 1);
  const w = clamp((r - lo) / span, 0, 1);
  return w * a2 + (1 - w) * a3;
}

// Body length (shoulders to ankles) in image units, from true 3D lengths: not fooled by folding.
function bodyLen(f) {
  if (f._B) return f._B;
  const w = (a, b) => len(sub(pt(f, a, 1), pt(f, b, 1)));
  const leg = (w(L.lHip, L.lKn) + w(L.lKn, L.lAn) + w(L.rHip, L.rKn) + w(L.rKn, L.rAn)) / 2;
  f._B = (w(SH, HP) + leg) * imgScale(f) || 0.3;
  return f._B;
}
// Height of a point above the lowest body point, in body lengths.
function hgt(f, s) {
  if (f._floor == null) { let m = 0; for (let i = 11; i < 33; i++) m = Math.max(m, f.lm[i].y); f._floor = m; }
  return (f._floor - pt(f, s).y) / bodyLen(f);
}
// Direction of a→b in the picture, in degrees from straight up (0 = up, 90 = sideways, 180 = down).
const tilt = (f, a, b) => angleBetween(sub(pt(f, b), pt(f, a)), { x: 0, y: -1, z: 0 });
// Elevation of a→b above horizontal in degrees (+ up, − down).
const elev = (f, a, b) => 90 - tilt(f, a, b);
// Leg spread angle between the two legs, measured at the hips.
const spread = (f) => jointBlend(f, L.lAn, HP, L.rAn);
// Stricter version: two legs angled toward the camera look wider in the picture than they are,
// so only trust the picture when both legs are nearly flat to the camera.
const spreadStrict = (f) => jointBlend(f, L.lAn, HP, L.rAn, 0.75, 0.2);
const knee = (f, S) => jointBlend(f, S.hip, S.kn, S.an);
const kneeMin = (f) => Math.min(knee(f, LEFT), knee(f, RIGHT));
const elbowMin = (f) => Math.min(jointBlend(f, L.lSh, L.lEl, L.lWr), jointBlend(f, L.rSh, L.rEl, L.rWr));
const hipLine = (f) => jointBlend(f, SH, HP, AN);   // 180 = straight body
const hipFlex = (f) => jointBlend(f, SH, HP, KN);   // small = folded (pike)
const shoulderOpen = (f) => jointBlend(f, HP, SH, WR); // 180 = arms overhead in line with body
const legGap = (f) => len(sub(f.wl[L.lAn], f.wl[L.rAn])) / (len(sub(f.wl[L.lHip], f.wl[L.rHip])) || 0.2);
const toe = (f, S) => jointBlend(f, S.kn, S.an, S.toe); // ~180 pointed, ~90 flexed
// Angle between the line joining the feet and the shoulder line: ~90 front split, ~0 straddle.
// (Uses shoulders, not hips: MediaPipe often reads the hips as twisted in a split; on the labelled clips
// every front split measured 57–89° by shoulders.)
function legsVsShoulders(f) {
  const a = angleBetween(sub(f.wl[L.lSh], f.wl[L.rSh]), sub(f.wl[L.lAn], f.wl[L.rAn]));
  return Math.min(a, 180 - a);
}
// +1 face up, -1 face down (only meaningful when lying horizontally)
function faceUp(f) {
  const d = (pt(f, EAR).y - pt(f, L.nose).y) / bodyLen(f);
  return d > 0.015 ? 1 : d < -0.015 ? -1 : 0;
}

// ---------- hold finding ----------
// Best window of `win` seconds where most frames match okFn, ranked by median score(frame).
function bestWindow(frames, scoreFn, okFn, win = 0.6) {
  let best = null;
  for (let i = 0; i < frames.length; i++) {
    const t0 = frames[i].t, w = [];
    for (let j = i; j < frames.length && frames[j].t <= t0 + win; j++) w.push(frames[j]);
    if (w.length < 3) continue;
    const ok = w.filter(okFn);
    if (ok.length < w.length * 0.6) continue;
    const s = median(ok.map(scoreFn));
    if (best == null || s > best.score) best = { start: i, end: i + w.length - 1, score: s };
  }
  return best;
}
// Grow a window while frames still match (allowing short dropouts) to get the whole hold.
function expandHold(frames, seg, okFn) {
  let { start, end } = seg, miss = 0;
  while (end + 1 < frames.length) { if (okFn(frames[end + 1])) { end++; miss = 0; } else if (++miss <= 2) end++; else break; }
  while (end > seg.end && !okFn(frames[end])) end--;
  miss = 0;
  while (start - 1 >= 0) { if (okFn(frames[start - 1])) { start--; miss = 0; } else if (++miss <= 2) start--; else break; }
  while (start < seg.start && !okFn(frames[start])) start++;
  return { ...seg, start, end };
}
function representative(frames, seg, metricFn) {
  const slice = frames.slice(seg.start, seg.end + 1);
  const m = median(slice.map(metricFn));
  let best = slice[0], bd = Infinity;
  for (const f of slice) { const d = Math.abs(metricFn(f) - m); if (d < bd) { bd = d; best = f; } }
  return best;
}

const SEV = { minor: 5, medium: 12, major: 20 };

// ---------- shared checks ----------
// Report a "should be straight" joint.  joints: indices to highlight.
function straightCheck(out, value, { what, joints, fix, minor = 165, major = 150, good }) {
  if (value == null) return;
  if (value < major) out.faults.push({ severity: "major", title: `Bent ${what}`, detail: `${cap(what)} about ${round(value)}°. ${fix}`, joints });
  else if (value < minor) out.faults.push({ severity: "minor", title: `${cap(what)} slightly bent`, detail: `${cap(what)} about ${round(value)}°. ${fix}`, joints });
  else if (good) out.goods.push(good);
}
function togetherCheck(out, gap, joints = [L.lAn, L.rAn]) {
  if (gap > 1.6) out.faults.push({ severity: "medium", title: "Legs apart", detail: "Squeeze the legs together all the way to the toes.", joints });
  else out.goods.push("Legs together.");
}
// Toe point: knee–ankle–toe angle. On the coach-labelled split clips flexed feet measured 96–114°,
// pointed feet 122–167°.
function toesCheck(out, hold, sides, { limit = 118, severity = "minor", title = "Toes not pointed" } = {}) {
  const vals = [];
  for (const S of sides) {
    const v = median(hold.map((f) => (vis(f, S.toe) > 0.5 ? toe(f, S) : null)));
    if (v != null) vals.push([v, S]);
  }
  if (!vals.length) return;
  const [worst, S] = vals.sort((a, b) => a[0] - b[0])[0];
  if (worst < limit) out.faults.push({ severity, title, detail: "The foot looks flexed. Point through the toes so the foot continues the line of the leg.", joints: [S.toe] });
  else out.goods.push("Pointed toes.");
}
function holdCheck(out, sec, target = 3) {
  if (sec < target * 0.5) out.faults.push({ severity: "minor", title: "Short hold", detail: `Held about ${sec.toFixed(1)} s. Aim for ${target}+ seconds.`, joints: [] });
}
const cap = (s) => s[0].toUpperCase() + s.slice(1);

// Generic skill builder: shape(f) says whether a frame looks like the position, quality(f) ranks frames,
// check(hold, ctx) produces metrics, faults and goods.
function skill(def) {
  const find = (frames) => {
    const seg0 = bestWindow(frames, def.quality, def.shape, def.win || 0.6);
    if (!seg0) return null;
    return expandHold(frames, seg0, def.holdOk ? def.holdOk(seg0) : def.shape);
  };
  return {
    id: def.id, name: def.name, tip: def.tip, group: def.group,
    detectScore(frames) {
      if (!frames.length) return null;
      const seg = find(frames);
      if (!seg) return null;
      const n = frames.filter(def.shape).length;
      return { conf: (n / frames.length) * (def.weight || 1), seg };
    },
    analyze(frames) {
      const seg = find(frames);
      if (!seg) return { skill: def.id, skillName: def.name, found: false };
      const hold = frames.slice(seg.start, seg.end + 1);
      const sec = frames[seg.end].t - frames[seg.start].t;
      const out = { faults: [], goods: [], metrics: [], extra: {} };
      def.check(hold, sec, out, frames, seg);
      const keyFrame = representative(frames, seg, def.keyMetric || def.quality);
      out.metrics.push({ label: "Hold time", value: `${sec.toFixed(1)} s`, target: def.holdTarget ? `${def.holdTarget} s+` : "" });
      const score = Math.max(0, 100 - out.faults.reduce((s, f) => s + SEV[f.severity], 0));
      return {
        skill: def.id, skillName: def.name, found: true,
        start: frames[seg.start].t, end: frames[seg.end].t, keyFrame,
        metrics: out.metrics, faults: out.faults.sort((a, b) => SEV[b.severity] - SEV[a.severity]),
        goods: out.goods, notes: out.notes || [], score, ...out.extra,
      };
    },
  };
}
const M = (hold, fn) => median(hold.map(fn));

// ======================================================================
// SPLITS & SITTING
// ======================================================================
// Hips near the floor (body lengths). Front splits get more room: the front foot nearest the camera sits
// lower in the picture, which makes the hips look higher (labelled right-side splits read up to 0.38).
const hipsLow = (f, lim = 0.3) => hgt(f, HP) < lim;
const splitHipsLow = (f) => hipsLow(f, 0.42);

export const frontSplit = skill({
  id: "front-split", name: "Front split", group: "Splits & sits",
  tip: "Film from the side, about 3–4 m away, with the whole body in frame.",
  shape: (f) => splitHipsLow(f) && spread(f) > 95 && legsVsShoulders(f) > 45,
  quality: spread,
  win: 0.8,
  holdOk: (seg) => (f) => splitHipsLow(f) && spread(f) > seg.score - 20 && legsVsShoulders(f) > 40,
  check(hold, sec, out) {
    // The torso faces the front leg.
    const votes = hold.reduce((s, f) => {
      const w = f.wl, hip = pt(f, HP, 1), fc = sub(w[L.nose], pt(f, SH, 1));
      return s + (dot(sub(w[L.lAn], hip), fc) > dot(sub(w[L.rAn], hip), fc) ? 1 : -1);
    }, 0);
    const leftFront = votes >= 0;
    const F = leftFront ? LEFT : RIGHT, B = leftFront ? RIGHT : LEFT;
    out.extra.frontLeg = leftFront ? "left" : "right";

    // Thresholds below were calibrated on 30 coach-labelled clips (good / knee bent / flexed foot / lean),
    // filmed from the front-side. The camera under-reads a flat split, so "good" splits measured 144–161°.
    const m = {
      split: M(hold, spread),
      frontKnee: M(hold, (f) => knee(f, F)),
      backKnee: M(hold, (f) => knee(f, B)),
      // back foot lifting behind = back knee bending (seen when the back leg is side-on to the camera)
      backFootUp: M(hold, (f) => hgt(f, B.an) - hgt(f, B.kn)),
      backFootVsFront: M(hold, (f) => hgt(f, B.an) - hgt(f, F.an)),
      // head below shoulder level or torso folded toward the camera = leaning forward
      headVsShoulders: M(hold, (f) => (pt(f, SH).y - pt(f, L.nose).y) / bodyLen(f)),
      torsoShown: M(hold, (f) => len(sub(pt(f, SH), pt(f, HP))) / ((len(sub(pt(f, SH, 1), pt(f, HP, 1))) * imgScale(f)) || 1)),
      // face tipped up (nose above the ears) = leaning back
      noseUp: M(hold, (f) => (pt(f, EAR).y - pt(f, L.nose).y) / bodyLen(f)),
      hands: hold.filter((f) => Math.max(f.lm[L.lWr].y, f.lm[L.rWr].y) > pt(f, HP).y - bodyLen(f) * 0.08).length / hold.length,
      // How high the hips sit above the line from the front ankle to the back knee (the legs' line on the
      // floor), in body lengths. In a split that's all the way down the hips rest on that line.
      // Labelled clips: all the way down ≤ 0.06; not all the way down 0.11–0.29.
      hipUp: M(hold, (f) => {
        const a = pt(f, F.an), b = pt(f, B.kn), p = pt(f, HP);
        const t = ((p.x - a.x) * (b.x - a.x) + (p.y - a.y) * (b.y - a.y)) / ((b.x - a.x) ** 2 + (b.y - a.y) ** 2 || 1e-9);
        return (a.y + t * (b.y - a.y) - p.y) / bodyLen(f);
      }),
    };
    m.leanFwd = m.headVsShoulders < 0 || m.torsoShown < 0.72;
    m.leanBack = !m.leanFwd && m.noseUp > 0.03;
    m.backBent = m.backKnee < 118 || (m.backFootUp > 0.045 && m.backFootVsFront > 0.17);

    if (m.hipUp > 0.2 || m.split < 125) out.faults.push({ severity: "major", title: "Split is not down yet", detail: "Hips are well up off the floor. Keep working lunges, half splits and split slides, and only go as low as you can with straight legs.", joints: HP });
    else if (m.hipUp > 0.085 || m.split < 138) out.faults.push({ severity: "medium", title: "Not all the way down", detail: "Hips are sitting up off the floor instead of resting on it. Keep stretching this side and let the hips sink straight down, square to the front leg.", joints: HP });
    else out.goods.push("All the way down: hips on the floor.");

    straightCheck(out, m.frontKnee, { what: "front knee", joints: [F.kn], fix: "Lock the knee and pull the kneecap up.", minor: 158, major: 145, good: "Front leg straight." });
    if (m.backBent) out.faults.push({ severity: "major", title: "Back knee bent", detail: "The back knee is bending and the back foot is lifting. Reach the back leg long behind you with the knee straight and the top of the foot on the floor.", joints: [B.kn, B.an] });
    else out.goods.push("Back leg straight.");
    if (m.leanFwd) out.faults.push({ severity: "medium", title: "Leaning forward", detail: "The chest is dropping toward the front leg. Lift the chest and sit tall with shoulders over hips.", joints: [...SH, L.nose] });
    else if (m.leanBack) out.faults.push({ severity: "medium", title: "Leaning back", detail: "The upper body and head are tipping back. Sit upright with the shoulders over the hips and eyes forward.", joints: [...SH, L.nose] });
    else out.goods.push("Chest up, sitting tall.");
    if (m.hands > 0.5) (out.notes ||= []).push("Hands are on the floor. That's fine while sliding down; once you're comfortable, try holding with arms up.");
    toesCheck(out, hold, [F], { severity: "medium", title: "Front foot flexed" });

    out.metrics.push(
      { label: "Hip height off the floor", value: `${Math.max(0, round(m.hipUp * 100))}% of body`, target: "≤8%" },
      { label: "Split angle (on camera)", value: `${round(m.split)}°`, target: "≥138°" },
      { label: "Front knee", value: `${round(m.frontKnee)}°`, target: "≥158°" },
      { label: "Front foot", value: `${round(M(hold, (f) => toe(f, F)))}°`, target: "≥118° pointed" },
    );
  },
});

export const straddleSplit = skill({
  id: "straddle", name: "Straddle / middle split", group: "Splits & sits",
  tip: "Film from the front so both legs are visible.",
  shape: (f) => hipsLow(f) && spread(f) > 70 && legsVsShoulders(f) < 35 && hgt(f, AN) < 0.15,
  quality: spreadStrict,
  check(hold, sec, out) {
    const m = { spread: M(hold, spreadStrict), knee: M(hold, kneeMin), lean: M(hold, (f) => tilt(f, HP, SH)) };
    if (m.spread < 110) out.faults.push({ severity: "major", title: "Straddle is narrow", detail: `Legs open to about ${round(m.spread)}° (target 180°). Work pancake and frog stretches to widen it.`, joints: HP });
    else if (m.spread < 145) out.faults.push({ severity: "medium", title: "Straddle could be wider", detail: `Legs open to about ${round(m.spread)}°. Slide the heels further apart.`, joints: HP });
    else if (m.spread < 165) out.faults.push({ severity: "minor", title: "Almost a full middle split", detail: `About ${round(m.spread)}°. Keep pressing the hips forward.`, joints: HP });
    else out.goods.push(`Wide straddle: about ${round(m.spread)}°.`);
    straightCheck(out, m.knee, { what: "knees", joints: KN, fix: "Push the backs of the knees down so the legs are straight.", good: "Legs straight." });
    if (m.lean > 35) out.faults.push({ severity: "minor", title: "Chest dropping", detail: `Torso about ${round(m.lean)}° from upright. Sit tall (unless you're folding forward into a pancake on purpose).`, joints: SH });
    else out.goods.push("Sitting tall.");
    toesCheck(out, hold, [LEFT, RIGHT]);
    out.metrics.push({ label: "Leg spread", value: `${round(m.spread)}°`, target: "180°" }, { label: "Knees", value: `${round(m.knee)}°`, target: "≥165°" });
  },
});

export const pike = skill({
  id: "pike", name: "Pike sit & fold", group: "Splits & sits",
  tip: "Film from the side.",
  shape: (f) => hipsLow(f) && hgt(f, AN) < 0.12 && hgt(f, KN) < 0.25 && spread(f) < 40 && hipFlex(f) < 125 && tilt(f, HP, SH) < 100,
  quality: (f) => 180 - hipFlex(f),
  check(hold, sec, out) {
    const m = { fold: M(hold, hipFlex), knee: M(hold, kneeMin), gap: M(hold, legGap) };
    straightCheck(out, m.knee, { what: "knees", joints: KN, fix: "Press the backs of the knees into the floor.", good: "Legs straight." });
    togetherCheck(out, m.gap);
    if (m.fold > 100) (out.notes ||= []).push("Sitting tall in a pike. If you're stretching, fold forward from the hips with chest toward the knees.");
    else if (m.fold > 75) out.faults.push({ severity: "medium", title: "Fold deeper", detail: `Hip angle about ${round(m.fold)}°. Hinge from the hips (not the upper back) and reach the chest toward the knees.`, joints: HP });
    else if (m.fold > 45) out.faults.push({ severity: "minor", title: "Fold a little deeper", detail: `Hip angle about ${round(m.fold)}°. Aim for chest on the thighs.`, joints: HP });
    else out.goods.push("Deep fold.");
    toesCheck(out, hold, [LEFT, RIGHT]);
    out.metrics.push({ label: "Hip angle", value: `${round(m.fold)}°`, target: "≤45° folded" }, { label: "Knees", value: `${round(m.knee)}°`, target: "≥165°" });
  },
});

export const vSit = skill({
  id: "v-sit", name: "V-sit", group: "Splits & sits",
  tip: "Film from the side.",
  shape: (f) => hgt(f, HP) < 0.12 && hgt(f, AN) > 0.25 && hgt(f, SH) > 0.25 && hipFlex(f) > 25 && hipFlex(f) < 130 && hgt(f, WR) > 0.05 ,
  quality: (f) => elev(f, HP, AN),
  holdTarget: 3,
  check(hold, sec, out) {
    const m = { v: M(hold, hipFlex), legs: M(hold, (f) => elev(f, HP, AN)), knee: M(hold, kneeMin), gap: M(hold, legGap) };
    straightCheck(out, m.knee, { what: "knees", joints: KN, fix: "Lock the legs straight.", good: "Legs straight." });
    togetherCheck(out, m.gap);
    if (m.legs < 35) out.faults.push({ severity: "medium", title: "Legs too low", detail: `Legs are about ${round(m.legs)}° above the floor. Lift them higher, toward 60°.`, joints: AN });
    else out.goods.push(`Legs lifted to about ${round(m.legs)}°.`);
    if (m.v > 110) out.faults.push({ severity: "medium", title: "V is too open", detail: `Hip angle about ${round(m.v)}°. Bring chest and legs closer together (aim for 45–90°).`, joints: HP });
    toesCheck(out, hold, [LEFT, RIGHT]);
    holdCheck(out, sec, 3);
    out.metrics.push({ label: "V angle", value: `${round(m.v)}°`, target: "45–90°" }, { label: "Leg height", value: `${round(m.legs)}°`, target: "≥45°" });
  },
});

export const lSit = skill({
  id: "l-sit", name: "L-sit", group: "Splits & sits",
  tip: "Film from the side.",
  shape: (f) => hgt(f, WR) < 0.06 && hgt(f, HP) > 0.03 && hgt(f, SH) > hgt(f, HP) + 0.15 && tilt(f, HP, SH) < 45 && Math.abs(elev(f, HP, AN)) < 40,
  quality: (f) => -Math.abs(elev(f, HP, AN)),
  holdTarget: 3,
  check(hold, sec, out) {
    const m = { legs: M(hold, (f) => elev(f, HP, AN)), knee: M(hold, kneeMin), elbow: M(hold, elbowMin), gap: M(hold, legGap) };
    straightCheck(out, m.elbow, { what: "arms", joints: EL, fix: "Lock the elbows and push down through the hands.", minor: 160, major: 145, good: "Straight arms." });
    straightCheck(out, m.knee, { what: "knees", joints: KN, fix: "Squeeze the legs straight.", good: "Legs straight." });
    if (m.legs < -20) out.faults.push({ severity: "major", title: "Legs dropping", detail: `Legs are about ${round(-m.legs)}° below horizontal. Lift them level with the hips.`, joints: AN });
    else if (m.legs < -8) out.faults.push({ severity: "medium", title: "Legs slightly low", detail: `About ${round(-m.legs)}° below horizontal.`, joints: AN });
    else out.goods.push("Legs level.");
    togetherCheck(out, m.gap);
    toesCheck(out, hold, [LEFT, RIGHT]);
    holdCheck(out, sec, 3);
    out.metrics.push({ label: "Leg angle", value: `${round(m.legs)}°`, target: "0° (level)" }, { label: "Elbows", value: `${round(m.elbow)}°`, target: "≥160°" });
  },
});

// ======================================================================
// UPSIDE DOWN
// ======================================================================
const inverted = (f) => hgt(f, AN) > hgt(f, HP) + 0.25 && hgt(f, HP) > hgt(f, SH) + 0.15;

export const handstand = skill({
  id: "handstand", name: "Handstand", group: "Upside down",
  tip: "Film from the side so you can see the body line from hands to toes.",
  shape: (f) => inverted(f) && hgt(f, WR) < 0.1 && hgt(f, SH) > 0.15 && tilt(f, WR, AN) < 45,
  quality: (f) => -tilt(f, WR, AN),
  win: 0.5,
  holdTarget: 3,
  check(hold, sec, out) {
    // + = hips pushed toward the belly side (arch), − = toward the back (pike). Nose points to the belly side.
    const arch = hold.reduce((s, f) => {
      const sh = pt(f, SH), an = pt(f, AN), hp = pt(f, HP), front = sub(pt(f, L.nose), pt(f, EAR));
      const dir = sub(an, sh), t = dot(sub(hp, sh), dir) / (dot(dir, dir) || 1);
      return s + Math.sign(dot(sub(hp, add(sh, mul(dir, t))), front));
    }, 0) >= 0;
    const m = { line: M(hold, hipLine), shoulder: M(hold, shoulderOpen), elbow: M(hold, elbowMin), knee: M(hold, kneeMin), gap: M(hold, legGap), vert: M(hold, (f) => tilt(f, WR, AN)) };
    if (m.line < 155) out.faults.push({ severity: "major", title: arch ? "Arched back (banana shape)" : "Piked at the hips", detail: arch ? `Body line about ${round(m.line)}° (target 180°). Squeeze the glutes, ribs in, tuck the pelvis under (hollow body).` : `Body line about ${round(m.line)}°. Push the hips up over the shoulders and reach the feet to the ceiling.`, joints: HP });
    else if (m.line < 168) out.faults.push({ severity: "medium", title: arch ? "Slight arch" : "Slight pike", detail: `Body line about ${round(m.line)}°. ${arch ? "Hollow the body: ribs in, glutes tight." : "Stack the hips directly over the shoulders."}`, joints: HP });
    else out.goods.push("Straight body line.");
    if (m.shoulder < 150) out.faults.push({ severity: "major", title: "Shoulders closed", detail: `Shoulder angle about ${round(m.shoulder)}° (target ~180°). Push tall through the shoulders, ears covered by the arms.`, joints: SH });
    else if (m.shoulder < 165) out.faults.push({ severity: "medium", title: "Shoulders not fully open", detail: `Shoulder angle about ${round(m.shoulder)}°. Shrug up and push the floor away.`, joints: SH });
    else out.goods.push("Open shoulders.");
    straightCheck(out, m.elbow, { what: "arms", joints: EL, fix: "Lock the arms straight.", minor: 165, major: 150 });
    straightCheck(out, m.knee, { what: "knees", joints: KN, fix: "Squeeze the legs straight.", good: "Straight legs." });
    togetherCheck(out, m.gap);
    if (m.vert > 20) out.faults.push({ severity: "medium", title: "Not stacked vertically", detail: `Leaning about ${round(m.vert)}° off vertical. Stack wrists, shoulders, hips and ankles in one line.`, joints: AN });
    else if (m.vert > 10) out.faults.push({ severity: "minor", title: "Slightly off vertical", detail: `About ${round(m.vert)}° off vertical.`, joints: AN });
    toesCheck(out, hold, [LEFT, RIGHT]);
    holdCheck(out, sec, 3);
    out.metrics.push({ label: "Body line", value: `${round(m.line)}°`, target: "≥168°" }, { label: "Shoulder angle", value: `${round(m.shoulder)}°`, target: "≥165°" }, { label: "Off vertical", value: `${round(m.vert)}°`, target: "≤10°" });
  },
});

export const candlestick = skill({
  id: "candlestick", name: "Candlestick (shoulder stand)", group: "Upside down",
  tip: "Film from the side.",
  shape: (f) => hgt(f, SH) < 0.12 && hgt(f, HP) > 0.3 && hgt(f, AN) > hgt(f, HP) && tilt(f, HP, SH) > 120,
  quality: (f) => -tilt(f, HP, AN),
  holdTarget: 3,
  check(hold, sec, out) {
    const m = { line: M(hold, hipLine), vert: M(hold, (f) => tilt(f, HP, AN)), knee: M(hold, kneeMin), gap: M(hold, legGap) };
    if (m.line < 150) out.faults.push({ severity: "major", title: "Piked at the hips", detail: `Body line about ${round(m.line)}°. Push the hips up and reach the toes to the ceiling.`, joints: HP });
    else if (m.line < 165) out.faults.push({ severity: "medium", title: "Slight pike", detail: `Body line about ${round(m.line)}°. Squeeze the glutes and push the hips higher.`, joints: HP });
    else out.goods.push("Straight body line.");
    if (m.vert > 20) out.faults.push({ severity: "medium", title: "Legs not vertical", detail: `Legs about ${round(m.vert)}° off vertical. Stack the feet over the hips.`, joints: AN });
    straightCheck(out, m.knee, { what: "knees", joints: KN, fix: "Squeeze the legs straight.", good: "Straight legs." });
    togetherCheck(out, m.gap);
    toesCheck(out, hold, [LEFT, RIGHT]);
    holdCheck(out, sec, 3);
    out.metrics.push({ label: "Body line", value: `${round(m.line)}°`, target: "≥165°" }, { label: "Off vertical", value: `${round(m.vert)}°`, target: "≤20°" });
  },
});

export const bridge = skill({
  id: "bridge", name: "Bridge", group: "Upside down",
  tip: "Film from the side with hands and feet both in frame.",
  shape: (f) => {
    const leg = bodyLen(f);
    const wrX = pt(f, WR).x, anX = pt(f, AN).x;
    return hgt(f, HP) > hgt(f, SH) + 0.12 && hgt(f, HP) > 0.25 && hgt(f, L.nose) < hgt(f, SH) &&
      hgt(f, WR) < 0.08 && hgt(f, AN) < 0.08 && Math.abs(wrX - anX) > leg * 0.4;
  },
  quality: (f) => hgt(f, HP),
  holdTarget: 3,
  check(hold, sec, out) {
    // How far the arms slant from vertical, + when the shoulders hang back toward the feet.
    const armLag = (f) => {
      const sh = pt(f, SH), wr = pt(f, WR), an = pt(f, AN);
      const awayFromFeet = -(Math.sign(an.x - wr.x) || 1);
      return deg(Math.atan2((wr.x - sh.x) * awayFromFeet, wr.y - sh.y));
    };
    const m = { elbow: M(hold, elbowMin), shoulder: M(hold, shoulderOpen), lag: M(hold, armLag), feet: M(hold, legGap), knees: M(hold, (f) => len(sub(f.wl[L.lKn], f.wl[L.rKn])) / (len(sub(f.wl[L.lAn], f.wl[L.rAn])) || 0.2)) };
    straightCheck(out, m.elbow, { what: "arms", joints: EL, fix: "Push the floor away until the arms are locked straight.", minor: 165, major: 150, good: "Straight arms." });
    if (m.lag > 20) out.faults.push({ severity: "medium", title: "Shoulders not over the hands", detail: `Arms slant about ${round(m.lag)}° with the shoulders hanging back toward the feet. Push the chest and shoulders out over the hands.`, joints: SH });
    else out.goods.push("Shoulders over the hands.");
    if (m.feet > 2.2) out.faults.push({ severity: "minor", title: "Feet too wide", detail: "Keep the feet hip-width apart or together.", joints: AN });
    if (m.knees > 1.5) out.faults.push({ severity: "minor", title: "Knees falling out", detail: "Keep the knees in line with the feet.", joints: KN });
    holdCheck(out, sec, 3);
    out.metrics.push({ label: "Elbows", value: `${round(m.elbow)}°`, target: "≥165°" }, { label: "Arm slant", value: `${round(m.lag)}°`, target: "≤20°" });
  },
});

// ======================================================================
// SHAPES & HOLDS
// ======================================================================
const lying = (f) => hgt(f, HP) < 0.08 && tilt(f, HP, SH) > 50 && tilt(f, HP, SH) < 115 && tilt(f, HP, AN) > 30 && tilt(f, HP, AN) < 120;

export const hollow = skill({
  id: "hollow", name: "Hollow hold", group: "Shapes & holds",
  tip: "Film from the side, lying on your back.",
  shape: (f) => lying(f) && faceUp(f) >= 0 && hipFlex(f) > 110 && hgt(f, WR) > 0.0 && !(faceUp(f) === 0 && hgt(f, SH) < 0.02 && hgt(f, AN) < 0.02),
  quality: (f) => Math.min(elev(f, HP, SH), elev(f, HP, AN)),
  holdTarget: 5,
  check(hold, sec, out) {
    const m = { legs: M(hold, (f) => elev(f, HP, AN)), chest: M(hold, (f) => elev(f, HP, SH)), arms: M(hold, shoulderOpen), knee: M(hold, kneeMin), gap: M(hold, legGap) };
    if (m.legs < 4) out.faults.push({ severity: "major", title: "Legs on the floor", detail: "Lift the legs a few inches off the floor and press the lower back down.", joints: AN });
    else if (m.legs > 45) out.faults.push({ severity: "minor", title: "Legs high", detail: `Legs about ${round(m.legs)}° up. Lower them toward the floor to make the hollow harder, keeping the lower back down.`, joints: AN });
    else out.goods.push("Legs low and lifted.");
    if (m.chest < 8) out.faults.push({ severity: "medium", title: "Shoulders on the floor", detail: "Curl the head and shoulders up off the floor (look at your toes).", joints: SH });
    else out.goods.push("Shoulders lifted.");
    if (m.arms < 140) out.faults.push({ severity: "minor", title: "Arms not by the ears", detail: "Reach the arms overhead and squeeze them by the ears.", joints: WR });
    straightCheck(out, m.knee, { what: "knees", joints: KN, fix: "Squeeze the legs straight.", good: "Straight legs." });
    togetherCheck(out, m.gap);
    toesCheck(out, hold, [LEFT, RIGHT]);
    holdCheck(out, sec, 5);
    out.metrics.push({ label: "Leg height", value: `${round(m.legs)}°`, target: "5–30°" }, { label: "Shoulder lift", value: `${round(m.chest)}°`, target: "≥8°" });
  },
});

export const archHold = skill({
  id: "arch", name: "Arch hold (superman)", group: "Shapes & holds",
  tip: "Film from the side, lying on your tummy.",
  shape: (f) => lying(f) && faceUp(f) < 0 && hipFlex(f) > 120,
  quality: (f) => Math.min(elev(f, HP, SH), elev(f, HP, AN)),
  holdTarget: 5,
  check(hold, sec, out) {
    const m = { legs: M(hold, (f) => elev(f, HP, AN)), chest: M(hold, (f) => elev(f, HP, SH)), arms: M(hold, shoulderOpen), elbow: M(hold, elbowMin), knee: M(hold, kneeMin), gap: M(hold, legGap) };
    if (m.chest < 8) out.faults.push({ severity: "medium", title: "Chest not lifted", detail: "Lift the chest and arms off the floor, squeezing the upper back.", joints: SH });
    else out.goods.push("Chest lifted.");
    if (m.legs < 5) out.faults.push({ severity: "medium", title: "Legs not lifted", detail: "Squeeze the glutes and lift the legs off the floor.", joints: AN });
    else out.goods.push("Legs lifted.");
    if (m.arms < 140) out.faults.push({ severity: "minor", title: "Arms not overhead", detail: "Reach the arms long overhead by the ears.", joints: WR });
    straightCheck(out, m.elbow, { what: "arms", joints: EL, fix: "Reach long through straight arms.", minor: 160, major: 140 });
    straightCheck(out, m.knee, { what: "knees", joints: KN, fix: "Keep the legs straight.", good: "Straight legs." });
    togetherCheck(out, m.gap);
    toesCheck(out, hold, [LEFT, RIGHT]);
    holdCheck(out, sec, 5);
    out.metrics.push({ label: "Chest lift", value: `${round(m.chest)}°`, target: "≥8°" }, { label: "Leg lift", value: `${round(m.legs)}°`, target: "≥5°" });
  },
});

export const plank = skill({
  id: "plank", name: "Plank / front support", group: "Shapes & holds",
  tip: "Film from the side.",
  shape: (f) => tilt(f, AN, SH) > 55 && tilt(f, AN, SH) < 105 && hgt(f, HP) > 0.08 && hgt(f, AN) < 0.12 &&
    (hgt(f, WR) < 0.08 || hgt(f, EL) < 0.08) && tilt(f, EL, SH) < 40 && hgt(f, SH) >= hgt(f, HP) - 0.08,
  quality: hipLine,
  holdTarget: 10,
  check(hold, sec, out) {
    const sag = hold.filter((f) => { // hips below the shoulder–ankle line = sagging
      const sh = pt(f, SH), an = pt(f, AN), hp = pt(f, HP);
      const t = (hp.x - sh.x) / ((an.x - sh.x) || 1e-6);
      return hp.y > sh.y + t * (an.y - sh.y);
    }).length > hold.length / 2;
    const m = { line: M(hold, hipLine), elbow: M(hold, elbowMin), knee: M(hold, kneeMin), over: M(hold, (f) => Math.abs(pt(f, SH).x - pt(f, WR).x) / bodyLen(f)), forearm: M(hold, (f) => hgt(f, WR) < 0.06 ? 0 : 1) };
    if (m.line < 155) out.faults.push({ severity: "major", title: sag ? "Hips sagging" : "Hips piked up", detail: sag ? `Body line about ${round(m.line)}°. Squeeze glutes and tummy, tuck the pelvis (hollow) so the body is one straight line.` : `Body line about ${round(m.line)}°. Lower the hips into one straight line from shoulders to heels.`, joints: HP });
    else if (m.line < 168) out.faults.push({ severity: "medium", title: sag ? "Hips sagging a little" : "Hips piked a little", detail: `Body line about ${round(m.line)}° (target 180°).`, joints: HP });
    else out.goods.push("Straight body line.");
    if (m.forearm === 0) straightCheck(out, m.elbow, { what: "arms", joints: EL, fix: "Lock the arms straight.", minor: 160, major: 145, good: "Straight arms." });
    if (m.over > 0.15) out.faults.push({ severity: "minor", title: "Shoulders not over the hands", detail: "Stack the shoulders right above the hands.", joints: SH });
    straightCheck(out, m.knee, { what: "knees", joints: KN, fix: "Squeeze the legs straight.", good: "Straight legs." });
    holdCheck(out, sec, 10);
    out.metrics.push({ label: "Body line", value: `${round(m.line)}°`, target: "≥168°" });
  },
});

export const arabesque = skill({
  id: "arabesque", name: "Arabesque / scale", group: "Shapes & holds",
  tip: "Film from the side of the lifted leg.",
  shape: (f) => Math.min(hgt(f, L.lAn), hgt(f, L.rAn)) < 0.06 && Math.max(hgt(f, L.lAn), hgt(f, L.rAn)) > 0.25 && hgt(f, SH) > hgt(f, HP) && hgt(f, HP) > 0.35,
  quality: (f) => { const up = hgt(f, L.lAn) > hgt(f, L.rAn) ? LEFT : RIGHT; return elev(f, up.hip, up.an); },
  holdTarget: 2,
  check(hold, sec, out) {
    const leftUp = hold.filter((f) => hgt(f, L.lAn) > hgt(f, L.rAn)).length > hold.length / 2;
    const U = leftUp ? LEFT : RIGHT, S = leftUp ? RIGHT : LEFT;
    const m = { height: M(hold, (f) => elev(f, U.hip, U.an)), up: M(hold, (f) => knee(f, U)), sup: M(hold, (f) => knee(f, S)), chest: M(hold, (f) => tilt(f, HP, SH)) };
    if (m.height < -45) out.faults.push({ severity: "major", title: "Leg too low", detail: `Lifted leg is about ${round(-m.height)}° below horizontal. Lift it toward hip height.`, joints: [U.an] });
    else if (m.height < -10) out.faults.push({ severity: "medium", title: "Lift the leg higher", detail: `Lifted leg is about ${round(-m.height)}° below horizontal. Aim for level with the hip.`, joints: [U.an] });
    else out.goods.push("Leg lifted to hip height or higher.");
    straightCheck(out, m.up, { what: "lifted knee", joints: [U.kn], fix: "Reach the lifted leg long and straight.", good: "Lifted leg straight." });
    straightCheck(out, m.sup, { what: "standing knee", joints: [S.kn], fix: "Pull up through the standing leg.", good: "Standing leg straight." });
    if (m.chest > 70) out.faults.push({ severity: "medium", title: "Chest dropping", detail: `Torso about ${round(m.chest)}° from upright. Keep the chest lifted as the leg rises.`, joints: SH });
    toesCheck(out, hold, [U]);
    holdCheck(out, sec, 2);
    out.extra.frontLeg = undefined;
    out.metrics.push({ label: "Leg height", value: `${round(m.height)}°`, target: "≥ −10° (level)" }, { label: "Chest from upright", value: `${round(m.chest)}°`, target: "≤70°" });
  },
});

export const SKILLS = [frontSplit, straddleSplit, pike, vSit, lSit, handstand, candlestick, bridge, hollow, archHold, plank, arabesque];

export function autoDetect(frames) {
  let best = null;
  for (const s of SKILLS) {
    const d = s.detectScore(frames);
    if (d && (!best || d.conf > best.conf)) best = { skill: s, conf: d.conf };
  }
  return best;
}
