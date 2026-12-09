// Interpolation, track and car drawing shared by race.html, home.html and stint.html. app.py inlines this file into each page.
const NS = "http://www.w3.org/2000/svg";
const CAR_SCALE = 1.15;
const TRACK_W = 22; // wide enough for two cars side by side
const LANE = 5.6; // each car sits this far off the racing line, driver 1 on one side, driver 2 on the other

function el(tag, attrs, parent) {
  const e = document.createElementNS(NS, tag);
  for (const k in attrs) e.setAttribute(k, attrs[k]);
  if (parent) parent.appendChild(e);
  return e;
}

// ---------- interpolation ----------
function seg(ts, t) {  // largest i with ts[i] <= t, clamped so i+1 exists
  let lo = 0, hi = ts.length - 2;
  if (t <= ts[0]) return 0;
  if (t >= ts[hi]) return hi;
  while (lo < hi) { const m = (lo + hi + 1) >> 1; if (ts[m] <= t) lo = m; else hi = m - 1; }
  return lo;
}
function lerp(ts, vs, t) {
  const n = ts.length;
  if (t <= ts[0]) return vs[0];
  if (t >= ts[n - 1]) return vs[n - 1];
  const i = seg(ts, t), u = (t - ts[i]) / ((ts[i + 1] - ts[i]) || 1);
  return vs[i] + (vs[i + 1] - vs[i]) * u;
}
function cr(p0, p1, p2, p3, u) {  // Catmull-Rom: smooth curve through the GPS samples
  return 0.5 * (2 * p1 + (-p0 + p2) * u + (2 * p0 - 5 * p1 + 4 * p2 - p3) * u * u + (-p0 + 3 * p1 - 3 * p2 + p3) * u * u * u);
}
function posAt(P, t) {
  const ts = P.t, n = ts.length;
  t = Math.min(Math.max(t, ts[0]), ts[n - 1]);
  const i = seg(ts, t), u = (t - ts[i]) / ((ts[i + 1] - ts[i]) || 1);
  const a = Math.max(i - 1, 0), d = Math.min(i + 2, n - 1);
  return [cr(P.x[a], P.x[i], P.x[i + 1], P.x[d], u), cr(P.y[a], P.y[i], P.y[i + 1], P.y[d], u)];
}
function headingAt(P, t) {  // direction of travel in degrees, from the positions 0.06 s either side of t
  const ts = P.t, end = ts[ts.length - 1];
  let a = t - 0.06, b = t + 0.06;
  if (b > end) { b = end; a = end - 0.12; }
  if (a < ts[0]) { a = ts[0]; b = ts[0] + 0.12; }
  const p = posAt(P, a), q = posAt(P, b);
  return Math.atan2(q[1] - p[1], q[0] - p[0]) * 180 / Math.PI;
}
// ease a car's heading (c.ang, null to snap) toward the target so corners look smooth, not twitchy
function easeHeading(c, target, dt) {
  if (c.ang === null) c.ang = target;
  else c.ang += (((target - c.ang + 540) % 360) - 180) * Math.min(1, dt * 14);
  return c.ang;
}

// ---------- track ----------
function drawTrack(map, layer, pts) {
  // crop the view to the circuit itself (plus room for labels) so it fills the panel
  const xs = pts.map(p => p[0]), ys = pts.map(p => p[1]), m = 48;
  const x0 = Math.min(...xs) - m, y0 = Math.min(...ys) - m;
  map.setAttribute("viewBox", `${x0} ${y0} ${Math.max(...xs) + m - x0} ${Math.max(...ys) + m - y0}`);
  const d = "M " + pts.map(p => p[0] + " " + p[1]).join(" L ") + " Z";
  el("path", { d, fill: "none", stroke: "#f5f5f0", "stroke-opacity": 0.12, "stroke-width": TRACK_W + 4, "stroke-linejoin": "round" }, layer);
  el("path", { d, fill: "none", stroke: "#24272d", "stroke-width": TRACK_W, "stroke-linejoin": "round" }, layer);
  el("path", { d, fill: "none", stroke: "#3a3f48", "stroke-width": 0.8, "stroke-dasharray": "5 7", "stroke-linejoin": "round" }, layer);
}

// corner numbers from the circuit info, labeled just off the track
function drawCorners(layer, corners) {
  corners.forEach(c => {
    el("line", { x1: c.on[0], y1: c.on[1], x2: c.label[0], y2: c.label[1], stroke: "#5d636d", "stroke-width": 0.6 }, layer);
    el("circle", { cx: c.label[0], cy: c.label[1], r: 6.5, fill: "#17191e", stroke: "#8b919c", "stroke-width": 0.7 }, layer);
    el("text", { x: c.label[0], y: c.label[1] + 2.4, "text-anchor": "middle", "font-size": c.name.length > 2 ? 5.5 : 6.8,
                 "font-weight": 700, "font-family": "Arial, sans-serif", fill: "#d6d9de" }, layer).textContent = c.name;
  });
}

// DRS zones: green tint over the track, an activation line, and a label on the outside
function drawDrsZones(layer, track, zones) {
  const xs = track.map(p => p[0]), ys = track.map(p => p[1]);
  const mid = [(Math.min(...xs) + Math.max(...xs)) / 2, (Math.min(...ys) + Math.max(...ys)) / 2];
  zones.forEach(z => {
    z.paths.forEach(pts => {
      const dz = "M " + pts.map(p => p[0] + " " + p[1]).join(" L ");
      el("path", { d: dz, fill: "none", stroke: DRS_GREEN, "stroke-opacity": 0.18, "stroke-width": TRACK_W, "stroke-linejoin": "round" }, layer);
      el("path", { d: dz, fill: "none", stroke: DRS_GREEN, "stroke-width": 1.1, "stroke-dasharray": "2 3", opacity: 0.85 }, layer);
    });
    const pts = z.paths[0], a = pts[0], b = pts[Math.min(4, pts.length - 1)];
    const len = Math.hypot(b[0] - a[0], b[1] - a[1]) || 1;
    let n = [-(b[1] - a[1]) / len, (b[0] - a[0]) / len];
    if ((a[0] - mid[0]) * n[0] + (a[1] - mid[1]) * n[1] < 0) n = [-n[0], -n[1]];  // point away from the middle
    el("line", { x1: a[0] - n[0] * 11, y1: a[1] - n[1] * 11, x2: a[0] + n[0] * 11, y2: a[1] + n[1] * 11,
                 stroke: DRS_GREEN, "stroke-width": 1.6 }, layer);
    const g = el("g", { transform: `translate(${a[0] + n[0] * 26} ${a[1] + n[1] * 26})` }, layer);
    el("rect", { x: -18, y: -7, width: 36, height: 13, rx: 3, fill: "#0a0a0a", stroke: DRS_GREEN, "stroke-width": 0.8 }, g);
    el("text", { x: 0, y: 2.6, "text-anchor": "middle", "font-size": 8, "font-weight": 700,
                 "font-family": "ui-monospace,Menlo,Consolas,monospace", fill: DRS_GREEN }, g).textContent = "DRS " + z.n;
  });
}

function drawStartLine(layer, s, ang) {
  const g = el("g", { transform: `translate(${s[0]} ${s[1]}) rotate(${ang})` }, layer);
  el("rect", { x: -12, y: -1.6, width: 24, height: 3.2, fill: "#f5f5f0" }, g);
  for (const [x, y] of [[-12, -1.6], [-4, -1.6], [4, -1.6], [-8, 0], [0, 0], [8, 0]]) el("rect", { x, y, width: 4, height: 1.6, fill: "#111" }, g);
}

// ---------- cars ----------
// Approximate 2025 liveries: body, accent stripes, nose tip, wings.
// The glow and UI accents use the official team color that FastF1 provides.
const LIVERIES = [
  ["red bull",     { body: "#1E3170", accent: "#E8002D", nose: "#FFC906", wing: "#16244E" }],
  ["mclaren",      { body: "#FF8000", accent: "#1A1A1A", nose: "#FF8000", wing: "#1A1A1A" }],
  ["ferrari",      { body: "#DC0000", accent: "#FFFFFF", nose: "#DC0000", wing: "#1A1A1A" }],
  ["mercedes",     { body: "#121212", accent: "#C8CCD0", nose: "#00D7B6", wing: "#121212" }],
  ["aston",        { body: "#00594F", accent: "#CEDC00", nose: "#00594F", wing: "#0C2A26" }],
  ["alpine",       { body: "#0078C1", accent: "#FF87BC", nose: "#FF87BC", wing: "#0A1E3C" }],
  ["williams",     { body: "#0B2A5B", accent: "#00A3E0", nose: "#00A3E0", wing: "#0B2A5B" }],
  ["racing bulls", { body: "#F2F2F2", accent: "#1634CB", nose: "#1634CB", wing: "#1634CB" }],
  ["haas",         { body: "#F2F2F2", accent: "#E6002B", nose: "#F2F2F2", wing: "#1A1A1A" }],
  ["sauber",       { body: "#121212", accent: "#52E252", nose: "#52E252", wing: "#121212" }],
];
function liveryFor(team, color) {
  const t = (team || "").toLowerCase();
  const hit = LIVERIES.find(([key]) => t.includes(key));
  return hit ? hit[1] : { body: color, accent: "#111111", nose: color, wing: "#111111" };
}

function carMarkup(dr) {
  // top-down car centered on (0,0), nose pointing +x
  const L = liveryFor(dr.team, dr.color), glow = dr.color;
  const wheel = `fill="#0a0a0a" stroke="#333" stroke-width="0.35"`;
  return `
    <g style="filter:drop-shadow(0 0 3px ${glow})">
      <circle class="tr" cx="-14" cy="0" r="1.4" fill="${glow}" opacity="0.55"/>
      <circle class="tr" cx="-17" cy="0" r="1.15" fill="${glow}" opacity="0.35"/>
      <circle class="tr" cx="-20" cy="0" r="0.95" fill="${glow}" opacity="0.2"/>
      <circle class="tr" cx="-23" cy="0" r="0.75" fill="${glow}" opacity="0.1"/>
      <ellipse cx="0" cy="0" rx="14" ry="5.5" fill="${glow}" opacity="0.15"/>
      <rect x="-9" y="-5" width="4" height="1.8" rx="0.5" ${wheel}/>
      <rect x="-9" y="3.2" width="4" height="1.8" rx="0.5" ${wheel}/>
      <rect x="5" y="-4.7" width="3.4" height="1.5" rx="0.5" ${wheel}/>
      <rect x="5" y="3.2" width="3.4" height="1.5" rx="0.5" ${wheel}/>
      <path d="M-11 -1.6 L-6 -2 L-4 -3.8 Q0 -4.4 3 -3.6 L5 -2 L11 -0.9 Q12.4 0 11 0.9 L5 2 L3 3.6 Q0 4.4 -4 3.8 L-6 2 L-11 1.6 Z"
            fill="${L.body}" stroke="${glow}" stroke-width="0.4" stroke-opacity="0.8"/>
      <path d="M-4 -3.1 Q0 -3.7 3 -3" fill="none" stroke="${L.accent}" stroke-width="0.6" stroke-linecap="round"/>
      <path d="M-4 3.1 Q0 3.7 3 3" fill="none" stroke="${L.accent}" stroke-width="0.6" stroke-linecap="round"/>
      <rect x="-10" y="-0.35" width="6.5" height="0.7" rx="0.3" fill="${L.accent}"/>
      <rect x="3" y="-0.3" width="5" height="0.6" rx="0.3" fill="${L.accent}" opacity="0.9"/>
      <path d="M8 -1.25 L11 -0.9 Q12.4 0 11 0.9 L8 1.25 Z" fill="${L.nose}"/>
      <ellipse cx="0.5" cy="0" rx="2.7" ry="1.35" fill="#0b0d12"/>
      <circle cx="0" cy="0" r="0.9" fill="#f2f2f2"/>
      <rect x="-12.6" y="-3.6" width="1.6" height="7.2" rx="0.4" fill="${L.wing}" stroke="${L.accent}" stroke-width="0.3"/>
      <rect x="11.3" y="-4.4" width="1.3" height="8.8" rx="0.4" fill="${L.wing}" stroke="${L.accent}" stroke-width="0.3"/>
      <rect x="-12.2" y="-0.5" width="0.9" height="1" fill="#ff2a2a"/>
      <rect class="drsfx" x="-13.4" y="-3.6" width="0.8" height="7.2" rx="0.3" fill="${"#22c55e"}"
            style="display:none;filter:drop-shadow(0 0 2px #22c55e)"/>
    </g>`;
}

function addCar(layer, dr) {
  // the car plus its name tag, in one group so the leader can be drawn on top
  const wrap = el("g", {}, layer);
  const body = el("g", {}, wrap);
  body.innerHTML = carMarkup(dr);
  const label = el("g", {}, wrap);
  const w = Math.max(30, dr.code.length * 6.2 + 11);
  el("rect", { x: -w / 2, y: -8, width: w, height: 12, rx: 3, fill: "#0a0a0a", stroke: dr.color, "stroke-width": 0.8 }, label);
  const txt = el("text", { x: 0, y: 1.5, "text-anchor": "middle", "font-size": 9, "font-weight": 700,
                           "font-family": "Arial, sans-serif", fill: dr.color }, label);
  txt.textContent = dr.code;
  return { wrap, body, label, trail: [...body.querySelectorAll(".tr")], drsfx: body.querySelector(".drsfx") };
}

function placeCar(c, x, y, ang, side, speed, moving) {
  // each car drives its own side of the track, and its label sits just outside that side
  const r = ang * Math.PI / 180;
  const nx = -Math.sin(r) * side, ny = Math.cos(r) * side;
  const carX = x + nx * LANE, carY = y + ny * LANE;
  c.body.setAttribute("transform", `translate(${carX.toFixed(2)} ${carY.toFixed(2)}) rotate(${ang.toFixed(2)}) scale(${CAR_SCALE})`);
  const lx = x + nx * (LANE + 19), ly = y + ny * (LANE + 19) + 2;
  c.label.setAttribute("transform", `translate(${lx.toFixed(2)} ${ly.toFixed(2)})`);
  const gap = 2.5 + speed / 350 * 4;
  c.trail.forEach((dot, i) => {
    dot.setAttribute("cx", (-14 - i * gap).toFixed(2));
    dot.style.display = moving ? "" : "none";
  });
}
