// Speed around the lap chart used twice by race.html (lap speed and tire wear). app.py inlines this file into the page.
// speedChart(wrap, drivers, corners, zones, onJump, opts) fills wrap with the chart and returns update(states).
// drivers: [{code, color, dashed, live, tel: {t, pct, speed, throttle, gear, drs}}], corners: [{name, pct}],
// zones: [{n, pct: [[from, to]]}], onJump(pct) runs on a click, states: [{pct, speed}] per driver.
// opts overrides SPEED_AXIS to plot another series: tel[opts.x] against tel[opts.y] on xMin..xMax, with the y axis
// fixed to yRange while zoomed out. A live driver draws faint and dashed, plus a solid line up to its dot.
// A points driver also marks each sample. A passive driver is a thin reference line with no dot, hover or state,
// listed after the drivers that have states. update.redraw() redraws after a driver's tel is swapped.
const DRS_GREEN = "#22c55e";
const SPEED_CHART_CSS = `
  .chartwrap { margin-top:14px; position:relative; }
  .tip { position:absolute; pointer-events:none; display:none; z-index:5; min-width:170px;
         background:rgba(10,10,12,.95); border:1px solid #33363d; border-radius:8px; padding:8px 10px;
         font-size:12px; line-height:1.5; font-variant-numeric:tabular-nums; box-shadow:0 6px 20px rgba(0,0,0,.4); }
  .tip .hd { font:600 11px ui-monospace,Menlo,Consolas,monospace; letter-spacing:1px; color:var(--accent); margin-bottom:4px; }
  .tip .row { display:flex; gap:8px; align-items:baseline; }
  .tip .row b { min-width:34px; }
  .chart { width:100%; height:230px; display:block; cursor:crosshair; }
`;
const SPEED_AXIS = {
  title: "Speed around the lap", x: "pct", y: "speed", xMin: 0, xMax: 100, unit: " km/h", yRange: null, yPad: 2, yMinSpan: 10,
  xLabel: p => +p.toFixed(1) + "%",
  tipHead: p => `${p.toFixed(1)}% of lap`,
  tipRow: (T, p, k, v) => `<b style="color:#eee">${v.toFixed(0)}</b> km/h · ${lerp(T.pct, T.throttle, p).toFixed(0)}% thr · ` +
                         `gear ${T.gear[k]}${T.drs.length && T.drs[k] === 1 ? ` · <span style="color:${DRS_GREEN}">DRS</span>` : ""}`,
};
const SPEED_CHART_HTML = title => `
    <div class="top mono"><span>${title}</span><span style="color:var(--muted)">hover for details · scroll to zoom · drag to pan · click to jump
      <button id="zoomReset" style="margin-left:8px; padding:3px 8px; visibility:hidden;">Reset zoom</button></span></div>
    <svg id="chart" class="chart" xmlns="http://www.w3.org/2000/svg"></svg>
    <div id="tip" class="tip"></div>
  `;

function speedChart(wrap, drivers, corners, zones, onJump, opts) {
  const o = { ...SPEED_AXIS, ...opts };
  if (!speedChart.styled) document.head.insertAdjacentHTML("beforeend", `<style>${SPEED_CHART_CSS}</style>`);
  speedChart.styled = true;
  wrap.innerHTML = SPEED_CHART_HTML(o.title);
  // element lookups stay inside wrap, and each chart after the first gets its own clip id, so a page can hold two
  const clipId = "plotClip" + (speedChart.count || "");
  speedChart.count = (speedChart.count || 0) + 1;
  // Zoom: scroll to zoom the lap axis around the cursor, drag to pan, double-click (or Reset zoom) to see the whole lap.
  // While zoomed, the speed axis fits whatever stretch of the lap is on screen.
  const chart = wrap.querySelector("#chart");
  const M = { l: 40, r: 12, t: 10, b: 24 };
  let CW = 800, CH = 230, chartDots = [], hoverLine, hoverDots = [], lastStates = null;
  let vx0 = o.xMin, vx1 = o.xMax, yLo = 0, yHi = 400;
  const cx = p => M.l + (p - vx0) / (vx1 - vx0) * (CW - M.l - M.r);
  const cy = v => M.t + (1 - (v - yLo) / (yHi - yLo)) * (CH - M.t - M.b);
  const inView = p => p >= vx0 && p <= vx1;
  const niceStep = (span, target) => [0.5, 1, 2, 5, 10, 20, 25, 50, 100].find(s => span / s <= target) || 100;

  function fitY() {
    let lo = Infinity, hi = -Infinity;
    if (o.yRange && vx0 <= o.xMin && vx1 >= o.xMax) {
      [yLo, yHi] = o.yRange;
      return niceStep(yHi - yLo, 6);
    }
    drivers.forEach(dr => dr.tel[o.x].forEach((p, i) => {
      if (p >= vx0 - 0.5 && p <= vx1 + 0.5) { lo = Math.min(lo, dr.tel[o.y][i]); hi = Math.max(hi, dr.tel[o.y][i]); }
    }));
    if (!isFinite(lo)) { lo = 0; hi = 350; }
    const step = niceStep(Math.max(hi - lo, o.yMinSpan), 6);
    yLo = Math.floor((lo - o.yPad) / step) * step; yHi = Math.ceil((hi + o.yPad) / step) * step;
    return step;
  }

  function drawChart() {
    CW = chart.clientWidth || 800; CH = chart.clientHeight || 230;
    chart.setAttribute("viewBox", `0 0 ${CW} ${CH}`);
    chart.innerHTML = "";
    const ystep = fitY();
    const axis = { fill: "#8b919c", "font-size": 10, "font-family": "ui-monospace,Menlo,Consolas,monospace" };
    const defs = el("defs", {}, chart), clip = el("clipPath", { id: clipId }, defs);
    el("rect", { x: M.l, y: M.t, width: CW - M.l - M.r, height: CH - M.t - M.b }, clip);

    for (let v = yLo; v <= yHi + 1e-9; v += ystep) {
      el("line", { x1: M.l, x2: CW - M.r, y1: cy(v), y2: cy(v), stroke: "#23262c" }, chart);
      el("text", { ...axis, x: M.l - 6, y: cy(v) + 3, "text-anchor": "end" }, chart).textContent = +v.toFixed(1);
    }
    const xstep = niceStep(vx1 - vx0, 8);
    for (let p = Math.ceil(vx0 / xstep) * xstep; p <= vx1 + 1e-9; p += xstep) {
      el("text", { ...axis, x: cx(p), y: CH - 6, "text-anchor": "middle" }, chart).textContent = o.xLabel(p);
    }
    el("text", { ...axis, x: M.l, y: M.t + 2, "text-anchor": "start", "dominant-baseline": "hanging", fill: "#5d636d" }, chart).textContent = o.unit;

    const plot = el("g", { "clip-path": `url(#${clipId})` }, chart);
    corners.forEach(c => {
      el("line", { x1: cx(c.pct), x2: cx(c.pct), y1: M.t, y2: CH - M.b, stroke: "#5d636d", "stroke-opacity": 0.35, "stroke-dasharray": "1 3" }, plot);
      el("text", { ...axis, x: cx(c.pct), y: CH - M.b - 4, "text-anchor": "middle", fill: "#6b717b", "font-size": 9 }, plot).textContent = "T" + c.name;
    });
    zones.forEach(z => {
      z.pct.forEach(([p0, p1]) => {
        el("rect", { x: cx(p0), y: M.t, width: Math.max(1, cx(p1) - cx(p0)), height: CH - M.t - M.b, fill: DRS_GREEN, opacity: 0.09 }, plot);
      });
      const shown = z.pct.map(([a, b]) => [Math.max(a, vx0), Math.min(b, vx1)]).filter(([a, b]) => b > a);
      if (shown.length) {
        const w = shown.reduce((m, r) => (r[1] - r[0] > m[1] - m[0] ? r : m));
        el("text", { ...axis, x: (cx(w[0]) + cx(w[1])) / 2, y: M.t + 12, "text-anchor": "middle", fill: DRS_GREEN,
                     "font-weight": 700 }, plot).textContent = "DRS " + z.n;
      }
    });
    drivers.forEach(dr => {
      const pts = dr.tel[o.x].map((p, i) => [p, i]).filter(([p]) => p >= vx0 - 2 && p <= vx1 + 2)
        .map(([p, i]) => cx(p).toFixed(1) + "," + cy(dr.tel[o.y][i]).toFixed(1)).join(" ");
      el("polyline", { points: pts, fill: "none", stroke: dr.color, "stroke-width": dr.passive ? 1.2 : 1.6,
                       opacity: dr.live ? 0.35 : dr.passive ? 0.7 : 0.85, "stroke-linejoin": "round",
                       ...(dr.dashed ? { "stroke-dasharray": dr.passive ? "2 3" : "6 4" } : {}) }, plot);
      if (dr.points) dr.tel[o.x].forEach((p, i) => inView(p) &&
        el("circle", { cx: cx(p), cy: cy(dr.tel[o.y][i]), r: 3, fill: dr.color, opacity: 0.75 }, plot));
    });
    chartDots = drivers.map(dr => {
      if (dr.passive) return null;
      const live = dr.live ? el("polyline", { fill: "none", stroke: dr.color, "stroke-width": 2.4, "stroke-linejoin": "round" }, plot) : null;
      const guide = el("line", { y1: M.t, y2: CH - M.b, stroke: dr.color, "stroke-opacity": 0.35, "stroke-dasharray": "3 4" }, plot);
      const dot = el("circle", { r: 5.5, fill: dr.color, stroke: "#fff", "stroke-width": 1.5,
                                 style: `filter:drop-shadow(0 0 5px ${dr.color})` }, plot);
      return { guide, dot, live };
    });
    hoverLine = el("line", { y1: M.t, y2: CH - M.b, stroke: "#c9ccd2", "stroke-width": 1, opacity: 0.6, style: "display:none" }, chart);
    hoverDots = drivers.map(dr => dr.passive ? null :
      el("circle", { r: 4, fill: "#101216", stroke: dr.color, "stroke-width": 2, style: "display:none" }, plot));
    wrap.querySelector("#zoomReset").style.visibility = vx0 > o.xMin || vx1 < o.xMax ? "visible" : "hidden";
    if (lastStates) update(lastStates);
  }

  function setView(a, b) {
    const full = o.xMax - o.xMin, span = Math.min(full, Math.max(full * 0.02, b - a));  // never tighter than 2% of the axis
    a = Math.min(Math.max(a, o.xMin), o.xMax - span);
    vx0 = a; vx1 = a + span;
    drawChart();
  }
  drawChart();
  new ResizeObserver(drawChart).observe(chart);

  // hover: crosshair + tooltip with both drivers' telemetry at that point of the lap
  const tip = wrap.querySelector("#tip");
  const pctFromEvent = e => {
    const r = chart.getBoundingClientRect();
    const u = ((e.clientX - r.left) / r.width * CW - M.l) / (CW - M.l - M.r);
    return Math.min(vx1, Math.max(vx0, vx0 + u * (vx1 - vx0)));
  };
  function hideHover() {
    tip.style.display = "none"; hoverLine.style.display = "none";
    hoverDots.forEach(d => d && (d.style.display = "none"));
  }
  function showHover(e) {
    const p = pctFromEvent(e), X = cx(p);
    hoverLine.setAttribute("x1", X); hoverLine.setAttribute("x2", X); hoverLine.style.display = "";
    const rows = drivers.filter(dr => !dr.passive).map((dr, i) => {
      const T = dr.tel, k = Math.min(seg(T[o.x], p) + 1, T[o.x].length - 1), v = lerp(T[o.x], T[o.y], p);
      hoverDots[i].setAttribute("cx", X); hoverDots[i].setAttribute("cy", cy(v)); hoverDots[i].style.display = "";
      return `<div class="row"><b style="color:${dr.color}">${dr.code}</b><span>${o.tipRow(T, p, k, v)}</span></div>`;
    });
    const near = corners.reduce((best, c) => (Math.abs(c.pct - p) < Math.abs((best || { pct: 1e9 }).pct - p) ? c : best), null);
    const turn = near && Math.abs(near.pct - p) < Math.max(0.4, (vx1 - vx0) * 0.015) ? ` · T${near.name}` : "";
    const zone = zones.find(z => z.pct.some(([a, b]) => p >= a && p <= b));
    tip.innerHTML = `<div class="hd">${o.tipHead(p)}${turn}${zone ? " · DRS " + zone.n : ""}</div>` + rows.join("");
    tip.style.display = "block";
    const wrap = tip.parentElement.getBoundingClientRect(), cr = chart.getBoundingClientRect();
    let left = e.clientX - wrap.left + 14;
    if (left + tip.offsetWidth > wrap.width) left = e.clientX - wrap.left - tip.offsetWidth - 14;
    tip.style.left = left + "px";
    tip.style.top = (cr.top - wrap.top + 8) + "px";
  }

  let drag = null;  // { x, v0, v1, moved }
  chart.addEventListener("mousedown", e => { drag = { x: e.clientX, v0: vx0, v1: vx1, moved: false }; });
  window.addEventListener("mouseup", () => { if (drag && drag.moved) chart.style.cursor = "crosshair"; });
  chart.addEventListener("mousemove", e => {
    if (drag && e.buttons === 1) {
      const dx = e.clientX - drag.x;
      if (Math.abs(dx) > 3) drag.moved = true;
      if (drag.moved && (drag.v0 > o.xMin || drag.v1 < o.xMax)) {
        chart.style.cursor = "grabbing";
        const r = chart.getBoundingClientRect();
        const dp = dx / r.width * CW / (CW - M.l - M.r) * (drag.v1 - drag.v0);
        setView(drag.v0 - dp, drag.v1 - dp);
        hideHover();
        return;
      }
    }
    showHover(e);
  });
  chart.addEventListener("mouseleave", () => { hideHover(); });
  chart.addEventListener("wheel", e => {
    e.preventDefault();
    const p = pctFromEvent(e), f = Math.exp(e.deltaY * 0.0015);
    setView(p - (p - vx0) * f, p + (vx1 - p) * f);
    showHover(e);
  }, { passive: false });
  chart.addEventListener("dblclick", () => setView(o.xMin, o.xMax));
  wrap.querySelector("#zoomReset").onclick = () => setView(o.xMin, o.xMax);
  chart.addEventListener("click", e => {
    // jump to that point of the lap (not after a drag)
    if (drag && drag.moved) { drag = null; return; }
    drag = null;
    onJump(pctFromEvent(e));
  });

  function update(states) {  // move each driver's dot to its { pct, speed } (keys opts.x, opts.y)
    lastStates = states;
    chartDots.forEach((cd, i) => {
      if (!cd) return;
      const s = states[i], vis = inView(s[o.x]) ? "" : "none";
      cd.dot.style.display = vis; cd.guide.style.display = vis;
      const X = cx(s[o.x]), Y = cy(s[o.y]);
      if (cd.live) {
        const T = drivers[i].tel, done = T[o.x].map((p, j) => [p, T[o.y][j]]).filter(([p]) => p < s[o.x]);
        cd.live.setAttribute("points", [...done, [s[o.x], s[o.y]]].map(([p, v]) => cx(p).toFixed(1) + "," + cy(v).toFixed(1)).join(" "));
      }
      cd.dot.setAttribute("cx", X.toFixed(1)); cd.dot.setAttribute("cy", Y.toFixed(1));
      cd.guide.setAttribute("x1", X.toFixed(1)); cd.guide.setAttribute("x2", X.toFixed(1));
    });
  }
  update.redraw = drawChart;
  return update;
}
