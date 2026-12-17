(() => {
  "use strict";
  const FQ = window.FuelQuest;
  const { N, MAX_FUEL, NA } = FQ;
  const S = 100, NS_SVG = "http://www.w3.org/2000/svg";
  const $ = (id) => document.getElementById(id);
  const board = $("board");
  const el = (tag, attrs = {}, parent) => {
    const n = document.createElementNS(NS_SVG, tag);
    for (const k in attrs) n.setAttribute(k, attrs[k]);
    if (parent) parent.appendChild(n);
    return n;
  };
  const center = (r, c) => [c * S + S / 2, r * S + S / 2];
  const cellKind = (r, c) => {
    const k = FQ.key(r, c);
    if (FQ.WALLS.has(k)) return "wall";
    if (FQ.HAZARDS.has(k)) return "hazard";
    if (FQ.RECHARGE.has(k)) return "pump";
    if (r === FQ.GOAL[0] && c === FQ.GOAL[1]) return "goal";
    return "floor";
  };

  // ---------- static board ----------
  const gTiles = el("g", {}, board), gOverlay = el("g", {}, board), gItems = el("g", {}, board);
  const trail = el("polyline", { fill: "none", stroke: "#1d2b24", "stroke-width": 4, "stroke-linecap": "round",
    "stroke-linejoin": "round", "stroke-dasharray": "2 10", opacity: 0.55 }, board);
  for (let r = 0; r < N; r++) for (let c = 0; c < N; c++) {
    const kind = cellKind(r, c), x = c * S, y = r * S;
    el("rect", { x: x + 1, y: y + 1, width: S - 2, height: S - 2, rx: 10,
      fill: { wall: "#3a3f3b", hazard: "#f6ddd6", pump: "#dbe8f2", goal: "#d8ecdf", floor: (r + c) % 2 ? "#f7f4ec" : "#fbf9f4" }[kind] }, gTiles);
    if (kind === "hazard") {
      const g = el("g", { transform: `translate(${x + 50} ${y + 50})` }, gTiles);
      el("path", { d: "M0 -26 L26 20 H-26 Z", fill: "#d6492f" }, g);
      el("rect", { x: -3, y: -10, width: 6, height: 16, rx: 2, fill: "#fff" }, g);
      el("circle", { cx: 0, cy: 12, r: 3.4, fill: "#fff" }, g);
    } else if (kind === "pump") {
      const g = el("g", { transform: `translate(${x + 50} ${y + 52})` }, gTiles);
      el("rect", { x: -16, y: -26, width: 24, height: 44, rx: 4, fill: "#2f6f9f" }, g);
      el("rect", { x: -11, y: -20, width: 14, height: 10, rx: 2, fill: "#dbe8f2" }, g);
      el("path", { d: "M8 -18 h8 v26 a4 4 0 0 1 -8 0", fill: "none", stroke: "#2f6f9f", "stroke-width": 4 }, g);
    } else if (kind === "goal") {
      const g = el("g", { transform: `translate(${x + 40} ${y + 50})` }, gTiles);
      el("rect", { x: -2, y: -30, width: 5, height: 60, rx: 2, fill: "#1d2b24" }, g);
      el("path", { d: "M3 -30 L36 -19 L3 -8 Z", fill: "#2f8a5b" }, g);
    } else if (kind === "wall") {
      el("path", { d: `M${x + 18} ${y + 34} h64 M${x + 18} ${y + 50} h64 M${x + 18} ${y + 66} h64`, stroke: "#555b56", "stroke-width": 3 }, gTiles);
    }
  }
  el("rect", { x: 6, y: 6, width: S - 12, height: S - 12, rx: 10, fill: "none", stroke: "#1d2b24",
    "stroke-width": 2.5, "stroke-dasharray": "7 6" }, gTiles);
  const coins = FQ.COLLECTIBLES.map(([r, c]) => {
    const [cx, cy] = center(r, c);
    const g = el("g", { transform: `translate(${cx} ${cy})` }, gItems);
    el("circle", { r: 17, fill: "#c99a17" }, g);
    el("circle", { r: 11, fill: "none", stroke: "#f6dd8a", "stroke-width": 3 }, g);
    return g;
  });

  // overlay: one arrow + one shade per cell
  const shades = [], arrows = [];
  for (let r = 0; r < N; r++) for (let c = 0; c < N; c++) {
    const [cx, cy] = center(r, c);
    shades.push(el("rect", { x: c * S + 1, y: r * S + 1, width: S - 2, height: S - 2, rx: 10, fill: "#2f8a5b", opacity: 0 }, gOverlay));
    const a = el("g", { transform: `translate(${cx} ${cy})` }, gOverlay);
    const inner = el("g", { class: "arrow" }, a);
    el("path", { d: "M0 -24 L12 -8 H5 V22 H-5 V-8 H-12 Z", fill: "#1d2b24", opacity: 0.22 }, inner);
    arrows.push(inner);
  }

  // agent
  const agent = el("g", { class: "agent" }, board);
  const body = el("g", { class: "body" }, agent);
  el("circle", { r: 26, fill: "#f2b33d", stroke: "#1d2b24", "stroke-width": 4 }, body);
  const nose = el("path", { d: "M0 -16 L9 2 H-9 Z", fill: "#1d2b24" }, body);
  const slipFlag = el("text", { class: "slipflag", "text-anchor": "middle", y: -38 }, agent);
  slipFlag.textContent = "slip!";

  // fuel gauge
  const fuelCells = $("fuelCells");
  for (let i = 0; i < MAX_FUEL; i++) fuelCells.appendChild(document.createElement("i"));

  // ---------- planning ----------
  const model = FQ.buildModel();
  const plan = FQ.valueIteration(model);
  const ANG = [0, 180, 270, 90];

  // ---------- state ----------
  let ep, path, timer = null, overlay = "arrows", agentKind = "vi", randomRng;
  const tally = { vi: { n: 0, goal: 0, hazard: 0, no_fuel: 0, timeout: 0 }, random: { n: 0, goal: 0, hazard: 0, no_fuel: 0, timeout: 0 } };

  function speedMs() { return [900, 650, 480, 360, 260, 190, 140, 100, 70, 45][$("speed").value - 1]; }

  function newRun() {
    stop();
    const seed = Math.max(0, parseInt($("seed").value, 10) || 0);
    ep = new FQ.Episode(seed);
    randomRng = FQ.rng(seed + 7919);
    path = [center(ep.r, ep.c)];
    agent.style.setProperty("--dur", "0ms");
    render(null);
    requestAnimationFrame(() => agent.style.setProperty("--dur", speedMs() + "ms"));
    caption(`Seed ${seed}. Full tank, three coins on the board.`);
  }

  function chooseAction() {
    return agentKind === "vi" ? plan.pi[ep.state()] : Math.floor(randomRng() * NA);
  }

  function tick() {
    if (ep.done) return finish();
    const a = chooseAction();
    const res = ep.step(a);
    path.push(center(ep.r, ep.c));
    render(res);
    if (ep.done) finish();
  }

  const NAMES = ["up", "down", "left", "right"];
  function render(res) {
    const [x, y] = center(ep.r, ep.c);
    agent.style.setProperty("--dur", speedMs() + "ms");
    agent.style.transform = `translate(${x}px, ${y}px)`;
    if (res) {
      nose.setAttribute("transform", `rotate(${ANG[res.move]})`);
      if (res.slipped && res.move !== res.action) {
        slipFlag.classList.remove("show"); void slipFlag.getBBox(); slipFlag.classList.add("show");
      }
      if (res.r === ep.r && res.c === ep.c && !res.done && res.reward === -1 && path.length > 1) {
        const p = path[path.length - 2];
        if (p[0] === x && p[1] === y) { body.parentNode.classList.remove("bump"); void body.getBBox(); body.parentNode.classList.add("bump"); }
      }
      let msg = `Step ${ep.t}: wanted ${NAMES[res.action]}`;
      if (res.slipped && res.move !== res.action) msg += `, slipped ${NAMES[res.move]}`;
      if (res.picked) msg += ". Coin, +5";
      if (FQ.RECHARGE.has(FQ.key(ep.r, ep.c)) && !res.done) msg += ". Tank refilled";
      caption(msg + ".");
    }
    trail.setAttribute("points", path.map((p) => p.join(",")).join(" "));
    coins.forEach((g, i) => g.style.opacity = ep.m & (1 << i) ? 0.12 : 1);
    [...fuelCells.children].forEach((c, i) => c.classList.toggle("on", i < ep.f));
    fuelCells.classList.toggle("low", ep.f <= 4);
    $("fuelNum").textContent = ep.f;
    $("stepNum").textContent = ep.t;
    $("retNum").textContent = ep.total;
    drawOverlay();
  }

  function drawOverlay(Vsnap) {
    const f = Math.max(1, ep.f), m = ep.m;
    let lo = Infinity, hi = -Infinity;
    const V = Vsnap || plan.V;
    if (overlay === "value") for (let r = 0; r < N; r++) for (let c = 0; c < N; c++) {
      if (cellKind(r, c) !== "floor" && cellKind(r, c) !== "pump") continue;
      const v = V[FQ.encode(r, c, f, m)]; lo = Math.min(lo, v); hi = Math.max(hi, v);
    }
    for (let r = 0; r < N; r++) for (let c = 0; c < N; c++) {
      const i = r * N + c, kind = cellKind(r, c), open = kind === "floor" || kind === "pump";
      const s = FQ.encode(r, c, f, m);
      arrows[i].style.opacity = overlay === "arrows" && kind === "floor" ? 1 : 0;
      arrows[i].style.transform = `rotate(${ANG[plan.pi[s]]}deg)`;
      if (overlay === "value" && open && hi > lo) {
        const t = (V[s] - lo) / (hi - lo);
        shades[i].setAttribute("fill", t > 0.5 ? "#2f8a5b" : "#d6492f");
        shades[i].setAttribute("opacity", (Math.abs(t - 0.5) * 0.9).toFixed(3));
      } else shades[i].setAttribute("opacity", 0);
    }
  }

  function finish() {
    stop();
    const o = ep.outcome, t = tally[agentKind];
    t.n++; t[o]++;
    drawScore();
    caption({ goal: `Made it in ${ep.t} steps with ${ep.f} fuel left. Return ${ep.total}.`,
      hazard: `Drove into a hazard after ${ep.t} steps. Return ${ep.total}.`,
      no_fuel: `Ran dry after ${ep.t} steps. Return ${ep.total}.`,
      timeout: `Hit the 100-step limit.` }[o], true);
    $("play").textContent = "Drive again";
  }

  function caption(text, strong) { $("caption").innerHTML = strong ? `<b>${text}</b>` : text; }
  function stop() { clearInterval(timer); timer = null; $("play").textContent = ep && !ep.done ? "Drive" : $("play").textContent; }
  function play() {
    if (timer) { stop(); $("play").textContent = "Drive"; return; }
    if (ep.done) { $("seed").value = (parseInt($("seed").value, 10) || 0) + 1; newRun(); }
    $("play").textContent = "Pause";
    timer = setInterval(tick, speedMs());
  }

  function drawScore() {
    const pct = (a, b) => (b ? Math.round((100 * a) / b) + "%" : "–");
    $("scoreBody").innerHTML = [["vi", "Value Iteration"], ["random", "Random"]].map(([k, name]) => {
      const t = tally[k];
      return `<tr><td>${name}</td><td>${t.n}</td><td>${pct(t.goal, t.n)}</td><td>${pct(t.hazard, t.n)}</td><td>${pct(t.no_fuel, t.n)}</td></tr>`;
    }).join("");
  }

  function batch() {
    for (const k of ["vi", "random"]) for (let i = 0; i < 500; i++) {
      const seed = 10000 + i, e = new FQ.Episode(seed), rr = FQ.rng(seed + 7919);
      while (!e.done) e.step(k === "vi" ? plan.pi[e.state()] : Math.floor(rr() * NA));
      tally[k].n++; tally[k][e.outcome]++;
    }
    drawScore();
    $("batchNote").textContent = "Seeds 10000–10499. The Python evaluation reports 91–93% for Value Iteration and 0% for random.";
  }

  // convergence sparkline, replayable
  function drawSweeps(upto) {
    const svg = $("sweeps"); svg.innerHTML = "";
    const d = plan.deltas, lg = d.map((v) => Math.log10(Math.max(v, 1e-7)));
    const hi = Math.max(...lg), lo = Math.log10(1e-7);
    const pts = lg.slice(0, upto).map((v, i) => `${8 + (i / (d.length - 1)) * 284},${6 + ((hi - v) / (hi - lo)) * 52}`);
    el("line", { x1: 8, x2: 292, y1: 6 + ((hi + 6) / (hi - lo)) * 52, y2: 6 + ((hi + 6) / (hi - lo)) * 52, stroke: "#d6cfbd", "stroke-dasharray": "3 3" }, svg);
    el("polyline", { points: pts.join(" "), fill: "none", stroke: "#1d2b24", "stroke-width": 2 }, svg);
    const t = el("text", { x: 292, y: 68, "text-anchor": "end", "font-size": 10, "font-family": "monospace", fill: "#5d6b62" }, svg);
    t.textContent = `sweep ${upto}/${d.length} · max change ${d[upto - 1].toExponential(1)}`;
  }
  function replan() {
    stop();
    const prev = overlay; overlay = "value";
    document.querySelector('input[name=overlay][value=value]').checked = true;
    const snaps = [];
    FQ.valueIteration(model, { onSweep: (k, delta, V) => { if (k <= 41) snaps.push(V); } });
    let k = 0;
    const iv = setInterval(() => {
      drawOverlay(snaps[k]); drawSweeps(k + 1);
      caption(`Planning sweep ${k + 1}: values spread back from the flag.`);
      if (++k >= snaps.length) { clearInterval(iv); drawOverlay(); caption("Planning done. Every cell now knows its best move for every fuel level."); }
    }, 90);
    void prev;
  }

  // ---------- wire up ----------
  $("play").onclick = play;
  $("step").onclick = () => { stop(); if (ep.done) newRun(); else tick(); };
  $("reset").onclick = newRun;
  $("seed").onchange = newRun;
  $("speed").oninput = () => { if (timer) { clearInterval(timer); timer = setInterval(tick, speedMs()); } };
  $("replan").onclick = replan;
  $("batch").onclick = batch;
  document.querySelectorAll("input[name=agent]").forEach((r) => r.onchange = () => { agentKind = r.value; newRun(); });
  document.querySelectorAll("input[name=overlay]").forEach((r) => r.onchange = () => { overlay = r.value; drawOverlay(); });
  document.addEventListener("keydown", (e) => {
    if (e.target.tagName === "INPUT") return;
    if (e.key === " ") { e.preventDefault(); play(); }
    if (e.key === "ArrowRight") $("step").click();
  });

  drawScore(); drawSweeps(plan.deltas.length); newRun();
})();
