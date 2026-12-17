// FuelQuest engine for the browser. A line-for-line port of env.py (rules) and
// agents/dp.py (Value Iteration) so the web demo plays the same game the Python
// agents were trained on. tests/test_web_engine.js checks V(start) and the sweep
// count against agents/dp_summary.json.
(function (root) {
  "use strict";
  const GAMMA = 0.95, N = 8, MAX_FUEL = 15, MAX_STEPS = 100, SLIP = 0.1;
  const START = [0, 0], GOAL = [7, 7];
  const key = (r, c) => r * N + c;
  const set = (cells) => new Set(cells.map(([r, c]) => key(r, c)));
  const WALLS = set([[1, 3], [2, 3], [3, 5], [4, 2], [5, 5], [6, 3]]);
  const HAZARDS = set([[1, 5], [3, 1], [4, 6], [6, 5]]);
  const COLLECTIBLES = [[2, 6], [5, 1], [1, 4]];
  const RECHARGE = set([[3, 4], [5, 6]]);
  const R = { step: -1, collect: 5, goal: 100, hazard: -50, noFuel: -50 };
  const ACTIONS = [[-1, 0], [1, 0], [0, -1], [0, 1]]; // up, down, left, right
  const NA = 4, NM = 1 << COLLECTIBLES.length;
  const NS = N * N * (MAX_FUEL + 1) * NM;
  const collectIndex = new Map(COLLECTIBLES.map(([r, c], i) => [key(r, c), i]));

  const encode = (r, c, f, m) => ((r * N + c) * (MAX_FUEL + 1) + f) * NM + m;
  function decode(s) {
    const m = s % NM; s = (s - m) / NM;
    const f = s % (MAX_FUEL + 1); s = (s - f) / (MAX_FUEL + 1);
    return [Math.floor(s / N), s % N, f, m];
  }

  // Same rule order as FuelNavigatorEnv._transition.
  function transition(r0, c0, fuel, mask, move) {
    let r = r0 + ACTIONS[move][0], c = c0 + ACTIONS[move][1];
    if (r < 0 || r >= N || c < 0 || c >= N || WALLS.has(key(r, c))) { r = r0; c = c0; }
    let f = fuel - 1;
    const k = key(r, c);
    if (HAZARDS.has(k)) return { r, c, f, m: mask, reward: R.hazard, done: true, outcome: "hazard" };
    if (r === GOAL[0] && c === GOAL[1]) return { r, c, f, m: mask, reward: R.goal, done: true, outcome: "goal" };
    if (RECHARGE.has(k)) f = MAX_FUEL;
    if (f <= 0) return { r, c, f: 0, m: mask, reward: R.noFuel, done: true, outcome: "no_fuel" };
    let reward = R.step, m = mask, picked = false;
    if (collectIndex.has(k)) {
      const bit = 1 << collectIndex.get(k);
      if (!(m & bit)) { reward += R.collect; m |= bit; picked = true; }
    }
    return { r, c, f, m, reward, done: false, outcome: null, picked };
  }

  function absorbing(r, c, f) {
    const k = key(r, c);
    return WALLS.has(k) || HAZARDS.has(k) || (r === GOAL[0] && c === GOAL[1]) || f === 0;
  }

  // Flattened model: for each (s, a) the 4 physical moves with their probabilities.
  function buildModel() {
    const next = new Int32Array(NS * NA * NA), rew = new Float64Array(NS * NA * NA);
    const cont = new Float64Array(NS * NA * NA), prob = new Float64Array(NS * NA * NA);
    const absorb = new Uint8Array(NS);
    for (let s = 0; s < NS; s++) {
      const [r, c, f, m] = decode(s);
      if (absorbing(r, c, f)) { absorb[s] = 1; continue; }
      for (let a = 0; a < NA; a++) for (let d = 0; d < NA; d++) {
        const i = (s * NA + a) * NA + d, t = transition(r, c, f, m, d);
        prob[i] = SLIP / NA + (d === a ? 1 - SLIP : 0);
        next[i] = encode(t.r, t.c, t.f, t.m); rew[i] = t.reward; cont[i] = t.done ? 0 : 1;
      }
    }
    return { next, rew, cont, prob, absorb };
  }

  // Synchronous Value Iteration, as in agents/dp.py. onSweep(k, delta) lets the UI animate it.
  function valueIteration(model, { theta = 1e-6, onSweep } = {}) {
    let V = new Float64Array(NS);
    const pi = new Uint8Array(NS), Q = new Float64Array(NS * NA);
    const deltas = [];
    const qOf = (Vk) => {
      for (let s = 0; s < NS; s++) for (let a = 0; a < NA; a++) {
        let q = 0;
        if (!model.absorb[s]) for (let d = 0; d < NA; d++) {
          const i = (s * NA + a) * NA + d;
          q += model.prob[i] * (model.rew[i] + GAMMA * model.cont[i] * Vk[model.next[i]]);
        }
        Q[s * NA + a] = q;
      }
    };
    for (let k = 0; k < 10000; k++) {
      qOf(V);
      const V2 = new Float64Array(NS);
      let delta = 0;
      for (let s = 0; s < NS; s++) {
        let best = -Infinity;
        for (let a = 0; a < NA; a++) best = Math.max(best, Q[s * NA + a]);
        V2[s] = best; delta = Math.max(delta, Math.abs(best - V[s]));
      }
      V = V2; deltas.push(delta);
      if (onSweep) onSweep(k + 1, delta, V);
      if (delta < theta) break;
    }
    qOf(V);
    for (let s = 0; s < NS; s++) {
      let ba = 0;
      for (let a = 1; a < NA; a++) if (Q[s * NA + a] > Q[s * NA + ba]) ba = a;
      pi[s] = ba;
    }
    return { V, pi, Q, sweeps: deltas.length, deltas };
  }

  // Small seeded PRNG (mulberry32) so a seed replays the same slips.
  function rng(seed) {
    let t = seed >>> 0;
    return () => {
      t += 0x6D2B79F5; let x = t;
      x = Math.imul(x ^ (x >>> 15), x | 1);
      x ^= x + Math.imul(x ^ (x >>> 7), x | 61);
      return ((x ^ (x >>> 14)) >>> 0) / 4294967296;
    };
  }

  class Episode {
    constructor(seed) { this.rand = rng(seed); this.reset(); }
    reset() { [this.r, this.c] = START; this.f = MAX_FUEL; this.m = 0; this.t = 0; this.total = 0; this.done = false; this.outcome = null; return this.state(); }
    state() { return encode(this.r, this.c, this.f, this.m); }
    step(action) {
      const slipped = this.rand() < SLIP;
      const move = slipped ? Math.floor(this.rand() * NA) : action;
      const t = transition(this.r, this.c, this.f, this.m, move);
      Object.assign(this, { r: t.r, c: t.c, f: t.f, m: t.m });
      this.t++; this.total += t.reward;
      this.done = t.done || this.t >= MAX_STEPS;
      this.outcome = t.done ? t.outcome : (this.t >= MAX_STEPS ? "timeout" : null);
      return { ...t, slipped, move, action };
    }
  }

  const api = { GAMMA, N, MAX_FUEL, MAX_STEPS, SLIP, START, GOAL, WALLS, HAZARDS, COLLECTIBLES, RECHARGE,
    R, ACTIONS, NA, NS, NM, key, encode, decode, transition, buildModel, valueIteration, rng, Episode };
  if (typeof module !== "undefined" && module.exports) module.exports = api; else root.FuelQuest = api;
})(typeof window !== "undefined" ? window : globalThis);
