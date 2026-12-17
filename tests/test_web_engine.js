// node tests/test_web_engine.js : the browser engine must match the Python DP results.
const assert = require("assert");
const fs = require("fs");
const path = require("path");
const FQ = require("../web/engine.js");
const summary = JSON.parse(fs.readFileSync(path.join(__dirname, "..", "agents", "dp_summary.json"), "utf8"));

const vi = FQ.valueIteration(FQ.buildModel());
const vStart = vi.V[FQ.encode(0, 0, FQ.MAX_FUEL, 0)];
assert.strictEqual(vi.sweeps, summary.sweeps, `sweeps ${vi.sweeps} != ${summary.sweeps}`);
assert.ok(Math.abs(vStart - summary.V_start) < 1e-4, `V_start ${vStart} != ${summary.V_start}`);

// Rule spot checks mirroring tests/test_env.py.
let t = FQ.transition(0, 2, 5, 0, 3);            // right into wall (1,3)? no: (0,3) is open
assert.deepStrictEqual([t.r, t.c, t.f, t.reward], [0, 3, 4, -1]);
t = FQ.transition(2, 2, 5, 0, 3);                // (2,3) is a wall: stay put, still pay fuel
assert.deepStrictEqual([t.r, t.c, t.f], [2, 2, 4]);
t = FQ.transition(2, 4, 1, 0, 1);                // last fuel onto recharge (3,4) refills
assert.deepStrictEqual([t.f, t.done], [FQ.MAX_FUEL, false]);
t = FQ.transition(0, 5, 5, 0, 1);                // into hazard (1,5)
assert.deepStrictEqual([t.reward, t.done, t.outcome], [-50, true, "hazard"]);
t = FQ.transition(0, 6, 1, 0, 3);                // ordinary step that empties the tank
assert.deepStrictEqual([t.reward, t.outcome], [-50, "no_fuel"]);

// Greedy rollouts succeed most of the time (Python reports 92.6% on seeds 0..999).
let wins = 0;
for (let seed = 0; seed < 1000; seed++) {
  const ep = new FQ.Episode(seed);
  while (!ep.done) ep.step(vi.pi[ep.state()]);
  if (ep.outcome === "goal") wins++;
}
assert.ok(wins > 880 && wins < 970, `success ${wins}/1000`);
console.log(`ok: sweeps=${vi.sweeps} V_start=${vStart.toFixed(6)} greedy success=${wins / 10}%`);
