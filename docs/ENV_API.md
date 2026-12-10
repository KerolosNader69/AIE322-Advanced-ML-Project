# Fuel Navigator: Environment API (v1.0)

## Changes log
Any change to the rules, layout, rewards or constants **must** bump the version below and add a line here.

| Version | Date       | Change |
|---------|------------|--------|
| v1.0    | 2026-12-10 | First release: 8x8 layout, 3 collectible-mask bits (one per collectible), `P` model, `info` dict. |

2026-12-10: docs only, no version bump (added "Known rule details").

## Quick start
```python
from env import FuelNavigatorEnv
env = FuelNavigatorEnv(seed=0); s, done = env.reset(), False
while not done:
    s, r, done, info = env.step(env.rng.integers(env.n_actions))  # random action
print(env.decode(s), r, info)   # last state, last reward, {'truncated': ..., 'outcome': ...}
```

## State
A state is the tuple `(row, col, fuel, mask)`:

| Field | Range | Meaning |
|-------|-------|---------|
| row   | 0..7  | grid row, 0 = top |
| col   | 0..7  | grid column, 0 = left |
| fuel  | 0..15 | remaining fuel; starts at 15 |
| mask  | 0..7  | 3 bits, bit *i* set once collectible *i* (order of `COLLECTIBLES`) has been picked up |

`mask` is an addition to the (row, col, fuel) of the original spec: without it a collectible's "pays once" rule cannot be represented in `P`.

**The integer encoding is what tabular methods should use.** `n_states = 8 * 8 * 16 * 8 = 8192`.
```python
s = env.encode(row, col, fuel, mask=0)   # tuple fields -> int in [0, 8192)
row, col, fuel, mask = env.decode(s)     # int -> tuple
```
`reset()` and `step()` already return the integer. `encode` takes the four fields as separate arguments; for a tuple use `env.encode(*state)`. Wall cells have valid indices but an episode never occupies them. Goal and hazard cells are entered in an episode, and entering one ends it. Fuel-out and timeout states are reached through fuel and step limits.

## Actions
`n_actions = 4`

| Action | Direction | (d_row, d_col) |
|--------|-----------|----------------|
| 0 | up    | (-1, 0) |
| 1 | down  | (+1, 0) |
| 2 | left  | (0, -1) |
| 3 | right | (0, +1) |

The intended move succeeds with probability 0.9. With probability 0.1 the agent slips to a uniformly random neighbour (all 4 directions, so it can coincide with the intended one). The intended direction therefore has probability 0.925 and each other direction 0.025. Moving into a wall or off the grid leaves the agent in place (it still costs fuel).

## Transition model `P`
`env.P[state][action]` is a list of `(prob, next_state, reward, done)`. Outcomes with the same `(next_state, reward, done)` are merged. Terminal and wall-cell states are absorbing: `[(1.0, s, 0.0, True)]`. `P` and `step()` call the same rule function (`_transition`), so they cannot disagree. The 100-step limit is **not** in `P` (it needs the step count); `done` in `P` means a real termination only.

Example, `env.P[env.encode(0, 0, 15, 0)][3]` (start state, action right):
```
(0.925, (0, 1, 14, 0), -1, False)    # intended move: right
(0.050, (0, 0, 14, 0), -1, False)    # slip up or left: bump the edge, stay in place
(0.025, (1, 0, 14, 0), -1, False)    # slip down
```
(Next states shown decoded as `(row, col, fuel, mask)`; in `P` they are integers. The start state is integer 120.)

## Rewards and termination
All values are constants in `env.py`.

| Event | Reward | Ends episode |
|-------|--------|--------------|
| ordinary step | -1 (`R_STEP`) | no |
| first pickup of a collectible | +5 (`R_COLLECT`) on top of the step cost, so +4 net | no |
| goal reached | +100 (`R_GOAL`) | yes |
| hazard entered | -50 (`R_HAZARD`) | yes |
| fuel reaches 0 before the goal | -50 (`R_NO_FUEL`) | yes |
| 100 steps elapsed | none extra | yes (truncated) |

- Every step costs 1 fuel (also a bump into a wall). A recharge station sets fuel to 15, applied after the fuel cost.
- **Priority when several things happen on one step:** hazard, then goal, then recharge, then out-of-fuel. Landing on the goal or a recharge station with the last unit of fuel is therefore not a failure.
- **Terminal rewards replace the -1 step cost** (the goal step gives exactly +100, a hazard step exactly -50). The collectible bonus applies only to non-terminal steps.
- A real termination takes precedence over the step limit.

## `info` dict
`step()` returns `info = {"truncated": bool, "outcome": str | None}`.

| `outcome` | Meaning |
|-----------|---------|
| `"goal"` | goal reached |
| `"hazard"` | hazard entered |
| `"no_fuel"` | fuel reached 0 |
| `"timeout"` | step limit hit (`truncated` is `True`) |
| `None` | episode still running |

`truncated` is `True` only for the step-limit ending. Calling `step()` after `done` raises `RuntimeError`.

## Known rule details
- **Bumping a wall on a recharge station refuels.** A move into a wall (or off the grid) leaves the agent in place, and that counts as stepping on the cell it stands on. If that cell is a recharge station, fuel is reset to 15.
  - The current layout does not exploit this. Arriving on a station always sets fuel to 15, so the agent is never on a station with less than 15 fuel, and a bump there gains nothing. The optimal policy moves off the stations (down from (3,4), right from (5,6)); stays on a station in simulation come from random slips into the wall.
  - Both current stations already touch a wall: (3,4) is next to the wall at (3,5), and (5,6) is next to the wall at (5,5). A layout change can make the rule matter, for example by moving a wall or a station, or by placing a station on the grid edge. Any layout change that puts a station next to a wall or an edge must be re-checked with `scripts/check_design.py` (and the reference numbers below updated if they move).

## Constants: do not change without telling the team
Changing any of these invalidates the reference numbers below and everyone's results. Bump the version and log it.

- **Layout** (`env.py`): start (0, 0); goal (7, 7); walls (1,3) (2,3) (3,5) (4,2) (5,5) (6,3); hazards (1,5) (3,1) (4,6) (6,5); collectibles (2,6) (5,1) (1,4); recharge (3,4) (5,6).
- **`GAMMA = 0.95`**. It lives in `env.py` and is not used by the env logic itself; import it.
- **`MAX_FUEL = 15`** (start fuel and recharge value).
- **`MAX_STEPS = 100`** (step limit). Also `SLIP_PROB = 0.1` and the reward constants above.

## Reference numbers
From `scripts/check_design.py` (Value Iteration on `P`, gamma = 0.95, stop when max change < 1e-6):

| Quantity | Value |
|----------|-------|
| VI sweeps | 41 |
| V(start, fuel 15, mask 0) | 34.806 |
| Success rate of the greedy policy, 1000 episodes with seeds 0..999 | 92.6% |
| Average reward (same runs) | 79.62 |

Use these to check your own DP code. **RL methods must be evaluated on different seeds** (for example 1000 and up, not 0 to 999) so that evaluation does not reuse the episodes that produced the reference numbers. Run `python scripts/teammate_smoke_test.py` after pulling to confirm your copy of the environment works.
