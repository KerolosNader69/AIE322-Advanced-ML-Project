# Fuel Navigator

An 8x8 stochastic gridworld for tabular RL and Dynamic Programming.

```
pip install -r requirements.txt
pytest
python run_random.py
```

## Rules (all implemented once in `FuelNavigatorEnv._transition`)
- Actions: 0=up, 1=down, 2=left, 3=right. Intended move succeeds w.p. 0.9; w.p. 0.1 the agent
  slips to a uniformly random neighbour. Walls / grid edge leave the agent in place.
- Each step costs 1 fuel (start fuel 15). Recharge stations set fuel to 15.
- Rewards: step -1; first collectible +5 (on top of the step cost, so +4 net); goal +100;
  hazard -50; fuel 0 before the goal -50. Terminal rewards replace the -1 step cost.
- Priority when several things happen on one step: hazard > goal > recharge > out of fuel.
- Episode ends on goal, hazard, empty fuel, or 100 steps (`info["truncated"] = True`).
- `GAMMA = 0.95` is a module constant in `env.py`.

## Interface
`reset() -> state`, `step(a) -> (state, reward, done, info)`, `n_states`, `n_actions`,
and `P[s][a] = [(prob, next_state, reward, done), ...]`. `P` is built by calling the same
`_transition` function that `step()` uses, so DP and the simulator cannot disagree.
`info` has `truncated` (bool) and `outcome` (`goal`/`hazard`/`no_fuel`/`timeout`/`None`).

## Two deliberate deviations from the written spec
1. **State includes a collected-collectibles bitmask.** A state is `(row, col, fuel, mask)`,
   so `n_states = 8*8*16*8 = 8192` (not 1024). Without it, "pays once, then the cell is
   empty" cannot be represented in `P`, and a DP policy would farm the +5 forever.
2. **The 100-step limit is not in `P`.** It needs the step count in the state; it is applied
   by `step()` only. With gamma = 0.95 the effect on DP is negligible.

Editing the level: change `WALLS`, `HAZARDS`, `COLLECTIBLES`, `RECHARGE`, `START`, `GOAL`
at the top of `env.py` (`test_layout_is_valid` checks counts, overlaps and reachability).
