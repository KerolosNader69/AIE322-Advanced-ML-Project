"""Fuel Navigator: a small stochastic gridworld for tabular RL / Dynamic Programming.

Design principle
----------------
ALL game rules live in ONE function, `FuelNavigatorEnv._transition`.
Both the simulator (`step`) and the transition model (`P`) call it, so Dynamic
Programming and sampled experience cannot disagree.

State
-----
The spec's state is (row, col, fuel). To keep the process Markov we also track
WHICH collectibles were already picked up (a 3-bit mask), because a collectible
pays only once. Without it, P (a pure function of the state) could not represent
"the cell becomes empty", and a DP policy would learn to farm the +5 forever.
So a full state is (row, col, fuel, collected_mask) and is encoded as one int.
"""

import numpy as np

# --------------------------------------------------------------------------
# Constants (all easy to change)
# --------------------------------------------------------------------------
GAMMA = 0.95  # Discount factor. Kept here, NOT in the env logic; DP/RL code imports it.

GRID_SIZE = 8          # 8 x 8 grid, rows/cols 0-indexed
MAX_FUEL = 15          # fuel ranges 0..15; also the value a recharge station sets
MAX_STEPS = 100        # episode time limit (truncation)
SLIP_PROB = 0.1        # prob. of slipping to a uniformly random neighbour

# Layout map: edit these sets to change the level. Cells are (row, col).
START = (0, 0)
GOAL = (7, 7)
WALLS = frozenset({(1, 3), (2, 3), (3, 5), (4, 2), (5, 5), (6, 3)})        # 6 walls
HAZARDS = frozenset({(1, 5), (3, 1), (4, 6), (6, 5)})                      # 4 hazards
COLLECTIBLES = ((2, 6), (5, 1), (1, 4))                                    # 3 (ordered: index = mask bit)
RECHARGE = frozenset({(3, 4), (5, 6)})                                     # 2 stations

# Reward values
R_STEP = -1            # every ordinary step
R_COLLECT = 5          # first pickup of a collectible (added on top of the step cost)
R_GOAL = 100           # reaching the goal
R_HAZARD = -50         # entering a hazard
R_NO_FUEL = -50        # fuel hits 0 before the goal

# Actions: 0=up, 1=down, 2=left, 3=right  ->  (d_row, d_col)
ACTIONS = {0: (-1, 0), 1: (1, 0), 2: (0, -1), 3: (0, 1)}
N_ACTIONS = 4


class FuelNavigatorEnv:
    def __init__(self, seed=None):
        # Seeded generator -> same seed gives the same sequence of states.
        self.rng = np.random.default_rng(seed)
        self._n_collect = len(COLLECTIBLES)
        self._n_masks = 1 << self._n_collect
        self._n_states = GRID_SIZE * GRID_SIZE * (MAX_FUEL + 1) * self._n_masks

        # Current episode variables (set properly by reset()).
        self._pos = START
        self._fuel = MAX_FUEL
        self._mask = 0
        self._t = 0
        self._done = True

        # Build the full transition model once, from the same rules as step().
        self.P = self._build_P()

    # ------------------------------------------------------------------
    # Properties and state encoding
    # ------------------------------------------------------------------
    @property
    def n_states(self):
        return self._n_states

    @property
    def n_actions(self):
        return N_ACTIONS

    def encode(self, row, col, fuel, mask=0):
        """(row, col, fuel, collected_mask) -> integer in [0, n_states)."""
        return ((row * GRID_SIZE + col) * (MAX_FUEL + 1) + fuel) * self._n_masks + mask

    def decode(self, s):
        """Inverse of encode: integer -> (row, col, fuel, mask)."""
        s, mask = divmod(s, self._n_masks)
        s, fuel = divmod(s, MAX_FUEL + 1)
        row, col = divmod(s, GRID_SIZE)
        return row, col, fuel, mask

    # ------------------------------------------------------------------
    # The single source of truth for the rules
    # ------------------------------------------------------------------
    @staticmethod
    def _transition(pos, fuel, mask, move):
        """Apply ONE physical move (an action index 0..3 AFTER any slip).

        Returns (new_pos, new_fuel, new_mask, reward, terminated).
        Deterministic: randomness (slipping) is handled by the callers.
        """
        # Rule 1: movement. Walls and the grid edge block the move (agent stays put).
        dr, dc = ACTIONS[move]
        r, c = pos[0] + dr, pos[1] + dc
        if not (0 <= r < GRID_SIZE and 0 <= c < GRID_SIZE) or (r, c) in WALLS:
            r, c = pos
        new_pos = (r, c)

        # Rule 2: every step costs 1 fuel.
        new_fuel = fuel - 1

        # Rule 3: terminal events. Their reward REPLACES the -1 step cost
        # (so reaching the goal yields exactly +100, a hazard exactly -50).
        # Priority: hazard > goal > recharge > out-of-fuel, so a step that lands on the
        # goal or a recharge station with the last unit of fuel is not a failure.
        if new_pos in HAZARDS:
            return new_pos, new_fuel, mask, R_HAZARD, True
        if new_pos == GOAL:
            return new_pos, new_fuel, mask, R_GOAL, True

        # Rule 4: recharge station refills the tank (applied after the fuel cost).
        if new_pos in RECHARGE:
            new_fuel = MAX_FUEL

        # Rule 5: running out of fuel before reaching the goal ends the episode.
        if new_fuel <= 0:
            return new_pos, 0, mask, R_NO_FUEL, True

        # Rule 6: ordinary step costs -1; first pickup of a collectible adds +5,
        # then the cell is "empty" (its mask bit is set, so it never pays again).
        reward = R_STEP
        if new_pos in COLLECTIBLES:
            bit = 1 << COLLECTIBLES.index(new_pos)
            if not mask & bit:
                reward += R_COLLECT
                mask |= bit
        return new_pos, new_fuel, mask, reward, False

    # ------------------------------------------------------------------
    # Transition model for Dynamic Programming
    # ------------------------------------------------------------------
    def _build_P(self):
        """P[s][a] = list of (prob, next_state, reward, done).

        Stochastic movement: the intended move happens w.p. 0.9; w.p. 0.1 the agent
        slips to one of the 4 neighbours chosen uniformly (which can coincide with
        the intended direction). So each direction d has probability
            0.1/4 + (0.9 if d == action else 0).
        Outcomes that lead to the same (next_state, reward, done) are merged.

        NOTE: the 100-step time limit is NOT in P (that would need the step count in
        the state). It is handled in step() only, via info['truncated'].
        """
        P = {}
        for s in range(self._n_states):
            row, col, fuel, mask = self.decode(s)
            pos = (row, col)
            # Terminal / unreachable states are absorbing with zero reward, so
            # value iteration can sweep over every integer state safely.
            absorbing = (pos in WALLS or pos in HAZARDS or pos == GOAL or fuel == 0)
            P[s] = {}
            for a in range(N_ACTIONS):
                if absorbing:
                    P[s][a] = [(1.0, s, 0.0, True)]
                    continue
                merged = {}
                for d in range(N_ACTIONS):
                    prob = SLIP_PROB / N_ACTIONS + (1 - SLIP_PROB if d == a else 0.0)
                    new_pos, new_fuel, new_mask, reward, done = self._transition(pos, fuel, mask, d)
                    ns = self.encode(new_pos[0], new_pos[1], new_fuel, new_mask)
                    key = (ns, reward, done)
                    merged[key] = merged.get(key, 0.0) + prob
                P[s][a] = [(p, ns, r, done) for (ns, r, done), p in merged.items()]
        return P

    # ------------------------------------------------------------------
    # Simulator
    # ------------------------------------------------------------------
    def reset(self):
        """Start a new episode at START with full fuel. Returns the integer state."""
        self._pos = START
        self._fuel = MAX_FUEL
        self._mask = 0
        self._t = 0
        self._done = False
        return self._state()

    def step(self, action):
        """Sample one transition. Returns (next_state, reward, done, info)."""
        if self._done:
            raise RuntimeError("Episode is over; call reset().")
        if action not in ACTIONS:
            raise ValueError(f"Invalid action {action!r}; expected 0..3.")

        # Stochastic movement: slip w.p. 0.1 to a uniformly random neighbour.
        if self.rng.random() < SLIP_PROB:
            move = int(self.rng.integers(N_ACTIONS))
        else:
            move = action

        # Same rule function that built P.
        self._pos, self._fuel, self._mask, reward, terminated = self._transition(
            self._pos, self._fuel, self._mask, move)
        self._t += 1

        # Step limit: separate flag. A real termination takes precedence.
        truncated = (not terminated) and self._t >= MAX_STEPS
        self._done = terminated or truncated

        if terminated:
            if self._pos == GOAL:
                outcome = "goal"
            elif self._pos in HAZARDS:
                outcome = "hazard"
            else:
                outcome = "no_fuel"
        else:
            outcome = "timeout" if truncated else None
        info = {"truncated": truncated, "outcome": outcome}
        return self._state(), reward, self._done, info

    def _state(self):
        return self.encode(self._pos[0], self._pos[1], self._fuel, self._mask)

    def set_state(self, row, col, fuel, mask=0, t=0):
        """Place the agent in an arbitrary state (for tests/debugging). Returns the state."""
        self._pos, self._fuel, self._mask, self._t, self._done = (row, col), fuel, mask, t, False
        return self._state()
