# Pseudocode (from env.py)

```
TRANSITION(pos, fuel, mask, move):   # the one rule function, used by step and P
  cell <- pos + delta[move]
  if cell is off-grid or in WALLS: cell <- pos
  fuel <- fuel - 1
  if cell in HAZARDS: return cell, fuel, mask, -50, terminated
  if cell == GOAL:    return cell, fuel, mask, +100, terminated
  if cell in RECHARGE: fuel <- 15
  if fuel <= 0: return cell, 0, mask, -50, terminated
  reward <- -1
  if cell is an unpicked collectible: reward += 5; set its mask bit
  return cell, fuel, mask, reward, not terminated

RESET(): pos <- START; fuel <- 15; mask <- 0; t <- 0; return encode(state)

STEP(action):
  error if episode already over
  move <- random direction if rand() < 0.1 else action
  (pos, fuel, mask, reward, terminated) <- TRANSITION(state, move)
  t <- t + 1
  truncated <- not terminated and t >= 100
  return encode(state), reward, terminated or truncated, {truncated, outcome}

BUILD_P():
  for every state s and action a:
    if cell(s) is wall/hazard/goal or fuel(s) == 0: P[s][a] <- [(1, s, 0, done)]
    else for each direction d of 4:
      prob <- 0.1/4 + (0.9 if d == a else 0)
      (outcome) <- TRANSITION(s, d); merge equal outcomes by summing prob
```
