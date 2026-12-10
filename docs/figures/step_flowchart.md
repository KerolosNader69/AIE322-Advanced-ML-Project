# Flowchart of `step(action)`

Mirrors `FuelNavigatorEnv.step` and `_transition` in `env.py`.
Priority when several events coincide: hazard, goal, recharge, out of fuel.
Terminal rewards replace the -1 step cost. The collectible bonus is only reached on
non-terminal steps, after the fuel check.

```mermaid
flowchart TD
    A(["step(action)"]) --> B{"rand() < 0.1 (slip)?"}
    B -- yes --> C["move = uniformly random direction of 4"]
    B -- no --> D["move = action"]
    C --> E
    D --> E{"target cell outside grid or a wall?"}
    E -- yes --> F["stay in place"]
    E -- no --> G["move to target cell"]
    F --> H
    G --> H["fuel = fuel - 1"]
    H --> I{"cell is a hazard?"}
    I -- yes --> I2["reward = -50, terminated"]
    I -- no --> J{"cell is the goal?"}
    J -- yes --> J2["reward = +100, terminated"]
    J -- no --> K{"cell is a recharge station?"}
    K -- yes --> K2["fuel = 15"]
    K -- no --> L
    K2 --> L{"fuel <= 0?"}
    L -- yes --> L2["reward = -50, terminated (out of fuel)"]
    L -- no --> M["reward = -1"]
    M --> N{"collectible not yet picked up?"}
    N -- yes --> N2["reward += 5, set its mask bit"]
    N -- no --> O
    N2 --> O["t = t + 1"]
    I2 --> O
    J2 --> O
    L2 --> O
    O --> P{"not terminated and t >= 100?"}
    P -- yes --> P2["truncated = true"]
    P -- no --> Q
    P2 --> Q(["return state, reward, done, info"])
```
