# FuelQuest

FuelQuest is a reinforcement learning project about navigating a stochastic grid world with a limited fuel supply. The agent must reach the goal while avoiding hazards, collecting rewards, and deciding when a detour to refuel is worthwhile.

**Live demo:** https://refuel-reach.vercel.app (runs entirely in the browser)

![The Value Iteration agent driving to the flag, slipping once and refuelling on the way](docs/figures/web_demo.gif)

The web demo in `web/` ports the rules from `env.py` and Value Iteration from `agents/dp.py` to plain JavaScript. It reproduces the Python result exactly (41 sweeps, V(start) = 34.806), which `node tests/test_web_engine.js` checks. In the page you can watch the agent drive, switch to a random driver, see the policy arrows change as fuel drops, replay the 41 planning sweeps, and simulate 500 runs per agent.

## Project Overview

The project compares three reinforcement learning methods in the same environment:

- **Value Iteration** — a model-based Dynamic Programming method that uses the known transition model.
- **Q-learning** — a model-free, off-policy Temporal-Difference method using epsilon-greedy exploration.
- **REINFORCE** — a Monte Carlo policy-gradient method with a moving-average baseline.

A random agent is included as a baseline. All methods use the same grid, rewards, random seeds, and evaluation protocol so their results can be compared fairly.

## Environment

The environment is an 8 × 8 grid with walls, hazards, collectible rewards, recharge stations, and a goal. The agent's state includes its row, column, and remaining fuel.

- **Actions:** Up, down, left, and right
- **Fuel:** Starts at up to 15 units; each move uses 1 unit. A recharge station restores fuel to 15.
- **Stochastic movement:** The intended move succeeds with probability 0.9. With probability 0.1, the agent slips to a random neighboring cell.
- **Walls:** Moving into a wall leaves the agent in place.
- **Episode limit:** 100 steps
- **Discount factor:** 0.95

### Rewards and Termination

| Event | Reward |
|---|---:|
| Each step | -1 |
| First pickup of a collectible | +5 |
| Reach the goal | +100 |
| Enter a hazard | -50 |
| Run out of fuel before reaching the goal | -50 |

An episode ends when the agent reaches the goal, enters a hazard, runs out of fuel, or reaches the 100-step limit.

## Project Structure

```text
.
├── env.py                 # Grid environment and transition logic
├── agents/
│   ├── dp.py               # Value Iteration
│   ├── qlearning.py        # Q-learning
│   └── reinforce.py        # REINFORCE policy gradient
├── evaluate.py             # Shared greedy evaluation for all methods (writes results/)
├── viz.py                  # Pygame grid, fuel gauge and agent path
├── web/                    # Browser demo: engine.js (rules + Value Iteration), app.js, index.html
├── scripts/
│   ├── tune_rl.py          # Hyperparameter search on validation seeds
│   └── make_convergence.py # Convergence plot from training logs
└── tests/
```

The structure above follows the project design. Update it if the repository uses different filenames or folders.

## Setup

The project uses Python, NumPy, and Pygame. From the repository directory, create and activate a virtual environment, then install the dependencies:

```bash
python -m venv .venv
```

Activate it, then run:

```bash
python -m pip install numpy pygame
```

## Running the Project

```bash
python -m agents.dp           # Value Iteration + its checks
python -m agents.qlearning    # Q-learning, logs to agents/logs/
python -m agents.reinforce    # REINFORCE, logs to agents/logs/
python evaluate.py            # shared evaluation -> results/
python -m scripts.make_convergence
python viz.py --policy dp     # Pygame window (SPACE = new seed, N = next policy)
python -m http.server -d web  # web demo at http://localhost:8000
node tests/test_web_engine.js # web engine matches the Python DP
```

## Training Configuration

The design report specifies the following initial settings:

| Setting | Value |
|---|---:|
| Q-learning learning rate | 0.1 |
| Q-learning exploration | 1.0 decayed to 0.05 |
| REINFORCE learning rate | 0.02 (tuned; spec default 0.01) |
| Value Iteration convergence threshold | 1e-6 |
| Training episodes for Q-learning and REINFORCE | 5,000 per run |
| Random seeds | 5 |
| Evaluation episodes | 100 per seed, seeds 1000-1099 |

These are design settings and may change as the implementation is tuned.

## Evaluation

Each trained policy is evaluated greedily on 100 held-out episodes using fixed evaluation seeds that are not used for training or model selection. The planned metrics are:

- Average total reward per episode, reported as mean and standard deviation across seeds
- Goal success rate
- Fuel-out rate
- Training reward curve with a 100-episode moving average
- Training time per run

## Results

Evaluation: greedy policy, 100 episodes on each of 5 held-out seeds (evaluation seeds 1000-1099, never used for training or tuning). Mean ± std across the 5 training seeds (5 blocks of 20 episodes for the random baseline). Produced by `python evaluate.py`.

| Method | Average reward | Success rate | Fuel-out rate | Training time (s) |
|---|---:|---:|---:|---:|
| Value Iteration | 77.39 ± 0.00 | 91.0% ± 0.0 | 0.0% | 0.03 |
| Q-learning | -0.24 ± 34.89 | 40.0% ± 20.1 | 43.8% | 0.25 |
| REINFORCE | 48.21 ± 14.34 | 78.8% ± 8.5 | 7.6% | 1.55 |
| Q-learning (20,000 episodes) | 54.62 ± 7.99 | 75.6% ± 5.7 | 11.2% | 1.23 |
| Random baseline | -62.18 ± 0.35 | 0.0% ± 0.0 | 64.0% | N/A |

Notes:
- The DP reference of 92.6% in `docs/ENV_API.md` is on seeds 0-999. On seeds 1000-1099 DP scores 91.0%.
- Q-learning at the specified 5,000 episodes has not converged (see `docs/figures/convergence.png`). The 20,000-episode row is a sensitivity check, not the specified run.
- Hyperparameters were chosen on validation seeds 500-599 (`python -m scripts.tune_rl`, results in `agents/tuned_config.json`).

![Training convergence](docs/figures/convergence.png)

## Limitations

- The environment is small and uses fixed hazards and recharge stations.
- Tabular Q-learning may require many episodes to visit enough states.
- Results depend on reward values and hyperparameters.
- Policy-gradient results can vary because of high variance.

## Contributors

| Member | Responsibilities |
|---|---|
| Kerolos Nader | Environment design and implementation (`env.py`), Dynamic Programming / Value Iteration (`agents/dp.py`), figures, and teammate documentation (`docs/ENV_API.md`) |
| Youssef Moharm | Q-learning (`agents/qlearning.py`), REINFORCE policy gradient (`agents/reinforce.py`), and training logs |
| Rodina Hassan | Evaluation protocol (`evaluate.py`), plots and convergence curves, Pygame visualization (`viz.py`), and report sections 5 to 7 |

## License

No license has been selected yet. Until a license is added, others do not automatically have permission to reuse, modify, or distribute this code.
