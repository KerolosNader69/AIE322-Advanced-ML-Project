# FuelQuest

FuelQuest is a reinforcement learning project about navigating a stochastic grid world with a limited fuel supply. The agent must reach the goal while avoiding hazards, collecting rewards, and deciding when a detour to refuel is worthwhile.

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
├── train.py                # Training loops and episode logs
├── evaluate.py             # Greedy evaluation on held-out episodes
└── viz.py                  # Pygame grid visualization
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

The exact commands depend on the implementation. If the files follow the structure above, typical commands may look like:

```bash
python train.py
python evaluate.py
python viz.py
```

Adjust these commands to match the actual command-line options and entry points in the repository.

## Training Configuration

The design report specifies the following initial settings:

| Setting | Value |
|---|---:|
| Q-learning learning rate | 0.1 |
| Q-learning exploration | 1.0 decayed to 0.05 |
| REINFORCE learning rate | 0.01 |
| Value Iteration convergence threshold | 1e-6 |
| Training episodes for Q-learning and REINFORCE | 5,000 per run |
| Random seeds | 5 |
| Evaluation episodes | 100 per seed |

These are design settings and may change as the implementation is tuned.

## Evaluation

Each trained policy is evaluated greedily on 100 held-out episodes using fixed evaluation seeds that are not used for training or model selection. The planned metrics are:

- Average total reward per episode, reported as mean and standard deviation across seeds
- Goal success rate
- Fuel-out rate
- Training reward curve with a 100-episode moving average
- Training time per run

## Results

Results have not yet been added. Fill in this table after running the experiments.

| Method | Average reward | Success rate | Fuel-out rate | Training time (s) |
|---|---:|---:|---:|---:|
| Value Iteration | TBD | TBD | TBD | TBD |
| Q-learning | TBD | TBD | TBD | TBD |
| REINFORCE | TBD | TBD | TBD | TBD |
| Random baseline | TBD | TBD | TBD | N/A |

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
| Rehab Ali | Evaluation protocol (`evaluate.py`), plots and convergence curves, Pygame visualization (`viz.py`), and report sections 5 to 7 |

## License

No license has been selected yet. Until a license is added, others do not automatically have permission to reuse, modify, or distribute this code.
