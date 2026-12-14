# Team Contribution Log

Project: FuelQuest (Fuel-Limited Navigator), AIE322 Advanced Machine Learning.

Each member's tasks and the evidence for them. Evidence is the file paths in the repository and the commit hashes on `main`.

## Member 1: Kerolos Nader

**Tasks**
- Designed the environment as an RL problem: states, actions, transitions, rewards, termination, and assumptions (report section 2).
- Implemented the environment in `env.py` with `reset()`, `step()`, the transition model `P`, and the `encode`/`decode` helpers.
- Implemented Dynamic Programming (Value Iteration) from scratch in `agents/dp.py`.
- Wrote the tests: `tests/test_env.py` (14 tests) and `tests/test_dp.py` (4 tests).
- Produced the figures: the grid layout, the state-transition diagram, the optimal policy map, the step flowchart, and the pseudocode (`docs/figures/`, `scripts/make_figures.py`, `scripts/make_policy_figure.py`).
- Wrote the teammate documentation (`docs/ENV_API.md`) and the smoke test (`scripts/teammate_smoke_test.py`).
- Wrote the design-check script that verified the layout and the recharge rule (`scripts/check_design.py`).
- Wrote report sections 1 to 4 and the DP row of the results table.

**Evidence**
- Commit `664977c`: "Initial project: Fuel-Limited Navigator environment, DP agent, and figures".
- Commit `90bb7c2`: merge with the team repository, with the setup notes in `docs/SETUP.md`.
- Files: `env.py`, `agents/dp.py`, `agents/convergence_dp.csv`, `agents/dp_summary.json`, `tests/test_env.py`, `tests/test_dp.py`, `docs/ENV_API.md`, `docs/figures/`.

## Member 2: Youssef Moharm

**Tasks**
- Implemented tabular Q-learning in `agents/qlearning.py`, with epsilon-greedy exploration and decay over 4,000 episodes.
- Implemented REINFORCE with a softmax policy and a moving-average baseline in `agents/reinforce.py`.
- Saved the per-episode training logs for 5 seeds (`agents/logs/`) and the run summaries (`agents/qlearning_summary.json`, `agents/reinforce_summary.json`).
- Wrote the team README and the initial README update in the team repository.

**Evidence**
- Commits `1cdf2d3` and `3d9255a` (README in the team repository).
- Commit `ec05960`: "Add tabular Q-learning and REINFORCE agents".
- Files: `agents/qlearning.py`, `agents/reinforce.py`, `agents/logs/*.csv`, `agents/qlearning_summary.json`, `agents/reinforce_summary.json`.

## Member 3: Rodina Hassan

**Tasks**
- Built the shared evaluation for all methods in `evaluate.py`: 100 held-out episodes per seed on evaluation seeds 1000 to 1099, and mean and standard deviation across seeds.
- Ran the hyperparameter search on validation seeds 500 to 599 (`scripts/tune_rl.py`, `agents/tuned_config.json`).
- Built the Pygame visualization of the grid, the fuel gauge, and the agent path (`viz.py`).
- Made the convergence plot from the training logs (`scripts/make_convergence.py`, `docs/figures/convergence.png`).
- Wrote the results files (`results/results.json`, `results/results_table.md`, `results/training_time.json`).
- Wrote report sections 5 to 7: the analysis, the conclusion, and the team contribution table.

**Evidence**
- Commit `4ffcf29`: "Tune RL agents, shared evaluation, visualization and convergence plot".
- Commit `02547c3`: "final".
- Files: `evaluate.py`, `viz.py`, `scripts/tune_rl.py`, `scripts/make_convergence.py`, `results/`, `docs/figures/convergence.png`.

## Shared work

- Repository setup, README, and the contributors section: `620b0c5` ("Add contributors section to README").
- Integration of the three parts and final checks: `90bb7c2` and `02547c3`.
- Report writing reviewed by all members before submission.

> **To verify before submission:** the author of each commit in the table above. Run `git log --format="%h %an %s"` in the repository. The commit hashes are from the local history of `main`, and the author names come from git, not from this file.
