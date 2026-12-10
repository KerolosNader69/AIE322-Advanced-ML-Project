"""Play 100 episodes with a uniformly random agent and report average reward / success rate."""
import numpy as np

from env import FuelNavigatorEnv

N_EPISODES = 100

env = FuelNavigatorEnv(seed=0)
agent_rng = np.random.default_rng(1)  # separate RNG for the agent's action choices

returns, successes = [], 0
for _ in range(N_EPISODES):
    env.reset()
    total, done = 0.0, False
    while not done:
        s, r, done, info = env.step(int(agent_rng.integers(env.n_actions)))
        total += r
    returns.append(total)
    successes += info["outcome"] == "goal"

print(f"Episodes:       {N_EPISODES}")
print(f"Average reward: {np.mean(returns):.2f}")
print(f"Success rate:   {successes / N_EPISODES:.0%}")
