import gymnasium as gym
import numpy as np
import pandas as pd
import itertools
from pathlib import Path

N_EPISODES = 5000
MAX_STEPS = 200
EVAL_WINDOW = 100

def run_training(alpha, gamma, epsilon_decay, epsilon_min=0.01, seed=None):
    env = gym.make("Taxi-v4")
    if seed is not None:
        np.random.seed(seed)

    n_states = env.observation_space.n
    n_actions = env.action_space.n
    q_table = np.zeros((n_states, n_actions))

    epsilon = 1.0
    episode_rewards = []
    episode_successes = []
    convergence_episode = None

    for episode in range(N_EPISODES):
        state, _ = env.reset()
        total_reward = 0
        terminated = False

        for step in range(MAX_STEPS):
            if np.random.random() < epsilon:
                action = env.action_space.sample()
            else:
                action = np.argmax(q_table[state])

            next_state, reward, terminated, truncated, _ = env.step(action)
            best_next = np.max(q_table[next_state])
            td_target = reward + gamma * best_next * (not terminated)
            q_table[state, action] += alpha * (td_target - q_table[state, action])

            state = next_state
            total_reward += reward
            if terminated or truncated:
                break

        episode_rewards.append(total_reward)
        episode_successes.append(1 if (terminated and total_reward > 0) else 0)
        epsilon = max(epsilon_min, epsilon * epsilon_decay)

        # Track first episode where rolling success crosses 90%
        if convergence_episode is None and episode >= EVAL_WINDOW:
            if np.mean(episode_successes[-EVAL_WINDOW:]) >= 0.9:
                convergence_episode = episode + 1

    env.close()
    final_success = np.mean(episode_successes[-EVAL_WINDOW:])
    final_reward = np.mean(episode_rewards[-EVAL_WINDOW:])

    return {
        "alpha": alpha,
        "gamma": gamma,
        "epsilon_decay": epsilon_decay,
        "final_success_rate": final_success,
        "final_avg_reward": final_reward,
        "converged_by_episode": convergence_episode if convergence_episode else "N/A",
    }

# ---------- Sweep grid ----------
alphas = [0.05, 0.1, 0.5]
gammas = [0.90, 0.95, 0.99]
epsilon_decays = [0.99, 0.995, 0.9995]

results = []
for alpha, gamma, eps_decay in itertools.product(alphas, gammas, epsilon_decays):
    print(f"Running: alpha={alpha}, gamma={gamma}, eps_decay={eps_decay}")
    result = run_training(alpha, gamma, eps_decay, seed=42)
    results.append(result)
    print(f"  -> success rate: {result['final_success_rate']:.2%}, "
          f"converged: {result['converged_by_episode']}")

df = pd.DataFrame(results)
Path("results").mkdir(exist_ok=True)
df.to_csv("results/tuning_results.csv", index=False)
print("\nTop 5 configs by final success rate:")
print(df.sort_values("final_success_rate", ascending=False).head())