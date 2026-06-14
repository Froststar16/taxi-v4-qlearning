import gymnasium as gym
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

# ---------- Hyperparameters ----------
ALPHA = 0.1          # learning rate
GAMMA = 0.99         # discount factor
EPSILON_START = 1.0
EPSILON_MIN = 0.01
EPSILON_DECAY = 0.995   # multiplicative decay per episode
N_EPISODES = 5000
MAX_STEPS = 200
EVAL_WINDOW = 100        # rolling window for success rate

# ---------- Setup ----------
env = gym.make("Taxi-v4")
n_states = env.observation_space.n
n_actions = env.action_space.n

q_table = np.zeros((n_states, n_actions))

def choose_action(state, epsilon):
    if np.random.random() < epsilon:
        return env.action_space.sample()
    return np.argmax(q_table[state])

# ---------- Training loop ----------
epsilon = EPSILON_START
episode_rewards = []
episode_successes = []  # 1 if terminated (not truncated) with reward > 0

for episode in range(N_EPISODES):
    state, _ = env.reset()
    total_reward = 0
    terminated = False

    for step in range(MAX_STEPS):
        action = choose_action(state, epsilon)
        next_state, reward, terminated, truncated, _ = env.step(action)

        # Q-learning update
        best_next = np.max(q_table[next_state])
        td_target = reward + GAMMA * best_next * (not terminated)
        td_error = td_target - q_table[state, action]
        q_table[state, action] += ALPHA * td_error

        state = next_state
        total_reward += reward

        if terminated or truncated:
            break

    episode_rewards.append(total_reward)
    episode_successes.append(1 if (terminated and total_reward > 0) else 0)

    epsilon = max(EPSILON_MIN, epsilon * EPSILON_DECAY)

    if (episode + 1) % 500 == 0:
        recent_success = np.mean(episode_successes[-EVAL_WINDOW:])
        recent_reward = np.mean(episode_rewards[-EVAL_WINDOW:])
        print(f"Episode {episode+1:5d} | "
              f"avg reward (last {EVAL_WINDOW}): {recent_reward:6.2f} | "
              f"success rate: {recent_success:.2%} | "
              f"epsilon: {epsilon:.3f}")

env.close()

# ---------- Save Q-table ----------
np.save("q_table.npy", q_table)

# ---------- Plot training curve ----------
Path("results").mkdir(exist_ok=True)

window = 100
rolling_success = np.convolve(episode_successes, np.ones(window)/window, mode="valid")
rolling_reward = np.convolve(episode_rewards, np.ones(window)/window, mode="valid")

fig, axes = plt.subplots(1, 2, figsize=(12, 4))

axes[0].plot(rolling_reward)
axes[0].set_title(f"Rolling Avg Reward (window={window})")
axes[0].set_xlabel("Episode")
axes[0].set_ylabel("Avg Reward")
axes[0].grid(alpha=0.3)

axes[1].plot(rolling_success)
axes[1].axhline(0.9, color="red", linestyle="--", label="90% target")
axes[1].set_title(f"Rolling Success Rate (window={window})")
axes[1].set_xlabel("Episode")
axes[1].set_ylabel("Success Rate")
axes[1].legend()
axes[1].grid(alpha=0.3)

plt.tight_layout()
plt.savefig("results/training_curve.png", dpi=150)
plt.show()

final_success = np.mean(episode_successes[-EVAL_WINDOW:])
print(f"\nFinal success rate (last {EVAL_WINDOW} episodes): {final_success:.2%}")