import gymnasium as gym
import numpy as np
import imageio
from pathlib import Path

env = gym.make("Taxi-v4", render_mode="rgb_array")
q_table = np.load("q_table.npy")

frames = []
state, _ = env.reset(seed=123)
frames.append(env.render())

for step in range(50):
    action = np.argmax(q_table[state])
    state, reward, terminated, truncated, _ = env.step(action)
    frames.append(env.render())
    if terminated or truncated:
        break

env.close()

Path("results").mkdir(exist_ok=True)
imageio.mimsave("results/agent_demo.gif", frames, fps=4)
print(f"Saved GIF with {len(frames)} frames to results/agent_demo.gif")