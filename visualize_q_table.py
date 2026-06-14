import gymnasium as gym
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

env = gym.make("Taxi-v4")
q_table = np.load("q_table.npy")

# Taxi-v3 state encoding: ((taxi_row * 5 + taxi_col) * 5 + pass_loc) * 4 + dest
LOCATIONS = ["R", "G", "Y", "B", "In Taxi"]  # passenger location labels
DEST_NAMES = ["R", "G", "Y", "B"]

V = np.max(q_table, axis=1)  # state-value function

fixed_dest = 0  # choose a destination to visualize (0 = Red)

fig, axes = plt.subplots(1, 5, figsize=(20, 4))

for pass_loc in range(5):
    grid = np.zeros((5, 5))
    for row in range(5):
        for col in range(5):
            state = ((row * 5 + col) * 5 + pass_loc) * 4 + fixed_dest
            grid[row, col] = V[state]

    ax = axes[pass_loc]
    im = ax.imshow(grid, cmap="viridis")
    ax.set_title(f"Passenger: {LOCATIONS[pass_loc]}")
    ax.set_xticks(range(5))
    ax.set_yticks(range(5))
    for r in range(5):
        for c in range(5):
            ax.text(c, r, f"{grid[r,c]:.1f}", ha="center", va="center",
                    color="white", fontsize=8)
    fig.colorbar(im, ax=ax, fraction=0.046)

fig.suptitle(f"State-Value Heatmap V(s) = max_a Q(s,a)  |  Destination: {DEST_NAMES[fixed_dest]}",
              fontsize=13)
plt.tight_layout()
Path("results").mkdir(exist_ok=True)
plt.savefig("results/q_heatmap.png", dpi=150)
plt.show()
env.close()