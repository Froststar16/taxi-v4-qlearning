# 🚕 Taxi-v4 Q-Learning Solver

> My first from scratch reinforcement learning agent that actually *learns* a policy through trial and error — no fixed policy, no hand-coded rules, just Q-learning and 5,000 episodes of driving around a 5x5 grid.

![Python](https://img.shields.io/badge/python-3.10%2B-blue)
![Gymnasium](https://img.shields.io/badge/gymnasium-Taxi--v4-green)
![Status](https://img.shields.io/badge/status-complete-brightgreen)

![Trained agent demo](results/agent_demo.gif)

---

## 📌 TL;DR

| Metric | Result |
|---|---|
| **Target** | >90% success rate in <5,000 episodes |
| **Achieved** | ✅ ~96-98% success rate, converged by **episode ~1,525** |
| **Best config** | α = 0.1, γ = 0.99, ε-decay = 0.995 |
| **Algorithm** | Tabular Q-learning, ε-greedy exploration |
| **Environment** | `Taxi-v4` (Gymnasium) |

---

## 🗺️ The Problem

Taxi-v4 drops an agent into a 5x5 grid world with a simple but surprisingly tricky job: pick up a passenger from one of four colored locations (R, G, Y, B), then drop them off at another.

- **States: 500** — encoded from taxi row/column (25 positions), passenger location (5 options: R/G/Y/B/in-taxi), and destination (4 options)
- **Actions: 6** — move south / north / east / west, pickup, dropoff
- **Rewards:** -1 per step (efficiency pressure), +20 for a correct dropoff, -10 for an illegal pickup/dropoff

There's no obvious "shape" to the reward early on — the agent gets -1 forever until, by luck, it stumbles into a correct pickup-drive-dropoff sequence. That sparsity is what makes this a fun first Q-learning project: you can *watch* the agent go from "wandering randomly and racking up -700 per 100 episodes" to "solving it cleanly in ~13 steps."

---

## 🧠 The Approach

<details>
<summary><b>Click to expand: Q-learning in plain English</b></summary>

Q-learning learns a table `Q[state, action]` — the expected long-term return of taking `action` in `state` and then acting optimally forever after. The update rule is:

```
Q(s, a) ← Q(s, a) + α [ r + γ · max_a' Q(s', a') − Q(s, a) ]
```

The agent acts using **ε-greedy**: with probability ε it picks a random action (exploration), otherwise it picks the action with the highest known Q-value (exploitation). ε starts at 1.0 and decays toward 0.01 over training, so the agent explores a lot early and exploits its learned policy later.

The key thing that makes this *off-policy*: the update always uses `max_a' Q(s', a')` — the best possible next action — regardless of what the agent actually does next. So even while the agent is bumbling around exploring, it's learning about the *greedy/optimal* policy underneath.
</details>

---

## 📈 Results

### Training curve

![Training curve](results/training_curve.png)

- **Left:** rolling average reward (window=100). Starts around -650 (mostly random wandering, frequent -10 penalties) and flattens out near 0 by ~episode 1,000 — meaning the agent is consistently solving episodes in close to the minimum number of steps.
- **Right:** rolling success rate (window=100), crossing the **90% target line around episode 1,500-1,600** and settling in the **95-98%** range for the rest of training.

### Q-table heatmap — what did the agent actually learn?

![Q-table heatmap](results/q_heatmap.png)

This shows `V(s) = max_a Q(s,a)` — i.e., "how good does the agent think this situation is?" — projected onto the 5x5 grid, for each passenger state, with destination fixed at **R**.

A few things worth pointing out (the kind of stuff I'd want a reviewer to notice):

- **"Passenger: In Taxi" panel** — values are highest near the top-left, which is exactly where the R destination is. The agent has correctly learned "once I have the passenger, head toward R."
- **"Passenger: R" panel is *all zeros*** — at first this looked like a bug to me, but it's not! Taxi's `reset()` never spawns an episode where the passenger's pickup location *equals* their destination (that combination would be a trivial zero-step episode), so the agent never visits those 25 states and they stay at their initial value of 0. Once I realized this, it actually told me my Q-table was behaving *correctly* — it's a nice example of "unreachable states stay at their prior" rather than a training failure.
- **G / Y / B panels** show a clear gradient toward higher values as you approach R (the fixed destination) and the respective pickup point — exactly the "value increases as you get closer to where reward happens" pattern you'd hope to see from a converged value function.

### Hyperparameter sweep

I swept α ∈ {0.05, 0.1, 0.5}, γ ∈ {0.90, 0.95, 0.99}, and ε-decay ∈ {0.99, 0.995, 0.9995} — 27 configs, 5,000 episodes each. Full results in [`results/tuning_results.csv`](results/tuning_results.csv) and [`notebooks/tuning_log.ipynb`](notebooks/tuning_log.ipynb).

**Top 5 configs:**

| α | γ | ε-decay | Final success rate | Converged by episode |
|---|---|---|---|---|
| 0.1 | 0.99 | 0.995 | **99%** | **1,525** |
| 0.5 | 0.90 | 0.995 | 99% | 737 |
| 0.1 | 0.95 | 0.990 | 98% | 1,828 |
| 0.1 | 0.90 | 0.990 | 98% | 1,758 |
| 0.5 | 0.90 | 0.990 | 98% | 640 |

**The big lesson from this sweep:** my first run used ε-decay = 0.9995, which sounds barely different from 0.995 — but with `epsilon_min = 0.01`, that one extra digit means epsilon doesn't hit its floor until ~episode 9,200 instead of ~920. With a 5,000-episode budget, the 0.9995 run still had ~8% random actions at episode 5,000, which tanked the measured success rate even though the underlying Q-table was already nearly converged. **ε-decay has to be calibrated against your episode budget, not chosen in isolation.**

---

## 🛠️ My Design Decisions

<details>
<summary><b>Why "success" = terminated AND positive reward</b></summary>

An episode can end via `truncated=True` (hit the 200-step cap without finishing) or `terminated=True` (actually dropped the passenger off, correctly or not — though an incorrect dropoff isn't possible in this env, only an *illegal* pickup/dropoff which gives -10 but doesn't end the episode). Defining success as `terminated and total_reward > 0` filters out runs that timed out, giving a clean "did the agent actually finish the job, and reasonably efficiently?" metric.
</details>

<details>
<summary><b>Why the <code>(not terminated)</code> mask matters</b></summary>

```python
td_target = reward + gamma * best_next * (not terminated)
```

When an episode ends, there's no "next state" to bootstrap from — `max_a' Q(s', a')` should contribute exactly zero to the update. Forgetting this mask is a really common Q-learning bug: it causes the agent to chase phantom future value through terminal states, which can subtly slow or destabilize convergence.
</details>

<details>
<summary><b>Why I used Taxi-v4, not Taxi-v3</b></summary>

`Taxi-v3` is deprecated in current Gymnasium versions in favor of `Taxi-v4`, which fixes bugs in the optional `is_rainy` / `fickle_passenger` stochasticity arguments. I used the **default deterministic settings** (`is_rainy=False`, `fickle_passenger=False`), so the environment dynamics are identical to the "classic" Taxi problem — just running on the maintained version.
</details>

---

## 💭 Reflections

This was my first time training an agent that *learns its own policy* rather than evaluating one I'd already specified (coming from hand-solving Bellman equations on a 4x4 GridWorld!). The thing that surprised me most was how much the success-rate curve depended on a hyperparameter I almost didn't think to tune carefully — ε-decay felt like an afterthought next to α and γ, but it ended up being the difference between "stuck at ~75%" and "99%."

Next on my RL roadmap: dynamic programming (policy/value iteration), then Monte Carlo and SARSA, building toward deep RL (DQN, PPO) and eventually MuJoCo continuous control.

---

## 🚀 Running it yourself

```bash
git clone https://github.com/<your-username>/taxi-v4-qlearning.git
cd taxi-v4-qlearning
python -m venv venv
venv\Scripts\activate          # Windows
pip install -r requirements.txt

python train.py                 # trains agent, saves q_table.npy + training curve
python visualize_q_table.py     # generates Q-table heatmap
python record_gif.py            # records agent demo GIF
```

For the hyperparameter sweep:
```bash
python tune.py                  # ~27 configs x 5000 episodes, logs to results/tuning_results.csv
```

---

## 📁 Project Structure

```
taxi-v4-qlearning/
├── README.md
├── requirements.txt
├── train.py                  # main training script
├── tune.py                    # hyperparameter sweep
├── visualize_q_table.py       # Q-table heatmap
├── record_gif.py              # agent rollout GIF
├── q_table.npy                # trained Q-table
├── results/
│   ├── training_curve.png
│   ├── q_heatmap.png
│   ├── tuning_results.csv
│   └── agent_demo.gif
└── notebooks/
    └── tuning_log.ipynb
```

---

## 📚 References

- Sutton & Barto, *Reinforcement Learning: An Introduction*
- [Gymnasium Taxi documentation](https://gymnasium.farama.org/environments/toy_text/taxi/)
- [OpenAI Spinning Up](https://spinningup.openai.com/)