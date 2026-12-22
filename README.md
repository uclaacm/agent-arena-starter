# ACM AI at UCLA · Agent Arena

Welcome to Agent Arena! Imagine you're in the middle of a game. Your opponent is about to reach your left tower. You can afford to play a card to defend it, but that would leave your right tower wide open. What would you do?

At ACM AI, we're going to see if we can teach a computer to make that decision. We call the program that plays for us an **agent**. We'll start by writing a rule ourselves. Then we'll explore two ways to learn a strategy, by watching other players and by playing games.

## My first five minutes

1. Open **[My first agent](https://colab.research.google.com/github/uclaacm/agent-arena-starter/blob/main/notebooks/first-agent.ipynb)**. You can start on your own. You won't need a team or a GPU.
2. Click the play button beside the first box of Python. Try changing `energy_percent` from 40 to 80. Did your agent change its mind?
3. Keep going one cell at a time. You'll play a pair of games and download a file called `first-agent.onnx`.

Open a lesson in Colab. Each starts from a fresh runtime.

If this is your first time seeing Python, feel free to keep our [ACM AI Beginner Track introduction](https://github.com/uclaacm/ai-beginner-w22/blob/b074529fd1c1a4238636317b5d490f4a98aedb7a/Workshop%201%3A%20Intro%20to%20ML/intro.ipynb) open as a reference. Each workshop below works on its own.

## What would you like to try?

| Lesson | Question | Take home | ACM AI slides |
| --- | --- | --- | --- |
| [01 · My first agent](https://colab.research.google.com/github/uclaacm/agent-arena-starter/blob/main/notebooks/first-agent.ipynb) | When should I save energy? | `first-agent.onnx` | [Features and weights · 12–17](https://github.com/uclaacm/ai-beginner-w22/blob/b074529fd1c1a4238636317b5d490f4a98aedb7a/Workshop%203%3A%20Linear%20Regression/Workshop%203%20Slides.pdf) |
| [02 · My first trained agent](https://colab.research.google.com/github/uclaacm/agent-arena-starter/blob/main/notebooks/introduction.ipynb) | Can I learn by watching someone play? | `student.onnx` | [Softmax and cross-entropy · 19–29](https://github.com/uclaacm/ai-beginner-w22/blob/b074529fd1c1a4238636317b5d490f4a98aedb7a/Workshop%205%3A%20Multiclass%20Classification/Workshop%205%20Slides.pdf) |
| [03 · My first RL agent](https://colab.research.google.com/github/uclaacm/agent-arena-starter/blob/main/notebooks/reinforcement-learning.ipynb) | Can I learn from wins and losses? | `rl.onnx` | [Policy gradients · 20–29](https://docs.google.com/presentation/d/1FBG_FrP3lp5GTpXvPBVNE_998WJ6lIGt17zEkF6idOM/preview) |
| [04 · My first diffusion agent](https://colab.research.google.com/github/uclaacm/agent-arena-starter/blob/main/notebooks/diffusion.ipynb) | Can I recover a scrambled move? | `diffusion.onnx` | [Diffusion and denoising · 16–20](https://docs.google.com/presentation/d/1Gc1ZcdDwkU8-8JKfqpYFfBdCEdKl_Nq5XpZoQSdxTz0/preview) |

## What can the player do?

Your agent gets the same board you play on. Try pointing the first card at column 8 and row 11. That move has number 229. The other 2,559 card and tile combinations each have a number too. Move 0 means wait.

When your agent is free, the game shows your agent what changed, what it can legally play and what it chose to remember. Your model gives each move a score. The highest legal score wins. If two are tied, the lower move number wins.

**What would you remember?** A bridge might be empty now even though your opponent just sent three units across it. The [history and self-play workshop](https://colab.research.google.com/github/uclaacm/agent-arena-starter/blob/main/notebooks/advanced.ipynb) builds a player that remembers the strongest recent push on each side. You can replace its update rule with your own.

## What if I need more time?

Both players start thinking at the same time. Suppose yours takes 650 ms and mine takes 20 ms. At 0.5 seconds, I play a card and get another look at the board. At 1 second, your order arrives alongside my second move. If your tile is blocked, you keep your energy. Now you see what happened and can decide again.

Run `uv run evaluate.py` and look at `latency_ms` and `skipped`. Every missed half-second boundary costs a chance to react. The ladder measures your actual model on the judge machine. Try `uv run train.py --method ppo --latency-ms 650` to practice against a faster opponent. This training setting stays on your computer.

In [model.py](model.py), a single yes-or-no question controls whether to spend extra work defending a lane. The Arena judge can skip the unused branch of a scalar `torch.where`. Try changing the pressure threshold.

## How do I enter?

1. Run the last notebook cell to check your player and download its ONNX file. This file holds your model and its memory update rule.
2. Sign in to the event site, open **Practice** and try beating your own model. Try attacking the same lane twice.
3. Open **Submit → My agent**. Choose your file. The server checks it and runs a game against a copy of itself. Your captain activates the version your team wants to use for ranked games.

All submissions use one full-grid ONNX format. If you have a model from an earlier workshop, train a new one in these notebooks. Keep your personal games on your own computer. Your team's Elo and rated game count stay with the team when you change agents. Check the dashboard for how many games you need before your team can qualify.

## Can I teach my agent to play like me?

Play a complete practice game. On the results screen, choose the training data download. Save the `.npz` file next to `train.py` and call it `my-game.npz`. Then try this experiment.

```sh
uv run train.py --method clone --data my-game.npz --out logs/mine.onnx
uv run python -m training.entry check logs/mine.onnx
uv run evaluate.py --player logs/mine.onnx --against adaptive --pairs 2
```

Play against `mine.onnx` in Practice. Did it copy the way you defend? One short recording may give it very few examples of a particular move. Try a few different matches and list the recordings together after `--data`. Save a separate game to check what it learned. Only the ONNX file goes to the competition.

**What does the check do?** It checks the file and plays a local game against a copy of the agent. This can catch a mistake that only appears after several turns. For a quick file inspection, add `--structure-only`. The competition server still runs its own validation.

## How do I train locally?

Clone this repository. The [SDK source](https://github.com/uclaacm/agent-arena-starter/tree/c6f1559bcd1b31468c5cf363e9046e7f8417bec2) is pinned to this release.

```sh
git clone https://github.com/uclaacm/agent-arena-starter.git
cd agent-arena-starter
```

[Install uv](https://docs.astral.sh/uv/getting-started/installation/). Run the first two commands for a quick start. The rest are experiments you can try after your first match.

```sh
uv run train.py
uv run evaluate.py --player logs/student.onnx --against adaptive --pairs 1
uv run train.py --method clone --data my-game.npz --out logs/clone.onnx
uv run train.py --method ppo --pretrain 3 --games 2 --against self --out logs/rl.onnx
uv run train.py --method ppo --games 4 --against logs/student.onnx --out logs/rival.onnx
uv run train.py --method diffusion --steps 2 --out logs/diffusion.onnx
uv run model.py
uv run evaluate.py --player logs/tracker.onnx --against logs/rl.onnx
uv run python -m training.entry check logs/tracker.onnx
uv run --extra notebook jupyter lab
```

The `random` opponent draws uniformly from all legal actions, including wait. An explicit path to `random.onnx` runs a different model with fixed random weights. Choose the same rival and seeds when you compare two agents.

The first run installs Python dependencies and compiles the simulator. Each pair of matches changes sides using the same opening. Imitation and diffusion learn from **72 simulated games** that come with the SDK. Three teachers play three opponents across 36 openings, with both sides recorded. Use `--data` to replace them with your own recordings. To inspect the games and the list of seeds, run `uv run python -m arena.assets synthetic` and open `logs/synthetic.zip`.

Try the same PPO command twice. With `--pretrain 3`, your agent watches the recordings three times before playing against itself. Leave that flag out to learn from rewards alone. Save each version with a different `--out` name. Then try them against a teammate's ONNX file on a fresh opening with `uv run evaluate.py --player logs/rl.onnx --against teammate.onnx --seed 50000 --pairs 2`. Look at how often each agent plays cards as well as who wins.

## How do I write my own player?

Edit [model.py](model.py). Your PyTorch model takes six inputs and returns two tensors. No batch dimension is needed for one decision.

| Input | Shape | What it tells you |
| --- | --- | --- |
| `board` | 12 × 32 × 20 | Counts, health, terrain and coordinates |
| `entities` | 30 × 15 | Both sides' towers, units and targets |
| `hand` | 4 × 12 | Card IDs, cost and combat stats |
| `global` | 9 | Clock, elapsed ticks, energy and previous move receipt |
| `legal` | 2,561 | Boolean mask of allowed moves |
| `memory` | M | Your own previous output, initially zero |

Return `logits` with 2,561 scores and `next_memory` with M values. Set `memory_size` on your model or pass it to the exporter. Choose 1 to 256 values. Everything except the mask is float32. Each player starts every game with fresh memory. The server never shares it with opponents or spectators.

```python
from arena import export_onnx
from model import LaneTracker

print(export_onnx(LaneTracker(), "logs/tracker.onnx"))
```

The trained players learn an extra score for each card and tile together. Try comparing two cards on the same pair of tiles. A good place for a ranged unit may be a poor place for a frontline unit. You can change how these scores are learned in `SpatialPolicy` in the SDK.

The exporter checks the file and compares the saved player with PyTorch before replacing a previous export. The judge accepts static ONNX opset 17 graphs up to 64 KiB using a bounded set of tensor operations. Read the SDK README for the limits. If your model needs an unsupported operation, the exporter tells you which operation to change.
