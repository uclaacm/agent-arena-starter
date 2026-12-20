# Agent Arena

Build a player, test it from both sides and play against it yourself. You can train without joining a team.

## Start in a notebook

Open a lesson in Colab. Each starts from a fresh runtime.

| Lesson | What you change | Take home | ACM AI slides |
| --- | --- | --- | --- |
| [01 · My first agent](https://colab.research.google.com/github/uclaacm/agent-arena-starter/blob/main/notebooks/first-agent.ipynb) | Score legal moves and decide when to save energy | `first-agent.onnx` | [Features and weights · 12–17](https://github.com/uclaacm/ai-beginner-w22/blob/b074529fd1c1a4238636317b5d490f4a98aedb7a/Workshop%203%3A%20Linear%20Regression/Workshop%203%20Slides.pdf) |
| [02 · My first trained agent](https://colab.research.google.com/github/uclaacm/agent-arena-starter/blob/main/notebooks/introduction.ipynb) | Fit a student to synthetic demonstrations and test on unseen games | `student.onnx` | [Softmax and cross-entropy · 19–29](https://github.com/uclaacm/ai-beginner-w22/blob/b074529fd1c1a4238636317b5d490f4a98aedb7a/Workshop%205%3A%20Multiclass%20Classification/Workshop%205%20Slides.pdf) |
| [03 · My first RL agent](https://colab.research.google.com/github/uclaacm/agent-arena-starter/blob/main/notebooks/reinforcement-learning.ipynb) | Run PPO from scratch and learn from tower damage and wins | `rl.onnx` | [Policy gradients · 20–29](https://docs.google.com/presentation/d/1FBG_FrP3lp5GTpXvPBVNE_998WJ6lIGt17zEkF6idOM/preview) |
| [04 · My first diffusion agent](https://colab.research.google.com/github/uclaacm/agent-arena-starter/blob/main/notebooks/diffusion.ipynb) | Recover noisy actions and measure how extra sampling steps delay play | `diffusion.onnx` | [Diffusion and denoising · 16–20](https://docs.google.com/presentation/d/1Gc1ZcdDwkU8-8JKfqpYFfBdCEdKl_Nq5XpZoQSdxTz0/preview) |

Choose a CPU runtime and run the cells in order. Each lesson compares your agent with a baseline on the same openings. Download the ONNX file before disconnecting. In **Practice**, choose **Upload my own policy**. Then use **Submit → My agent** to enter the model ladder. After validation, the captain chooses which version plays ranked games.

[Advanced · Full-grid self-play](https://colab.research.google.com/github/uclaacm/agent-arena-starter/blob/main/notebooks/advanced.ipynb) uses PyTorch for imitation, diffusion, reward refinement and PPO. It produces a Python ZIP for local play or Python events. Keep personal recordings and credentials off shared runtimes.

## Choose the submission file

The hosted model ladder accepts **one ONNX file**. Each of the first four lessons exports it. With local training, submit `logs/student.onnx`. Check a file with `uv run python -m training.entry check logs/student.onnx`.

The SDK exports two ONNX graphs. A linear model scores each of the 17 candidate moves. A diffusion model scores those same moves once per denoising step. The arena handles legality, sampling and the decision clock. Use the supplied exporter to keep the input columns and graph layout compatible. Arbitrary ONNX graphs are unsupported.

For **Python events**, edit `agent.py` and implement `Player.act(self, state)`. Test it with `uv run evaluate.py --player agent --against adaptive`. Upload that file on the Python judge. For a trained grid checkpoint, see the single-file export below. Keep private files and credentials out of submissions.

## Train locally with uv

Clone this repository. The [SDK source](https://github.com/uclaacm/agent-arena-starter/tree/75b2f6aed68983ad44d8443c4f521239bd7aaa66) is pinned to this release.

```sh
git clone https://github.com/uclaacm/agent-arena-starter.git
cd agent-arena-starter
```

[Install uv](https://docs.astral.sh/uv/getting-started/installation/) and run these two commands. The first run sets up Python 3.12, JAX and CPU PyTorch. Allow extra time for the first simulation to compile.

```sh
uv run train.py
uv run evaluate.py --against adaptive
```

This trains a student from synthetic demonstrations and plays Adaptive from both sides. Check wins, draws, losses and rejected actions. Two games verify the setup. Compare more seeds and opponents before drawing conclusions.

**Play your bot.** On the event site, open **Practice → Upload my own policy** and select `logs/student.onnx`. When ready, sign in, join or create a team and upload the same file under **Submit agent**. Keep a copy before retraining. Training a compact model again replaces the default output.

## Train your own PyTorch network

[distill.py](distill.py) trains a teacher on synthetic decisions, then teaches a smaller student to copy the probabilities it assigns to legal moves. Replace `Teacher` with your own CPU PyTorch network. Its inputs are candidate features shaped `[batch, 17, len(FEATURES)]` and a Boolean legal mask shaped `[batch, 17]`. Return one score per candidate. Column zero means wait.

```sh
uv run distill.py
uv run distill.py --steps 3
uv run evaluate.py --player logs/distilled-1.onnx --against adaptive --pairs 2
uv run evaluate.py --player logs/distilled-3.onnx --against adaptive --pairs 2
```

The first student is linear and responds in one decision interval. The second is a neural denoiser and takes three. The two commands use the same teacher seed. Compare their games against the same opponent before submitting either file. Each command replaces its previous export for that step count.

Distillation is approximate. The script keeps whole games out of training and reports agreement on their decisions. For diffusion it checks the first prediction from noise. Only a full game exercises repeated sampling and the cost of delayed actions. Your original network stays local. To train a compatible denoiser directly in PyTorch, use `Denoiser` and export its weights with `model.policy(steps)`. Keep its layers and input order unchanged.

## Write a bot by hand

Edit [agent.py](agent.py). Try changing how much energy the player saves. A player waits or deploys one card per decision. Test your edits with the following command.

```sh
uv run evaluate.py --player agent --against bridge --pairs 2
```

## Export a trained full-grid player

A Python event runs your own `Player.act` in the judge. Train a full-grid policy, export a separate file with its weights inside and check it before uploading.

```sh
uv run train.py --method grid-clone --epochs 3
uv run evaluate.py --player logs/grid-clone --against adaptive
uv run python -m training.entry pack logs/grid-clone --out logs/entry/agent.py
uv run python -m training.entry check logs/entry/agent.py
```

Upload **logs/entry/agent.py** at a Python event. This command keeps your original player and refuses to overwrite an earlier export. Use a new output folder for each version. A custom player that reads other files needs its original ZIP. The hosted model ladder accepts the ONNX exports above.

## Try another method

| Goal | Command |
| --- | --- |
| Improve a compact policy with PPO against House | `uv run train.py --method ppo` |
| Learn a discrete diffusion policy | `uv run train.py --method diffusion --out logs/slow.onnx` |
| Refine it with rewards | `uv run train.py --method refine --start logs/slow.onnx` |
| Train full-grid PPO against a frozen copy of itself | `uv run train.py --method grid-ppo` |
| Rotate through opponents in both seats | `uv run train.py --method grid-ppo --start evolution --pool self adaptive bridge student --games 8 --out logs/mixed` |
| Reflect demonstrations to cover both lanes | `uv run train.py --method grid-clone --mirror --out logs/mirror` |
| Evaluate your grid checkpoint | `uv run evaluate.py --player logs/grid-ppo --against adaptive` |
| Learn from a personal grid practice recording | `uv run train.py --method grid-clone --data match.npz` |
| Try evolutionary search | `uv run train.py --method evolution` |
| List bundled datasets and pretrained players | `uv run python -m arena.assets` |
| Export the pretrained PPO player | `uv run python -m arena.assets ppo` |

Use `--mirror` with grid cloning or grid diffusion to reflect positions, targets and legal cells together. Split off whole matches for evaluation before mirroring. A copy gives you another training example from the same game. Use `--pool` with grid PPO and set `--games` to a multiple of twice the pool size. Each opponent gets a game in each seat per rotation. The opponent named `self` plays a frozen copy of the preceding policy.

Use `uv run train.py --method ppo --help` for method-specific options. Choose a fresh folder with `--out` for each grid run. Grid checkpoints and hand-written agents are for local practice and Python events. The model ladder accepts only compact policies. Local evaluation uses the simulator clock. A timed judge also measures how long your agent takes to reply.

## Train against another player

Start from the bundled expert imitator and choose a training rival. Use `self` to train against your previous policy, `selfplay` to face the pretrained PPO player, or a checkpoint folder to face a teammate. Then compare the new player with the original on the same opening, in both seats, with 100 ms and 501 ms delays. The timed comparison plays eight games.

```sh
uv run train.py --method grid-ppo --start student --against self --games 2 --out logs/team
uv run python -m training.benchmark --candidates student logs/team --rivals adaptive --pairs 1 --resume --out logs/timed.json
```

A 501 ms reply misses the next 500 ms prompt. Compare missed prompts with wins, draws and losses. For all ten grid baselines, use `uv run python -m training.benchmark --all --out logs/all.json --plan` to prepare the 240-game comparison. Replace `--plan` with `--resume` to run it or continue after a pause.

## Local JupyterLab

On a laptop or cloud VM, start JupyterLab from the starter folder.

```sh
uv run --extra notebook jupyter lab notebooks/first-agent.ipynb
```

For a remote VM add `--no-browser --ip=127.0.0.1 --port=8888`, then forward that port from your laptop with `ssh -N -L 8888:127.0.0.1:8888 user@host`. Keep the Jupyter token private. Download trained models before disconnecting. Keep personal recordings and credentials off shared runtimes.

**Read more** · [PyTorch basics](https://docs.pytorch.org/tutorials/beginner/basics/intro.html) · [Behavior cloning](https://imitation.readthedocs.io/en/latest/algorithms/bc.html) · [PPO](https://spinningup.openai.com/en/latest/algorithms/ppo.html) · [Diffusion policy](https://diffusion-policy.cs.columbia.edu/) · [Evolution](https://arxiv.org/abs/1712.06567)
