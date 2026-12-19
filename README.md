# Agent Arena

Build a player, test it from both sides and play against it yourself. You can train without joining a team.

## Start in a notebook

Open a lesson in Colab. Each starts from a fresh runtime.

| Lesson | What you change | Take home | ACM AI slides |
| --- | --- | --- | --- |
| [01 · My first agent](https://colab.research.google.com/github/uclaacm/agent-arena-starter/blob/main/notebooks/first-agent.ipynb) | Score legal moves and decide when to save energy | `first-agent.json` | [Features and weights · 12–17](https://github.com/uclaacm/ai-beginner-w22/blob/b074529fd1c1a4238636317b5d490f4a98aedb7a/Workshop%203%3A%20Linear%20Regression/Workshop%203%20Slides.pdf) |
| [02 · My first trained agent](https://colab.research.google.com/github/uclaacm/agent-arena-starter/blob/main/notebooks/introduction.ipynb) | Fit a student to synthetic demonstrations and test on unseen games | `student.json` | [Softmax and cross-entropy · 19–29](https://github.com/uclaacm/ai-beginner-w22/blob/b074529fd1c1a4238636317b5d490f4a98aedb7a/Workshop%205%3A%20Multiclass%20Classification/Workshop%205%20Slides.pdf) |
| [03 · My first RL agent](https://colab.research.google.com/github/uclaacm/agent-arena-starter/blob/main/notebooks/reinforcement-learning.ipynb) | Run PPO from scratch and learn from tower damage and wins | `rl.json` | [Policy gradients · 20–29](https://docs.google.com/presentation/d/1FBG_FrP3lp5GTpXvPBVNE_998WJ6lIGt17zEkF6idOM/preview) |
| [04 · My first diffusion agent](https://colab.research.google.com/github/uclaacm/agent-arena-starter/blob/main/notebooks/diffusion.ipynb) | Recover noisy actions and measure how extra sampling steps delay play | `diffusion.json` | [Diffusion and denoising · 16–20](https://docs.google.com/presentation/d/1Gc1ZcdDwkU8-8JKfqpYFfBdCEdKl_Nq5XpZoQSdxTz0/preview) |

Choose a CPU runtime and run the cells in order. Each lesson compares your agent with a baseline on the same openings. Download the JSON before disconnecting. In **Practice**, choose **Upload my own policy**. Then use **Submit → My agent** to enter the JSON ladder. After validation, the captain chooses which version plays ranked games.

[Advanced · Full-grid self-play](https://colab.research.google.com/github/uclaacm/agent-arena-starter/blob/main/notebooks/advanced.ipynb) uses PyTorch for imitation, diffusion, reward refinement and PPO. It produces a Python ZIP for local play or Python events. Keep personal recordings and credentials off shared runtimes.

## Train locally with uv

Clone this repository. The [SDK source](https://github.com/uclaacm/agent-arena-starter/tree/7949b25a5a8425bae11d4b141c8e08156cc9c357) is pinned to this release.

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

**Play your bot.** On the event site, open **Practice → Upload my own policy** and select `logs/student.json`. When ready, sign in, join or create a team and upload the same file under **Submit agent**. Keep a copy before retraining. Training a compact model again replaces the default output.

## Write a bot by hand

Edit [agent.py](agent.py). Try changing how much energy the player saves. A player waits or deploys one card per decision. Test your edits with the following command.

```sh
uv run evaluate.py --player agent --against bridge --pairs 2
```

## Try another method

| Goal | Command |
| --- | --- |
| Improve a compact policy with PPO against House | `uv run train.py --method ppo` |
| Learn a discrete diffusion policy | `uv run train.py --method diffusion --out logs/slow.json` |
| Refine it with rewards | `uv run train.py --method refine --start logs/slow.json` |
| Train full-grid PPO against a frozen copy of itself | `uv run train.py --method grid-ppo` |
| Evaluate your grid checkpoint | `uv run evaluate.py --player logs/grid-ppo --against adaptive` |
| Learn from a personal grid practice recording | `uv run train.py --method grid-clone --data match.npz` |
| Try evolutionary search | `uv run train.py --method evolution` |
| List bundled datasets and pretrained players | `uv run python -m arena.assets` |
| Export the pretrained PPO player | `uv run python -m arena.assets ppo` |

Use `uv run train.py --method ppo --help` for method-specific options. Choose a fresh folder with `--out` for each grid run. Grid checkpoints and hand-written agents are for local practice and Python events. The JSON ladder accepts only compact policies. Local evaluation uses the simulator clock. A timed judge also measures how long your agent takes to reply.

## Local JupyterLab

On a laptop or cloud VM, start JupyterLab from the starter folder.

```sh
uv run --extra notebook jupyter lab notebooks/first-agent.ipynb
```

For a remote VM add `--no-browser --ip=127.0.0.1 --port=8888`, then forward that port from your laptop with `ssh -N -L 8888:127.0.0.1:8888 user@host`. Keep the Jupyter token private. Download trained models before disconnecting. Keep personal recordings and credentials off shared runtimes.

**Read more** · [PyTorch basics](https://docs.pytorch.org/tutorials/beginner/basics/intro.html) · [Behavior cloning](https://imitation.readthedocs.io/en/latest/algorithms/bc.html) · [PPO](https://spinningup.openai.com/en/latest/algorithms/ppo.html) · [Diffusion policy](https://diffusion-policy.cs.columbia.edu/) · [Evolution](https://arxiv.org/abs/1712.06567)
