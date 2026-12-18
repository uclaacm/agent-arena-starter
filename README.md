# Agent Arena

Train a bot, test it against a defender, then play against it yourself. Your first submission is one JSON file. You can train without signing in.

## First match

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

**Play your bot.** On the event site, open **Custom game → Upload my own policy** and select `logs/student.json`. When ready, sign in, join or create a team and upload the same file under **Submit agent**. Keep a copy before retraining. Training a compact model again replaces the default output.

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

## Learn in a notebook

[Introduction](notebooks/introduction.ipynb) teaches legal actions and imitation. [Advanced](notebooks/advanced.ipynb) compares full-grid imitation, diffusion, reward refinement and PPO self-play.

[Introduction in Colab](https://colab.research.google.com/github/uclaacm/agent-arena-starter/blob/main/notebooks/introduction.ipynb) · [Advanced in Colab](https://colab.research.google.com/github/uclaacm/agent-arena-starter/blob/main/notebooks/advanced.ipynb)

On a laptop or cloud VM, start JupyterLab from the starter folder.

```sh
uv run --extra notebook jupyter lab notebooks/introduction.ipynb
```

For a remote VM add `--no-browser --ip=127.0.0.1 --port=8888`, then forward that port from your laptop with `ssh -N -L 8888:127.0.0.1:8888 user@host`. Keep the Jupyter token private. Download trained models before disconnecting. Keep personal recordings and credentials off shared runtimes.

**Read more** · [PyTorch basics](https://docs.pytorch.org/tutorials/beginner/basics/intro.html) · [Behavior cloning](https://imitation.readthedocs.io/en/latest/algorithms/bc.html) · [PPO](https://spinningup.openai.com/en/latest/algorithms/ppo.html) · [Diffusion policy](https://diffusion-policy.cs.columbia.edu/) · [Evolution](https://arxiv.org/abs/1712.06567)
