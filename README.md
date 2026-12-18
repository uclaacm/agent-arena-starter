# Agent Arena starter kit

**First time here?** Start with [the introduction](docs/INTRO.md) and open [intro.ipynb](intro.ipynb) in the extracted folder. Run `python -m training.entry list` to see available entries. For a quick strength check, see [the screening guide](docs/SCREEN.md).

**Learn the cards.** Choose **Deck** in the lobby and select a portrait. The [role list](web/static/roles.js) maps each card ID in the [roster](engine/roster.json) to its player-facing name and tactic.

**Play first.** Open **Custom game** and try Adaptive or Bridge. Use any highlighted cell on a grid server. Finish a match to download your personal NPZ decisions. Keep recordings and keys private. **Save on this device** retains both downloads in the practice log for the current browser profile. Use direct downloads on shared computers.

**Run an experiment.** Open [grid.ipynb](grid.ipynb) in Jupyter or follow the shell setup below. Pick `adaptive`, `bridge`, `random`, `clone`, `ppo`, `diffusion`, `refined` or `evolution`. The five trained players in `examples/grid/` include their weights. The other three use Python alone. [Grid training](docs/GRID-TRAINING.md) covers self-play, human recordings and training every model.

## Four Jupyter notebooks

| Notebook | What you make |
| --- | --- |
| [Intro](intro.ipynb) | A compact JSON entry you can upload to the ladder |
| [Workshop](workshop.ipynb) | A compact imitation policy and diffusion model |
| [Grid](grid.ipynb) | PyTorch agents trained with self-play, PPO, diffusion and evolution |
| [Challengers](challengers.ipynb) | Two ready-to-play Python packages and a paired evaluation |

**Run locally.** Follow the [setup guide](docs/INTRO.md) or start with Challengers in Jupyter. With `TRAIN = False` it uses the bundled results and only needs the standard library. For retraining, use Python 3.12 and install the [PyTorch package](docs/TORCH.md) before setting `TRAIN = True`.

**Open in Colab.** Run the first cell to load the matching SDK and dependencies. Save your work before disconnecting.

- [intro.ipynb](https://colab.research.google.com/github/uclaacm/agent-arena-starter/blob/main/intro.ipynb)
- [workshop.ipynb](https://colab.research.google.com/github/uclaacm/agent-arena-starter/blob/main/workshop.ipynb)
- [grid.ipynb](https://colab.research.google.com/github/uclaacm/agent-arena-starter/blob/main/grid.ipynb)
- [challengers.ipynb](https://colab.research.google.com/github/uclaacm/agent-arena-starter/blob/main/challengers.ipynb)

**Compare challengers.** The `reference/` directory includes two learned players, four synthetic games and [the results](reference/report.json). Run `python -m training.challengers --out logs/challengers` to train both in a new directory. See [evaluation](docs/SCREEN.md) for opponents and seeds. Keep these small-sample results separate from ladder standings.

## Choose the format shown by your event

**Grid Python.** Begin with [grid training](docs/GRID-TRAINING.md). Generate synthetic matches, train on your own downloads, or play a Gymnasium opponent. Use a Python 3.12 environment.

```sh
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m training.grid eval random --against bridge
```

Install [CPU PyTorch](docs/TORCH.md) for the learning exercises. Save additional grid NPZ files in `recordings/` and run the following.

```sh
python -m training.grid eval ppo --against diffusion
python -m training.grid clone examples/grid/*.npz --out logs/student
python -m training.grid ppo --start logs/student --games 2 --out logs/team
python -m training.grid eval logs/team --against adaptive
```

To rebuild the complete set, run `python -m training.grid_suite --out logs/suite`.

In a trusted Python event select the generated `agent.py`, `arena.json` and `policy.json` together. Alternatively start from the single-file Bridge, Adaptive or Random example in `examples/python/`. Every prompt contains a seat-local mask in `state["legal_cells"]`. Your model can wait or place one card. It cannot steer troops.

**JSON ladder.** Start by submitting `examples/house.json`. This ladder accepts one bounded policy file. Use the [compact training guide](docs/TRAINING.md) and a separate working folder. Add `--combat grid` for compact simulation on a grid server. The workshop notebook and `examples/demo.npz` use the original 17 choices. Keep full-grid recordings separate.

**Rules.** Read [deployment](docs/DECKS.md), [combat](docs/COMBAT.md) and [the full design](docs/MATCH.md). Run `python -m engine.reference --table` for stats or `python -m engine.verify --seed 33 --combat grid` to compare repeated runs.

**Watch.** Check **My team** for validation, then **My games** for the active version. Use **On air** to follow another match. Elo and the full replay appear when the broadcast finishes.
