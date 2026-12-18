# Your first entry

Use [intro.ipynb](../intro.ipynb) for a guided run or follow the shell commands below. The introduction runs locally, trains a compact policy and saves it for browser submission. A separate [grid notebook](../grid.ipynb) covers full-cell PyTorch agents, self-play, imitation, PPO, diffusion and evolution.

## Set up

Unzip the starter and open a terminal in its root. On macOS or Linux with Python 3.12, run the following. Skip the JupyterLab install if your editor already runs notebooks.

```sh
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m training.entry list
python -m pip install jupyterlab
python -m jupyter lab intro.ipynb
```

On Windows, use `py -3.12 -m venv .venv` and activate with `.venv\Scripts\Activate.ps1` in PowerShell. Choose the environment you just created as your notebook kernel.

## Train a compact policy

```sh
python -m training clone examples/demo.npz --epochs 20 --out logs/student.json
python -m training.entry check logs/student.json
python -m training eval logs/student.json --combat grid --against house --games 2 --seed 7000
```

The first simulation compiles JAX code and can take longer than subsequent games. A pair of games checks that the agent plays. Compare more seeds and opponents before drawing conclusions. See [compact training](TRAINING.md) to customize the scorer.

## Play and submit in your browser

1. Open **Custom game** and pick **Upload my own policy…**. Select `logs/student.json` or a file under `examples/trained/` to face that agent privately. Start a game, then tap a card and a highlighted tile. Finish to save your own NPZ decisions and replay. A grid practice NPZ belongs in [grid training](GRID-TRAINING.md).
2. On a JSON event, open **Competition → Submit agent**. Sign in with your event account or enter the team key issued by the organizer. Choose the same compact JSON file. A new upload uses a submission slot.
3. Open **My team** for the validation result and version. A queued receipt means the server still needs to test the agent. A failed check keeps the last valid player active. Follow **My games** for broadcasts and completed replays.

## Optional terminal submission

Use this path only for compact JSON events with team keys. For Google sign-in use the browser. Replace the example URL with the organizer's verified event origin. The first command validates locally and makes no request. The second queues a real version. Keep your key file outside the starter folder and out of notebooks and source control.

```sh
python -m training.entry submit logs/student.json --server https://event.example
python -m training.entry submit logs/student.json --server https://event.example --key-file "$HOME/arena/team.key" --send
```

The CLI sends a single request over HTTPS. Local rehearsals can use HTTP on loopback. It never follows redirects. If the connection drops, check **My team** before submitting again.

## Package a full-grid SDK player

Start from [Bridge](../examples/python/bridge/agent.py) or a trained folder such as `examples/grid/ppo`. A Python player implements `Player(Agent).act(state)`. It returns one deployment or waits each turn. [The SDK](../orchestrator/agent_sdk.py) includes helpers for choosing legal cells.

```sh
python -m training.entry check examples/python/bridge
python -m training.entry pack examples/grid/ppo --out logs/ppo.zip
```

The checker reads the starter file layout, syntax, grid rule ID and encoded size. It never runs the submitted code. Runtime validation happens in the private judge. The ZIP is for sharing. Extract it and select the individual files together on the organizer's trusted local Python event at `/python`. A scripted player contains `agent.py` alone. A grid checkpoint also includes `arena.json` and `policy.json`. Keep all three together. The weights file alone cannot be submitted to a compact ladder.

The public JSON ladder accepts one validated compact policy. Executable Python entries are currently limited to trusted private rehearsals.
