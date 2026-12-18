# Train your first PyTorch player

The optional CPU baseline imitates House on the bundled synthetic demonstrations. It trains one linear scorer shared by all legal moves. It exports an uploadable policy and a Python player from the same weights.

## Train and submit

Use Python 3.12 and install the project requirements first. In your activated environment, choose the appropriate PyTorch wheel.

```sh
# macOS
python -m pip install torch==2.15.0

# Linux CPU
python -m pip install --index-url https://download.pytorch.org/whl/cpu torch==2.15.0
```

For the guided exercise, open `workshop.ipynb` and set `use_torch = True` in the optional PyTorch section. It uses the recordings selected at the start and compares the new model against the other candidates.

For a command-line run, start in the checkout or extracted starter kit. Choose a new output directory each time.

```sh
python -m training.torch_clone examples/demo.npz --epochs 100 --out logs/my-player
python -m training eval logs/my-player/policy.json --against rush warden house --games 48 --seed 5000
```

Select **Submit agent** and upload only `logs/my-player/policy.json` to the current JSON league. Keep your training files and credentials private. To train locally from personal recordings, replace `examples/demo.npz` with one or more compatible NPZ paths.

## Try the same policy with measured inference

This separate local pilot requires Docker. Use only trusted player folders. Build the optional CPU image, then play against the bridge example.

```sh
docker build -f docker/torch.Dockerfile -t aaa-torch:local .
python -m orchestrator.timed_match logs/my-player examples/python/bridge \
  --image aaa-torch:local --seed 27 --trace logs/torch.json --frames logs/torch.jsonl
python -m orchestrator.timed_match --verify logs/torch.json
```

The pilot runs each seat in its own container. Each agent loads its weights once. Response time includes communication with the worker. The pilot charges measured time, while the current web league charges one simulated credit per linear evaluation. Results may differ between the two runtimes.

The exported folder contains `agent.py`, the arena constants in `arena.json` and finite, bounded weights in `policy.json`. The player reads JSON and never unpickles a model. Edited Python code runs only in the local pilot.

## What to learn from the baseline

- The dataset records 4,407 decisions across 12 games. Only 359 decisions had an available deployment. Training excludes padding and forced waits, while retaining waits chosen over legal moves.
- The scorer uses visible hand identity, energy, lane, deployment depth, opposing Spire damage and troop counts. The wait action scores zero. A masked softmax gives probability only to legal choices during training. Inference chooses the highest score.
- The pilot's full grid supports more cells. This example stays on the four sites represented in the demonstrations. Both seats see their home side at y = 0.
- Compare against held-out opponents and seeds. Falling training loss alone does not establish a stronger agent. When changing features, check that training and pilot inference still agree with `python -m pytest tests/test_torch_clone.py -q` in the full checkout.
