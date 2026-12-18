# Train a full-grid agent

Use the grid starter kit, Python 3.12 and an activated environment with `python -m pip install -r requirements.txt`. The simulator uses JAX. Install [CPU PyTorch](TORCH.md#train-and-submit) for learned players. You can run all three commands locally without Docker.

```sh
python -m training.grid demo --teacher adaptive --against bridge --seed 33 --out logs/demo.npz
python -m training.grid clone logs/demo.npz --epochs 50 --out logs/grid-player
python -m training.grid eval logs/grid-player --against adaptive --seed 5000 --pairs 2
```

The first command records one complete synthetic game from Adaptive's perspective. Repeat with new seeds, opponents and `--seat 1` to collect more. Use a fresh output directory for each model. The evaluation plays each seed in both seats. Review wins, draws, losses, deployment count and rejected orders. A model that mostly waits can achieve low training loss and still lose games.

## Included reference players

The kit contains two synthetic Adaptive vs Bridge games from opposite seats with seed 33. Together they have 929 decisions and 89 successful placements. Both use the current grid rules. No human recordings are included. The models below are deliberately small starting points. Each played one held-out game per seat against Adaptive with seed 5000, using prompt-boundary timing. Two games per player are insufficient for a ranking.

| CLI name | How it chooses an action | Source |
| --- | --- | --- |
| `adaptive` | Cover open lanes, then counterattack the weaker tower | [Rules](../examples/python/adaptive/agent.py) |
| `bridge` | Save energy for a left-lane push | [Rules](../examples/python/bridge/agent.py) |
| `random` | Uniformly sample a legal action ID, including wait | [Sampler](../examples/python/random/agent.py) |
| `clone` | Imitate a teacher's voluntary waits, card choices and placements | [Imitation](../training/grid.py) |
| `ppo` | Learn from a frozen opponent in alternating seats | [PPO](../training/grid_ppo.py) |
| `diffusion` | Denoise a random legal action over four steps | [Diffusion](../training/grid_player.py) |
| `refined` | Fine-tune diffusion with on-policy rewards | [REINFORCE](../training/grid.py) |
| `evolution` | Keep the highest-scoring policy and mutate its weights | [Evolution](../training/grid_evolution.py) |

Start with [the notebook](../grid.ipynb) or use the shell. To reproduce all five trained players and the two-game evaluation of each of the eight opponents, run one command in the kit root. The three scripted players need no training.

```sh
python -m training.grid_suite --out logs/suite
```

Compare `logs/suite/report.json` with [the supplied results](../examples/grid/report.json). The report records data hashes, training settings, seeds, deployments and rejected orders. The **Agents** screen shows those figures beside each agent. The separate blue vs Adaptive exhibition uses 100 ms per reply and seed 5000. Run `python -m league.showcase` in the full server checkout to regenerate the replays. The generator checks every frame against the trace. **Play against it** measures actual reply time in private practice.

## Mix opponents and algorithms

Use a name above or the path of a new model directory on either side of `eval`, as a `demo` teacher or as an opponent. The local loader reads the two JSON files using the kit's own player code. To evaluate custom architectures, pass a Python callable to GridDuel below or use the container pilot. Each new training directory contains all three files needed for a trusted Python entry.

```sh
python -m training.grid eval random --against bridge
python -m training.grid selfplay adaptive --games 2 --out logs/mirror
python -m training.grid clone logs/mirror/*.npz --out logs/student
python -m training.grid ppo --start logs/student --games 4 --out logs/team
python -m training.grid eval logs/team --against logs/student --pairs 2
```

**Recording self-play** runs two copies of the same fixed policy with independent per-seat seeds. Each NPZ holds one perspective, alternating seats across games. Neither copy changes during collection. A single isolated match can be collected with `demo`.

**PPO self-play** trains an actor and value function. The first rival is a frozen copy of the starting player. Each subsequent rival is the policy from the previous match, frozen before that match's update. The actor samples a card or wait, then a legal cell for a deployment. The clipped PPO objective uses the joint log probability. Forced waits propagate future rewards but have no action gradient. The critic sees energy, both armies and tower health. Only the actor ships. Use `--against adaptive` or a model folder for a fixed rival.

**Evolution** scores every candidate from both seats on the same seed per generation. A win earns two points and a draw earns one. Total reward breaks ties, then the incumbent wins an exact tie. A population of four evaluated over two generations costs 16 matches. Each generation gets a new seed. Both trainers can initialize from clone, evolution or PPO actor weights. Evolution uses greedy actions, PPO samples. A warm start resets optimizer and critic state. Use `refine` for diffusion.

```sh
python -m training.grid ppo --games 2 --seed 73 --against self --out logs/ppo
python -m training.grid evolve --population 4 --generations 2 --seed 73 --against bridge --out logs/evolution
python -m training.grid eval logs/ppo --against logs/evolution --seed 6000 --pairs 2
```

## Learn from your own play

Finish a game in **Practice** on a grid server and download your personal NPZ file. Save it in `recordings/`. Include synthetic examples or use only your own matches.

```sh
python -m training.grid clone recordings/*.npz --out logs/personal
python -m training.grid eval logs/personal --against bridge --pairs 2
```

Keep recordings private. Upload only the generated player files to a trusted Python event. The baseline first scores each hand slot against waiting, using energy and visible threats. A second model scores legal cells for the chosen card, using distance to bridges, towers and nearby troops. Imitation excludes forced waits and failed drops. Voluntary waits teach the policy to save energy. The weights live in JSON and can be inspected with a text editor.

## Train a diffusion policy and fine-tune it online

Start with the same synthetic or personal recordings. These commands create two independent player folders. The second contains new weights after online training. Evaluate them against the same held-out seeds and opponent.

```sh
python -m training.grid diffusion logs/demo.npz --steps 4 --epochs 20 --seed 33 --out logs/grid-diffusion
python -m training.grid refine logs/grid-diffusion --against bridge --games 2 --seed 41 --out logs/grid-refined
python -m training.grid eval logs/grid-diffusion --against adaptive --seed 5000 --pairs 2
python -m training.grid eval logs/grid-refined --against adaptive --seed 5000 --pairs 2
```

**What gets denoised?** One action ID for the current observation. At noise level *t* out of *T*, the trainer replaces the demonstrated action with a uniformly sampled legal ID with probability *t/T*. The model predicts the original slot or wait, then the original cell if a card was played. Noise-dependent weights learn when to trust a proposed slot, location or nearby cell. Voluntary waits and deployments receive equal total weight in the slot loss when both occur.

**How does a match work?** The player starts with a uniformly sampled legal action. Each reverse step predicts a clean action and samples the preceding noise level conditioned on that prediction and the current corrupted action. The final prediction becomes the order. Waiting is always legal. If no card can be played, the player waits without sampling. The training seed controls corruption. During games the SDK supplies a separate seed at reset. Evaluation derives a reproducible stream from the game seed and seat.

**How does RL change the model?** Each episode of `refine` plays the current policy against a named rival or model directory, alternating seats. REINFORCE updates the model once per game. For every decision, it multiplies the gradient of the sampled reverse sequence's log probability by the sum of all rewards from that prompt through the end. The sampler's fixed transitions add no trainable term. This small baseline uses no critic. Two games demonstrate the workflow and give a noisy estimate. A high training return can still lead to worse held-out results.

**How much inference can you afford?** Compare `--steps 1`, `--steps 2` and `--steps 4` on the same start data and seeds. One step makes a single stochastic prediction at full noise. More steps add inference work on each eligible prompt. Local evaluation scores the policy at a fixed prompt interval. Measure actual latency in the Docker pilot below before choosing your step count.

## Run your own RL loop

```python
from training.grid import GridDuel

env = GridDuel(opponent="adaptive", seat=1)
obs, info = env.reset(seed=42)
env.action_space.seed(42)
while True:
    action = env.action_space.sample(mask=obs["action_mask"])
    obs, reward, done, truncated, info = env.step(action)
    if done or truncated:
        print(info["winner"])
        break
```

Replace the random action with your policy's masked choice. Pass a name, model directory or callable as `opponent`. A callable can implement your own architecture. It receives the same dictionary from the other seat's perspective and returns an integer action ID. Each prompt advances one decision interval. The reward is normalized net tower damage plus a terminal win (+1), loss (−1) or draw (0). For batched research, use `training.grid.view` and `engine.grid.order` with `jax.vmap` and `engine.step`.

**Action 0 waits.** A deployment ID is `1 + slot * 640 + y * 20 + x`, from 1 to 2,560. Use `engine.grid.index(slot, x, y)` for validated cells. Home is at y = 0 in both seats. The `action_mask` lists legal IDs with waiting first. Reshape its last 2,560 entries to `(4, 32, 20)` for a heatmap. Spells target the selected cell directly.

## Inspect the recordings

```python
from training.grid import demonstrations

game = demonstrations(["logs/demo.npz"])
print(game.view.units.shape, game.action.shape)
print(game.view.action_mask[0, 1:].reshape(4, 32, 20).sum(axis=(1, 2)))
```

Each file contains one complete game with no padding. Each row stores pre-action `tick`, `energy`, `hand`, `next_card`, `towers`, `units` and `action_mask`, then `action`, `accepted`, `reward`, `elapsed_ticks` and `done`. Unit rows are `[card, hp, x, y]`. Ignore rows with zero HP. Both towers and units list your side first. Tower order is Heart, left Spire, right Spire. Read `cards`, `units_per_tile` and `units_per_energy` from the NPZ to interpret the integers. Metadata includes source, seed, seat, result, format and rules hash. The loader rejects old 17-action data and changes to the grid rules. Use `done` to separate games before sampling sequences for diffusion or recurrent policies.

## Test measured latency

The Gym and evaluation loops apply actions at prompt boundaries. Use a trusted Docker pilot to measure actual inference and delivery. From the starter directory with Docker running, use the CPU image and a different seed.

```sh
docker build -f docker/torch.Dockerfile -t aaa-torch:local .
python -m orchestrator.timed_match logs/grid-player examples/python/bridge \
  --combat grid --image aaa-torch:local --seed 17 --trace logs/grid-trace.json --frames logs/grid.jsonl
python -m orchestrator.timed_match --verify logs/grid-trace.json
```

For a controlled experiment add `--fixed-latency-ms 80 501` to the match command. Those values assign simulated inference durations to the two seats. Compare prompt counts and outcomes with the measured run. Substitute `logs/grid-diffusion` or `logs/grid-refined` for `logs/grid-player` to benchmark the denoiser. The generated `agent.py`, `arena.json` and `policy.json` belong together. Only the private Python event with the matching grid rules and PyTorch image accepts this package. The bounded JSON ladder uses its own policy format.
