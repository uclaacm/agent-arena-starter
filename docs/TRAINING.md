# Train a team for Agent Arena

See the [PyTorch guide](TORCH.md) for an optional CPU imitation learning example that produces a web submission and a local Python player.

The [deck guide](DECKS.md) covers preset selection and the 17 card-play actions. The workshop generates current synthetic matches on demand. The bundled demo and example model weights come from an earlier 16-card simulation and remain usable for learning the feature format. Generate fresh matches for balance or accuracy comparisons.

## Play a match and enter

Unzip the starter kit, open a terminal in the extracted directory and use Python 3.12.
For a guided run, open `workshop.ipynb` with a Python 3.12 kernel in this directory.
The first game compiles the JAX simulation and takes longer than later games in the same process.
A laptop CPU is enough for these examples.

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m training play examples/trained/ppo.json house --seed 27
python -m training clone examples/demo.npz --out team.json
python -m training eval team.json --against random rush --games 20 --seed 1000
```

On Windows, activate the environment with `.venv\Scripts\Activate.ps1` in PowerShell.
The play command writes `logs/training.jsonl`. In a full checkout, run `make web` to view this local replay.

Use the organizer's competition page, enter your team key and submit **team.json**.
The server checks the file and runs self-play before the new version enters the ladder.
Send only the JSON policy. Training code, datasets, credentials and local paths stay on your machine.

## Compare attack timing

The compact trainer defaults to `instant`. Add `--combat grid` to simulation commands for the grid demo. These commands produce 17-action data. Use [grid training](GRID-TRAINING.md) for personal 2,561-action recordings and Python agents. To study reactions to combat timing, add `--combat delayed` to `play`, `data`, `eval`, `ppo` or `refine`. Use `--combat fine` for ten combat substeps per public tick and a finer position grid. The same switch works in `python -m engine.balance`. Run `python -m engine.verify --seed 33` to compare repeated games and check timing precision. Cloning and diffusion imitation read recorded choices, so generate the intended mode of data first. The [combat guide](COMBAT.md) includes a paired dataset experiment.

```sh
python -m training ppo --combat delayed --against warden rush --games 4 --updates 2 --out probe.json
python -m training eval probe.json --combat delayed --against warden rush --games 12 --seed 1000
python -m training eval probe.json --combat instant --against warden rush --games 12 --seed 1000
```

```python
from training.env import Arena, Duel

duel = Duel("house", combat="delayed")
observation, info = duel.reset(seed=27)
observation, reward, done, truncated, info = duel.step(0)
two_seats = Arena(costs=(1, 4), combat="delayed")
```

All three modes keep the 17-action policy interface and decision stride. The compact policy features do not expose pending shots. Expect higher compute cost at 100 Hz. For privileged diagnostics inspect the board's `shots` field or the delayed replay. Do not supply these records to an entrant. The browser and league still use the default mode.

## Play against your own bot and train on your decisions

1. Open **Play a bot** on the competition page. Choose a starter, a trained example or **Upload my own policy…**.
   Choosing your file sends it to the practice server for this match. Practice leaves Elo unchanged.
2. Play the blue side. Select an affordable card, then choose a lane and placement before the next decision.
   Let the game finish. Download **Training data (.npz)** and put it next to the extracted kit's `training` directory.
3. Repeat against different rivals. Keep files with the moves you want to imitate.
   Each file contains the decisions you made, including waits, plus the opponent's compute cost.
   Practice exports omit the opponent's policy weights.

Use the actual downloaded filenames. One file works too. The archive in the kit contains synthetic games.

```sh
# Compare a fast linear clone with a four-step diffusion agent on the same demonstrations.
python -m training clone practice-1.npz practice-2.npz --out quick.json
python -m training diffusion practice-1.npz practice-2.npz --steps 4 --out team.json
# Mix in starter games if you have very few recordings.
python -m training diffusion practice-1.npz examples/demo.npz --steps 2 --out mixed.json
# Fine-tune from new games against a fixed pool, then evaluate on fresh seeds.
python -m training refine team.json --against quick.json rush warden --games 12 --updates 20 --out tuned.json
python -m training eval team.json --against rush warden --games 40 --seed 8000
python -m training eval tuned.json --against rush warden --games 40 --seed 8000
```

Play a practice game against the model you prefer before submitting it.
Each decision where a card was playable counts equally, including intentional waits.
The trainers skip turns where waiting was the only legal move. One short human game
can get overwhelmed by the starter data. Collect examples of both opening and defending.

## Reaction time and compute budget

Regulation lasts three minutes. A tie can extend play by up to two minutes of sudden death.
Each seat has 600 compute credits for the full five minutes. The engine charges **one credit per
half-second of simulated inference**, including a decision to wait. The cost comes from the
model file's actual inference algorithm. The machine's wall-clock speed has no effect.

| Model | Cost | Order delay | Observation interval | Orders by 3 min | Orders by 5 min |
| --- | ---: | ---: | ---: | ---: | ---: |
| Linear v1 | 1 | Immediate | 0.5 s | 360 | 600 |
| Diffusion, 2 steps | 2 | 0.5 s | 1 s | 180 | 300 |
| Diffusion, 4 steps | 4 | 1.5 s | 2 s | 90 | 150 |
| Diffusion, 8 steps | 8 | 3.5 s | 4 s | 45 | 75 |

A busy agent cannot issue another order. For example, a four-step agent observing at 0 s
places its order at 1.5 s. Its next observation comes at 2 s. The battlefield keeps moving
during inference. The engine checks the pending card and placement at execution.
A troop needs another second after deployment to move or attack. An order still in flight
when play ends has no effect. The agent must have enough credits left to cover the entire decision.

Energy starts at six and refills at one point every 2.8 seconds. It regenerates twice as fast
after two minutes and three times as fast after four. During the last minute of overtime, an
eight-step policy can gain over four energy between observations. Compare that delay with
the cost of the cards you want to play. Measure win rate on the same seeds for each setting.

## Discrete diffusion and online fine-tuning

Reproduce the included `examples/trained/diffusion.json` with

```sh
python -m training diffusion examples/demo.npz --steps 4 --updates 400 --seed 1 --out diffusion.json
python -m training refine diffusion.json --against random rush warden house --games 8 --updates 10 --seed 100 --out refined.json
```

A v2 JSON file has exactly three fields. `version` is 2. `steps` is an integer from 2 to 8.
`network` is a 36 × 8 matrix of finite values in [−100, 100].
The first 35 rows map a candidate's 31 features, a flag for the current noisy action,
the normalized diffusion time, their interaction and a bias to eight tanh units.
The last row reads out one score per candidate. Illegal actions stay masked throughout.

Training picks a time t between 1 and K, the number of steps. It replaces a demonstrated
action with a uniformly random legal action with probability t/K, then learns to predict the
original choice with cross-entropy. Sampling starts at a random legal action. Each reverse
step predicts a clean choice and samples the preceding state using the categorical
posterior. The last step returns a single action. See `training/policy.py` for the sampler.

`refine` plays new games and updates the same denoiser with reward-weighted regression.
Each proposed action contributes in proportion to the exponential of its return from that time
through the end of the game. This includes tower damage and results while the model was
busy. Forced waits and idle frames have zero weight in the action loss. Fine-tuning can
reduce performance, so keep the original file and evaluate both versions.

## Change the strategy

Start with any file under `examples/`. Rush spends quickly on the left bridge.
Warden holds energy and reacts to large pushes. House supports groups near a damaged tower.
Random samples uniformly from legal options. Trained files are under `examples/trained/`.
Every command accepts a starter name or a path to any policy file you have.

This v1 policy favors cheap units, then pushes down a weakened lane.

```json
{
  "version": 1,
  "temperature": 0,
  "weights": {"deploy": 4, "cost": -2, "front": 1, "weak": 3, "card:Pebbles": 0.5}
}
```

A linear policy scores 17 choices every half-second using the dot product of weights and features.
Action 0 waits with score zero. Actions 1–16 deploy from one of four hand slots at either bridge
or the matching home Spire. For zero-based slot, lane and depth, the index is
`1 + 4 * slot + 2 * lane + depth`. Left and rear are zero. Spells hit the mirrored position.
The legal mask hides unavailable moves before sampling. The policy only sees its own hand and
energy, both armies and tower health. When both seats are ready, they see the same position from their own perspectives.

Weights are finite numbers in [−100, 100]. Omitted features have weight zero.
Temperature 0 chooses the highest score, breaking ties by lowest action index.
Temperature 0.01–100 samples proportionally to `exp(score / temperature)`.
The UTF-8 file must fit in 64 KiB. Unknown fields and features are rejected.

| Feature | Value on a deploy |
| --- | --- |
| `deploy`, `front`, `left` | 1 for any deploy, bridge depth, or left lane respectively |
| `energy` | Current share of maximum energy |
| `weak` | Fraction of the opposing lane Spire's HP already lost |
| `support`, `threat` | Own and enemy units in this lane, each capped at three and divided by three |
| `rear_guard` | Threat at rear depth, zero at the bridge |
| `cost`, `speed`, `ranged`, `armor` | Card cost, speed, reach and HP relative to the highest playable value |
| `siege` | 1 for a card targeting buildings |
| `splash_defense` | Threat multiplied by relative splash radius |
| `escort` | Support multiplied by relative reach |
| `card:<name>` | 1 for this card, with exact case from `engine/roster.json` |

## Reinforcement learning

```sh
# Train against a pool, alternating seats against each opponent.
python -m training ppo --against random rush warden house --games 12 --updates 20 --seed 1 --out team.json
# Fine-tune from a previous run or a cloned policy.
python -m training ppo --start team.json --against warden examples/trained/ppo.json --out next.json
# Compare on held-out games with the same seeds.
python -m training eval team.json --against warden --seed 2000 --games 200
python -m training eval next.json --against warden --seed 2000 --games 200
```

`--games` is the batch size per PPO update. Each game gets a distinct consecutive seed.
An opponent stays fixed for the run, even if the output path names the same file.
For self-play, pass a saved version to both `--start` and `--against`.
Use a multiple of twice the opponent count for the total number of games across updates
to give everyone equal games in each seat.
Measure on a fresh seed range after changing your policy.

The clipped PPO trainer uses a linear actor, a linear critic, generalized advantage estimation
and four optimization passes per rollout. Exploration uses temperature 1 even with a greedy
starting policy. Reward is net enemy tower HP lost divided by one side's initial tower HP,
plus +1 for victory, −1 for defeat or 0 for a draw on the last decision. The competition uses
only the game result. Inspect `training/learn.py` for the update and `training/rollout.py` for
batched JAX play. No executable submissions run on the server.

## Demonstrations and imitation

```sh
python -m training data --teacher house --against random rush warden --seed 27 --games 12 --out demo.npz
python -m training clone demo.npz --epochs 80 --out imitation.json
```

The historical `examples/demo.npz` used those settings on the earlier board. In 12 matches on seeds 27–38,
House won 5, drew 0 and lost 7. The archive contains 4,407 teacher decisions.
House could deploy a card on 359 of those turns. All 12 matches are synthetic.
Behavior cloning and diffusion imitation minimize cross-entropy on turns with a choice.
The archive retains all the rewards and forced waits so you can train a value function.

```python
import numpy as np
with np.load("examples/demo.npz", allow_pickle=False) as data:
    valid = data["valid"]
    features = data["features"][valid]   # [decision, action, feature]
    mask = data["legal"][valid]
    action = data["action"][valid]
    reward = data["reward"][valid]
    print(features.shape, data["names"])
```

New synthetic archives include `decks`, two rows of eight names in seat order, and `combat`, the timing mode.
The first two axes of unfiltered decisions are game and time. Synthetic episodes have 600
half-second intervals, padded after the match ends. Human files can be shorter. Each game also includes
`seed`, teacher `seat` and `result` (+1, 0, −1 from that seat).
Synthetic games include packed `actor` and `opponent` vectors. The first element is cost. For a linear agent, the next entries are temperature and weights
in `names` order, with zero padding. For a diffusion agent, the remaining elements are the
row-major network. Human archives mark `source` as `human` and record `opponent_cost` only for the rival.
`valid` excludes both postgame padding and busy steps. To calculate return, keep rewards on
busy steps until after computing the cumulative sum. For imitation, keep rows where
`valid & data["legal"][..., 1:].any(axis=-1)` or load them directly with
`training.learn.demonstrations(paths, choices_only=True)`. Archive loading uses numeric arrays
and strings only. A new feature order requires regenerating demonstrations.

## Historical results on the earlier 16-card board

The three bundled models played each opponent on seeds 2000–2023, with 12 games in
each seat. Each cell reports wins / draws / losses for the row model. Use fresh results for the current rules. Use more games and fresh seeds before selecting a submission.

| Model | Random | Rush | Warden | House |
| --- | --- | --- | --- | --- |
| Clone | 14 / 0 / 10 | 16 / 0 / 8 | 0 / 0 / 24 | 11 / 0 / 13 |
| Diffusion (4 steps) | 10 / 0 / 14 | 12 / 0 / 12 | 2 / 0 / 22 | 8 / 0 / 16 |
| PPO | 17 / 0 / 7 | 13 / 0 / 11 | 4 / 0 / 20 | 15 / 0 / 9 |

Warden beat the three learned policies in 66 of 72 games. Try collecting human defenses
against Warden, train a second clone and compare both clones on new seeds. To study the speed
tradeoff, keep the same diffusion weights and evaluate different step counts.

Clone and Diffusion learned from the 12 demonstrations. PPO started from zero and played
240 games against the four scripted opponents over 20 updates. These CPU runs used
Python 3.12, JAX 0.12.1 and Optax 0.2.9. To reproduce one cell, substitute the model file
and opponent in this command.

```sh
python -m training eval examples/trained/diffusion.json --against rush --seed 2000 --games 24
```

## Other local interfaces

```python
from training.env import Duel, Arena

env = Duel(opponent="examples/trained/ppo.json", seat=1)
obs, info = env.reset(seed=123)
action = env.action_space.sample(mask=obs["action_mask"])
obs, reward, terminated, truncated, info = env.step(action)

arena = Arena()
views, infos = arena.reset(seed=123)
actions = {i: arena.action_space(i).sample(mask=views[i]["action_mask"]) for i in arena.agents}
views, rewards, terminated, truncated, infos = arena.step(actions)
```

Duel follows Gymnasium. The opponent uses its actual policy cost. Set `cost=4`
to simulate a four-step learner or use `Arena(costs=(1, 4))` to assign each seat.
The action mask permits only wait during inference. Arena implements PettingZoo's parallel interface with simultaneous
seats 0 and 1. Both provide `features` and `action_mask` matching the archive. You can train
other architectures locally and distill into the upload format.

To pit a trained policy against a trusted local protocol agent, use `python -m training.agent POLICY`
as its command. Give JAX time to compile on startup. The orchestrator appends the seat ID.

```sh
python -m orchestrator.cli --agent-a "python -m training.agent examples/trained/ppo.json --seed 27" \
  --agent-b "python -m training.agent rush" --seed 27 --deadline-seconds 5 \
  --decisions-path logs/duel.decisions.jsonl
```
