# ACM AI Agent Arena SDK · Full grid

Every player receives the same observation, returns 2,561 scores and manages private history. Use the [workshop starter](https://github.com/uclaacm/agent-arena-starter) with its pinned SDK. For direct development here, run `uv sync --extra grid` on Python 3.12.

### One turn

Call `arena.export_onnx(model, "player.onnx", memory_size=6)` on a CPU-compatible PyTorch module. The six arguments to `forward` are positional. The ONNX input names are `board`, `entities`, `hand`, `global`, `legal`, `memory`. All tensors are unbatched float32 except the Boolean mask. See [grid_observation.py](training/grid_observation.py) for ordered column names and units.

| Name | Shape | Meaning |
| --- | --- | --- |
| board | 12 × 32 × 20 | Channels first, indexed by row and then column. Counts and HP for friendly and opposing units, air counts, tower HP, river, bridges and coordinates |
| entities | 30 × 15 | Friendly side followed by opposing side, each with three towers and twelve deployment slots. Track a lifetime by spawn ID. Empty rows are zero |
| hand | 4 × 12 | Four cards in slot order, including cost, count, speed, range and targeting flags |
| global | 9 | Tick, elapsed ticks, energy, capacity, next card, energy multiplier, time remaining in ticks, overtime, previous order accepted |
| legal | 2,561 | The engine checks energy, zones, terrain, occupancy, formation room and card type |
| memory | M | 1–256 values. Initialized to zero for each seat, each game |

Output `logits[2561]` and `next_memory[M]`. Choose M when exporting. Carry any numeric history you want. History advances once per inference, including deliberate waits. Missed prompts leave history alone. It never publishes the state. The highest legal score plays. Ties favor the first index. Zero means wait. Otherwise use `1 + slot * 640 + y * 20 + x`. Both seats see their own towers at the bottom. The simulator applies the world transform. A game runs at 10 ticks per second with a prompt every 5 ticks for up to 600 decisions. Model cost is capped per prompt.

### Measured decision time

At each 500 ms boundary a player with no outstanding move sees the board. The judge measures the bounded model evaluation, legal selection and memory update with a monotonic clock. It excludes model loading, observation projection and simulator compilation. A move lands at the first boundary at or after completion, at least one interval after the prompt. Durations of exactly 500 ms and 500 ms plus one nanosecond occupy one and two intervals respectively.

Physics resolves first. Both due orders are checked against that same board. A blocked tile costs no energy. If the match has ended, outstanding moves expire. The new prompt follows delivery. Use `global[1]` for elapsed ticks and `global[8]` for the last acceptance flag. Accelerated games simulate the measured delay without sleeping. Live play keeps a separate in-flight job for each seat. The replay stores the original frames, including reply counts, missed buckets and whether the player was still thinking. A new run can cross a timing boundary on different hardware.

Use `torch.where(scalar_bool, detailed_scores, quick_scores)` with two identical shapes. The judge evaluates the selected branch and all dependencies needed for either output. Element-wise masks still use both branches. The validator checks both paths against the size and work limits. Eager PyTorch can compute both branches, so profile the exported model with `uv run evaluate.py`.

The private team dashboard reports average and p95 latency and the number of replies exceeding 500 ms for the selected version after the result is released. Public frames omit those timings. The local evaluation report includes latency percentiles in milliseconds, missed buckets and expired orders for the candidate across both seats. Use `train("ppo", latency_ms=650)` or `GridDuel.step(action, inference_ns=650_000_000)` to simulate extra latency during training. Older demonstration files show decisions taken before delivery timing was introduced.

### Submission limits

Use one self-contained ONNX opset 17 file under the 65,536 byte limit (inclusive). The SDK checks your export against PyTorch and `arena.check_onnx(path)` inspects a saved model locally. Run `arena.preflight_onnx(path)` to play through a full seed-zero self-play game before submitting. The judge repeats these checks on its own hardware. It rejects other formats, external data, dynamic shapes, subgraphs, custom kernels and functions. A non-finite decision in competition forfeits the game.

[The interpreter](training/onnx_policy.py) evaluates a fixed tensor program using NumPy. Supported operations include arithmetic, comparisons, logical masks, Where, Tanh, Relu, Sigmoid, Softmax, ReduceSum, ReduceMean, ReduceMax, MatMul, Gemm, Reshape, Slice, Concat, Gather, Shape, Cast, Transpose, Squeeze, Unsqueeze and Flatten. The right operand of MatMul is a vector or matrix. Supply constant integer axes and reshape sizes. The file can have at most 256 nodes. A tensor can have up to five axes and 131,072 elements. The work limit is 2,000,000 per decision, counting operator input and output elements and matrix multiply terms. The export report shows the model’s static work and byte totals. Measure actual inference time with a match on the intended hardware.

### Train and compete

Read [grid_net.py](training/grid_net.py) for an editable PyTorch player and [grid_learn.py](training/grid_learn.py) for recurrent imitation, PPO and action denoising. By default, supervised training streams the 72 bundled synthetic games one at a time. The recordings use seeds 9000 through 9035 in both seats. The notebooks use seed 33 for a separate quiz and start their paired games at 31000. You can supply your own NPZ files with `data=[...]`. Keep your evaluation games separate.

```python
from training.grid_learn import train
from arena import export_onnx

student = train("clone")
player = train("ppo", initial=student, against="self", games=2)
export_onnx(player, "selfplay.onnx")
```

PPO makes a copy so you can compare the student before and after training. Omit `initial` to start with the default weights. PPO can train against `self`, a reference or another ONNX path. Compare sides with `arena.duel.evaluate("player.onnx", against="rush", pairs=2)`. The [full-grid demonstration reader](training/grid_observation.py) aligns previous receipts and clears state across matches. Practice and synthetic recordings preserve each visible unit’s spawn ID, target row, cooldown and deployment delay. These describe the board when the player decided. Opponent hands, energy and memory stay private. Regenerate recordings after a rules change. The loader rejects incompatible games and incomplete tracking data.

### How the models learn

`GridNet` starts with separate card and tile scores. `SpatialPolicy` learns an additional interaction between each card and each tile. It starts at zero so you can compare the original policy to the trained one. To prevent large placement grids from making waits rare, the learner compares wait with the best available play, then splits the chance of playing among legal moves. PPO uses the same probabilities for sampling and updates. The judge selects the highest legal score.

The discrete diffusion exercise corrupts the training label with a random legal move. Inference starts with the board scores, then refines them using evidence for an exact move, its card slot and its tile. This is deterministic refinement. The model updates memory once per decision, even when it takes multiple steps.
