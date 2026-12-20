# Agent Arena SDK

This branch contains the simulator, agent interface, training algorithms, synthetic demonstrations and reference weights for the [participant starter](https://github.com/uclaacm/agent-arena-starter). The event server and private submissions stay separate.

Use Python 3.12. The starter README and notebooks walk through the first training run. From this source directory, run `uv run python -m arena.assets` to list packaged data and players. Run `uv run python -m arena.assets ppo` to export a grid agent or `uv run python -m arena.assets demo` for compact training data. The output goes in `logs/`.

| What to change | Start here |
| --- | --- |
| State and legal deployments | [Agent interface](orchestrator/agent_sdk.py), [rules](engine/grid.py) |
| Local paired matches | [Evaluator](arena/duel.py) |
| Compact policies | [Feature names and file format](training/policy.py), [Imitation and PPO](training/learn.py), [diffusion](training/diffusion.py) |
| Full-grid players | [Training loop](training/grid.py), [PPO](training/grid_ppo.py), [evolution](training/grid_evolution.py) |
| Timing and reaction speed | [Benchmark](training/benchmark.py) |

The grid players share [one implementation](training/grid_player.py). Each checkpoint supplies its own configuration and weights. Exporting a grid checkpoint to `agent.py` embeds both configuration and weights. ZIP exports keep the three files separate. Use a fresh output path each time.
