# Check an agent from both seats

Run these commands in the starter directory after [setting up grid training](GRID-TRAINING.md). Scripted players use the base requirements. Learned players also require CPU PyTorch.

```sh
python -m training.screen --out logs/starter.json
python -m training.screen clone ppo logs/team --seed 8200 --pairs 3 --out logs/candidates.json
```

The first run evaluates all eight agents against Bridge and Random on seed 8100. Every pairing plays twice, once in each seat. This takes 32 simulated games. The second command compares two shipped agents and one checkpoint folder on seeds 8200 through 8202, for 36 games. Each run needs a new output filename. Omit `--out` to print JSON. Keep the same kit, weights and dependency versions for a repeat.

## Read the results

- `players.ppo.total` counts wins, draws, losses, accepted deployments, rejected orders and prompts from PPO's perspective. Look at `players.ppo.opponents.bridge` and `players.ppo.opponents.random` separately.
- `games` counts all simulated games. The top-level `total` pools the candidates' results. Bridge and Random serve as controls, so each also plays its own mirror matchup in the default run. Bridge against Random and Random against Bridge revisit the same fixtures from opposite perspectives. These results are correlated.
- Every game uses the simulator's fixed decision interval. Measure actual inference delay separately in the judging runtime. The local loader interprets JSON weights using the supplied model. It never imports a checkpoint directory's Python code.

## Pick a checkpoint

Use the short run to catch illegal orders, idle policies and weaknesses against either opponent. One pair per opponent gives very little evidence of playing strength. For a selection run, compare the current checkpoint and several candidates on the same larger set of seeds. Compare match points (two per win and one per draw) against each rival. A policy can place more cards and still lose more games.

After choosing a candidate, freeze the weights. Report both players on unused seeds and add Adaptive as a third opponent. Keep the final seeds out of training and selection. For example, with `logs/team` as the chosen checkpoint and `ppo` as the incumbent:

```sh
python -m training.screen ppo logs/team --seed 9300 --pairs 10 --out logs/held-out.json
python -m training.grid eval ppo --against adaptive --seed 9300 --pairs 10
python -m training.grid eval logs/team --against adaptive --seed 9300 --pairs 10
```

## Train challengers

Run `python -m training.challengers --out logs/challengers` to imitate the evolutionary player on four new games and initialize a PPO actor from its weights. Eight self-play games update the actor. Both candidates and the shipped clone and PPO play Bridge and Random in both seats on seeds 8200–8201. The candidates also face Adaptive on 9300–9301. Review `report.json` before choosing a folder. Both candidate directories include playable files. These small comparisons can catch an idle policy, but estimates of win rates need more seeds.
