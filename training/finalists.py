"""Teach compact policies from synthetic games and test against both cup finalists."""

import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from engine import load_params
from engine.grid import RULES
from .diffusion import imitate
from .entry import compact
from .learn import clone, ppo
from .policy import FEATURES, export, pack, read_policy
from .rollout import batch

RIVALS = ("rush", "warden")
HOLDOUT = (72101, 72102, 72103, 72104)
ORIGINAL = ("student", "rl", "diffusion")
CANDIDATES = ("clone", "ppo", "denoiser")


def paired(player, rivals, seed):
    """Repeat a deck seed with each policy in both seats."""
    seats = np.tile(np.array([0, 1], np.int32), len(rivals))
    return (np.full(len(seats), seed, np.uint32),
            np.stack([player] * len(seats)), np.repeat(rivals, 2, axis=0), seats)


def pool(names):
    return np.stack([pack(read_policy(name)) for name in names])


def train(folder):
    folder.mkdir(parents=True)
    params = load_params(combat="grid")
    teacher = pack(read_policy("warden"))
    paths = []
    for i, opponents in enumerate((("rush", "house"), ("warden", "random"))):
        group = paired(teacher, pool(opponents), 70101 + i)
        result, data = batch(*group, params)
        path = folder / f"defense-{i}.npz"
        np.savez_compressed(path, **data._asdict(), names=FEATURES, combat="grid",
                            seed=group[0], seat=group[3], actor=group[1], opponent=group[2],
                            result=result, rules=RULES)
        paths.append(path)
        print("Teacher games", opponents, result.tolist(), flush=True)
    student = export(clone(paths, 180), 0)
    denoiser = imitate(paths, steps=2, updates=240, seed=70103)
    optimized = ppo(pack(student), pool(RIVALS), params, first=71001, games=4, updates=4)
    # Evaluate both linear learners with deterministic, greedy action selection.
    policies = dict(clone=student, ppo=export(optimized, 0), denoiser=denoiser)
    for name, policy in policies.items():
        path = folder / (name + ".json")
        path.write_text(json.dumps(policy, allow_nan=False) + "\n")
        assert json.loads(compact(path)) == policy
    (folder / "rules.txt").write_text(RULES + "\n")


def aggregate(rows):
    wins = sum(value == 1 for value in rows)
    losses = sum(value == -1 for value in rows)
    draws = len(rows) - wins - losses
    return dict(wins=wins, draws=draws, losses=losses, points=wins + draws / 2)


def evaluate(original, folder, checkpoint=lambda: None):
    if (folder / "rules.txt").read_text().strip() != RULES:
        raise ValueError("Train against this grid release first")
    params = load_params(combat="grid")
    rivals = pool(RIVALS)
    files = {name: (original if name in ORIGINAL else folder) / (name + ".json")
             for name in (*ORIGINAL, *CANDIDATES)}
    players = {name: compact(path) for name, path in files.items()}
    plan = dict(rules=RULES, seeds=list(HOLDOUT), opponents=list(RIVALS),
                rival_digest=sha256(rivals.tobytes()).hexdigest(),
                digests={k: sha256(v).hexdigest() for k, v in players.items()})
    output = folder / "scores.json"
    report = json.loads(output.read_text()) if output.exists() else dict(plan=plan, scores={})
    if report["plan"] != plan:
        raise ValueError("Inputs changed. Use a new experiment folder")
    for name, encoded in players.items():
        if name in report["scores"]:
            continue
        player = pack(json.loads(encoded))
        rows = []
        for seed in HOLDOUT:
            group = paired(player, rivals, seed)
            outcomes, _ = batch(*group, params, record="scores")
            for i, score in enumerate(outcomes.tolist()):
                if score not in (-1, 0, 1):
                    raise ValueError("Unexpected game result")
                rows.append(dict(opponent=RIVALS[i // 2], seat=i % 2, seed=seed, result=score))
            print(name, seed, outcomes.tolist(), flush=True)
        score = dict(overall=aggregate([r["result"] for r in rows]),
                     by_opponent={r: aggregate([g["result"] for g in rows if g["opponent"] == r])
                                  for r in RIVALS}, games=rows)
        report["scores"][name] = score
        staged = output.with_suffix(".tmp")
        staged.write_text(json.dumps(report, indent=2) + "\n")
        staged.replace(output)
        print(name, score["overall"], flush=True)
        checkpoint()
    return report


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("folder", type=Path)
    cli.add_argument("--original", type=Path, help="Folder with original exports. Omit to train.")
    args = cli.parse_args()
    if args.original:
        evaluate(args.original, args.folder)
    else:
        train(args.folder)
