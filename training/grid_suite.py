"""Rebuild the starter policies from synthetic examples and evaluate both seats."""

import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from .grid import EXAMPLES, FORMAT, PLAYERS, RULES, WEIGHTS, clone, evaluate, refine
from .grid_evolution import train as evolve
from .grid_ppo import train as ppo


def build(out):
    out.mkdir(parents=True, exist_ok=False)
    games = []
    files = sorted(EXAMPLES.glob("adaptive-33-seat*.npz"))
    for path in files:
        with np.load(path, allow_pickle=False) as rows:
            if rows["source"] != "synthetic":
                raise ValueError("Only synthetic demonstrations belong in the starter")
            games.append(dict(name=path.name, prompts=len(rows["action"]),
                              placements=int(rows["accepted"].sum()), sha256=sha256(path.read_bytes()).hexdigest()))
    settings = dict(clone_epochs=50, diffusion_epochs=20, steps=4, seed=33,
                    refine=dict(games=2, seed=41, opponent="bridge"),
                    ppo=dict(games=2, seed=73, against="self"),
                    evolution=dict(generations=2, population=4, seed=73, against="bridge"))
    clone(files, settings["clone_epochs"], out / "clone", seed=settings["seed"])
    clone(files, settings["diffusion_epochs"], out / "diffusion", steps=settings["steps"], seed=settings["seed"])
    refine(out / "diffusion", out=out / "refined", **settings["refine"])
    ppo(out=out / "ppo", **settings["ppo"])
    evolve(out=out / "evolution", **settings["evolution"])
    test = dict(seed=5000, opponent="adaptive", seats=[0, 1])
    report = dict(rules=RULES, format=FORMAT, games=games, training=settings, held_out=test)
    for name in (*WEIGHTS, *PLAYERS):
        player = out / name if name in WEIGHTS else name
        report[name] = evaluate(player, test["opponent"], test["seed"], pairs=1)
        print(name, report[name])
    (out / "report.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path, help="A new directory")
    try:
        build(parser.parse_args().out)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
