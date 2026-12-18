"""Try stronger students and compare against the starters before replacing anything."""

import argparse
import json
from pathlib import Path

from . import grid
from .grid_ppo import train
from .screen import screen


def build(out):
    out.mkdir(parents=True, exist_ok=False)
    paths = []
    for i in range(4):
        path = out / f"expert-{i}.npz"
        opponent = "adaptive" if i < 2 else "bridge"
        path.write_bytes(grid.synthetic(310 + i, i % 2, "evolution", opponent))
        paths.append(path)
    grid.clone(paths, epochs=60, out=out / "student")
    train(start="evolution", games=8, seed=200, out=out / "selfplay")
    report = screen(["clone", out / "student", "ppo", out / "selfplay"], seed=8200, pairs=2)
    for name in ("student", "selfplay"):
        candidate = report["players"].pop(str(out / name))
        report["players"][name] = candidate
        candidate["adaptive_holdout"] = grid.evaluate(out / name, "adaptive", seed=9300, pairs=2)
    (out / "report.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path, help="New experiment directory")
    build(parser.parse_args().out)
