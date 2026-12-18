"""Fit a CPU PyTorch policy and export both a web submission and a timed player."""

import argparse
import json
from pathlib import Path
from shutil import copyfile

import numpy as np
import torch
from torch.nn import functional as F

from engine import ARENA, HEART, NAMES, ROSTER, SPIRE
from training.learn import demonstrations
from training.policy import EXAMPLES, FEATURES, LIMIT, validate_policy

# Only use features reconstructible by the tiny SDK player without simulator imports.
INPUTS = (
    "deploy", "front", "left", "energy", "weak", "support", "threat", "rear_guard",
    *("card:" + name for name in NAMES[:HEART]),
)


def train(paths, epochs):
    if epochs < 1:
        raise ValueError("Choose at least one epoch")
    data = demonstrations(paths, choices_only=True)
    columns = [FEATURES.index(name) for name in INPUTS]
    inputs = torch.from_numpy(np.asarray(data.features)[..., columns].copy())
    legal = torch.from_numpy(np.array(data.legal, dtype=bool))
    targets = torch.from_numpy(np.array(data.action, dtype=np.int64))
    if not legal.gather(1, targets[:, None]).all():
        raise ValueError("Demonstrations include illegal target actions")

    weights = torch.zeros(len(INPUTS), requires_grad=True)
    optimizer = torch.optim.Adam([weights], lr=0.1)

    def loss():
        logits = (inputs @ weights).masked_fill(~legal, -torch.inf)
        return F.cross_entropy(logits, targets)

    initial = loss().item()
    for _ in range(epochs):
        optimizer.zero_grad()
        loss().backward()
        optimizer.step()
        with torch.no_grad():
            weights.clamp_(-LIMIT, LIMIT)
    print(f"{len(targets)} choices, training loss {initial:.4f} -> {loss().item():.4f}")
    return validate_policy(dict(version=1, temperature=0,
                                weights=dict(zip(INPUTS, weights.tolist(), strict=True))))


def export(policy, folder):
    """Refuse to overwrite user code or accidentally mount an unrelated directory."""
    config = dict(max_energy=ARENA["max_energy"], spire_hp=ROSTER[SPIRE]["hp"],
                  spire_y=ARENA["spire_y"])
    folder.mkdir(parents=True, exist_ok=False)
    copyfile(EXAMPLES / "python/torch_player/agent.py", folder / "agent.py")
    for name, data in [("arena", config), ("policy", policy)]:
        (folder / f"{name}.json").write_text(json.dumps(data, allow_nan=False, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path, nargs="+")
    parser.add_argument("--out", type=Path, required=True, help="New player directory")
    parser.add_argument("--epochs", type=int, default=100)
    args = parser.parse_args()
    torch.set_num_threads(1)
    try:
        export(train(args.data, args.epochs), args.out)
    except (ValueError, OSError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
