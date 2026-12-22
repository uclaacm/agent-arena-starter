"""Compare grid players against Bridge and Random on the same seeds, from both seats."""

import argparse
from collections import Counter
import json
from pathlib import Path
import sys

from . import grid

OPPONENTS = ("bridge", "random")
BASELINES = tuple(grid.BASELINES)


def screen(players=BASELINES, *, seed=8100, pairs=1):
    """Count results from each candidate's perspective, including control mirrors."""
    if not players or len(set(players)) != len(players):
        raise ValueError("Choose at least one player and list each player only once")
    results = {}
    totals = Counter()
    for player in players:
        breakdown = {}
        counts = Counter()
        for opponent in OPPONENTS:
            row = grid.evaluate(player, opponent, seed, pairs)
            if row["wins"] + row["draws"] + row["losses"] != 2 * pairs:
                raise ValueError(f"Incomplete paired evaluation of {player} against {opponent}")
            breakdown[opponent] = row
            counts.update(row)
        results[str(player)] = dict(total=dict(counts), opponents=breakdown)
        totals.update(counts)
        print(f"{player}  {counts['wins']}W {counts['draws']}D {counts['losses']}L  "
              f"{counts['deployments']} plays, {counts['rejected']} rejected, {counts['expired']} expired",
              file=sys.stderr, flush=True)
    return dict(format=grid.FORMAT, rules=grid.RULES, seed=seed, pairs=pairs, seats=[0, 1],
                opponents=list(OPPONENTS), games=2 * pairs * len(OPPONENTS) * len(players),
                total=dict(totals), players=results)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("players", nargs="*", default=BASELINES,
                        help="Baseline names or grid checkpoint folders. Defaults to all bundled grid players.")
    parser.add_argument("--seed", type=int, default=8100, help="First seed shared by every matchup")
    parser.add_argument("--pairs", type=int, default=1, help="Consecutive seeds per opponent")
    parser.add_argument("--out", type=Path, help="New JSON file. Defaults to stdout.")
    args = parser.parse_args(argv)
    try:
        if args.out and args.out.exists():
            parser.error(f"Choose a new output file. {args.out} already exists.")
        raw = json.dumps(screen(args.players, seed=args.seed, pairs=args.pairs), indent=2)
        if args.out:
            args.out.parent.mkdir(parents=True, exist_ok=True)
            with args.out.open("x") as file:
                print(raw, file=file)
        else:
            print(raw)
    except (ImportError, OSError, ValueError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
