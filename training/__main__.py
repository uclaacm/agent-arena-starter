"""Run from the repository root with python -m training --help."""

import argparse
import json
from pathlib import Path

import numpy as np

from engine import load_params
from engine.model import COMBAT_MODES
from engine.compute import MAX_COST
from engine.decks import DECKS, RANKED, lineup

from .diffusion import imitate, refine
from .learn import clone, ppo, schedule
from .policy import FEATURES, export, pack, read_policy
from .rollout import batch, play_match


def parser():
    root = argparse.ArgumentParser(description=__doc__)
    cmd = root.add_subparsers(dest="command", required=True)

    def positive(value):
        if int(value) < 1:
            raise argparse.ArgumentTypeError("expected a positive integer")
        return int(value)

    def sub(name, description, out=None):
        p = cmd.add_parser(name, help=description)
        if out:
            p.add_argument("--out", type=Path, default=Path(out))
        if name != "clone":
            p.add_argument("--seed", type=int, default=1)
        if name in ("play", "data", "eval", "ppo", "refine"):
            p.add_argument("--combat", choices=COMBAT_MODES, default="instant",
                           help="Delayed adds wind-up and travel. Fine resolves these at 100 Hz.")
            p.add_argument("--deck", choices=tuple(DECKS), default=RANKED,
                           help="Shared eight-card preset. Defaults to the ranked pool.")
        if name in ("data", "eval", "ppo", "refine"):
            p.add_argument("--games", type=positive, default=16, help="games per update for PPO")
            p.add_argument("--against", nargs="+", default=["random", "rush", "warden"])
        return p

    play = sub("play", "create a replay", "logs/training.jsonl")
    play.add_argument("policies", nargs=2)
    evaluate = sub("eval", "evaluate over alternating seats")
    evaluate.add_argument("policy")
    data = sub("data", "save demonstration episodes", "demo.npz")
    data.add_argument("--teacher", default="house")
    bc = sub("clone", "imitate demonstrations", "clone.json")
    bc.add_argument("dataset", type=Path, nargs="+")
    bc.add_argument("--epochs", type=positive, default=80)
    rl = sub("ppo", "train with clipped PPO", "team.json")
    rl.add_argument("--start", default="random")
    rl.add_argument("--updates", type=positive, default=20)
    diff = sub("diffusion", "train a discrete diffusion policy", "diffusion.json")
    diff.add_argument("dataset", type=Path, nargs="+")
    diff.add_argument("--steps", type=int, choices=range(2, MAX_COST + 1), default=4)
    diff.add_argument("--updates", type=positive, default=400)
    tune = sub("refine", "fine-tune diffusion with online reward-weighted regression", "refined.json")
    tune.add_argument("policy")
    tune.add_argument("--updates", type=positive, default=20)
    return root


def main(argv=None):
    cli = parser()
    args = cli.parse_args(argv)
    if hasattr(args, "out"):
        args.out.parent.mkdir(exist_ok=True, parents=True)
    if hasattr(args, "seed") and not 0 <= args.seed <= 2**32 - getattr(args, "games", 1) * getattr(
        args, "updates", 1
    ):
        cli.error("game seeds must fit in unsigned 32-bit integers")
    if hasattr(args, "deck"):
        selection = {"mode": "preset", "blue": args.deck, "red": args.deck}
    if args.command == "play":
        winner, frames = play_match(*map(read_policy, args.policies), args.seed,
                                    selection=selection, combat=args.combat)
        args.out.write_text("".join(json.dumps(frame) + "\n" for frame in frames))
        print("draw" if winner is None else f"winner {args.policies[winner]}")
    elif args.command == "clone":
        args.out.write_text(json.dumps(export(clone(args.dataset, args.epochs), 0), indent=2) + "\n")
    elif args.command == "diffusion":
        policy = imitate(args.dataset, args.steps, args.updates, args.seed)
        args.out.write_text(json.dumps(policy, indent=2) + "\n")
    else:
        params = load_params(selection=selection, combat=args.combat)
        pool = np.stack([pack(read_policy(name)) for name in args.against])
        if args.command == "refine":
            policy = refine(
                pack(read_policy(args.policy)), pool, params, args.seed, args.games, args.updates
            )
            args.out.write_text(json.dumps(policy, indent=2) + "\n")
        elif args.command == "ppo":
            weights = ppo(
                pack(read_policy(args.start)), pool, params, args.seed, args.games, args.updates
            )
            args.out.write_text(json.dumps(export(weights, 1), indent=2) + "\n")
        else:
            save = args.command == "data"
            player = pack(read_policy(args.teacher if save else args.policy))
            group = schedule(player, pool, args.seed, args.games)
            results, data = batch(*group, params, record="data" if save else "scores")
            print(
                f"{args.games} games  W {int((results == 1).sum())}  "
                f"D {int((results == 0).sum())}  L {int((results == -1).sum())}"
            )
            if save:
                seeds, actors, opponents, seats = group
                with args.out.open("wb") as f:
                    np.savez_compressed(
                        f,
                        **data._asdict(),
                        names=FEATURES,
                        combat=args.combat,
                        decks=np.asarray(lineup(selection)),
                        seed=seeds,
                        seat=seats,
                        result=results,
                        actor=actors,
                        opponent=opponents,
                    )
    if hasattr(args, "out"):
        print(args.out)


if __name__ == "__main__":
    main()
