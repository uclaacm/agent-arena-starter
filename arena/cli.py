"""Participant commands for training and paired matchups."""

import argparse
import json
from pathlib import Path

STUDENT = Path("logs/student.onnx")


def _positive(value):
    n = int(value)
    if n < 1:
        raise argparse.ArgumentTypeError("Use a positive whole number")
    return n


def train_main(argv=None):
    from arena import export_onnx
    from training.grid_learn import train

    cli = argparse.ArgumentParser(description="Train a recurrent full-grid player.")
    cli.add_argument("--method", choices=("clone", "ppo", "diffusion"), default="clone")
    cli.add_argument("--out", type=Path, default=STUDENT)
    cli.add_argument("--data", type=Path, nargs="+", help="Full-grid demonstrations")
    cli.add_argument(
        "--against",
        default=argparse.SUPPRESS,
        help="PPO opponent or self (default adaptive)",
    )
    cli.add_argument("--seed", type=int, default=73)
    cli.add_argument("--epochs", type=_positive, default=3)
    cli.add_argument(
        "--latency-ms",
        type=int,
        default=argparse.SUPPRESS,
        help="Simulate learner latency in PPO training only",
    )
    cli.add_argument(
        "--games",
        type=_positive,
        default=argparse.SUPPRESS,
        help="PPO games (default 2)",
    )
    cli.add_argument(
        "--steps",
        type=_positive,
        default=argparse.SUPPRESS,
        help="Diffusion steps (default 2)",
    )
    cli.add_argument(
        "--pretrain", type=_positive, default=argparse.SUPPRESS, metavar="EPOCHS",
        help="Fit a clone on the bundled synthetic games before PPO",
    )
    args = vars(cli.parse_args(argv))
    for method, flags in (
        ("ppo", ("games", "latency_ms", "against", "pretrain")),
        ("diffusion", ("steps",)),
    ):
        for option in flags:
            if option in args and args["method"] != method:
                cli.error(f"--{option.replace('_', '-')} requires --method {method}")
    out = args.pop("out")
    try:
        if "pretrain" in args:
            if args.get("data") is not None:
                cli.error("--pretrain uses the bundled games. Omit --data for PPO.")
            args["initial"] = train("clone", epochs=args.pop("pretrain"), seed=args["seed"])
        print(export_onnx(train(**args), out))
    except (ValueError, OSError) as exc:
        cli.error(str(exc))


def evaluate_main(argv=None):
    cli = argparse.ArgumentParser(
        description="Play both seats against a named opponent or checkpoint."
    )
    cli.add_argument(
        "--player",
        default=str(STUDENT) if STUDENT.exists() else "agent",
        help="agent for your local Player, a baseline name, a model file or grid directory",
    )
    cli.add_argument(
        "--against",
        default="adaptive",
        help="Opponent name, model file or grid directory",
    )
    cli.add_argument(
        "--pairs", type=_positive, default=1, help="Number of paired seeds"
    )
    cli.add_argument("--seed", type=int, default=7000, help="First game seed")
    args = cli.parse_args(argv)
    try:
        from .duel import evaluate

        candidate, opponent = args.player, args.against
        if "agent" in (candidate, opponent):
            from agent import Player

            if candidate == "agent":
                candidate = Player
            if opponent == "agent":
                opponent = Player
        print(
            f"{args.player} vs {args.against} · {args.pairs * 2} games · first seed {args.seed}",
            flush=True,
        )
        print(
            json.dumps(evaluate(candidate, opponent, seed=args.seed, pairs=args.pairs))
        )
    except (OSError, ValueError, ImportError) as error:
        cli.error(str(error))
