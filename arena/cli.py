"""Participant commands for training and paired matchups."""

import argparse
import json
from pathlib import Path

from . import DATA


STUDENT = Path("logs/student.onnx")
COMPACT = ("clone", "ppo", "diffusion", "refine")
GRID = ("grid-clone", "grid-ppo", "grid-diffusion", "grid-refine", "evolution")


def _positive(value):
    n = int(value)
    if n < 1:
        raise argparse.ArgumentTypeError("Use a positive whole number")
    return n


def _training_options(argv):
    # Select the algorithm first so --help and accepted flags match that method.
    method = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    method.add_argument("--method", choices=COMPACT + GRID, default="clone")
    name = method.parse_known_args(argv)[0].method
    compact = name in COMPACT
    algo = name.removeprefix("grid-")
    cli = argparse.ArgumentParser(
        parents=[method], allow_abbrev=False, formatter_class=argparse.ArgumentDefaultsHelpFormatter,
        description="Train an ONNX model or a grid player. Use --method NAME --help for each recipe.",
    )
    cli.add_argument("--out", type=Path, default=STUDENT if compact else Path("logs") / name,
                     help="Arena ONNX model" if compact else "New checkpoint directory")
    if name != "clone":
        cli.add_argument("--seed", type=int, default=73, help="First random seed")
    if algo in ("clone", "diffusion"):
        sources = cli.add_mutually_exclusive_group()
        if not compact:
            cli.add_argument("--mirror", action="store_true", help="Also train on lane reflections")
            sources.add_argument("--expert", action="store_true", help="Use the four bundled Evolution games")
        sources.add_argument("--data", nargs="+", type=Path, help="Training NPZ files, defaults to bundled examples")
        if name != "diffusion":
            cli.add_argument("--epochs", type=_positive, default=20, help="Passes over the examples")
        if algo == "diffusion":
            cli.add_argument("--steps", type=_positive, default=4, help="Denoising steps")
    else:
        opponent = "house" if compact else "self" if algo == "ppo" else "bridge"
        opponents = cli.add_mutually_exclusive_group()
        opponents.add_argument("--against", default=opponent, help="Training opponent")
        if name == "grid-ppo":
            opponents.add_argument("--pool", nargs="+", help="Rotate opponents in two-seat pairs. "
                                   "Set --games to a multiple of twice the pool size.")
        cli.add_argument("--start", help="Initial policy")
        if algo == "evolution":
            cli.add_argument("--population", type=_positive, default=2, help="Candidates per generation")
            cli.add_argument("--generations", type=_positive, default=1, help="Generations")
        else:
            cli.add_argument("--games", type=_positive, default=2, help="Games per update or total grid games")
    if compact and algo != "clone":
        cli.add_argument("--updates", type=_positive, default=20 if algo == "diffusion" else 1,
                         help="Optimization updates")
    return cli, cli.parse_args(argv)


def _train_compact(args):
    from training.__main__ import main
    from training.entry import compact

    if args.out.suffix.lower() not in (".onnx", ".json"):
        raise ValueError("Choose an .onnx output for the model ladder")
    options = [args.method, "--out", str(args.out)]
    if args.method in ("clone", "diffusion"):
        options.extend(map(str, args.data or [DATA / "demo.npz"]))
    else:
        if args.against == "self":
            raise ValueError("Use --method grid-ppo for self-play")
        if args.against in ("bridge", "adaptive"):
            raise ValueError(f"Use --method grid-{args.method} to train against {args.against}. "
                             "Compact training supports house, random, rush, warden or another Arena model.")
        options.extend(["--combat", "grid", "--against", args.against])
        if args.method == "ppo":
            options.extend(["--start", args.start or str(DATA / "trained/clone.json")])
        else:
            # The compact refinement command takes the model as a positional argument.
            options.insert(1, args.start or str(DATA / "trained/diffusion.json"))
    for flag in ("games", "seed", "epochs", "steps", "updates"):
        if hasattr(args, flag):
            options.extend(["--" + flag, str(getattr(args, flag))])
    main(options)
    size = len(compact(args.out))
    print(f"Valid compact policy ({size} bytes). Submit {args.out} to the model ladder.")


def _train_grid(args):
    from training import grid
    from training.entry import bundle

    if args.out.exists():
        raise ValueError("Choose a new checkpoint directory with --out")
    if args.method in ("grid-clone", "grid-diffusion"):
        paths = args.data or sorted(grid.EXAMPLES.glob("*.npz"))
        if args.expert:
            paths = sorted((DATA.parent / "reference").glob("expert-*.npz"))
        grid.clone(paths, args.epochs, args.out, steps=getattr(args, "steps", None),
                   seed=args.seed, mirror=args.mirror)
    elif args.method == "grid-refine":
        source = Path(args.start) if args.start else grid.EXAMPLES / "diffusion"
        grid.refine(source, args.against, args.seed, args.games, args.out)
    elif args.method == "grid-ppo":
        from training.grid_ppo import train
        train(games=args.games, against=args.pool or args.against, start=args.start,
              seed=args.seed, out=args.out)
    else:
        from training.grid_evolution import train
        train(population=args.population, generations=args.generations, against=args.against,
              start=args.start, seed=args.seed, out=args.out)
    bundle(args.out)
    print(f"Saved grid checkpoint in {args.out}. Keep all three files together.")


def train_main(argv=None):
    cli, args = _training_options(argv)
    try:
        if args.method in COMPACT:
            _train_compact(args)
        else:
            _train_grid(args)
        print(f"Test both seats with uv run evaluate.py --player {args.out} --against adaptive")
    except (OSError, ValueError, ImportError) as error:
        cli.error(str(error))


def evaluate_main(argv=None):
    cli = argparse.ArgumentParser(description="Play both seats against a named opponent or checkpoint.")
    cli.add_argument("--player", default=str(STUDENT) if STUDENT.exists() else "agent",
                     help="agent for your local Player, a baseline name, a model file or grid directory")
    cli.add_argument("--against", default="adaptive", help="Opponent name, model file or grid directory")
    cli.add_argument("--pairs", type=_positive, default=1, help="Number of paired seeds")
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
        print(f"{args.player} vs {args.against} · {args.pairs * 2} games · first seed {args.seed}", flush=True)
        print(json.dumps(evaluate(candidate, opponent, seed=args.seed, pairs=args.pairs)))
    except (OSError, ValueError, ImportError) as error:
        cli.error(str(error))
