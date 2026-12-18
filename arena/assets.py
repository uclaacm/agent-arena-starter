"""Copy a bundled dataset or a ready-to-play model out of the SDK."""
import argparse
from pathlib import Path

from . import DATA, ROOT


def datasets():
    files = [DATA / "demo.npz", *sorted((DATA / "grid").glob("*.npz")),
             *sorted((ROOT / "reference").glob("expert-*.npz"))]
    return {f.stem: f for f in files}


def players():
    from training.grid import PLAYERS, REFERENCES, WEIGHTS
    return {
        **{name: DATA / "python" / name for name in PLAYERS},
        **{name: DATA / "grid" / name for name in WEIGHTS},
        **{name: ROOT / "reference" / name for name in REFERENCES},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    choices = datasets() | players()
    parser.add_argument("name", choices=choices, nargs="?")
    parser.add_argument("--out", type=Path, default=Path("logs"))
    args = parser.parse_args()
    if args.name is None:
        print("Datasets", *datasets())
        print("Players", *players())
        return
    source = choices[args.name]
    args.out.mkdir(parents=True, exist_ok=True)
    if source.is_file():
        target = args.out / source.name
        with target.open("xb") as f:
            f.write(source.read_bytes())
    else:
        from training.entry import package
        target = args.out / (args.name + ".zip")
        package(source, target)
    print(target)


if __name__ == "__main__":
    main()
