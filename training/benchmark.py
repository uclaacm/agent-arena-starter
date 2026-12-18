"""Compare trusted local grid checkpoints at fixed reaction delays."""

import argparse
from collections import Counter
from dataclasses import asdict
from hashlib import sha256
import json
from pathlib import Path
from tempfile import NamedTemporaryFile
import time

from orchestrator.latency import latency_summary
from orchestrator.settings import SETTINGS
from orchestrator.timed_match import play, research_seed
from training.grid import RULES, load_player


RIVALS = ("adaptive", "bridge", "random")
DELAYS_MS = (100, 501)
RIVAL_MS = 100


class TimedSeat:
    """Sample in-process act cost separately from the injected game clock."""

    def __init__(self, source, seed, seat):
        self.player = load_player(source, research_seed(seed, seat))
        self.elapsed_ns = 0
        self.samples = []

    def act(self, data):
        start = time.perf_counter_ns()
        action = self.player.act(data)
        self.elapsed_ns = time.perf_counter_ns() - start
        self.samples.append(self.elapsed_ns)
        return action


def fixtures(paths, first_seed, pairs):
    for seed in range(first_seed, first_seed + pairs):
        for rival in RIVALS:
            for path in paths:
                for delay in DELAYS_MS:
                    for seat in (0, 1):
                        yield dict(candidate=str(path), rival=rival, seed=seed,
                                   delay_ms=delay, seat=seat)


def run_game(candidate, rival, seed, delay_ms, seat):
    player = TimedSeat(Path(candidate), seed, seat)
    other = TimedSeat(rival, seed, 1 - seat)
    players = [player, other] if seat == 0 else [other, player]
    delays = [delay_ms, RIVAL_MS] if seat == 0 else [RIVAL_MS, delay_ms]
    trace = play(players, seed, combat="grid", fixed_latency_ms=delays)
    if not trace["done"]:
        raise RuntimeError("Incomplete match")
    stats = latency_summary(trace)[seat]
    winner = trace["winner"]
    samples = sorted(player.samples)
    return dict(outcome="draws" if winner == -1 else "wins" if winner == seat else "losses",
                ticks=trace["ticks"], state_sha256=trace["state_sha256"],
                act_ns=dict(p50=samples[(len(samples) - 1) // 2],
                            p95=samples[(len(samples) * 95 - 1) // 100]),
                **{key: stats[key] for key in ("opportunities", "skipped", "applied",
                                               "wait", "illegal", "expired")})


def summarize(games):
    groups = {}
    for game in games:
        key = game["candidate"], game["delay_ms"], game["rival"]
        counts = groups.setdefault(key, Counter(wins=0, draws=0, losses=0))
        counts[game["outcome"]] += 1
        for field in ("opportunities", "skipped", "applied", "wait", "illegal", "expired"):
            counts[field] += game[field]
    return [dict(candidate=name, delay_ms=delay, rival=rival, **counts)
            for (name, delay, rival), counts in sorted(groups.items())]


def benchmark(paths, first_seed, pairs, out):
    if pairs < 1 or not 0 <= first_seed <= 2**32 - pairs:
        raise ValueError("Choose at least one pair and valid unsigned seeds")
    if not paths or len(set(p.resolve() for p in paths)) != len(paths):
        raise ValueError("Choose distinct checkpoint directories")
    if out.exists():
        raise FileExistsError(f"Choose a new output file. {out} already exists.")
    out.parent.mkdir(parents=True, exist_ok=True)
    expected = len(paths) * len(RIVALS) * len(DELAYS_MS) * pairs * 2
    metadata = dict(format="aaa-paired-benchmark-v1", rules=RULES, settings=asdict(SETTINGS),
                    checkpoint_sha256={
                        str(p): {name: sha256((p / name).read_bytes()).hexdigest()
                                 for name in ("policy.json", "arena.json")} for p in paths},
                    first_seed=first_seed, pairs=pairs, rival_delay_ms=RIVAL_MS,
                    candidate_delays_ms=list(DELAYS_MS), rivals=list(RIVALS))
    games = []
    out.touch(exist_ok=False)
    for fixture in fixtures(paths, first_seed, pairs):
        game = dict(**fixture, **run_game(**fixture))
        games.append(game)
        print(f"{len(games)}/{expected} {fixture} {game['outcome']}", flush=True)
        report = dict(**metadata, complete=len(games) == expected,
                      summary=summarize(games), games=games)
        with NamedTemporaryFile(mode="w", dir=out.parent, delete=False) as tmp:
            json.dump(report, tmp, indent=2)
            tmp.write("\n")
        Path(tmp.name).replace(out)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--candidates", type=Path, nargs="+",
                        default=[Path("reference/student"), Path("reference/selfplay")])
    parser.add_argument("--first-seed", type=int, default=14000)
    parser.add_argument("--pairs", type=int, default=2, help="Seeds per opponent and delay")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    try:
        benchmark(args.candidates, args.first_seed, args.pairs, args.out)
    except (ImportError, OSError, ValueError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
