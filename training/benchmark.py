"""Compare bundled grid players and local checkpoints at fixed reaction delays."""

import argparse
from collections import Counter
from dataclasses import asdict
from hashlib import sha256
import json
from pathlib import Path
from tempfile import NamedTemporaryFile
import time

from engine.grid import WIDTH
from orchestrator.latency import latency_summary
from orchestrator.settings import SETTINGS
from orchestrator.timed_match import play, research_seed
from training.grid import BASELINES, PLAYERS, REFERENCES, ROOT, RULES, load_player


RIVALS = tuple(PLAYERS)
DELAYS_MS = (100, 501)
RIVAL_MS = 100


class TimedSeat:
    """Sample in-process act cost separately from the injected game clock."""

    def __init__(self, source, seed, seat):
        self.player = load_player(source, research_seed(seed, seat))
        self.elapsed_ns = 0
        self.samples = []
        self.capped = 0
        self.initial_hp = None
        self.first_damage = None

    def act(self, data):
        self.capped += int(data["elixir"] == data["max_energy"])
        hp = sum(data["towers"]["enemy"].values())
        if self.initial_hp is None:
            self.initial_hp = hp
        elif self.first_damage is None and hp < self.initial_hp:
            self.first_damage = data["tick"]
        start = time.perf_counter_ns()
        action = self.player.act(data)
        self.elapsed_ns = time.perf_counter_ns() - start
        self.samples.append(self.elapsed_ns)
        return action


def fixtures(paths, first_seed, pairs, rivals):
    for seed in range(first_seed, first_seed + pairs):
        for rival in rivals:
            for path in paths:
                for delay in DELAYS_MS:
                    for seat in (0, 1):
                        yield dict(candidate=str(path), rival=rival, seed=seed,
                                   delay_ms=delay, seat=seat)


def deployments(events, seat):
    """Count only confirmed orders, using the actual arrival tick."""
    applied = [row for row in events if row["seat"] == seat and row["status"] == "applied"]
    left = sum(row["action"]["x"] < WIDTH // 2 for row in applied)
    return dict(left=left, right=len(applied) - left, cards=dict(Counter(row["card"] for row in applied)),
                first_deploy_tick=applied[0]["arrival"] if applied else None)


def run_game(candidate, rival, seed, delay_ms, seat):
    player = TimedSeat(candidate, seed, seat)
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
                **deployments(trace["events"], seat),
                prompts=len(samples), capped_prompts=player.capped,
                first_observed_damage_tick=player.first_damage,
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
        for field in ("left", "right", "prompts", "capped_prompts", "opportunities", "skipped",
                      "applied", "wait", "illegal", "expired"):
            counts[field] += game[field]
    return [dict(candidate=name, delay_ms=delay, rival=rival, **counts)
            for (name, delay, rival), counts in sorted(groups.items())]


def paired_changes(report, baseline, candidate):
    """Match identical openings before comparing results. Never score a partial pairing."""
    if not report["complete"] or len(report["games"]) != report["expected"]:
        raise ValueError("Finish the benchmark before comparing outcomes")
    if baseline == candidate or not {baseline, candidate} <= set(report["candidates"]):
        raise ValueError("Choose two different candidates in this report")
    scores = {"wins": 2, "draws": 1, "losses": 0}
    results = {(g["candidate"], g["rival"], g["delay_ms"], g["seat"], g["seed"]): scores[g["outcome"]]
               for g in report["games"]}
    if len(results) != report["expected"]:
        raise ValueError("Duplicate benchmark fixture")
    rows = []
    for rival in report["rivals"]:
        for delay in report["candidate_delays_ms"]:
            delta = [results[candidate, rival, delay, seat, seed] - results[baseline, rival, delay, seat, seed]
                     for seed in range(report["first_seed"], report["first_seed"] + report["pairs"])
                     for seat in (0, 1)]
            rows.append(dict(baseline=baseline, candidate=candidate, rival=rival, delay_ms=delay,
                             improved=sum(x > 0 for x in delta), tied=delta.count(0),
                             regressed=sum(x < 0 for x in delta), score_change=sum(delta) / 2))
    return rows


def _folder(name):
    return BASELINES.get(name, Path(name))


def _hashes(name):
    files = ["agent.py"] if name in PLAYERS else ["policy.json", "arena.json"]
    return {file: sha256((_folder(name) / file).read_bytes()).hexdigest() for file in files}


def _save(out, metadata, games, failures):
    report = dict(**metadata, complete=len(games) == metadata["expected"],
                  summary=summarize(games), games=games, failures=failures)
    with NamedTemporaryFile(mode="w", dir=out.parent, delete=False) as tmp:
        json.dump(report, tmp, indent=2)
        tmp.write("\n")
    Path(tmp.name).replace(out)
    return report


def benchmark(paths, first_seed, pairs, out, *, rivals=RIVALS, resume=False, plan_only=False):
    """Play deterministic paired fixtures. Only resume a matching report in fixture order."""
    if pairs < 1 or not 0 <= first_seed <= 2**32 - pairs:
        raise ValueError("Choose at least one pair and valid unsigned seeds")
    names = list(map(str, paths))
    if not names or len({_folder(name).resolve() for name in names}) != len(names):
        raise ValueError("Choose distinct candidate names or checkpoint directories")
    if not rivals or len(set(rivals)) != len(rivals) or set(rivals) - set(BASELINES):
        raise ValueError("Choose distinct built-in rivals")
    if out.exists() and not resume:
        raise FileExistsError(f"Choose a new output file or use --resume. {out} already exists.")
    expected = len(names) * len(rivals) * len(DELAYS_MS) * pairs * 2
    metadata = dict(format="aaa-paired-benchmark-v3", rules=RULES, settings=asdict(SETTINGS),
                    candidates=names, expected=expected,
                    checkpoint_sha256={name: _hashes(name) for name in names},
                    rival_sha256={name: _hashes(name) for name in rivals},
                    source_sha256={name: sha256((ROOT / name).read_bytes()).hexdigest()
                                   for name in ("training/grid.py", "training/grid_player.py", "training/benchmark.py",
                                                "orchestrator/agent_sdk.py", "orchestrator/timed_match.py")},
                    first_seed=first_seed, pairs=pairs, rival_delay_ms=RIVAL_MS,
                    candidate_delays_ms=list(DELAYS_MS), rivals=list(rivals))
    plan = fixtures(names, first_seed, pairs, rivals)
    if resume and out.exists():
        report = json.loads(out.read_text())
        if not isinstance(report, dict) or any(report.get(k) != v for k, v in metadata.items()):
            raise ValueError("The benchmark plan, rules or player files changed. Choose a new report.")
        games = report.get("games")
        failures = report.get("failures")
        if not isinstance(failures, list):
            raise ValueError("Invalid benchmark failure list")
        if not isinstance(games, list) or len(games) > expected:
            raise ValueError("Invalid benchmark game list")
        for game in games:
            fixture = next(plan)
            if not isinstance(game, dict) or any(game.get(k) != v for k, v in fixture.items()):
                raise ValueError("Recorded games do not match fixture order")
        try:
            totals = summarize(games)
        except (KeyError, TypeError) as exc:
            raise ValueError("Invalid recorded game") from exc
        if report.get("summary") != totals or report.get("complete") != (len(games) == expected):
            raise ValueError("Invalid partial benchmark totals")
    else:
        out.parent.mkdir(parents=True, exist_ok=True)
        out.touch(exist_ok=False)
        games, failures = [], []
        report = _save(out, metadata, games, failures)
    if plan_only:
        return report
    for fixture in plan:
        try:
            game = dict(**fixture, **run_game(**fixture))
        except (Exception, KeyboardInterrupt) as exc:
            # Keep the same pairing pending. A failed trial must never count as a loss.
            failures.append(dict(**fixture, error=type(exc).__name__))
            _save(out, metadata, games, failures)
            raise
        games.append(game)
        report = _save(out, metadata, games, failures)
        print(f"{len(games)}/{expected} {fixture} {game['outcome']}", flush=True)
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    inputs = parser.add_mutually_exclusive_group()
    inputs.add_argument("--candidates", nargs="+", help="Baseline names or checkpoint folders")
    inputs.add_argument("--all", action="store_true", help="Include all grid baselines: " + ", ".join(BASELINES))
    parser.add_argument("--compare", nargs=2, action="append", metavar=("BASELINE", "CANDIDATE"),
                        help="Print matched changes between two listed players after the last game")
    parser.add_argument("--rivals", nargs="+", choices=tuple(BASELINES), default=RIVALS)
    parser.add_argument("--first-seed", type=int, default=14000)
    parser.add_argument("--pairs", type=int, default=2, help="Seeds per opponent and delay")
    parser.add_argument("--out", type=Path, required=True)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--plan", action="store_true", help="Write a resumable plan without playing games")
    mode.add_argument("--resume", action="store_true", help="Continue the same report or create it")
    args = parser.parse_args(argv)
    candidates = tuple(BASELINES) if args.all else args.candidates or REFERENCES
    try:
        for baseline, candidate in args.compare or []:
            if baseline == candidate or not {baseline, candidate} <= set(candidates):
                raise ValueError("Choose two different candidates for --compare")
        report = benchmark(candidates, args.first_seed, args.pairs, args.out,
                           rivals=args.rivals, resume=args.resume, plan_only=args.plan)
    except (ImportError, OSError, ValueError) as exc:
        parser.error(str(exc))
    if args.plan:
        print(f"Planned {report['expected']} games. Replace --plan with --resume to play.")
        return
    for baseline, candidate in args.compare or []:
        for row in paired_changes(report, baseline, candidate):
            print(json.dumps(row))
    print("Candidate vs rival   Delay   W/D/L   Missed prompts")
    for row in report["summary"]:
        print(f"{row['candidate']} vs {row['rival']}   {row['delay_ms']} ms   "
              f"{row['wins']}/{row['draws']}/{row['losses']}   "
              f"{row['skipped']}/{row['opportunities']}")


if __name__ == "__main__":
    main()
