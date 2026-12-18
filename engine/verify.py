"""Reproduce fixed-seed spectator traces and measure AAA flight quantization."""

import argparse
import hashlib
import json

import jax.numpy as jnp
import numpy as np

from orchestrator.settings import SETTINGS
from .model import COMBAT_MODES, MAX_FLIGHT, ROSTER, SPIRE, SUBSTEPS, UNITS
from .systems import flight_steps, radius_units, squared, units


def timing_report():
    """Use every positive common lattice point along one Spire radius."""
    reach = ROSTER[SPIRE]["reach"]
    count = round(reach * UNITS)
    samples = np.arange(1, count + 1)
    x = jnp.asarray(samples / UNITS, jnp.float32)[:, None]
    ideal = samples / count * MAX_FLIGHT * 1000 / SETTINGS.ticks_per_second
    report = {}
    for mode, n in (("delayed", 1), ("fine", SUBSTEPS)):
        points = units(x, n) if n > 1 else x
        radius = units(reach, n) if n > 1 else reach
        steps = flight_steps(squared(points, 0, 0, 0, n),
                             radius_units(radius, n), MAX_FLIGHT, n)
        # Independent exact rational oracle. Never round the ideal time first.
        expected = (samples * MAX_FLIGHT * n + count - 1) // count
        actual = np.asarray(steps).reshape(-1)
        np.testing.assert_array_equal(actual, expected)
        error = actual * 1000 / (SETTINGS.ticks_per_second * n) - ideal
        report[mode] = dict(hz=SETTINGS.ticks_per_second * n,
                            units_per_tile=UNITS * n,
                            mean_error_ms=float(error.mean()), max_error_ms=float(error.max()))
    return dict(samples=count, results=report,
                ratio=report["delayed"]["mean_error_ms"] / report["fine"]["mean_error_ms"])


def repeat(mode, seed, a, b):
    from training.rollout import play_match
    from training.policy import read_policy

    def run():
        winner, frames = play_match(read_policy(a), read_policy(b), seed, combat=mode)
        payload = json.dumps(frames, sort_keys=True, allow_nan=False, separators=(",", ":"))
        return dict(winner=winner, snapshots=len(frames), final_tick=frames[-1]["tick"],
                    sha256=hashlib.sha256(payload.encode()).hexdigest())

    first = run()
    second = run()
    if first != second:
        raise RuntimeError(f"Replay mismatch in {mode} mode for seed {seed}: {first} vs {second}")
    return dict(combat=mode, runs=2, **first)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--seed", type=int, default=33)
    cli.add_argument("--combat", choices=COMBAT_MODES, nargs="+", default=COMBAT_MODES)
    cli.add_argument("--policies", nargs=2, default=["house", "rush"])
    args = cli.parse_args()
    if not 0 <= args.seed < 2**32:
        cli.error("seed must fit in an unsigned 32-bit integer")
    report = dict(seed=args.seed, policies=args.policies, projectile_timing=timing_report(),
                  replays=[repeat(mode, args.seed, *args.policies) for mode in args.combat])
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
