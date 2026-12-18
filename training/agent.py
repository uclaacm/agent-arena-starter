"""Run a JSON policy as a local stdin/stdout agent via python -m training.agent."""

import argparse
import json
import sys

import jax
import numpy as np

from engine import HEART, NAMES, SLOTS, SPIRE, Observation, load_params

from .policy import choices, choose, decision_key, pack, packed_cost, read_policy


def from_protocol(view):
    hp = np.zeros((2, SLOTS), np.int32)
    card = np.zeros_like(hp)
    x = np.zeros_like(hp, dtype=np.float32)
    y = np.zeros_like(x)
    for side, name in enumerate(("own", "enemy")):
        towers = view["towers"][name]
        hp[side, :3] = [towers[k] for k in ("king", "left", "right")]
        card[side, :3] = [HEART, SPIRE, SPIRE]
        for slot, unit in enumerate(view[f"{name}_troops"], 3):
            hp[side, slot] = unit["hp"]
            card[side, slot] = NAMES.index(unit["card"])
            x[side, slot], y[side, slot] = unit["x"], unit["y"]
    return Observation(
        view["tick"],
        view["elixir"],
        np.array(list(map(NAMES.index, view["hand"]))),
        NAMES.index(view["next_card"]),
        hp,
        card,
        x,
        y,
        np.array(view["legal"]),
    )


@jax.jit
def decide(obs, policy, seed, turn, seat, p):
    features, mask, actions = choices(obs, seat, p)
    idx = choose(decision_key(seed, turn, seat), policy, features, mask)
    return actions[idx]


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("policy")
    cli.add_argument("--seed", type=int, default=0)
    cli.add_argument("seat", type=int, choices=[0, 1])
    args = cli.parse_args()
    policy, p = pack(read_policy(args.policy)), load_params()
    for line in sys.stdin:
        view = json.loads(line)
        request = view["request_id"]
        slot, x, y = jax.device_get(
            decide(from_protocol(view), policy, np.uint32(args.seed), request - 1, args.seat, p)
        )
        result = {"request_id": request, "action": "none", "cost": int(packed_cost(policy))}
        if slot >= 0:
            result.update(action="deploy", card=view["hand"][int(slot)], x=float(x), y=float(y))
        print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
