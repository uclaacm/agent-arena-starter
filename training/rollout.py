"""One closed-loop simulation for competition, demonstrations, evaluation and RL."""

from functools import partial
from operator import itemgetter
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

from engine import HEART, MAX_STEPS, SPIRE, load_params, observe, reset, step
from engine.compute import ready
from engine import grid

from .policy import choices, choose, decision_key, pack, packed_cost


class Episode(NamedTuple):
    features: jax.Array
    legal: jax.Array
    action: jax.Array
    reward: jax.Array
    valid: jax.Array


def outcome(state, seat):
    return jnp.where(state.winner == -1, 0.0, jnp.where(state.winner == seat, 1.0, -1.0))


def reward(state, after, seat, p):
    """Dense, zero-sum tower damage plus terminal result. No reward after done."""
    lost = (state.hp[:, :3] - after.hp[:, :3]).sum(1)
    hp = p.hp[HEART] + 2 * p.hp[SPIRE]
    damage = (lost[1 - seat] - lost[seat]) / hp
    return jnp.where(state.done, 0.0, damage + outcome(after, seat))


def observe_options(state, seat, p):
    features, legal, actions = choices(observe(state, seat, p), seat, p)
    if p.grid is not None:
        slot, x, y = actions.T
        valid, _ = grid.allowed(state, seat, p, slot, x, y)
        legal = (slot < 0) | valid
    return features, legal, actions


def decide_move(state, seed, turn, seat, policy, p):
    """Common seat inference for human practice, league, and learning games."""
    features, mask, actions = observe_options(state, seat, p)
    valid = ~state.done & ready(state.clock, packed_cost(policy))[seat]
    idx = choose(decision_key(seed, turn, seat), policy, features, mask, valid)
    return actions[idx], Episode(features, mask, idx, jnp.float32(0), valid)


def _both(state, seed, turn, policies, p):
    return jax.vmap(lambda player: decide_move(state, seed, turn, player, policies[player], p))(
        jnp.arange(2)
    )


@jax.jit
def live_step(state, seed, turn, policies, p):
    moves, _ = _both(state, seed, turn, policies, p)
    return step(state, moves, p, costs=packed_cost(policies))


def _game(seed, policies, seat, p, record):
    initial = reset(jax.random.key(seed), p)
    costs = packed_cost(policies)

    def move(state, t):
        moves, samples = _both(state, seed, t, policies, p)
        after = step(state, moves, p, costs=costs)
        if record == "replay":
            sample = after
        elif record == "data":
            sample = jax.tree.map(itemgetter(seat), samples)._replace(
                reward=reward(state, after, seat, p)
            )
        else:
            sample = None
        return after, sample

    final, samples = jax.lax.scan(move, initial, jnp.arange(MAX_STEPS))
    if record == "replay":
        samples = jax.tree.map(lambda a, b: jnp.concatenate((a[None], b)), initial, samples)
    return final.winner, samples


@partial(jax.jit, static_argnames="record")
def batch(seeds, a, b, seats, p, record="data"):
    """Each row specifies a seed, learner, opponent and learner seat."""

    def run(seed, learner, opponent, seat):
        sides = jnp.stack([learner, opponent])
        ordered = jnp.where(seat == 0, sides, sides[::-1])
        winner, sample = _game(seed, ordered, seat, p, record)
        return jnp.where(winner < 0, 0, jnp.where(winner == seat, 1, -1)), sample

    return jax.vmap(run)(seeds, a, b, seats)


_replay = jax.jit(partial(_game, seat=0, record="replay"))


def play_match(a: dict, b: dict, seed: int, *, selection=None, combat="instant",
               final_only=False) -> tuple[int | None, list[dict]]:
    """Run the official game and return the winning seat and spectator frames."""
    from orchestrator.match_log import build_snapshot

    policies = np.stack([pack(a), pack(b)])
    params = load_params(selection=selection, combat=combat)
    winner, frames = jax.device_get(_replay(np.uint32(seed), policies, p=params))
    if not frames.done[-1]:
        raise RuntimeError("Engine did not finish by MAX_STEPS")
    # Validation runs the very same compiled game. It needs proof of a
    # terminal, serializable result, but no spectator stream to archive.
    end = int(frames.done.argmax())
    indices = (end,) if final_only else range(end + 1)
    snapshots = [build_snapshot(jax.tree.map(itemgetter(i), frames)) for i in indices]
    return (int(winner) if winner >= 0 else None), snapshots
