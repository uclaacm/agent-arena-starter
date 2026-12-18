"""One in-flight inference per seat. Time and cost are in decision intervals."""
from typing import NamedTuple

import jax.numpy as jnp
from jax import Array

from orchestrator.settings import SETTINGS

MAX_STEPS = -(-SETTINGS.max_ticks // SETTINGS.poll_every_n_ticks)
BUDGET = MAX_STEPS
MAX_COST = 8
WAIT = (-1, 0, 0)


class Clock(NamedTuple):
    spent: Array
    busy: Array
    pending: Array
    card: Array


def reset_clock(dtype=jnp.float32) -> Clock:
    zero = jnp.zeros(2, jnp.int32)
    return Clock(zero, zero, jnp.broadcast_to(jnp.array(WAIT, dtype), (2, 3)), zero - 1)


def ready(clock: Clock, costs: Array) -> Array:
    """Seats with enough time for another complete inference."""
    costs = jnp.asarray(costs)
    valid = (costs >= 1) & (costs <= MAX_COST) & (costs == costs.astype(jnp.int32))
    return valid & (clock.busy == 0) & (costs <= BUDGET - clock.spent)


def schedule(clock: Clock, deck: Array, actions: Array, costs: Array) -> tuple[Clock, Array]:
    """Reserve the entire cost on admission. Release the order only on its last interval."""
    start = ready(clock, costs)
    charge = jnp.where(start, jnp.asarray(costs, jnp.int32), 0)
    duration = clock.busy + charge
    pending = jnp.where(start[:, None], actions, clock.pending)
    slot = pending[:, 0].astype(jnp.int32).clip(0, 3)
    held = deck[jnp.arange(2), slot]
    card = jnp.where(start, held, clock.card)
    due = (duration == 1) & (card == held)
    waiting = duration > 1
    idle = jnp.array(WAIT, clock.pending.dtype)
    after = Clock(
        spent=clock.spent + charge,
        busy=jnp.maximum(duration - 1, 0),
        pending=jnp.where(waiting[:, None], pending, idle),
        card=jnp.where(waiting, card, -1),
    )
    return after, jnp.where(due[:, None], pending, idle)
