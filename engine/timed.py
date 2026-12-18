"""Measured-time play. The host supplies at most one due order per seat per prompt."""
from typing import NamedTuple

import jax
import jax.numpy as jnp
from jax import Array

from orchestrator.settings import SETTINGS
from .compute import WAIT
from .model import Params, State
from .systems import deploy, tick


class TimedState(NamedTuple):
    board: State
    spell_due: Array  # Absolute impact tick of each seat's last cast, or -1.


def start(board: State) -> TimedState:
    """Start measured-time play from a fresh board."""
    return TimedState(board, jnp.full_like(board.spell, -1))


def advance(state: TimedState, actions: Array, offsets: Array, params: Params) -> TimedState:
    """Advance one prompt interval. Relative arrival ticks range from 1 to N.

    Use WAIT for a seat with no arrival. Physical events precede delivery on
    the same tick. A result on the prompt boundary is visible to that prompt.
    The caller retains any inference still pending beyond this interval.
    """
    n = SETTINGS.poll_every_n_ticks
    previous = state.board
    actions = jnp.asarray(actions) if params.phases.size > 1 else jnp.asarray(actions, jnp.float32)
    offsets = jnp.asarray(offsets)

    def frame(board, elapsed):
        # A cast flies for N ticks. Only last interval's spells can hit in
        # this interval, even if their owners already cast something else.
        hits = jnp.where(state.spell_due == board.tick + 1, previous.spell, -1)
        board = tick(board, params, spell_hits=(hits, previous.aim_x, previous.aim_y))
        due = (offsets == elapsed) & (actions[:, 0] != WAIT[0])

        def deliver():
            result = deploy(board, jnp.where(due[:, None], actions, jnp.asarray(WAIT, actions.dtype)), params)
            return result._replace(
                accepted=board.accepted | result.accepted,
                spell=jnp.where(due, result.spell, board.spell),
                aim_x=jnp.where(due, result.aim_x, board.aim_x),
                aim_y=jnp.where(due, result.aim_y, board.aim_y),
            )

        return jax.lax.cond(due.any() & ~board.done, deliver, lambda: board), None

    def run():
        initial = previous._replace(
            accepted=jnp.zeros_like(previous.accepted), spell=jnp.full_like(previous.spell, -1),
            aim_x=jnp.zeros_like(previous.aim_x), aim_y=jnp.zeros_like(previous.aim_y),
        )
        board, _ = jax.lax.scan(frame, initial, jnp.arange(1, n + 1))
        due = jnp.where(board.spell >= 0, previous.tick + offsets + n, -1)
        return TimedState(board, due.astype(state.spell_due.dtype))

    return jax.lax.cond(previous.done, lambda: state, run)
