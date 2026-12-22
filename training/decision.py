"""One outstanding decision per seat. Delivery happens only at a prompt boundary."""

from concurrent.futures import wait
from time import monotonic_ns

import jax
import jax.numpy as jnp
import numpy as np

from engine.compute import WAIT
from engine.timed import TimedState, advance
from orchestrator.latency import SECOND_NS, schedule
from orchestrator.settings import SETTINGS

POLL = SETTINGS.poll_every_n_ticks
INTERVAL_NS = POLL * SECOND_NS // SETTINGS.ticks_per_second


class InvalidDecision(ValueError):
    """A model failed during a turn. Failures in both seats count as a draw."""

    def __init__(self, seats):
        super().__init__("Model produced an invalid decision")
        self.winner = 1 - seats[0] if len(seats) == 1 else None


def boundary(board, moves, busy, params):
    """Simulate first, then recheck both orders against the same board.

    Every cast arrives on a boundary, so last turn's spell lands at this one.
    A game-ending physics event wins the tie against an arriving order.
    """
    due = jnp.where(board.spell >= 0, board.tick + POLL, -1)
    state = TimedState(board, due.astype(board.spell.dtype))
    after = advance(state, moves, jnp.full((2,), POLL, jnp.int32), params).board
    clock = board.clock._replace(
        spent=board.clock.spent + (busy == 0).astype(jnp.int32),
        busy=busy,
    )
    return after._replace(clock=clock)


step = jax.jit(boundary)


def deployment_result(board, seat):
    """A match-ending tick precedes delivery, so that order never reaches the legality check."""
    if board.done:
        return "expired"
    return "deployments" if board.accepted[seat] else "rejected"


def annotate(frame, board):
    """Store actual missed buckets in the replay. Never expose an outstanding action."""
    intervals = int(board.tick) // POLL
    for seat, player in enumerate(frame["players"]):
        replies = int(board.clock.spent[seat])
        player.pop("compute_budget", None)
        player.pop("compute_spent", None)
        player.pop("compute_busy", None)
        player.update(
            replies=replies,
            skipped=max(0, intervals - replies),
            thinking=bool(board.clock.busy[seat]) and not frame["game_over"],
        )
    return frame


class Seat:
    """Only the caller that owns this seat may start or release a move."""

    def __init__(self, player, seat, params):
        self.player = player
        self.seat = seat
        self.params = params
        self.pending = None
        self.flight = None
        self.latencies = []
        self.skipped = 0
        self.last_ns = None

    @property
    def busy(self):
        return self.flight is not None or self.pending is not None

    def _infer(self, state):
        move = self.player.act(state, self.seat, self.params)
        return move, self.player.elapsed_ns

    def prompt(self, state, pool=None):
        if self.busy:
            return
        self.sent = int(state.tick)
        if pool is None:
            self.pending = self._infer(state)
        else:
            self.flight = pool.submit(self._infer, state)

    def deliver(self, tick):
        """Close the interval starting at tick, even when a live call is still running."""
        if self.flight is not None and self.flight.done():
            self.pending = self.flight.result()
            self.flight = None
        if self.pending is not None:
            move, elapsed = self.pending
            if schedule(self.sent, elapsed).next_prompt <= tick + POLL:
                self.pending = None
                self.last_ns = elapsed
                self.latencies.append(elapsed)
                return move
        self.skipped += 1
        return WAIT


def collect(seats, state, pool=None):
    """Accelerated games charge measured time. Live games wait at most one bucket."""
    from .grid_model import ModelError

    failed = []
    deadline = monotonic_ns() + INTERVAL_NS
    for seat in seats:
        try:
            seat.prompt(state, pool)
        except ModelError:
            failed.append(seat.seat)
    flights = [s.flight for s in seats if s.flight is not None]
    if flights:
        wait(flights, timeout=max(0, deadline - monotonic_ns()) / SECOND_NS)
    moves = []
    for seat in seats:
        try:
            moves.append(seat.deliver(int(state.tick)))
        except ModelError:
            failed.append(seat.seat)
    if failed:
        raise InvalidDecision(failed)
    return np.asarray(moves, np.int32), np.array([s.busy for s in seats], np.int32)
