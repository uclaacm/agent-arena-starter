"""Grid simulation shared by validation, the ranked ladder, and live finals."""

from concurrent.futures import ThreadPoolExecutor

import jax
import jax.numpy as jnp
import numpy as np

from engine import HEART, MAX_STEPS, SPIRE, load_params, reset
from orchestrator.settings import SETTINGS
from . import decision
from .decision import InvalidDecision


def outcome(state, seat):
    return jnp.where(
        state.winner == -1, 0.0, jnp.where(state.winner == seat, 1.0, -1.0)
    )


def reward(state, after, seat, p):
    """Dense, zero-sum tower damage plus terminal result. No reward after done."""
    lost = (state.hp[:, :3] - after.hp[:, :3]).sum(1)
    hp = p.hp[HEART] + 2 * p.hp[SPIRE]
    damage = (lost[1 - seat] - lost[seat]) / hp
    return jnp.where(state.done, 0.0, damage + outcome(after, seat))


_reset = jax.jit(reset)


class MatchFrames(list):
    """Only the public list is serialized by replay and broadcast endpoints."""

    def __init__(self, frames=(), *, timings=None):
        super().__init__(frames)
        self.timings = timings if timings is not None else []


GRID_LOG = "aaa-grid-decisions-v1"


class DecisionLog:
    """Record only actual replies. Busy intervals are not voluntary waits."""

    def __init__(self):
        self.sent = [0, 0]
        self.events = []

    def record(self, previous, moves, board, timings):
        # Inference sees the hand at the prompt. A seat cannot play another
        # card until this order arrives, so its hand hasn't cycled since then.
        arrival = previous["tick"] + SETTINGS.poll_every_n_ticks
        for seat, player in enumerate(previous["players"]):
            if len(timings[seat]) == player["replies"]:
                continue
            slot, x, y = map(int, moves[seat])
            card = player["hand"][slot] if slot >= 0 else None
            action = dict(action="wait") if card is None else dict(action="deploy", slot=slot, x=x, y=y)
            # Physics can end the game before the scheduled order is applied.
            if board.done:
                status = "expired"
            elif card is None:
                status = "wait"
            else:
                status = "applied" if board.accepted[seat] else "illegal"
            self.events.append(dict(
                seat=seat, tick=self.sent[seat], elapsed_ns=timings[seat][-1],
                arrival=arrival, next_prompt=arrival, action=action, card=card, status=status,
            ))
            self.sent[seat] = arrival

    def finish(self, tick):
        return dict(
            format=GRID_LOG, combat="grid", ticks=tick, events=self.events,
            settings=dict(poll_every_n_ticks=SETTINGS.poll_every_n_ticks,
                          ticks_per_second=SETTINGS.ticks_per_second),
            unanswered=[dict(seat=i, tick=t) for i, t in enumerate(self.sent) if t < tick],
        )


def turns(a, b, seed, params, *, live=False, timings=None):
    """Yield the opening (no orders) and each pair of orders with the resulting board."""
    from .grid_model import GridPlayer

    if params.grid is None:
        raise ValueError("ONNX matches require grid combat")
    seats = [
        decision.Seat(GridPlayer(model), i, params) for i, model in enumerate((a, b))
    ]
    if timings is not None:
        timings.extend(s.latencies for s in seats)
    board = _reset(jax.random.key(np.uint32(seed)), params)
    if live:
        from .grid_observation import inputs

        # Compile observations and physics before the first live timestamp.
        inputs(board, 0, params, 0)
        decision.step.lower(
            board, np.zeros((2, 3), np.int32), np.zeros(2, np.int32), params
        ).compile()
    yield None, board
    pool = ThreadPoolExecutor(max_workers=2) if live else None
    try:
        for _ in range(MAX_STEPS):
            moves, busy = decision.collect(seats, board, pool)
            board = decision.step(board, moves, busy, params)
            yield moves, board
            if board.done:
                return
        raise RuntimeError("Engine did not finish by MAX_STEPS")
    finally:
        if pool is not None:
            pool.shutdown(wait=False, cancel_futures=True)


def play_match(
    a: dict,
    b: dict,
    seed: int,
    *,
    selection=None,
    combat="grid",
    final_only=False,
    on_frame=None,
) -> tuple[int | None, list[dict]]:
    """Play two stateful models. Only the engine state crosses into spectator frames."""
    from orchestrator.match_log import host_snapshot

    if final_only and on_frame is not None:
        raise ValueError("Live broadcasts require all frames")
    params = load_params(selection=selection, combat=combat)
    frames = MatchFrames()
    log = None if final_only else DecisionLog()

    def publish(board, moves=None, **extra):
        host = jax.device_get(board)
        if log is not None and moves is not None:
            log.record(frames[-1], moves, host, frames.timings)
        frame = decision.annotate(host_snapshot(host), host)
        frame.update(extra)
        frames.append(frame)
        if on_frame is not None:
            on_frame(frame)

    try:
        for moves, board in turns(
            a, b, seed, params, live=on_frame is not None, timings=frames.timings
        ):
            if not final_only or board.done:
                publish(board, moves)
    except InvalidDecision as failure:
        if final_only:
            raise  # Reject the submission during its self-play check.
        # Follow the same one-tick forfeit convention as the timed judge.
        # Unexpected engine and host failures are never scored as model errors.
        terminal = board._replace(
            tick=board.tick + 1,
            done=True,
            winner=-1 if failure.winner is None else failure.winner,
        )
        publish(terminal, forfeit="invalid_decision")
    if log is not None:
        frames.trace = log.finish(frames[-1]["tick"])
    return frames[-1]["winner"], frames
