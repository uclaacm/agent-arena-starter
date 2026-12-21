"""Grid simulation shared by validation, the ranked ladder, and live finals."""

from concurrent.futures import ThreadPoolExecutor

import jax
import jax.numpy as jnp
import numpy as np

from engine import HEART, MAX_STEPS, SPIRE, load_params, reset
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
    from orchestrator.match_log import build_snapshot

    if final_only and on_frame is not None:
        raise ValueError("Live broadcasts require all frames")
    params = load_params(selection=selection, combat=combat)
    frames = MatchFrames()

    def publish(frame):
        frames.append(frame)
        if on_frame is not None:
            on_frame(frame)

    try:
        for _, board in turns(
            a, b, seed, params, live=on_frame is not None, timings=frames.timings
        ):
            if not final_only or board.done:
                publish(decision.annotate(build_snapshot(board), board))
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
        publish(
            dict(
                decision.annotate(build_snapshot(terminal), terminal),
                forfeit="invalid_decision",
            )
        )
    return frames[-1]["winner"], frames
