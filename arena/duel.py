"""Play Arena models, grid checkpoints and local SDK agents together."""

from pathlib import Path
from time import perf_counter_ns

import jax
import numpy as np

from engine import load_params, reset
from training import decision
from orchestrator.agent_sdk import Agent
from orchestrator.timed_match import observation, order, research_seed
from training.grid import load_player
from training.policy import is_onnx_opponent, read_policy
from training.grid_model import GridPlayer


_reset = jax.jit(reset)


class LocalPlayer:
    def __init__(self, player):
        self.player = player

    def act(self, board, seat, params):
        view = observation(board, seat, params, None)
        start = perf_counter_ns()
        move = order(self.player.act(view), seat, cells=True)
        self.elapsed_ns = perf_counter_ns() - start
        return move


def _player(source, seed, seat, params):
    """Create one independently timed seat. Only explicit classes run user code."""
    if isinstance(source, type) and issubclass(source, Agent):
        player = source()
        player.reset(research_seed(seed, seat))
    elif not isinstance(source, (str, Path)):
        raise ValueError("Choose an Agent subclass, a baseline name or a model path")
    elif is_onnx_opponent(source):
        agent = GridPlayer(read_policy(source))
        return decision.Seat(agent, seat, params)
    else:
        player = load_player(source, research_seed(seed, seat))

    return decision.Seat(LocalPlayer(player), seat, params)


def evaluate(candidate, against="adaptive", *, seed=7000, pairs=1):
    """Play each seed in both seats at training speed, without wall-clock delays.

    Supply an Agent subclass, a full-grid ONNX file, a grid checkpoint directory
    or a built-in player name. Both sides receive the same grid rules.
    """
    if (
        type(pairs) is not int
        or pairs < 1
        or type(seed) is not int
        or not 0 <= seed <= 2**32 - pairs
    ):
        raise ValueError("Choose at least one pair and unsigned 32-bit game seeds")
    params = load_params(combat="grid")
    result = dict(wins=0, draws=0, losses=0, deployments=0, rejected=0, expired=0)
    latency = []
    result["skipped"] = 0
    for current in range(seed, seed + pairs):
        for seat in (0, 1):
            sources = (candidate, against) if seat == 0 else (against, candidate)
            seats = [_player(s, current, i, params) for i, s in enumerate(sources)]
            state = _reset(jax.random.key(np.uint32(current)), params)
            while not state.done:
                actions, busy = decision.collect(seats, state)
                state = decision.step(state, actions, busy, params)
                if actions[seat, 0] >= 0:
                    if state.done:
                        result["expired"] += 1
                    else:
                        result[
                            "deployments" if state.accepted[seat] else "rejected"
                        ] += 1
            me = seats[seat]
            result["expired"] += int(me.pending is not None and me.pending[0][0] >= 0)
            result["skipped"] += me.skipped
            latency.extend(me.latencies)
            if me.pending is not None:
                latency.append(me.pending[1])
            winner = int(state.winner)
            result[
                "draws" if winner == -1 else "wins" if winner == seat else "losses"
            ] += 1
    result["decisions"] = len(latency)
    latency.sort()
    result["latency_ms"] = {
        label: round(latency[(len(latency) * rank - 1) // 100] / 1e6, 3)
        for label, rank in (("p50", 50), ("p95", 95), ("max", 100))
    }
    return result
