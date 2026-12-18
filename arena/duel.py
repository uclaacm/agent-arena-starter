"""Play compact JSON policies, grid checkpoints and local SDK agents together."""

from pathlib import Path

import jax
import numpy as np

from engine import load_params, reset, step
from orchestrator.agent_sdk import Agent
from orchestrator.timed_match import observation, order, research_seed
from training.grid import PLAYERS, REFERENCES, load_player
from training.policy import PUBLIC, pack, policy_cost, read_policy
from training.rollout import decide_move

from . import ROOT


_reset = jax.jit(reset)
_step = jax.jit(step)


@jax.jit
def _compact(board, seed, turn, seat, weights, params):
    # The engine's credit clock holds costly actions until they are due.
    return decide_move(board, seed, turn, seat, weights, params)[0]


def _player(source, seed, seat, params):
    """Return an action callback and credit cost. Only explicit classes run user code."""
    if isinstance(source, type) and issubclass(source, Agent):
        player = source()
        player.reset(research_seed(seed, seat))
    elif not isinstance(source, (str, Path)):
        raise ValueError("Choose an Agent subclass, a baseline name or a model path")
    elif source not in PLAYERS and (source in PUBLIC or Path(source).suffix == ".json"):
        policy = read_policy(source)
        weights = pack(policy)

        def predict(board, turn):
            return _compact(board, np.uint32(seed), turn, seat, weights, params)

        return predict, policy_cost(policy)
    else:
        folder = ROOT / "reference" / source if source in REFERENCES else source
        player = load_player(folder, research_seed(seed, seat))

    def act(board, turn):
        view = observation(board, seat, params, None)
        return order(player.act(view), seat, cells=True)

    return act, 1


def evaluate(candidate, against="adaptive", *, seed=7000, pairs=1):
    """Play each seed in both seats at training speed, without wall-clock delays.

    Supply an Agent subclass, a compact JSON file, a grid checkpoint directory
    or a built-in player name. Both sides receive the same grid rules.
    """
    if type(pairs) is not int or pairs < 1 or type(seed) is not int or not 0 <= seed <= 2**32 - pairs:
        raise ValueError("Choose at least one pair and unsigned 32-bit game seeds")
    params = load_params(combat="grid")
    result = dict(wins=0, draws=0, losses=0, deployments=0, rejected=0, expired=0)
    for current in range(seed, seed + pairs):
        for seat in (0, 1):
            sources = (candidate, against) if seat == 0 else (against, candidate)
            players, costs = zip(*(_player(s, current, i, params) for i, s in enumerate(sources)))
            costs = np.asarray(costs, np.int32)
            state = _reset(jax.random.key(np.uint32(current)), params)
            turn = 0
            attempted = accepted = 0
            while not state.done:
                actions = np.asarray([play(state, turn) for play in players], np.int32)
                state = _step(state, actions, params, costs=costs)
                attempted += int(actions[seat, 0] >= 0)
                accepted += int(state.accepted[seat])
                turn += 1
            expired = int(state.clock.pending[seat, 0] >= 0)
            result["deployments"] += accepted
            result["expired"] += expired
            result["rejected"] += attempted - accepted - expired
            winner = int(state.winner)
            result["draws" if winner == -1 else "wins" if winner == seat else "losses"] += 1
    return result
