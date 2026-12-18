"""Protocol v1 subprocess seats using the same decision loop as training."""
from contextlib import ExitStack
from dataclasses import asdict
import json
from pathlib import Path
import time

import jax
import numpy as np

from engine import load_params, reset, step
from engine.compute import MAX_COST, ready
from orchestrator.agent_process import AgentProcess
from orchestrator.formats import DECISIONS, PROTOCOL_VERSION
from orchestrator.match_log import append_snapshot, build_snapshot
from orchestrator.settings import SETTINGS
from orchestrator.state_projection import decode, project_state

_advance = jax.jit(step)
_start = jax.jit(reset)
_available = jax.jit(ready)


def poll(agents, payloads, request_id, deadline_seconds):
    # Both requests leave before either response is read. One shared deadline.
    sent = [data is not None and agent.send_request(data) for agent, data in zip(agents, payloads)]
    deadline = time.monotonic() + deadline_seconds
    responses = []
    for agent, ok in zip(agents, sent):
        answer = agent.await_response(request_id, deadline) if ok else None
        if answer is not None:
            cost = answer.get("cost", 1)
            if type(cost) is not int or not 1 <= cost <= MAX_COST:
                answer = None
        responses.append(answer)
    return responses


class DecisionLog:
    """Associate delayed acceptance with the observation that produced the order."""

    def __init__(self):
        self.rows = []
        self.pending = [None, None]

    def record(self, before, after, payloads, actions, costs):
        for side, data in enumerate(payloads):
            if data is not None:
                action = actions[side]
                row = dict(tick=before, player=side, observation=data, action=action,
                           cost=int(costs[side]), execution_tick=None, accepted=None,
                           missed=action is None)
                self.rows.append(row)
                if costs[side] > data['compute_remaining']:
                    continue
                self.pending[side] = row
            row = self.pending[side]
            if row is not None and after.clock.busy[side] == 0:
                row['execution_tick'] = before
                if row['action'] and row['action']['action'] == 'deploy':
                    row['accepted'] = bool(after.accepted[side])
                self.pending[side] = None


def run_match(
    agent_a_command: list[str],
    agent_b_command: list[str],
    seed: int,
    deadline_seconds: float = SETTINGS.deadline_seconds,
    max_ticks: int = SETTINGS.max_ticks,
    startup_grace_seconds: float = SETTINGS.startup_grace_seconds,
    log_path: Path | None = None,
    decisions_path: Path | None = None,
) -> dict:
    """Run simultaneous decisions from tick zero. A custom tick cap can truncate a game."""
    if max_ticks < 1:
        raise ValueError('max_ticks must be positive')
    commands = [agent_a_command, agent_b_command]
    misses = [0, 0]
    forfeited = None
    params = load_params()
    state = _start(jax.random.key(seed), params)
    with ExitStack() as stack:
        if log_path is not None:
            log_path.parent.mkdir(parents=True, exist_ok=True)
            log_path.unlink(missing_ok=True)
            append_snapshot(log_path, build_snapshot(state))

        decisions = None
        if decisions_path is not None:
            decisions_path.parent.mkdir(parents=True, exist_ok=True)
            decisions = stack.enter_context(decisions_path.open('w'))
            history = DecisionLog()
            settings = {**asdict(SETTINGS), 'deadline_seconds': deadline_seconds,
                        'max_ticks': max_ticks, 'startup_grace_seconds': startup_grace_seconds}
            decisions.write(json.dumps({**DECISIONS, 'protocol_version': PROTOCOL_VERSION, 'seed': seed,
                                        'settings': settings, 'players': commands}) + '\n')

        agents = []
        for side, command in enumerate(commands):
            agent = AgentProcess(command + [str(side)])
            stack.callback(agent.close)
            agents.append(agent)

        request_id = 0
        grace_ends = time.monotonic() + startup_grace_seconds
        while not state.done and state.tick < max_ticks:
            request_id += 1
            available = jax.device_get(_available(state.clock, 1))
            payloads = [project_state(state, side, request_id, params) if ok else None
                        for side, ok in enumerate(available)]
            grace = time.monotonic() < grace_ends
            responses = poll(agents, payloads, request_id, deadline_seconds)
            costs = np.array([r.get('cost', 1) if r else 1 for r in responses], np.int32)
            actions, orders = zip(*(decode(response, data['hand'] if data else [])
                                    for response, data in zip(responses, payloads)))
            for side, response in enumerate(responses):
                if not available[side]:
                    continue
                if response is not None:
                    misses[side] = 0
                elif not grace:
                    misses[side] += 1

            before = int(state.tick)
            state = jax.device_get(_advance(state, np.asarray(orders, np.float32), params,
                                            max_ticks - before, costs=costs))
            if decisions:
                history.record(before, state, payloads, actions, costs)

            failures = [side for side, n in enumerate(misses) if n >= SETTINGS.max_consecutive_misses]
            if failures:
                forfeited = failures[0] if len(failures) == 1 else 'both'
                state = state._replace(done=True, winner=-1 if forfeited == 'both' else 1 - forfeited)
            if log_path is not None:
                append_snapshot(log_path, build_snapshot(state))

        result = dict(winner=int(state.winner) if state.winner >= 0 else None,
                      forfeited_by=forfeited, ticks=int(state.tick), completed=bool(state.done), seed=seed)
        if decisions:
            for row in history.rows:
                decisions.write(json.dumps(row) + '\n')
            decisions.write(json.dumps({'result': result}) + '\n')
        return result
