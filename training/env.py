"""Masked discrete actions for Gymnasium and PettingZoo users."""

from typing import ClassVar

import gymnasium as gym
import jax
import jax.numpy as jnp
import numpy as np
from pettingzoo import ParallelEnv

from engine import load_params, reset, step
from engine.compute import MAX_COST, ready

from .policy import ACTIONS, FEATURES, pack, packed_cost, read_policy
from .rollout import decide_move, observe_options, reward


@jax.jit
def _view(state, p):
    return jax.vmap(lambda i: observe_options(state, i, p))(jnp.arange(2))


@jax.jit
def _advance(state, moves, p, costs):
    after = step(state, moves, p, costs=costs)
    return after, reward(state, after, 0, p)


class Arena(ParallelEnv):
    """A simultaneous turn for both agents. Seat IDs match the game protocol."""

    metadata: ClassVar = {"name": "agent_arena_v1"}
    possible_agents: ClassVar = [0, 1]

    def __init__(self, costs=(1, 1), *, combat="instant"):
        if len(costs) != 2 or not all(type(i) is int and 1 <= i <= MAX_COST for i in costs):
            raise ValueError("Expected two bounded integer costs")
        self.costs = np.asarray(costs, np.int32)
        self.p = load_params(combat=combat)
        self._observations = gym.spaces.Dict(
            {
                "features": gym.spaces.Box(0, 1, (ACTIONS, len(FEATURES)), dtype=np.float32),
                "action_mask": gym.spaces.MultiBinary(ACTIONS),
            }
        )
        self._actions = gym.spaces.Discrete(ACTIONS)
        self.agents = []

    def observation_space(self, agent):
        return self._observations

    def action_space(self, agent):
        return self._actions

    def _observe(self):
        x, mask, self.moves = jax.device_get(_view(self.state, self.p))
        mask = np.array(mask)
        mask[~np.asarray(ready(self.state.clock, self.costs)), 1:] = False
        return {i: {"features": x[i], "action_mask": mask[i].astype(np.int8)} for i in self.agents}

    def reset(self, seed=None, options=None):
        self.agents = self.possible_agents.copy()
        self.seed = np.random.default_rng().integers(2**32) if seed is None else seed
        self.state = reset(jax.random.key(self.seed), self.p)
        return self._observe(), {i: {} for i in self.agents}

    def step(self, actions):
        if not self.agents:
            raise RuntimeError("Call reset() before starting a new game")
        if actions.keys() != set(self.agents) or not all(
            self._actions.contains(i) for i in actions.values()
        ):
            raise ValueError("Expected one action index in the action space per seat")
        moves = self.moves[self.agents, [actions[i] for i in self.agents]]
        self.state, score = _advance(self.state, moves, self.p, self.costs)
        obs = self._observe()
        done = bool(self.state.done)
        result = (
            obs,
            {0: float(score), 1: -float(score)},
            dict.fromkeys(self.agents, done),
            dict.fromkeys(self.agents, False),
            {i: {"winner": int(self.state.winner)} for i in self.agents},
        )
        if done:
            self.agents = []
        return result


_decide = jax.jit(decide_move)


class Duel(gym.Env):
    """Train one seat against a fixed JSON policy."""

    def __init__(self, opponent="house", seat=0, cost=1, *, combat="instant"):
        if seat not in (0, 1):
            raise ValueError("seat must be 0 or 1")
        self.seat = seat
        self.opponent = pack(opponent if isinstance(opponent, dict) else read_policy(opponent))
        costs = [cost, cost]
        costs[1 - seat] = int(packed_cost(self.opponent))
        self.arena = Arena(costs, combat=combat)
        self.action_space = self.arena.action_space(seat)
        self.observation_space = self.arena.observation_space(seat)

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self.obs, info = self.arena.reset(seed=seed, options=options)
        self.turn = 0
        return self.obs[self.seat], info[self.seat]

    def step(self, action):
        other = 1 - self.seat
        _, reply = _decide(
            self.arena.state, np.uint32(self.arena.seed), self.turn, other, self.opponent, self.arena.p
        )
        result = self.arena.step({self.seat: action, other: int(reply.action)})
        self.turn += 1
        self.obs = result[0]
        return tuple(item[self.seat] for item in result)
