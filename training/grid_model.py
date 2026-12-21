"""One private state per seat. Only the selected legal move leaves the actor."""

from time import perf_counter_ns

import numpy as np

from engine.grid import WIDTH, CELLS
from .grid_observation import inputs
from .onnx_policy import compile_model, encode


class ModelError(ValueError):
    """The model failed on a real position after its initial shape check."""


class GridPlayer:
    def __init__(self, policy):
        self.program = compile_model(encode(policy))
        self.memory = np.zeros(self.program.memory, np.float32)
        self.previous_tick = None

    def decide(self, obs):
        started = perf_counter_ns()
        try:
            scores, updated = self.program({**obs, "memory": self.memory})
        except (ValueError, IndexError, ArithmeticError) as exc:
            raise ModelError("Model produced an invalid decision") from exc
        choice = int(np.argmax(np.where(obs["legal"], scores, -np.inf)))
        # A next_memory output can be a view of a much larger tensor.
        self.memory = updated.copy()
        self.elapsed_ns = perf_counter_ns() - started
        return choice

    def act(self, state, seat, p):
        now = int(state.tick)
        obs = inputs(
            state,
            seat,
            p,
            0 if self.previous_tick is None else now - self.previous_tick,
        )
        choice = self.decide(obs)
        self.previous_tick = now
        if not choice:
            return np.array([-1, 0, 0], np.int32)
        slot, cell = divmod(choice - 1, CELLS)
        y, x = divmod(cell, WIDTH)
        return np.array([slot, x, y], np.int32)
