"""Participant API. No engine, host credentials or third-party packages needed."""

from abc import ABC, abstractmethod
from contextlib import redirect_stdout
import importlib
import json
import sys


class Agent(ABC):
    def reset(self, seed: int) -> None:
        """Load weights and initialize per-match state here."""

    @abstractmethod
    def act(self, state: dict) -> dict:
        """Return wait() or deploy(slot, x, y) on your local grid."""


def wait() -> dict:
    return {"action": "wait"}


def deploy(slot: int, x: int, y: int) -> dict:
    return {"action": "deploy", "slot": slot, "x": x, "y": y}


def nearest(state, slot, x, y):
    """Choose the legal cell closest to a tactic's intended target. Ties use cell ID."""
    if "legal_cells" not in state:
        return deploy(slot, x, y)
    width, height = state["grid"]["width"], state["grid"]["height"]
    start = 1 + slot * width * height
    mask = state["legal_cells"][start:start + width * height]
    cell = min((i for i, ok in enumerate(mask) if ok),
               key=lambda i: (i % width - x) ** 2 + (i // width - y) ** 2, default=None)
    return wait() if cell is None else deploy(slot, cell % width, cell // width)


def push(state, slot, x):
    """Aim a troop near the bridge or spend a spell on the enemy Spire."""
    grid = state["grid"]
    card = state["cards"][state["hand"][slot]]
    y = grid.get("home_y", grid["max_y"]) if card["speed"] else grid["spire_y"]
    if "legal_cells" in state and not card["count"]:
        y = grid["height"] - grid["spire_y"] - 1
    return nearest(state, slot, x, y)


def serve(module: str, seed: int) -> None:
    # The container runs this file directly. Expose the same base class to agent.py.
    sys.modules["agent_sdk"] = sys.modules[__name__]
    sys.modules["arena"] = sys.modules[__name__]
    sys.path.insert(0, "/agent")
    protocol = sys.stdout

    def send(data):
        print(json.dumps(data, allow_nan=False, separators=(",", ":")),
              file=protocol, flush=True)

    with redirect_stdout(sys.stderr):
        cls = importlib.import_module(module).Player
        if not isinstance(cls, type) or not issubclass(cls, Agent):
            raise TypeError("agent.py must export class Player(Agent)")
        agent = cls()
        agent.reset(seed)
        send({"ready": True})
        for line in sys.stdin:
            send(agent.act(json.loads(line)))


if __name__ == "__main__":
    serve(sys.argv[1], int(sys.argv[2]))
