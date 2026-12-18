"""Timed inference for the masked PyTorch clone. No simulator dependencies."""

import json
from pathlib import Path

import torch
from agent_sdk import Agent, deploy, wait


class Player(Agent):
    def reset(self, seed):
        folder = Path(__file__).parent
        self.arena = json.loads((folder / "arena.json").read_text())
        policy = json.loads((folder / "policy.json").read_text())
        self.weights = torch.tensor(list(policy["weights"].values()), dtype=torch.float32)
        self.names = list(policy["weights"])
        if not torch.isfinite(self.weights).all():
            raise ValueError("Invalid model parameters")

    def candidates(self, state):
        """Encode in the demonstrations' order: wait, then slot, lane and depth."""
        grid = state["grid"]
        actions = [wait()]
        rows = [[0.0] * len(self.names)]

        def pressure(units, right):
            count = sum((unit["x"] >= grid.get("width", grid["max_x"]) / 2) == right for unit in units)
            return min(count / 3, 1)

        lanes = []
        for right, lane in enumerate(("left", "right")):
            lanes.append(dict(
                left=1 - right, support=pressure(state["own_troops"], right),
                threat=pressure(state["enemy_troops"], right),
                weak=1 - state["towers"]["enemy"][lane] / self.arena["spire_hp"],
            ))
        for slot, card in enumerate(state["hand"]):
            if not state["legal"][slot]:
                continue
            for right, lane in enumerate(lanes):
                x = grid["max_x"] - grid["bridge_x"] if right else grid["bridge_x"]
                for front, y in enumerate((self.arena["spire_y"], grid["max_y"])):
                    if "legal_cells" in state:
                        stats = state["cards"][card]
                        bank = grid["home_y"] + 1
                        if not stats["count"]:
                            y = grid["height"] - (bank if front else grid["spire_y"] + 1)
                        elif stats["speed"]:
                            y = bank - 1 if front else grid["spire_y"] + 1
                        else:
                            y = (bank if front else grid["spire_y"]) - grid["building_setback"] - 1
                        index = 1 + (slot * grid["height"] + y) * grid["width"] + x
                        if not state["legal_cells"][index]:
                            continue
                    features = dict(lane, deploy=1, front=front,
                                    energy=state["elixir"] / self.arena["max_energy"],
                                    rear_guard=lane["threat"] * (1 - front))
                    rows.append([int(name == "card:" + card) if name.startswith("card:")
                                 else features[name] for name in self.names])
                    actions.append(deploy(slot, x, y))
        return actions, torch.tensor(rows, dtype=torch.float32)

    @torch.inference_mode()
    def act(self, state):
        actions, inputs = self.candidates(state)
        return actions[(inputs @ self.weights).argmax().item()]
