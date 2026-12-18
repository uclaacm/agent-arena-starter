"""Uniformly sample a legal grid action, including wait, from a per-match RNG."""
from random import Random

if __package__:
    from orchestrator.agent_sdk import Agent, deploy, wait
else:
    from agent_sdk import Agent, deploy, wait


class Player(Agent):
    def reset(self, seed):
        self.rng = Random(seed)

    def act(self, state):
        choice = self.rng.choice([i for i, allowed in enumerate(state["legal_cells"]) if allowed])
        if not choice:
            return wait()
        width = state["grid"]["width"]
        slot, cell = divmod(choice - 1, width * state["grid"]["height"])
        return deploy(slot, cell % width, cell // width)
