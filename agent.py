"""Edit Player.act and try it with uv run evaluate.py --player agent."""

from arena import Agent, push, wait


class Player(Agent):
    def act(self, state):
        # Save some energy for defense. Try changing this threshold.
        if state["elixir"] < 6:
            return wait()

        # Play the cheapest available card near the left bridge.
        slots = [i for i, legal in enumerate(state["legal"]) if legal]
        if not slots:
            return wait()
        slot = min(slots, key=lambda i: state["cards"][state["hand"][i]]["cost"])
        return push(state, slot, state["grid"]["bridge_x"])
