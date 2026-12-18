"""Save up for a left-lane push. Never spend the last four energy on offense."""
if __package__:  # Official practice opponent
    from orchestrator.agent_sdk import Agent, push, wait
else:  # Standalone entry in the participant container
    from agent_sdk import Agent, push, wait


class Player(Agent):
    def act(self, state):
        energy, cap = state["elixir"], state["max_energy"]
        if energy < cap - 2 or (state["own_troops"] and energy < cap):
            return wait()

        cards = state["cards"]
        slots = {i: cards[name] for i, name in enumerate(state["hand"])
                 if state["legal"][i] and cards[name]["cost"] <= energy - 4}
        # Lead with a siege unit, then a sturdy escort. Keep spells for a full meter.
        troops = [i for i, card in slots.items() if card["speed"]]
        grid = state["grid"]
        if troops:
            slot = max(troops, key=lambda i: (slots[i]["siege"], slots[i]["hp"]))
            return push(state, slot, grid["bridge_x"])
        if slots and energy >= cap:
            return push(state, min(slots, key=lambda i: slots[i]["cost"]), grid["bridge_x"])
        return wait()
