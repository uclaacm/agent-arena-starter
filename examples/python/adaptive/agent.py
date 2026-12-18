"""Protect uncovered lanes first. Use spare energy to attack the weaker Spire."""
from math import hypot

if __package__:  # Official practice opponent
    from orchestrator.agent_sdk import Agent, nearest, push, wait
else:  # Standalone entry in the participant container
    from agent_sdk import Agent, nearest, push, wait


class Player(Agent):
    def act(self, state):
        grid, cards = state["grid"], state["cards"]
        slots = {i: cards[name] for i, name in enumerate(state["hand"]) if state["legal"][i]}
        if not slots:
            return wait()

        # Start defending one deployment second before an enemy reaches the river.
        home = grid.get("home_y", grid["max_y"])
        far_bank = grid["height"] - home - int("home_y" in grid)
        threats = [unit for unit in state["enemy_troops"]
                   if cards[unit["card"]]["speed"]
                   and unit["y"] <= far_bank + cards[unit["card"]]["speed"]]
        for enemy in sorted(threats, key=lambda unit: unit["y"]):
            target = cards[enemy["card"]]

            def counters(card):
                # Siege units ignore mobile targets.
                return card["count"] and not card["siege"] and (card["anti_air"] or not target["flying"])

            def covers(ally):
                card = cards[ally["card"]]
                distance = hypot(ally["x"] - enemy["x"], ally["y"] - enemy["y"])
                return counters(card) and distance <= card["reach"] + card["speed"] + target["speed"]

            if any(covers(ally) for ally in state["own_troops"]):
                continue
            defenders = [i for i, card in slots.items() if counters(card)]
            if defenders:
                # Keep anti-air in hand against ground troops when possible.
                slot = min(defenders, key=lambda i: (slots[i]["anti_air"], slots[i]["cost"]))
                y = max(0, min(home, round(enemy["y"] - slots[slot]["reach"])))
                return nearest(state, slot, round(enemy["x"]), y)
            if "legal_cells" in state:
                spells = [i for i, card in slots.items() if not card["count"]]
                if spells:
                    slot = min(spells, key=lambda i: slots[i]["cost"])
                    return nearest(state, slot, int(enemy["x"]), int(enemy["y"]))

        energy, cap = state["elixir"], state["max_energy"]
        if energy < cap and (threats or state["own_troops"] or energy < cap - 2):
            return wait()

        # Cycle at full energy even if the current hand has no suitable counter.
        troops = [i for i, card in slots.items() if card["speed"] and energy - card["cost"] >= 4]
        if not troops and energy < cap:
            return wait()
        slot = min(troops or slots, key=lambda i: slots[i]["cost"])
        towers = state["towers"]["enemy"]
        x = grid["bridge_x"]
        if 0 < towers["right"] <= towers["left"] or towers["left"] == 0:
            x = grid["max_x"] - x
        return push(state, slot, x)
