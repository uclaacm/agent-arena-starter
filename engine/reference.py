"""Export the proposed grid combat profile from the simulator's balance data.

Run python -m engine.reference for JSON or add --table for a Markdown stat sheet.
Use combat="delayed" for wind-up and projectile flight. UI pixels never
enter the simulation.
"""
import argparse
import json

from orchestrator.settings import SETTINGS
from .grid import ACTIONS, FORMAT, RULES
from .model import ARENA, BODIES, ROSTER, UNITS, CONTACT, FINE_UNITS, SUBSTEPS, ENERGY_SCALE, flight_limit
from .decks import DECKS, RANKED


def profile(row):
    name = row["name"]
    permanent = row["cost"] == 0
    spell = row["count"] == 0
    mobile = row["speed"] > 0
    if spell:
        kind = "Spell"
    elif permanent:
        kind = "Tower"
    elif not mobile:
        kind = "Building"
    else:
        kind = "Air" if row["flying"] else "Ground"
    if spell:
        delivery = "Cast"
    elif name in CONTACT:
        delivery = "Contact"
    elif row["radius"]:
        delivery = "Area"
    else:
        delivery = "Tracked"
    target = "Structures" if row["siege"] else "All" if row["anti_air"] else "Ground"
    return dict(
        row, kind=kind, delivery=delivery, targets=target,
        ranked=permanent or name in DECKS[RANKED].cards,
        sight=max(row["reach"], ARENA["pursuit_range"]) if mobile else row["reach"],
        tower_damage=(row["damage"] * ARENA["spell_tower_percent"] + 50) // 100
                     if spell else row["damage"],
        deployment_ticks=0 if spell or permanent else SETTINGS.ticks_per_second,
        windup_ticks=0 if spell else 1,
        grid_windup_substeps=BODIES[name].windup,
        max_flight_ticks=flight_limit(row),
        body_radius_units=BODIES[name].radius * UNITS // 100 if not spell else None,
        mass=row["hp"] if mobile else None,
        cast_ticks=SETTINGS.poll_every_n_ticks if spell else 0,
        lifespan_ticks=ARENA["building_seconds"] * SETTINGS.ticks_per_second
                       if kind == "Building" else None,
    )


def reference():
    return dict(
        version=FORMAT, units_per_tile=UNITS, arena=ARENA,
        grid=dict(rules=RULES, actions=ACTIONS, units_per_tile=FINE_UNITS,
                  energy_scale=ENERGY_SCALE, substeps_per_tick=SUBSTEPS),
        ticks_per_second=SETTINGS.ticks_per_second,
        roster=[profile(row) for row in ROSTER], durability=list(durability()),
    )


def durability():
    """One fresh body, stationary and isolated, measured from first impact."""
    by_name = {row["name"]: row for row in ROSTER}
    spire = by_name["Spire"]
    for row in ROSTER:
        if not row["speed"]:
            continue
        hp = row["hp"]
        shots = (hp + spire["damage"] - 1) // spire["damage"]
        yield dict(name=row["name"], spire_hits=shots,
                   ticks_from_first_hit=(shots - 1) * spire["period"],
                   after_sunburst=max(0, hp - by_name["Sunburst"]["damage"]),
                   after_hailbloom=max(0, hp - by_name["Hailbloom"]["damage"]))


def table():
    yield "| Name | Class | Cost | Bodies | HP | Speed | Sight | Reach | Hit | Period | Splash | Targets | Delivery |"
    yield "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- |"
    for row in reference()["roster"]:
        values = [row[key] or "–" for key in (
            "name", "kind", "cost", "count", "hp", "speed", "sight", "reach",
            "damage", "period", "radius", "targets", "delivery")]
        yield "| " + " | ".join(map(str, values)) + " |"


def survival_table():
    yield "| Troop | Spire hits | First hit to lethal (s) | HP after Sunburst | HP after Hailbloom |"
    yield "| --- | ---: | ---: | ---: | ---: |"
    for example in durability():
        seconds = example["ticks_from_first_hit"] / SETTINGS.ticks_per_second
        yield (f"| {example['name']} | {example['spire_hits']} | {seconds:.1f} | "
               f"{example['after_sunburst']} | {example['after_hailbloom']} |")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--table", action="store_true")
    if parser.parse_args().table:
        print(*table(), "", *survival_table(), sep="\n")
    else:
        print(json.dumps(reference(), indent=2))
