"""Card pools are public. Only the two shuffled draw orders are hidden."""
from typing import NamedTuple


class Deck(NamedTuple):
    name: str
    style: str
    tip: str
    cards: tuple[str, ...]


RANKED = "cycle"
SIZE = 8
# Each column is also a playable faction. Drafting splits each pair once.
PAIRS = (
    ("Mossback", "Lumen"),
    ("Hoppers", "Roottusk"),
    ("Pollen", "Quill"),
    ("Thorn", "Puffcaps"),
    ("Pebbles", "Wisp"),
    ("Kiln", "Marble"),
    ("Bramble", "Cairn"),
    ("Sunburst", "Hailbloom"),
)
DECKS = {
    "cycle": Deck("Flash Current", "Fast cycle",
                  "Clear a lane with Roottusk, then send Lumen over the river under air cover.",
                  ("Lumen", "Pebbles", "Marble", "Thorn", "Pollen", "Roottusk", "Sunburst", "Hailbloom")),
    "beatdown": Deck("Moss March", "Beatdown",
                     "Build a push behind Mossback. Kiln clears groups and Pollen covers the air.",
                     ("Mossback", "Roottusk", "Pollen", "Kiln", "Pebbles", "Wisp", "Sunburst", "Hailbloom")),
    "bait": Deck("Spore Trap", "Spell bait",
                 "Draw out a splash spell with Puffcaps, then rush the other lane with Hoppers.",
                 ("Hoppers", "Puffcaps", "Pebbles", "Wisp", "Thorn", "Quill", "Cairn", "Hailbloom")),
    "pressure": Deck("Twin Rapids", "Bridge pressure",
                     "Split Lumen and Hoppers between bridges. Use Thorn to turn a defense into a push.",
                     ("Lumen", "Hoppers", "Thorn", "Roottusk", "Pollen", "Marble", "Sunburst", "Hailbloom")),
    "control": Deck("Briar Keep", "Control",
                    "Pull attackers into Cairn and protect Quill. Send Hoppers once the lane is clear.",
                    ("Cairn", "Quill", "Thorn", "Hoppers", "Wisp", "Marble", "Sunburst", "Hailbloom")),
    "air": Deck("Cloud Garden", "Air push",
                "Fly over the river with Lumen, Wisp and Pollen. Keep Sunburst for ranged defenders.",
                ("Lumen", "Wisp", "Pollen", "Puffcaps", "Bramble", "Roottusk", "Sunburst", "Hailbloom")),
    "grove": Deck("Grove", "Faction",
                  "A ground formation built around a heavy front line, siege runners and fire support.",
                  tuple(a for a, _ in PAIRS)),
    "vale": Deck("Vale", "Faction",
                 "Flying pressure backed by long-range defenders and a cheap area spell.",
                 tuple(b for _, b in PAIRS)),
}


def lineup(selection=None):
    """Validate a complete match configuration before allocating a practice worker."""
    if selection is None:
        selection = {"mode": "ranked"}
    if type(selection) is not dict:
        raise ValueError("Choose a practice mode.")
    if selection == {"mode": "ranked"}:
        return (DECKS[RANKED].cards,) * 2
    if selection.keys() == {"mode", "blue", "red"} and selection["mode"] == "preset":
        names = (selection["blue"], selection["red"])
        if all(type(name) is str and name in DECKS for name in names):
            return tuple(DECKS[name].cards for name in names)
    if selection.keys() == {"mode", "picks"} and selection["mode"] == "draft":
        picks = selection["picks"]
        if (type(picks) is list and len(picks) == SIZE
                and all(type(i) is int and i in (0, 1) for i in picks)):
            return tuple(tuple(pair[pick ^ side] for pair, pick in zip(PAIRS, picks, strict=True))
                         for side in (0, 1))
    raise ValueError("Choose two preset decks or finish all eight draft picks.")
