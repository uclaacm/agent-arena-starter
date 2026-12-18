"""Names and versions of every file and message format, so they're defined once. docs/FORMATS.md describes each,
and schemas/ has a JSON Schema per format. Adding a field keeps the version; renaming, removing, or changing the
meaning of one bumps it."""

PROTOCOL_VERSION = 1  # the messages agents receive and send (sent as "protocol_version" in every observation)
REPLAY = {"format": "agent-arena/replay", "version": 2}  # one spectator snapshot per recorded frame
DECISIONS = {"format": "agent-arena/decisions", "version": 1}  # what each player saw and did at every decision
BRACKET_RESULTS = {"format": "agent-arena/bracket-results", "version": 1}


def entity_defaults(card: str) -> dict:
    """Lossless defaults for individual JSONL replay records."""
    return {
        "kind": "unit",
        "is_tower": card in ("Heart", "Spire"),
        "active": True,
        "deploy_until": 0,
    }


def compact_snapshot(frame: dict) -> dict:
    """Keep every decision independently readable and leave live frames untouched."""
    if "entities" not in frame:
        return frame
    entities = []
    for entity in frame["entities"]:
        defaults = entity_defaults(entity["card"])
        entities.append({k: v for k, v in entity.items() if k not in defaults or v != defaults[k]})
    return {**frame, "replay_version": REPLAY["version"], "entities": entities}


def expand_snapshot(frame: dict) -> dict:
    if frame.get("replay_version") != REPLAY["version"]:
        return frame
    full = frame.copy()
    del full["replay_version"]
    full["entities"] = [entity_defaults(e["card"]) | e for e in frame["entities"]]
    return full
