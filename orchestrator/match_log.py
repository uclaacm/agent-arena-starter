import json
from pathlib import Path

import jax
import numpy as np

from engine import NAMES, ROSTER, State
from engine.compute import BUDGET
from engine.model import BODIES, ENERGY_SCALE, FINE_UNITS, SUBSTEPS
from orchestrator.settings import SETTINGS
from orchestrator.formats import compact_snapshot
from orchestrator.entity_view import iter_live_entities, position, tower_health


def recent_attacks(s, scale):
    """Release and arrival records keyed by spawn identity and simulation time."""
    steps = SUBSTEPS if s.fine is not None else 1
    now = int(s.fine.elapsed if s.fine is not None else s.tick)
    since = now - SETTINGS.poll_every_n_ticks * steps
    cards = {int(uid): NAMES[card] for uid, card in zip(s.uid.flat, s.card.flat)}
    grid = s.fine is not None and s.fine.grid is not None
    for q in (s.previous_shots, s.shots):
        yield from attack_events(q, scale, since, now, cards, steps, grid)


def attack_events(q, scale, since, now, cards, steps, grid):
    for owner, row in enumerate(q.released):
        for slot, start in enumerate(row):
            idx = owner, slot
            impact = int(q.impact[idx])
            if not start or impact <= since:
                continue
            card = ROSTER[q.card[idx]]
            x, y = position(q.source_x[idx] / scale, q.source_y[idx] / scale)
            tx, ty = position(q.x[idx] / scale, q.y[idx] / scale)
            event = dict(player_id=owner, card=card["name"], damage=card["damage"], is_tower=slot < 3,
                         source_id=int(q.source_uid[idx]), source_x=x, source_y=y,
                         target_id=int(q.target_uid[idx]), target_x=tx, target_y=ty,
                         release_substep=int(start), impact_substep=impact,
                         windup_substeps=BODIES[card["name"]].windup if grid else steps)
            if event["target_id"] in cards:
                event["target_card"] = cards[event["target_id"]]
            if card["radius"]:
                event["impact_radius"] = card["radius"]
            if now >= impact:
                event["connected"] = bool(q.connected[idx])
            yield event


def recent_impacts(s):
    # Snapshots align to poll boundaries except the final partial window.
    now = int(s.fine.elapsed)
    if not now:
        return
    window = len(s.impacts)
    first = (now - 1) // window * window
    for offset, owner, slot in np.argwhere(s.impacts[:now - first, :, :, 1]):
        uid, loss, x, y = s.impacts[offset, owner, slot]
        x, y = position(x / FINE_UNITS, y / FINE_UNITS)
        event = dict(target_id=int(uid), substep=first + int(offset) + 1, damage=abs(int(loss)), x=x, y=y)
        if loss < 0:
            event["wear"] = True
        yield event


def build_snapshot(battle: State) -> dict:
    """Convert a device state or one frame of a host rollout to replay v2."""
    return host_snapshot(jax.device_get(battle))


def host_snapshot(s: State) -> dict:
    """Use the already transferred arrays from a match or practice interval."""
    tick = int(s.tick)
    energy_scale = ENERGY_SCALE if s.fine is not None else 1
    overtime = tick > SETTINGS.regulation_ticks or (tick == SETTINGS.regulation_ticks and not s.done)
    deadline = SETTINGS.max_ticks if overtime else SETTINGS.regulation_ticks
    frame = dict(
        tick=tick,
        clock=dict(phase="overtime" if overtime else "regulation",
                   remaining_ticks=deadline - tick, energy_multiplier=SETTINGS.energy_multiplier(tick)),
        entities=[e for side in range(2) for e in iter_live_entities(s, side, spectator=True)],
        players=[
            dict(elixir=round(float(s.elixir[side]) / energy_scale, 3),
                 compute_spent=int(s.clock.spent[side]),
                 compute_busy=int(s.clock.busy[side]), compute_budget=BUDGET,
                 hand=[NAMES[c] for c in s.deck[side, :4]],
                 **{f'{name}_hp': hp for name, hp in tower_health(s, side).items()})
            for side in range(2)
        ],
        game_over=bool(s.done), winner=int(s.winner) if s.winner >= 0 else None)
    if s.shots is not None:
        # A sender can die or be replaced before its shot arrives.
        q = s.shots
        scale = FINE_UNITS if s.fine is not None else 1
        pending = []
        for owner, row in enumerate(q.due):
            for slot, due in enumerate(row):
                if due < 0:
                    continue
                idx = owner, slot
                x, y = position(q.x[idx] / scale, q.y[idx] / scale)
                impact = int(due) + 1
                shot = dict(player_id=owner, card=NAMES[q.card[idx]],
                            target_id=int(q.target_uid[idx]), target_x=x, target_y=y,
                            impact_tick=impact)
                if s.fine is not None:
                    shot.update(impact_tick=(impact + SUBSTEPS - 1) // SUBSTEPS,
                                impact_substep=impact)
                pending.append(shot)
        frame.update(combat="delayed", pending_shots=pending,
                     attacks=list(recent_attacks(s, scale)))
        if s.impacts is not None:
            frame["impacts"] = list(recent_impacts(s))
        if s.fine is not None:
            frame.update(combat="fine" if s.fine.grid is None else "grid", substep=int(s.fine.elapsed),
                         substeps_per_tick=SUBSTEPS)
    return frame


def append_snapshot(log_path: Path, snapshot: dict) -> None:
    with open(log_path, 'a') as f:
        f.write(json.dumps(compact_snapshot(snapshot), separators=(',', ':')) + '\n')
