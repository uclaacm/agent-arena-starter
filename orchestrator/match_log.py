import json
from pathlib import Path

import jax

from engine import NAMES, State
from engine.compute import BUDGET
from engine.model import ENERGY_SCALE, FINE_UNITS, SUBSTEPS
from orchestrator.settings import SETTINGS
from orchestrator.formats import compact_snapshot
from orchestrator.entity_view import iter_live_entities, position, tower_health


def build_snapshot(battle: State) -> dict:
    """Convert a device state or one frame of a host rollout to replay v2."""
    s = jax.device_get(battle)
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
        frame.update(combat="delayed", pending_shots=pending)
        if s.fine is not None:
            frame.update(combat="fine" if s.fine.grid is None else "grid", substep=int(s.fine.elapsed),
                         substeps_per_tick=SUBSTEPS)
    return frame


def append_snapshot(log_path: Path, snapshot: dict) -> None:
    with open(log_path, 'a') as f:
        f.write(json.dumps(compact_snapshot(snapshot), separators=(',', ':')) + '\n')
