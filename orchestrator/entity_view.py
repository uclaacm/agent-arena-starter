"""Host-side field conversion for protocol and spectator records."""
from engine import NAMES, ROSTER, Observation, State
from engine.model import FINE_UNITS, heart_active
from orchestrator.settings import SETTINGS


def position(x, y):
    return round(float(x), 4), round(float(y), 4)


def tower_health(s: State | Observation, player: int):
    return dict(zip(('king', 'left', 'right'), map(int, s.hp[player, :3])))


def iter_live_entities(s: State | Observation, player: int, *, spectator=False):
    """Only the spectator sees towers, in-flight spells, target and identity metadata."""
    scale = FINE_UNITS if spectator and s.fine is not None else 1
    for i, hp in enumerate(s.hp[player]):
        if hp <= 0 or (not spectator and i < 3):
            continue
        card = s.card[player, i]
        # Rounding a troop next to the center line can change a policy's lane choice.
        x, y = float(s.x[player, i]), float(s.y[player, i])
        if spectator:
            x, y = position(x / scale, y / scale)
        unit = dict(card=NAMES[card], x=x, y=y, hp=int(hp))
        if spectator:
            max_hp = ROSTER[card]['hp']
            until = int(s.deploy_until[player, i])
            active = heart_active(s.hp[player], max_hp) if i == 0 else s.tick >= until
            unit.update(id=int(s.uid[player, i]), max_hp=max_hp, player_id=player,
                        active=bool(active), deploy_until=until,
                        is_tower=i < 3, kind='unit')
            if ROSTER[card]["flying"]:
                unit["flying"] = True
            if i >= 3 and not ROSTER[card]["speed"]:
                unit["building"] = True
            target_id = int(s.target_uid[player, i])
            if target_id >= 0:
                unit.update(target_id=target_id)
            fired = int(s.attack_tick[player, i])
            if fired > 0 and int(s.tick) - fired < SETTINGS.poll_every_n_ticks:
                tx, ty = position(s.target_x[player, i] / scale, s.target_y[player, i] / scale)
                unit.update(attack_tick=fired, target_x=tx, target_y=ty)
                if s.fine is not None:
                    unit.update(release_substep=int(s.fine.released[player, i]),
                                impact_substep=int(s.fine.impact[player, i]))
                if ROSTER[card]['radius']:
                    unit['impact_radius'] = float(ROSTER[card]['radius'])
        yield unit

    if spectator and s.spell[player] >= 0:
        tx, ty = position(s.aim_x[player] / scale, s.aim_y[player] / scale)
        elapsed = (int(s.tick) - 1) % SETTINGS.poll_every_n_ticks + 1
        first_tick = int(s.tick) - elapsed + 1
        timing = dict(impact_tick=int(s.fine.spell_tick[player])) if s.fine is not None else {}
        yield dict(**timing, id=-(first_tick * 2 + player), card=NAMES[s.spell[player]],
                   player_id=player, is_tower=False, hp=1, max_hp=1, kind='projectile',
                   impact_radius=float(ROSTER[s.spell[player]]['radius']),
                   active=True, deploy_until=0, x=tx, y=ty, target_x=tx, target_y=ty)
