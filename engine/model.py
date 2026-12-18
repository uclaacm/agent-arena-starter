"""Immutable battle data. Both sides use the same local slot layout."""
import json
from fractions import Fraction
from math import lcm
from pathlib import Path
from typing import NamedTuple

import jax
from jax import Array
import jax.numpy as jnp

from .compute import Clock, reset_clock
from orchestrator.settings import SETTINGS
from .decks import DECKS, PAIRS, RANKED, lineup

ROOT = Path(__file__).parent
ROSTER = json.loads((ROOT / 'roster.json').read_text())
NAMES = tuple(row['name'] for row in ROSTER)
HEART, SPIRE = len(NAMES) - 2, len(NAMES) - 1
ARENA = json.loads((ROOT / 'arena.json').read_text())
SLOTS = ARENA['troop_slots'] + 3
COMBAT_MODES = ("instant", "delayed", "fine", "grid")
SUBSTEPS = 10
ENERGY_PER_TICK = (Fraction(ARENA["energy_per_second"]).limit_denominator()
                   / SETTINGS.ticks_per_second)
CONTACT = frozenset({"Mossback", "Pebbles", "Thorn", "Lumen", "Puffcaps", "Roottusk", "Hoppers"})
MAX_FLIGHT = 5


def flight_limit(row):
    return MAX_FLIGHT if row["count"] and row["name"] not in CONTACT else 0


def precision():
    """Smallest integral units per tile covering stats and one tick of motion."""
    values = [Fraction(str(ARENA["formation_spacing"])), Fraction(1, 2)]
    for r in ROSTER:
        values.extend((Fraction(str(r["reach"])), Fraction(str(r["radius"])),
                       Fraction(str(r["speed"])) / SETTINGS.ticks_per_second))
    return lcm(*(v.denominator for v in values))


UNITS = precision()
FINE_UNITS = UNITS * SUBSTEPS
ENERGY_SCALE = ENERGY_PER_TICK.denominator


def fixed_value(value, scale):
    number = Fraction(str(value)) * scale
    if number.denominator != 1:
        raise ValueError(f"{value} is not integral at scale {scale}")
    return int(number)


def fixed_stats():
    """Convert decimal configuration once. No floats enter fine-mode physics."""
    scale = {"speed": Fraction(UNITS, SETTINGS.ticks_per_second),
             "reach": FINE_UNITS, "radius": FINE_UNITS}
    stats = {}
    for key in ROSTER[0]:
        if key != "name":
            stats[key] = jnp.asarray([fixed_value(r[key], scale[key]) if key in scale else r[key]
                                      for r in ROSTER])
    arena = {k: fixed_value(v, FINE_UNITS if k in ("formation_spacing", "pursuit_range") else 1)
             for k, v in ARENA.items() if k not in ("troop_slots", "energy_per_second")}
    arena["energy_per_second"] = ENERGY_PER_TICK.numerator * SETTINGS.ticks_per_second
    return stats, arena


# Fine distance comparisons store floor(d² / 4) plus two remainder bits.
if (ARENA["width"] ** 2 + ARENA["height"] ** 2) * (UNITS * SUBSTEPS // 2) ** 2 >= 2 ** 31:
    raise ValueError("Combat distances exceed int32. Check arena dimensions and stat precision.")


if max(ARENA["width"], ARENA["height"]) * FINE_UNITS * UNITS * max(
        fixed_value(r["speed"], Fraction(UNITS, SETTINGS.ticks_per_second)) for r in ROSTER
) >= 2 ** 31:
    raise ValueError("Fixed-point movement exceeds int32")
if ARENA["formation_spacing"] * FINE_UNITS * 2 > 2 ** 12:
    raise ValueError("Fine separation exceeds the 12-bit square root")


def deck_catalog():
    """The practice picker and both viewers share the simulator's public values."""
    return {
        "ranked": RANKED,
        "arena": ARENA,
        "ticksPerSecond": SETTINGS.ticks_per_second,
        "decks": {key: deck._asdict() for key, deck in DECKS.items()},
        "pairs": PAIRS,
        "cards": {r["name"]: r for r in ROSTER if r["cost"]},
    }


class Params(NamedTuple):
    cost: Array
    hp: Array
    speed: Array
    reach: Array
    damage: Array
    radius: Array
    period: Array
    count: Array
    siege: Array
    flying: Array
    anti_air: Array
    decks: Array
    flight: Array | None
    phases: Array
    grid: Array | None
    width: float | int
    height: float | int
    river_width: float | int
    bridge_x: float | int
    heart_y: float | int
    spire_y: float | int
    starting_energy: float | int
    max_energy: float | int
    energy_per_second: float | int
    pursuit_range: float | int
    formation_spacing: float | int
    building_setback: float | int
    building_seconds: float | int
    spell_tower_percent: float | int


def load_params(*, selection=None, combat="instant") -> Params:
    if combat not in COMBAT_MODES:
        raise ValueError(f"Choose a combat mode from {COMBAT_MODES}")
    flight = None
    from .grid import VERSION
    grid = jnp.int32(VERSION) if combat == "grid" else None
    steps = SUBSTEPS if combat in ("fine", "grid") else 1
    if steps > 1:
        # Each flight boundary must be an even number of fine position units.
        if any((Fraction(str(r["reach"])) * UNITS) % (2 * MAX_FLIGHT)
               for r in ROSTER if flight_limit(r)):
            raise ValueError("Projectile ranges must support exact flight thresholds")
    if combat != "instant":
        # One pending shot per slot. Even a replacement must first deploy.
        if any(flight_limit(r) > r["period"] for r in ROSTER) or MAX_FLIGHT > SETTINGS.ticks_per_second:
            raise ValueError("Flight cannot outlast a release interval or replacement deployment")
        flight = jnp.asarray([flight_limit(r) for r in ROSTER], jnp.int32)
    cards = lineup(selection)
    decks = jnp.asarray([[NAMES.index(name) for name in row] for row in cards], jnp.int32)
    if steps > 1:
        stats, arena = fixed_stats()
    else:
        stats = {k: jnp.asarray([row[k] for row in ROSTER]) for k in ROSTER[0] if k != 'name'}
        arena = {k: float(v) for k, v in ARENA.items() if k != 'troop_slots'}
    return Params(decks=decks, flight=flight, grid=grid, phases=jnp.arange(steps, dtype=jnp.int32),
                  **stats, **arena)


class Shots(NamedTuple):
    """Launch records survive the sender. Due is a tick index, or -1 when empty."""
    due: Array
    card: Array
    target_uid: Array
    x: Array
    y: Array


class FineClock(NamedTuple):
    """Substeps elapsed, consecutive target lock duration and last release time."""
    elapsed: Array
    lock_age: Array
    released: Array
    impact: Array
    spell_tick: Array
    carry_x: Array
    carry_y: Array
    grid: Array | None


class State(NamedTuple):
    tick: Array
    done: Array
    winner: Array
    prefer_left: Array
    elixir: Array
    deck: Array
    hp: Array
    card: Array
    x: Array
    y: Array
    cooldown: Array
    uid: Array
    deploy_until: Array
    target_uid: Array
    attack_tick: Array
    target_x: Array
    target_y: Array
    accepted: Array
    spell: Array
    aim_x: Array
    aim_y: Array
    clock: Clock
    shots: Shots | None
    fine: FineClock | None


class Observation(NamedTuple):
    tick: Array
    elixir: Array
    hand: Array
    next_card: Array
    hp: Array
    card: Array
    x: Array
    y: Array
    legal: Array


def reset(key: Array, p: Params) -> State:
    zeros = jnp.zeros((2, SLOTS), jnp.int32)
    towers = jnp.array([HEART, SPIRE, SPIRE])
    card = zeros.at[:, :3].set(towers)
    fine = p.phases.size > 1
    scale = FINE_UNITS if fine else 1
    dtype = jnp.int32 if fine else jnp.float32
    x = zeros.astype(dtype).at[:, :3].set(
        jnp.array([p.width * scale // 2, p.bridge_x * scale, (p.width - p.bridge_x) * scale], dtype))
    y = jnp.array([p.heart_y, p.spire_y, p.spire_y], dtype) * scale
    y = jnp.zeros_like(x).at[:, :3].set(jnp.stack([y, p.height * scale - y]))
    shots = None if p.flight is None else Shots(zeros - 1, zeros, zeros - 1,
                                                jnp.zeros_like(x), jnp.zeros_like(y))
    preference = jax.random.fold_in(key, 2)
    prefer_left = ((jax.random.bits(preference, dtype=jnp.uint32) >> 31) == 0
                   if fine else jax.random.bernoulli(preference))
    # The ranked pool is fixed. Both seats independently shuffle their eight cards.
    deck = jax.vmap(jax.random.permutation)(jax.random.split(key), p.decks)
    return State(
        fine=FineClock(elapsed=jnp.int32(0), lock_age=zeros, released=zeros, impact=zeros,
                       spell_tick=zeros[:, 0], carry_x=zeros, carry_y=zeros, grid=p.grid) if fine else None,
        tick=jnp.int32(0), done=jnp.bool_(False), winner=jnp.int32(-1),
        # A mirrored fixture flips this bit along with the left/right terrain.
        prefer_left=prefer_left,
        elixir=jnp.full(2, p.starting_energy * (ENERGY_SCALE if fine else 1), dtype), deck=deck,
        hp=zeros.at[:, :3].set(p.hp[towers]), card=card, x=x, y=y, cooldown=zeros,
        uid=jnp.arange(2 * SLOTS, dtype=jnp.int32).reshape(2, SLOTS),
        deploy_until=zeros, target_uid=zeros - 1, attack_tick=zeros,
        target_x=jnp.zeros_like(x), target_y=jnp.zeros_like(y),
        accepted=jnp.zeros(2, bool), spell=jnp.full(2, -1, jnp.int32),
        aim_x=jnp.zeros(2, dtype), aim_y=jnp.zeros(2, dtype), clock=reset_clock(dtype), shots=shots)


def heart_active(hp, full_hp):
    """A Heart wakes on the first hit to itself or the loss of either Spire."""
    return (hp[..., 0] < full_hp) | (hp[..., 1:3] == 0).any(axis=-1)


def legal_slots(s: State, p: Params) -> Array:
    hand = s.deck[:, :4]
    free = (s.hp[:, 3:] <= 0).sum(axis=1, keepdims=True)
    price = p.cost[hand] * (ENERGY_SCALE if s.fine is not None else 1)
    return ~s.done & (price <= s.elixir[:, None]) & (p.count[hand] <= free)


def observe(s: State, player: Array, p: Params) -> Observation:
    order = jnp.array([player, 1 - player])
    hp = s.hp[order]
    visible = (hp > 0) | (jnp.arange(SLOTS) < 3)
    energy, x, y = s.elixir[player], s.x, s.y
    if s.fine is not None:
        energy, x, y = energy / ENERGY_SCALE, x / FINE_UNITS, y / FINE_UNITS
    return Observation(s.tick, energy, s.deck[player, :4], s.deck[player, 4],
                       hp, *(jnp.where(visible, field[order], 0) for field in (s.card, x, y)),
                       legal_slots(s, p)[player])
