"""Seat-local ONNX inputs for every tile. Coordinates use x right and y toward the opponent.

Board channels use [y, x] tile indices. Count, HP and air channels sum the
living non-tower bodies at each tile, including buildings and deploying units.
Tower HP marks one anchor per tower. River includes the two bridge crossings.

Entity rows contain your Heart, left Spire, right Spire and troop slots followed
by the same rows for your opponent. Empty rows are zero. Positions are fractional
tiles, spawn_id identifies one lifetime and target_row indexes a living enemy
(-1 for no target). Cooldown and deployment time are remaining simulation ticks.
The hand uses public roster units (speed in tiles per second, period in ticks).
The global accepted flag refers to the previous resolution, never a future move.
"""

from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

from engine import ARENA, HEART, ROSTER, SLOTS, SPIRE, grid
from engine.model import ENERGY_SCALE, FINE_UNITS, SUBSTEPS, heart_active
from orchestrator.settings import SETTINGS

BOARD = (
    "own_count",
    "enemy_count",
    "own_hp",
    "enemy_hp",
    "own_air",
    "enemy_air",
    "own_tower_hp",
    "enemy_tower_hp",
    "river",
    "bridge",
    "x",
    "y",
)
ENTITIES = (
    "alive",
    "enemy",
    "card",
    "x",
    "y",
    "hp",
    "max_hp",
    "spawn_id",
    "target_row",
    "cooldown",
    "deploy_ticks",
    "active",
    "flying",
    "reach",
    "damage",
)
HAND = (
    "card",
    "cost",
    "count",
    "hp",
    "speed",
    "reach",
    "damage",
    "radius",
    "period",
    "siege",
    "flying",
    "anti_air",
)
GLOBAL = (
    "tick",
    "elapsed_ticks",
    "energy",
    "max_energy",
    "next_card",
    "energy_multiplier",
    "remaining_ticks",
    "overtime",
    "accepted",
)
SHAPES = {
    "board": (len(BOARD), grid.HEIGHT, grid.WIDTH),
    "entities": (2 * SLOTS, len(ENTITIES)),
    "hand": (4, len(HAND)),
    "global": (len(GLOBAL),),
    "legal": (grid.ACTIONS,),
}

_STATS = np.array(
    [[i, *(row[name] for name in HAND[1:])] for i, row in enumerate(ROSTER)],
    dtype=np.float32,
)


def _terrain():
    y, x = np.indices((grid.HEIGHT, grid.WIDTH))
    river = (y >= grid.HOME) & (y < grid.HEIGHT - grid.HOME)
    center = np.where(
        x < grid.WIDTH // 2, ARENA["bridge_x"], grid.WIDTH - ARENA["bridge_x"]
    )
    bridge = river & (np.abs(x + 0.5 - center) <= ARENA["formation_spacing"])
    return np.stack((river, bridge, x, y)).astype(np.float32)


_TERRAIN = _terrain()

# XLA may implement float division by a constant as multiplication by its
# rounded reciprocal. Keep fixed-point values until the NumPy wire boundary.
_ENTITY_SCALE = np.ones(len(ENTITIES), dtype=np.float32)
_ENTITY_SCALE[[ENTITIES.index("x"), ENTITIES.index("y")]] = FINE_UNITS
_ENTITY_SCALE[ENTITIES.index("cooldown")] = SUBSTEPS
_GLOBAL_SCALE = np.ones(len(GLOBAL), dtype=np.float32)
_GLOBAL_SCALE[GLOBAL.index("energy")] = ENERGY_SCALE


class Tracking(NamedTuple):
    """Integer metadata for visible slots in local seat order, including towers."""

    spawn_id: jax.Array
    target_row: jax.Array
    cooldown_substeps: jax.Array
    deploy_ticks: jax.Array


def tracking(state, seat):
    """Mask retired slots before recording, and never export engine UIDs."""
    sides = jnp.array([seat, 1 - seat])
    uid = state.uid[sides]
    # Resolve by lifetime rather than slot. A target can die and its row be reused.
    matches = (state.target_uid[sides, :, None] == uid[::-1, None, :]) & (
        state.hp[sides[::-1], None, :] > 0
    )
    opposite = jnp.array([SLOTS, 0], jnp.int32)[:, None]
    target = jnp.where(
        matches.any(axis=2), opposite + matches.argmax(axis=2).astype(jnp.int32), -1
    )
    # Expose local identifiers so the same opening looks identical in either seat.
    spawn = uid // (2 * SLOTS) * (2 * SLOTS) + jnp.arange(1, 2 * SLOTS + 1, dtype=jnp.int32).reshape(
        uid.shape
    )
    visible = state.hp[sides] > 0
    return Tracking(
        jnp.where(visible, spawn, 0),
        jnp.where(visible, target, -1),
        jnp.where(visible, state.cooldown[sides], 0),
        jnp.where(visible, jnp.maximum(0, state.deploy_until[sides] - state.tick), 0),
    )


def _project(v, elapsed_ticks, accepted, combat=None):
    """Project a masked view with its decision-time combat metadata when present."""
    tower = jnp.arange(SLOTS) < 3
    cards, hp, x, y = jnp.moveaxis(v.units, -1, 0)
    cards = jnp.concatenate((jnp.array([[HEART, SPIRE, SPIRE]] * 2), cards), axis=1)
    hp = jnp.concatenate((v.towers, hp), axis=1)
    alive = hp > 0
    bx = ARENA["bridge_x"]
    home = jnp.array([ARENA["heart_y"], ARENA["spire_y"], ARENA["spire_y"]])
    x = jnp.concatenate(
        (jnp.array([[grid.WIDTH // 2, bx, grid.WIDTH - bx]] * 2) * FINE_UNITS, x),
        axis=1,
    )
    y = jnp.concatenate((jnp.stack((home, grid.HEIGHT - home)) * FINE_UNITS, y), axis=1)
    stats = jnp.asarray(_STATS)
    flying = stats[cards, HAND.index("flying")]
    side = jnp.broadcast_to(jnp.arange(2)[:, None], hp.shape)
    # Sum overlaps in integers. Air counts are a subset of non-tower bodies.
    bodies = alive & ~tower
    values = jnp.stack(
        (bodies, bodies * hp, bodies & flying.astype(bool), tower * hp), axis=-1
    )
    cols = jnp.clip(x // FINE_UNITS, 0, grid.WIDTH - 1)
    rows = jnp.clip(y // FINE_UNITS, 0, grid.HEIGHT - 1)
    board = jnp.zeros((2, grid.HEIGHT, grid.WIDTH, 4), jnp.int32)
    board = board.at[side, rows, cols].add(values).transpose(3, 0, 1, 2)
    board = jnp.concatenate((board.reshape(-1, grid.HEIGHT, grid.WIDTH), _TERRAIN))

    if combat is None:
        spawn = cooldown = deploy = jnp.zeros_like(hp)
        target = jnp.full_like(hp, -1)
    else:
        spawn, target, cooldown, deploy = combat
    active = (deploy == 0).at[:, 0].set(heart_active(hp, ROSTER[HEART]["hp"]))
    entities = jnp.stack(
        (
            alive,
            side,
            cards,
            x,
            y,
            hp,
            stats[cards, HAND.index("hp")],
            spawn,
            target,
            cooldown,
            deploy,
            active,
            flying,
            stats[cards, HAND.index("reach")],
            stats[cards, HAND.index("damage")],
        ),
        axis=-1,
    )
    entities = jnp.where(alive[..., None], entities, 0).reshape(SHAPES["entities"])
    clock = jnp.array(
        [
            v.tick,
            elapsed_ticks,
            v.energy,
            ARENA["max_energy"],
            v.next_card,
            SETTINGS.energy_multiplier(v.tick),
            SETTINGS.max_ticks - v.tick,
            v.tick >= SETTINGS.regulation_ticks,
            accepted,
        ],
        jnp.float32,
    )
    return {
        "board": board.astype(jnp.float32),
        "entities": entities.astype(jnp.float32),
        "hand": stats[v.hand],
        "global": clock,
        "legal": v.action_mask.astype(bool),
    }


@jax.jit
def _live(state, seat, p, elapsed_ticks):
    from .grid import view

    v = view(state, seat, p)
    return _project(v, elapsed_ticks, state.accepted[seat], tracking(state, seat))


def _host(projected):
    # JAX sorts dictionary keys when flattening. Preserve the model's input order.
    values = jax.device_get(projected)
    values["entities"] = np.divide(values["entities"], _ENTITY_SCALE)
    values["global"] = np.divide(values["global"], _GLOBAL_SCALE)
    return {name: values[name] for name in SHAPES}


def inputs(state, seat, p, elapsed_ticks):
    """Full pre-action game inputs. Pass zero elapsed ticks for a new match."""
    if seat not in (0, 1) or elapsed_ticks < 0:
        raise ValueError("Expected seat 0 or 1 and nonnegative elapsed ticks")
    return _host(_live(state, seat, p, elapsed_ticks))


_single = jax.jit(_project)
_many = jax.jit(jax.vmap(_project))


def from_view(view, elapsed_ticks=0, accepted=False):
    """Convert one compact Gym view, which omits tracking metadata."""
    from .grid import View

    if isinstance(view, dict):
        view = View(**view)
    return _host(_single(view, elapsed_ticks, accepted))


def from_recording(source):
    """Load a grid NPZ path or demonstrations() result with one leading time axis.

    New games preserve the live combat fields. The original compact synthetic
    examples have no tracking data. Their spawn_id, cooldown and deploy_ticks
    are zero, target_row is -1 for living entities, and troops are treated as
    active. Episode starts always have zero prior feedback.
    """
    from .grid import Sample, demonstrations

    samples = (
        source
        if isinstance(source, Sample)
        else demonstrations(source if isinstance(source, (list, tuple)) else [source])
    )

    # Recorded receipts describe the transition *after* each input. Shift by one
    # and stop at episode boundaries to avoid leaking action labels.
    def previous(values):
        prior = np.zeros_like(values)
        prior[1:] = np.where(samples.done[:-1], 0, values[:-1])
        return prior

    return _host(
        _many(
            samples.view,
            previous(samples.elapsed_ticks),
            previous(samples.accepted),
            samples.tracking,
        )
    )
