"""Seat-local cell rules shared by the server, human practice and batched play."""
from dataclasses import asdict
from hashlib import sha256
import json

import jax.numpy as jnp

from orchestrator.settings import SETTINGS
from .model import ARENA, ENERGY_SCALE, FINE_UNITS, ROSTER, ROOT, legal_slots

WIDTH, HEIGHT = ARENA["width"], ARENA["height"]
HOME = (HEIGHT - ARENA["river_width"]) // 2
FORWARD = 3
CELLS = WIDTH * HEIGHT
ACTIONS = 1 + 4 * CELLS
VERSION = 2
FORMAT = f"aaa-grid-v{VERSION}"


def rules_digest():
    """Bind event and dataset to the same physics, match settings and roster."""
    digest = sha256(json.dumps([FORMAT, ARENA, ROSTER, asdict(SETTINGS), FINE_UNITS, ENERGY_SCALE],
                               sort_keys=True).encode())
    for name in ("compute", "decks", "fixed", "grid", "model", "systems", "timed"):
        digest.update((ROOT / f"{name}.py").read_text().encode())
    return digest.hexdigest()


RULES = rules_digest()


def index(slot, x, y):
    """Row-major action ID for an already validated cell."""
    return 1 + slot * CELLS + y * WIDTH + x


def order(index, seat):
    """Decode a local action. The world transform happens once, at acceptance."""
    del seat
    value = jnp.asarray(index, jnp.int32) - 1
    slot = value // CELLS
    return jnp.stack((slot, jnp.where(slot < 0, 0, value % WIDTH),
                      jnp.where(slot < 0, 0, value // WIDTH % HEIGHT)), axis=-1)


def encode(actions):
    """Reject fractional or invalid orders before converting them to state integers."""
    raw = jnp.asarray(actions)
    a = raw.astype(jnp.int32)
    slot, x, y = a.T
    good = ((a == raw).all(axis=1) & (slot >= 0) & (slot < 4)
            & (x >= 0) & (x < WIDTH) & (y >= 0) & (y < HEIGHT))
    return jnp.where(good[:, None], a, jnp.array([-1, 0, 0], jnp.int32))


def world(x, y, seat):
    """Native integer center of a seat-local cell."""
    u = FINE_UNITS
    return x * u + u // 2, jnp.where(seat == 0, y, HEIGHT - 1 - y) * u + u // 2


def occupancy(s, p, seat):
    """One bit per obstacle kind. Include inactive reservations, exclude dead bodies."""
    u = FINE_UNITS
    x = jnp.clip(s.x // u, 0, WIDTH - 1)
    y = jnp.clip(s.y // u, 0, HEIGHT - 1)
    solid = p.speed[s.card] == 0
    # 2 blocks everything. 1 blocks new buildings only. Airborne bodies block neither.
    kind = jnp.where(s.hp <= 0, 0, jnp.where(solid, 2, (~p.flying[s.card]).astype(jnp.int32)))
    board = jnp.zeros((HEIGHT, WIDTH), jnp.int32).at[y, x].max(kind)
    for dx, dy in ((0, 1), (1, 0), (1, 1)):
        board = board.at[y[:, :3] - dy, x[:, :3] - dx].max(kind[:, :3])
    return jnp.where(seat == 0, board, board[::-1])


def allowed(s, seat, p, slot, x, y):
    """Local integer cells, broadcast over all choices or a single arriving order."""
    card = s.deck[seat, slot]
    count = p.count[card]
    occupied = occupancy(s, p, seat)
    left = x < WIDTH // 2
    lane = jnp.where(left, 1, 2)
    ground = ((jnp.arange(HEIGHT)[:, None] < HOME) | (
        (jnp.arange(HEIGHT)[:, None] >= HEIGHT - HOME)
        & (jnp.arange(HEIGHT)[:, None] < HEIGHT - HOME + FORWARD)
        & (s.hp[1 - seat, 1 + (jnp.arange(WIDTH) >= WIDTH // 2).astype(jnp.int32)] <= 0)))
    free = ground & (occupied < 2)
    # Fit the entire horizontal formation. A member blocked on one side may
    # take the next free position on the other side of the same anchor.
    left_free = (x > 0) & free[y, x - 1]
    right_free = (x < WIDTH - 1) & free[y, x + 1]
    room = left_free | right_free
    room3 = ((left_free & right_free) | (left_free & (x >= 2) & free[y, x - 2])
             | (right_free & (x + 2 < WIDTH) & free[y, x + 2]))
    mobile = free[y, x] & ((count == 1) | jnp.where(count == 2, room, room3))
    # Center-to-center setback measured in half tiles, with no square roots.
    dx = 2 * (x - jnp.where(left, p.bridge_x, p.width - p.bridge_x)) + 1
    dy = 2 * (y - p.spire_y) + 1
    clear = (s.hp[seat, lane] <= 0) | (dx * dx + dy * dy >= (2 * p.building_setback) ** 2)
    building = (y < HOME - p.building_setback) & clear & (occupied[y, x] == 0)
    valid = legal_slots(s, p)[seat, slot] & ((count == 0) | jnp.where(p.speed[card] > 0, mobile, building))
    shift = jnp.where(left_free, jnp.where(right_free, 0, -1), 1)
    return valid, shift


def mask(s, seat, p):
    """Wait followed by the four row-major deployment masks."""
    if p.grid is None:
        raise ValueError("Full-cell masks require combat='grid'")
    cells = jnp.arange(CELLS)
    valid, _ = allowed(s, seat, p, jnp.arange(4)[:, None], cells % WIDTH, cells // WIDTH)
    return jnp.concatenate((jnp.ones(1, dtype=bool), valid.reshape(-1)))
