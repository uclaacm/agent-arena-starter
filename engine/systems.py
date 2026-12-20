"""Pure deploy, motion and combat systems for one battle, vectorized over both sides."""
import jax
import jax.numpy as jnp
from jax import Array

from orchestrator.settings import SETTINGS
from .compute import schedule
from . import fixed, grid
from .model import (ENERGY_SCALE, FINE_UNITS, HEART, MAX_FLIGHT, SLOTS, UNITS,
                    Params, Shots, State, heart_active, legal_slots)


def units(value, factor=1):
    return jnp.rint(value * (UNITS * factor)).astype(jnp.int32)


def distance_parts(x, y, tx, ty, factor):
    """Sortable exact squared distances without requiring JAX x64 mode."""
    if factor > 1:
        return fixed.split_square(x - tx, y - ty)
    return (units(x) - units(tx)) ** 2 + (units(y) - units(ty)) ** 2, 0


def squared(x, y, tx, ty, factor=1):
    """Ceiling in squared comparison units. All configured radii are integral."""
    whole, rem = distance_parts(x, y, tx, ty, factor)
    return whole + (rem > 0)


def radius_units(value, factor):
    return units(value) if factor == 1 else value // 2


def left_lane(x, middle, prefer_left):
    return (x < middle) | ((x == middle) & prefer_left)


def encode_orders(actions, p):
    """Convert public tile coordinates to the native format at the input boundary."""
    if p.grid is not None:
        return grid.encode(actions)
    if p.phases.size == 1:
        return actions.astype(jnp.float32)
    slot, x, y = actions.T
    valid = ((slot == slot.astype(jnp.int32)) & (slot >= 0) & (slot < 4)
             & (x >= 0) & (x <= p.width) & (y >= 0) & (y <= p.height))
    xy = actions[:, 1:] * FINE_UNITS
    if jnp.issubdtype(actions.dtype, jnp.floating):
        xy = jnp.rint(xy)
    return jnp.column_stack((jnp.where(valid, slot, -1).astype(jnp.int32),
                             jnp.where(valid[:, None], xy, 0).astype(jnp.int32)))


def deploy(s: State, actions: Array, p: Params) -> State:
    return apply_orders(s, encode_orders(actions, p), p)


def apply_orders(s: State, actions: Array, p: Params) -> State:
    """Accept both orders against the same board and allocate whole formations or none."""
    slot, x, y = actions.T
    n = p.phases.size
    scale = FINE_UNITS if n > 1 else 1
    width, height = p.width * scale, p.height * scale
    middle, bank = width // 2, (height - p.river_width * scale) // 2
    setback, bridge = p.building_setback * scale, p.bridge_x * scale
    team = jnp.arange(2)
    index = jnp.clip(slot, 0, 3).astype(jnp.int32)
    card = s.deck[team, index]
    count = p.count[card]
    if p.grid is not None:
        valid, shift = jax.vmap(lambda seat, k, a, b: grid.allowed(s, seat, p, k, a, b))(
            team, index, x, y)
        valid &= slot == index
        x, y = grid.world(x, y, team)
    else:
        distance = jnp.where(team == 0, y, height - y)
        valid = ((slot == index) & (x >= 0) & (x <= width)
                 & (distance >= 0) & (distance <= bank)
                 & legal_slots(s, p)[team, index])
        building = (count > 0) & (p.speed[card] == 0)
        depth = jnp.minimum(distance, bank - setback)
        y = jnp.where(building, jnp.where(team == 0, depth, height - depth), y)
        lane_x = jnp.where(x < middle, bridge, width - bridge)
        whole, _ = distance_parts(lane_x, p.spire_y * scale, x, depth, n)
        on_spire = whole < radius_units(setback, n) ** 2
        inside = jnp.where(x < middle, setback, -setback)
        x = jnp.where(building & on_spire, lane_x + inside, x)
    free = (s.hp <= 0) & (jnp.arange(SLOTS) >= 3)
    rank = jnp.cumsum(free, axis=1)
    spawn = valid[:, None] & free & (rank <= count[:, None])
    offset = (2 * rank - count[:, None] - 1) * (p.formation_spacing // 2 if n > 1 else p.formation_spacing / 2)
    # Keep each member's identity on its reflected side of the formation.
    offset *= jnp.where(left_lane(x, middle, s.prefer_left), 1, -1)[:, None]
    if p.grid is not None:
        # Move the formation inward as a unit at edges and blocked neighbors.
        offset += (shift * (count - 1) * (p.formation_spacing // 2))[:, None]
    cycle = jnp.concatenate((s.deck.at[team, index].set(s.deck[:, 4])[:, :4],
                             s.deck[:, 5:], card[:, None]), axis=1)
    uid = (s.tick + 1) * (2 * SLOTS) + team[:, None] * SLOTS + jnp.arange(SLOTS)
    spell = valid & (count == 0)
    fine = s.fine
    if fine is not None:
        fine = fine._replace(lock_age=jnp.where(spawn, 0, fine.lock_age),
                             released=jnp.where(spawn, 0, fine.released),
                             impact=jnp.where(spawn, 0, fine.impact),
                             spell_tick=jnp.where(spell, s.tick + SETTINGS.poll_every_n_ticks, fine.spell_tick),
                             carry_x=jnp.where(spawn, 0, fine.carry_x),
                             carry_y=jnp.where(spawn, 0, fine.carry_y))
    return s._replace(
        fine=fine, accepted=valid, spell=jnp.where(spell, card, -1),
        aim_x=jnp.where(spell, x, 0), aim_y=jnp.where(spell, y if p.grid is not None else height - y, 0),
        deck=jnp.where(valid[:, None], cycle, s.deck),
        elixir=s.elixir - jnp.where(valid, p.cost[card], 0) * (ENERGY_SCALE if n > 1 else 1),
        uid=jnp.where(spawn, uid, s.uid), card=jnp.where(spawn, card[:, None], s.card),
        x=jnp.where(spawn, jnp.clip(x[:, None] + offset, 0, width), s.x),
        y=jnp.where(spawn, y[:, None], s.y),
        cooldown=jnp.where(spawn, 0, s.cooldown),
        deploy_until=jnp.where(spawn, s.tick + SETTINGS.ticks_per_second, s.deploy_until),
        target_uid=jnp.where(spawn, -1, s.target_uid),
        attack_tick=jnp.where(spawn, 0, s.attack_tick),
        hp=jnp.where(spawn, p.hp[card, None], s.hp))


def targets(s: State, p: Params):
    """Hold a living target in reach, otherwise pursue the nearest valid threat."""
    n = p.phases.size
    whole, rem = distance_parts(s.x[:, :, None], s.y[:, :, None],
                                s.x[::-1, None, :], s.y[::-1, None, :], n)
    d2 = whole + (rem > 0)
    reach = radius_units(p.reach[s.card, None], n)
    if p.grid is not None:
        # Ground melee must be able to stop outside the masonry even when
        # the next whole stride would enter it. Allow one substep plus the
        # rounding of its two components. Ranged and aerial reach stay fixed.
        walker = (p.speed[s.card] > 0) & ~p.flying[s.card]
        tower = jnp.arange(SLOTS) < 3
        touch = p.body_radius[s.card] + p.speed[s.card] + 1
        gap = touch[..., None] + p.body_radius[s.card[::-1, None, :]]
        reach = jnp.where(walker[..., None] & tower, jnp.maximum(reach, (gap + 1) // 2), reach)
    visible = d2 <= jnp.maximum(radius_units(p.pursuit_range, n), reach) ** 2
    stationary = p.speed[s.card[::-1, None, :]] == 0
    valid = ((s.hp[::-1, None, :] > 0)
             & ((jnp.arange(SLOTS) < 3) | visible)
             & (~p.siege[s.card, None] | stationary)
             & (p.anti_air[s.card, None] | ~p.flying[s.card[::-1, None, :]]))
    # Reusing a dead unit's slot must not transfer the lock to its replacement.
    within = valid & (d2 <= reach ** 2)
    locked = within & (s.target_uid[:, :, None] == s.uid[::-1, None, :])
    priority = jnp.where(valid, jnp.where(locked, -1, whole), jnp.iinfo(jnp.int32).max)
    tied = priority == priority.min(axis=2, keepdims=True)
    if n > 1:
        tied &= rem == jnp.min(jnp.where(tied, rem, 4), axis=2, keepdims=True)
    # An exact tie must not depend on which side's Spire occupies slot 1.
    middle = p.width * FINE_UNITS // 2 if n > 1 else p.width / 2
    same_lane = left_lane(s.x, middle, s.prefer_left)[:, :, None] == left_lane(
        s.x[::-1, None, :], middle, s.prefer_left)
    tied &= same_lane | ~(tied & same_lane).any(axis=2, keepdims=True)
    nearest = jnp.argmin(jnp.where(tied, s.uid[::-1, None, :], jnp.iinfo(jnp.int32).max), axis=2)
    tx, ty = (jnp.take_along_axis(a[::-1], nearest, axis=1) for a in (s.x, s.y))
    in_range = within.any(axis=2) & (s.hp > 0)
    return nearest, tx, ty, in_range


def contacts(s, p, x, y, span):
    """Simultaneous disc contacts across both teams on the integer board."""
    radius = p.body_radius[s.card]
    gap = radius[..., None] + radius.ravel()
    # Clip before squaring so
    # distant pairs cannot overflow, then discard them by the radius test.
    def difference(values):
        return jnp.clip(values[..., None] - values.ravel(), -gap, gap)

    dx, dy = difference(x), difference(y)
    d2 = dx * dx + dy * dy
    distance = fixed.isqrt(jnp.minimum(d2, gap * gap), 12)
    mobile = (s.hp > 0) & (s.tick >= s.deploy_until) & (p.speed[s.card] > 0)
    layer = p.flying[s.card]
    neighbors = ((s.hp.ravel() > 0) & (layer[..., None] == layer.ravel())
                 & (s.uid[..., None] != s.uid.ravel()))
    blocks = neighbors & (d2 < gap * gap)
    # Maximum HP sets mass, so a wounded tank still holds its ground.
    overlap = jnp.where(blocks, gap - distance, 0)
    mass = p.hp[s.card]
    total = jnp.maximum(1, mass[..., None] + mass.ravel())
    share = jnp.where(mobile.ravel(), fixed.round_div(overlap * mass.ravel(), total), overlap)
    normal = jnp.maximum(distance, 1)
    px = fixed.round_div(dx * share, normal)
    py = fixed.round_div(dy * share, normal)

    # An aligned impact has a vertical normal. A second horizontal impulse
    # used to carry both rivals in the same direction against the rail.
    # Only exact coincidences lack a normal. Split allies by spawn order
    # across the lane, and opposing bodies toward their respective banks.
    lane = jnp.where(left_lane(x, span // 2, s.prefer_left), 1, -1)
    rank = jnp.sign(s.uid[..., None] - s.uid.ravel())
    rivals = jnp.arange(2)[:, None, None] != (jnp.arange(2 * SLOTS) // SLOTS)
    forward = jnp.array([1, -1], jnp.int32)[:, None, None]
    px = jnp.where((distance == 0) & ~rivals, lane[..., None] * rank * share, px)
    py = jnp.where((distance == 0) & rivals, -forward * share, py)

    # Correct along both axes without turning a pile-up into a launch.
    # Use a single substep of each body's speed as the displacement bound.
    limit = jnp.where(mobile, p.speed[s.card], 0)
    def resolve(proposed, old, corrections):
        return jnp.clip(proposed - old + corrections.sum(axis=2), -limit, limit)
    sx, sy = resolve(x, s.x, px), resolve(y, s.y, py)
    length = fixed.isqrt(sx * sx + sy * sy, 12)
    scale = jnp.maximum(1, jnp.maximum(limit, length))
    x = s.x + fixed.round_div(sx * limit, scale)
    y = s.y + fixed.round_div(sy * limit, scale)

    # Constrain the actual candidate steps before checking pairs. A rail or
    # river bank can consume the displacement another unit was counting on.
    mid = p.height * FINE_UNITS // 2
    bank = p.river_width * FINE_UNITS // 2
    center = p.bridge_x * FINE_UNITS
    bridge = jnp.where(s.x < span // 2, center, span - center)
    entering = jnp.abs(s.y - mid) >= bank

    def terrain(x, y):
        x, y = jnp.clip(x, 0, span), jnp.clip(y, 0, 2 * mid)
        river = (jnp.abs(y - mid) < bank) & ~layer
        outside = jnp.abs(x - bridge) > p.formation_spacing
        y = jnp.where(river & entering & outside, mid + jnp.sign(s.y - mid) * bank, y)
        x = jnp.where(river & ~entering, jnp.clip(x, bridge - p.formation_spacing,
                                                 bridge + p.formation_spacing), x)
        return x, y

    x, y = terrain(x, y)
    # Rounded mobile positions have one fine unit of tolerance per body.
    # Spawns may start inside a neighbor. If we pin every other pair at
    # full spacing immediately, a formation can trap its middle member.
    # Let a walker transfer pressure between adjacent troops up to its
    # worst existing squared spacing deficit. That allowance falls to
    # zero as the formation separates and never applies to masonry.
    previous = difference(s.x)**2 + difference(s.y)**2
    walker = (p.speed[s.card] > 0).ravel()
    required = (gap - jnp.where(walker, 2, 0))**2
    pressure = jnp.maximum(0, jnp.where(neighbors & walker, required - previous, 0).max(axis=2))
    minimum = jnp.where(walker, required - pressure[..., None], jnp.minimum(previous, required))

    def conflicts(x, y):
        return neighbors & mobile[..., None] & (difference(x)**2 + difference(y)**2 < minimum)

    # A neighbor pinned against a rail may be unable to accept its share
    # of the impulse. Project the remaining step onto the contact tangent.
    # Scale by the old separation so this never needs a floating normal.
    old_x, old_y = difference(s.x), difference(s.y)
    vx, vy = x - s.x, y - s.y
    inward = -(old_x * vx[..., None] + old_y * vy[..., None])
    into = conflicts(x, y) & (inward > 0)
    # Simultaneous corners retain the conservative component check below.
    slide = into.sum(axis=2) == 1
    def select(values):
        return jnp.where(into & slide[..., None], values, 0).sum(axis=2)

    nx, ny, amount = select(old_x), select(old_y), select(inward)
    norm = jnp.maximum(1, nx * nx + ny * ny)
    def tangent(v, normal):
        # Round the normal correction away from the obstacle.
        return v + jnp.sign(normal) * ((jnp.abs(normal) * amount + norm - 1) // norm)

    tx, ty = tangent(vx, nx), tangent(vy, ny)
    legal = tx * tx + ty * ty <= (limit + 1)**2
    x, y = terrain(jnp.where(legal, s.x + tx, x), jnp.where(legal, s.y + ty, y))

    # Cancel only inward components still blocked. Recheck the formation
    # together, since a follower may need space its leader cannot vacate.
    # Each iteration removes at least one component, so this terminates
    # after at most two per mobile body, without a slot-order preference.
    def closing(old, new):
        return (new - old)[..., None] * (old[..., None] - old.ravel()) < 0

    def resolve_queue(x, y):
        conflict = conflicts(x, y)
        stop_x = (conflict & closing(s.x, x)).any(axis=2)
        stop_y = (conflict & closing(s.y, y)).any(axis=2)
        outside = jnp.abs(x - bridge) > p.formation_spacing
        # At a deck corner the two components can be legal only together.
        corner = ((entering & (jnp.abs(s.x - bridge) > p.formation_spacing) & stop_x)
                  | (~entering & outside & stop_y)) & ~layer
        return (jnp.where(stop_x | corner, s.x, x), jnp.where(stop_y | corner, s.y, y),
                (stop_x | stop_y).any())

    x, y, _ = jax.lax.while_loop(lambda state: state[2], lambda state: resolve_queue(*state[:2]),
                                 resolve_queue(x, y))
    return x, y


def route_bridge(s, tx, ty, mid, bank, span, center):
    """Compare walk lengths to both ends of each crossing, including the pull."""
    lanes = jnp.stack([center, span - center])
    near = jnp.maximum(jnp.abs(s.y - mid) - bank, 0)
    far = jnp.maximum(jnp.abs(ty - mid) - bank, 0)
    # The deck length is the same for either route. An actor already on a
    # deck must finish that crossing even if a new structure draws its aggro.
    lengths = (fixed.length(s.x[..., None] - lanes, near[..., None])
               + fixed.length(tx[..., None] - lanes, far[..., None]))
    home = left_lane(s.x, span // 2, s.prefer_left)
    left, right = lengths[..., 0], lengths[..., 1]
    use_left = jnp.where((jnp.abs(s.y - mid) < bank) | (left == right), home, left < right)
    return jnp.where(use_left, center, span - center)


def route_around(s, p, dx, dy, tx, ty, in_range, bridge, span, mid, bank):
    """Walk to the clear side of the first obstruction on the current segment."""
    length = fixed.length(dx, dy)
    # Project into the walker's frame. UNITS bounds products on the full
    # board while retaining sub-tile precision for glancing approaches.
    ux = fixed.round_div(dx * UNITS, jnp.maximum(1, length))
    uy = fixed.round_div(dy * UNITS, jnp.maximum(1, length))
    rx = s.x.ravel() - s.x[..., None]
    ry = s.y.ravel() - s.y[..., None]
    ahead = rx * ux[..., None] + ry * uy[..., None]
    lateral = ry * ux[..., None] - rx * uy[..., None]
    size = p.body_radius[s.card]
    clearance = (size[..., None] + size.ravel()) * UNITS
    speed = p.speed[s.card]
    ally = jnp.arange(2)[:, None, None] == (jnp.arange(2 * SLOTS) // SLOTS)
    waiting = in_range | (s.tick < s.deploy_until)
    traffic = ally & (waiting.ravel() | (speed.ravel() < speed[..., None]))
    terrain = (speed.ravel() == 0) & ((s.x.ravel() != tx[..., None]) | (s.y.ravel() != ty[..., None]))
    # Opposing siege units ignore one another when selecting targets, but
    # still occupy the same narrow crossing. Include them in the existing
    # first-obstacle query before they touch, without changing their locks.
    on_deck = jnp.abs(s.y - mid) <= bank
    siege = p.siege[s.card] & ~p.flying[s.card]
    # Start sharing the crossing even if the second walker is at the ramp.
    passing = (~ally & siege[..., None] & siege.ravel()
               & (on_deck[..., None] | on_deck.ravel()) & (jnp.abs(ry) <= 2 * bank))
    valid = ((terrain | traffic | passing) & (s.hp.ravel() > 0) & ~p.flying[s.card].ravel()
             & (ahead > 0) & (passing | (ahead <= length[..., None] * UNITS))
             & (jnp.abs(lateral) < clearance))
    # Spires exchange slots under a map reflection. They cannot both lie
    # abreast inside this narrow corridor. For equal projections prefer
    # friendly obstacles, then the lower slot within that team.
    cost = jnp.where(valid, 2 * ahead + ~ally, jnp.iinfo(jnp.int32).max)
    index = cost.argmin(axis=-1, keepdims=True)
    def first(values):
        return jnp.take_along_axis(values, index, axis=-1)[..., 0]

    cross = first(lateral)
    radius = first(clearance)
    seat = jnp.array([1, -1], jnp.int32)[:, None]
    inward = jnp.where(left_lane(s.x, span // 2, s.prefer_left), 1, -1)
    side = jnp.where(cross == 0, -seat * inward, -jnp.sign(cross))
    # Near a rail pass toward the open part of the deck instead of walking
    # into the clamp. The priority returns to the goal once the path clears.
    toward_center = jnp.sign(uy) * jnp.sign(first(rx) + s.x - bridge)
    side = jnp.where(on_deck & (toward_center != 0), toward_center, side)
    forward = jnp.maximum(0, first(ahead) - radius)
    offset = cross + side * radius
    # Convert each projection before the second multiplication to stay int32.
    advance = fixed.round_div(forward, UNITS)
    shift = fixed.round_div(offset, UNITS)
    sx = fixed.round_div(ux * advance - uy * shift, UNITS)
    sy = fixed.round_div(uy * advance + ux * shift, UNITS)
    # Share the available width. Keep an established left/right order,
    # otherwise use the spawn order with the seat bit removed. For identical
    # spawns, the match seed selects which bank takes the inside track.
    local = (s.uid - jnp.arange(2)[:, None] * SLOTS) * p.hp.size + s.card
    order = jnp.sign(local - local.ravel()[index[..., 0]])
    order = jnp.where(order == 0, jnp.where(s.prefer_south, seat, -seat), order)
    direction = jnp.where(first(rx) == 0, inward * order, -jnp.sign(first(rx)))
    room = (radius // UNITS + 1) // 2
    clear = direction * jnp.maximum(0, room - direction * (s.x - bridge))
    pass_by = first(passing)
    sx = jnp.where(pass_by, clear, sx)
    # Use the remaining circular clearance, so one walker need not back
    # away while its counterpart is already stepping onto the other side.
    gap = radius // UNITS
    across = jnp.minimum(gap, jnp.abs(first(rx)))
    along = fixed.isqrt(gap * gap - across * across, 12)
    stride = jnp.maximum(0, jnp.abs(first(ry)) - along) // 2
    sy = jnp.where(pass_by, jnp.sign(dy) * stride, sy)
    divert = valid.any(axis=-1) & ~p.flying[s.card] & ((shift != 0) | pass_by)
    return jnp.where(divert, sx, dx), jnp.where(divert, sy, dy)


def move(s, p, tx, ty, in_range):
    """Route across a bridge, pinning the crossing to its deck."""
    n = p.phases.size
    if n > 1:
        x, y = s.x, s.y
        mid, bank = p.height * FINE_UNITS // 2, p.river_width * FINE_UNITS // 2
        span, gap, center = p.width * FINE_UNITS, p.formation_spacing, p.bridge_x * FINE_UNITS
    else:
        x, y, tx, ty = (units(v) for v in (s.x, s.y, tx, ty))
        mid, bank = units(p.height / 2), units(p.river_width / 2)
        span, gap, center = units(p.width), units(p.formation_spacing), units(p.bridge_x)
    # Use signed offsets before rounding, so opposite displacements cancel.
    cross = ((y - mid) * (ty - mid) < 0) | (jnp.abs(y - mid) < bank) | (jnp.abs(ty - mid) < bank)
    cross &= ~p.flying[s.card]
    bridge = (route_bridge(s, tx, ty, mid, bank, span, center) if p.grid is not None else
              jnp.where(left_lane(x, span // 2, s.prefer_left), center, span - center))
    approach = jnp.abs(x - bridge) > gap
    north = (y > mid) | ((y == mid) & (jnp.arange(2)[:, None] == 1))
    entrance = mid + jnp.where(north, bank, -bank)
    goal_y = jnp.where(approach, entrance, jnp.clip(ty, mid - bank, mid + bank))
    on_deck = (jnp.abs(y - mid) < bank) & (jnp.abs(ty - mid) < bank)
    dx = jnp.where(cross & ~on_deck, jnp.where(approach, bridge, x), tx) - x
    dy = jnp.where(cross, goal_y, ty) - y
    if p.grid is not None:
        dx, dy = route_around(s, p, dx, dy, tx, ty, in_range, bridge, span, mid, bank)
    stopped = in_range | (s.hp == 0) | (s.tick < s.deploy_until)
    fine = s.fine
    if fine is None:
        distance = jnp.sqrt(dx ** 2 + dy ** 2)
        limit = jnp.where(stopped, 0, units(p.speed[s.card] / SETTINGS.ticks_per_second))
        progress = jnp.minimum(1., limit / jnp.maximum(distance, 1.))
        x += jnp.rint(dx * progress).astype(jnp.int32)
        y += jnp.rint(dy * progress).astype(jnp.int32)
    else:
        limit = jnp.where(stopped, 0, p.speed[s.card])
        sx, sy, fine = fixed.displacement(dx, dy, limit, fine, UNITS)
        x += sx
        y += sy

    if p.grid is not None:
        x, y = contacts(s, p, x, y, span)
        return x, y, fine

    # Resolve same-layer friendly contact simultaneously. Integer contributions
    # keep the result independent of reduction order when Spire slots swap.
    delta = x[:, :, None] - x[:, None, :]
    vertical = y[:, :, None] - y[:, None, :]
    # Beyond one formation gap, separation is already zero.
    d2 = jnp.clip(delta, -gap, gap) ** 2 + jnp.clip(vertical, -gap, gap) ** 2
    lane = jnp.where(left_lane(x, span // 2, s.prefer_left), 1, -1)
    tie = lane[:, :, None] * jnp.sign(s.uid[:, :, None] - s.uid[:, None, :])
    sign = jnp.where(delta != 0, jnp.sign(delta), tie)
    overlap = (fixed.separation(d2, gap) if fine is not None else
               jnp.rint(jnp.maximum(gap - jnp.sqrt(d2), 0.) / 2).astype(jnp.int32))
    spread = sign * overlap
    same_layer = p.flying[s.card[:, :, None]] == p.flying[s.card[:, None, :]]
    push = jnp.where((s.hp[:, None, :] > 0) & same_layer, spread, 0).sum(axis=2)
    x = jnp.clip(x + jnp.clip(push, -limit, limit), 0, span)
    deck = jnp.clip(x, bridge - gap, bridge + gap)
    x = jnp.where((jnp.abs(y - mid) < bank) & ~p.flying[s.card], deck, x)
    if fine is not None:
        return x, y, fine
    return x.astype(jnp.float32) / UNITS, y.astype(jnp.float32) / UNITS, None


def volley(s, p, card, target_uid, tx, ty, fire):
    """Tracked attacks follow a spawn. Area attacks retain the release point."""
    n = p.phases.size
    r = radius_units(p.radius[card, None], n)
    d2 = squared(tx[:, :, None], ty[:, :, None], s.x[::-1, None, :], s.y[::-1, None, :], n)
    hit = jnp.where(r > 0, d2 <= r * r, target_uid[:, :, None] == s.uid[::-1, None, :])
    hit &= p.anti_air[card, None] | ~p.flying[s.card[::-1, None, :]]
    return jnp.where(hit & fire[:, :, None], p.damage[card, None], 0).sum(axis=1)


def flight_steps(d2, reach, limit, n):
    """First arrival at or beyond the release distance, at least one step."""
    if n == 1:
        k = jnp.arange(1, MAX_FLIGHT, dtype=jnp.int32)[:, None, None]
        before = k ** 2 * reach ** 2 < limit ** 2 * jnp.minimum(d2, reach ** 2)
    else:
        stride = jnp.maximum(1, reach // (MAX_FLIGHT * n))
        return fixed.flight(d2, stride, MAX_FLIGHT * n)
    return 1 + before.sum(axis=0, dtype=jnp.int32)


def launches(s, p, fire, target_uid, tx, ty):
    """Consume arrivals before writing new launches, including on the same tick."""
    q = s.shots
    now = s.tick if s.fine is None else s.fine.elapsed
    arrived = volley(s, p, q.card, q.target_uid, q.x, q.y, q.due == now)
    limit = p.flight[s.card]
    ranged = fire & (limit > 0)
    n = p.phases.size
    travel = flight_steps(squared(s.x, s.y, tx, ty, n), radius_units(p.reach[s.card], n), limit, n)
    due = jnp.where(ranged, now + travel, jnp.where(q.due > now, q.due, -1))
    # Preserve the release identity even after death, retargeting and slot
    # reuse. A direct hit must still have its original victim at arrival.
    victims = ((q.target_uid[..., None] == s.uid[::-1, None, :])
               & (s.hp[::-1, None, :] > 0))
    area = p.radius[q.card] > 0
    connected = jnp.where(q.due == now, victims.any(axis=2) | area, q.connected)

    def endpoint(aim, previous, positions):
        # At contact retain the actual position before lethal damage removes
        # the victim from the next spectator sample. Splash stays on the ground.
        follow = victims & ((q.due == now) & ~area)[..., None]
        point = jnp.where(follow, positions[::-1, None, :], 0).sum(axis=2)
        return jnp.where(fire, aim, jnp.where(follow.any(axis=2), point, previous))
    shots = Shots(due, jnp.where(fire, s.card, q.card),
                  jnp.where(fire, target_uid, q.target_uid),
                  endpoint(tx, q.x, s.x), endpoint(ty, q.y, s.y),
                  jnp.where(fire, s.uid, q.source_uid),
                  jnp.where(fire, s.x, q.source_x), jnp.where(fire, s.y, q.source_y),
                  jnp.where(fire, now + 1, q.released),
                  jnp.where(fire, jnp.where(ranged, due + 1, now + 1), q.impact),
                  jnp.where(fire, ~ranged, connected))
    return shots, arrived[::-1], fire & ~ranged


def damage(s, p, target, tx, ty, fire, spell_hits=None, *, boundary=True):
    """Resolve immediate attacks and spells against the same snapshot."""
    uid = jnp.take_along_axis(s.uid[::-1], target, axis=1)
    outgoing = volley(s, p, s.card, uid, tx, ty, fire)
    # The interval-based runner casts at the prompt. Timed orders can land
    # between prompts, independently of the next spell already in flight.
    if spell_hits is None:
        due = (s.tick + 1) % SETTINGS.poll_every_n_ticks == 0
        spell_hits = jnp.where(due, s.spell, -1), s.aim_x, s.aim_y
    card, aim_x, aim_y = spell_hits
    spell = card[:, None]
    n = p.phases.size
    blast = squared(aim_x[:, None], aim_y[:, None], s.x[::-1], s.y[::-1], n)
    full = p.damage[spell]
    reduced = (full * jnp.int32(p.spell_tower_percent) + 50) // 100
    amount = jnp.where(jnp.arange(SLOTS) < 3, reduced, full)
    outgoing += jnp.where(boundary & (spell >= 0) & (blast <= radius_units(p.radius[spell], n) ** 2), amount, 0)
    return outgoing[::-1]


def building_decay(s, p):
    """Distribute a building's full HP over its active lifetime without rounding drift."""
    building = (jnp.arange(SLOTS) >= 3) & (p.speed[s.card] == 0)
    lifetime = jnp.int32(p.building_seconds * SETTINGS.ticks_per_second)
    age = jnp.clip(s.tick + 1 - s.deploy_until, 0, lifetime)
    hp = p.hp[s.card]
    loss = age * hp // lifetime - (age - 1) * hp // lifetime
    return jnp.where(building & (age > 0), loss, 0)


def recharge(s, p):
    multiplier = SETTINGS.energy_multiplier(s.tick)
    if s.fine is None:
        return jnp.minimum(p.max_energy, s.elixir + p.energy_per_second
                           * multiplier / SETTINGS.ticks_per_second)
    gain = p.energy_per_second // SETTINGS.ticks_per_second
    return jnp.minimum(p.max_energy * ENERGY_SCALE, s.elixir + gain * jnp.int32(multiplier))


def _advance(s: State, p: Params, spell_hits, phase) -> State:
    n = p.phases.size
    boundary = phase == n - 1
    fine = s.fine
    target, tx, ty, in_range = targets(s, p)
    if (s.shots is None) != (p.flight is None) or (fine is None) != (n == 1):
        raise ValueError("Reset the board when switching combat modes")
    x, y, fine = move(s, p, tx, ty, in_range)
    if s.shots is not None:
        # All units finish movement before anyone begins or releases a hit.
        s = s._replace(x=x, y=y)
        target, tx, ty, in_range = targets(s, p)
    awake = heart_active(s.hp, p.hp[HEART])
    ready = (s.tick >= s.deploy_until).at[:, 0].set(awake)
    engaged = in_range & ready
    fire = engaged & (s.cooldown == 0)
    target_uid = jnp.take_along_axis(s.uid[::-1], target, axis=1)
    shots = s.shots
    if shots is None:
        incoming = damage(s, p, target, tx, ty, fire, spell_hits)
    else:
        # A continuous lock pays the wind-up once before the first attack.
        # Changing the target restarts it, but never resets recovery.
        same = s.target_uid == target_uid
        fire &= same
        if fine is not None:
            windup = n if p.windup is None else p.windup[s.card]
            fire &= fine.lock_age >= windup
            held = jnp.where(same, fine.lock_age, 0)
            fine = fine._replace(elapsed=fine.elapsed + 1,
                                 lock_age=jnp.where(engaged, jnp.minimum(held + 1, windup), 0),
                                 released=jnp.where(fire, fine.elapsed + 1, fine.released))
        shots, arrived, contact = launches(s, p, fire, target_uid, tx, ty)
        if fine is not None:
            impact = jnp.where(contact, fine.elapsed, shots.due + 1)
            fine = fine._replace(impact=jnp.where(fire, impact, fine.impact))
        incoming = arrived + damage(s, p, target, tx, ty, contact, spell_hits, boundary=boundary)
    hp = jnp.maximum(0, s.hp - incoming - jnp.where(boundary, building_decay(s, p), 0))
    # Heart destruction is immediate. Simultaneous losses resolve on the same tick.
    hearts = hp[:, 0] > 0
    towers = hp[:, :3]
    diff = (towers[0] > 0).sum() - (towers[1] > 0).sum()
    clock = s.tick + jnp.int32(boundary)
    end = (~hearts.all() | ((clock >= SETTINGS.regulation_ticks) & (diff != 0))
           | (clock >= SETTINGS.max_ticks))
    weakest = jnp.where(towers > 0, towers, jnp.iinfo(towers.dtype).max).min(axis=1)
    score = jnp.where(diff != 0, diff, weakest[0] - weakest[1])
    score = jnp.where(hearts.all(), score, hearts[0].astype(jnp.int32) - hearts[1])
    winner = jnp.where(end & (score != 0), (score < 0).astype(jnp.int32), -1)
    previous = s.previous_shots
    if shots is not None:
        # Preserve the resolved endpoint and outcome until the next sample,
        # even when another release replaces the shooter's current record.
        previous = jax.tree.map(lambda old, last: jnp.where(fire, old, last), s.shots, previous)
        shots = shots._replace(due=jnp.where(end, -1, shots.due))
    impacts = s.impacts
    if impacts is not None:
        # Record only actual loss, once per victim even for simultaneous hits.
        loss = s.hp - hp
        # Negative loss marks passive wear. The viewer drains the building's
        # health without flashing a combat reaction every tick.
        row = jnp.stack((s.uid, jnp.where(incoming > 0, loss, -loss), x, y), axis=-1)
        impacts = impacts.at[s.fine.elapsed % impacts.shape[0]].set(jnp.where(loss[..., None] > 0, row, 0))
    return s._replace(
        previous_shots=previous, impacts=impacts,
        shots=shots, fine=fine, tick=s.tick + jnp.int32(boundary | end), done=end, winner=winner, x=x, y=y, hp=hp,
        cooldown=jnp.maximum(0, jnp.where(fire, p.period[s.card] * n, s.cooldown) - 1),
        target_uid=jnp.where(engaged, target_uid, -1),
        attack_tick=jnp.where(fire, s.tick + 1, s.attack_tick),
        target_x=jnp.where(fire, tx, s.target_x), target_y=jnp.where(fire, ty, s.target_y),
        elixir=jnp.where(boundary, recharge(s, p), s.elixir))


def tick(s: State, p: Params, *, spell_hits: tuple[Array, Array, Array] | None = None) -> State:
    def advance(phase, board):
        return jax.lax.cond(board.done, lambda: board,
                            lambda: _advance(board, p, spell_hits, phase))
    if p.phases.size == 1:
        return advance(0, s)
    return jax.lax.fori_loop(0, p.phases.size, advance, s)


def step(s: State, actions: Array, p: Params, remaining=SETTINGS.poll_every_n_ticks, *, costs=1) -> State:
    """One decision interval. Terminal states are absorbing, including after vmap."""
    def run():
        clock, orders = schedule(s.clock, s.deck, encode_orders(actions, p), costs)
        start = apply_orders(s._replace(clock=clock), orders, p)

        def advance(state, i):
            result = jax.lax.cond(i < remaining, lambda: tick(state, p), lambda: state)
            return result, None
        return jax.lax.scan(advance, start, jnp.arange(SETTINGS.poll_every_n_ticks))[0]
    return jax.lax.cond(s.done, lambda: s, run)
