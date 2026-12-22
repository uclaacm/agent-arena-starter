"""Integer geometry for the fine simulation. All operands fit 32-bit words."""
import jax
import jax.numpy as jnp


def round_div(value, divisor):
    """Nearest integer with symmetric half-to-even ties and a positive divisor."""
    q, r = jnp.divmod(jnp.abs(value), divisor)
    up = (r * 2 > divisor) | ((r * 2 == divisor) & ((q & 1) != 0))
    result = q + up.astype(jnp.int32)
    return jnp.where(value < 0, -result, result)


def isqrt(squared, bits):
    """Floor square root. Each trial sets one bit, most significant first."""
    def digit(i, root):
        guess = root | (jnp.uint32(1) << jnp.uint32(bits - 1 - i))
        return jnp.where(guess * guess <= squared, guess, root)

    squared = squared.astype(jnp.uint32)
    return jax.lax.fori_loop(0, bits, digit, jnp.zeros_like(squared)).astype(jnp.int32)


def contact_step(sx, sy, limit):
    """Project component-clipped impulses to the speed disc with one unit of tolerance."""
    length = isqrt(sx * sx + sy * sy, 12)
    scale = jnp.maximum(1, jnp.maximum(limit, length))
    dx = round_div(sx * limit, scale)
    dy = round_div(sy * limit, scale)
    # The floor root and both component roundings can err outward together.
    # Trim only those steps, preserving reflections and diagonal symmetry.
    over = dx * dx + dy * dy > (limit + 1)**2
    return dx - over * jnp.sign(dx), dy - over * jnp.sign(dy)


def split_square(dx, dy):
    # n² = 4a(a+b) + b for n = 2a+b. The two remainders sum to at most 2.
    a, b = dx >> 1, dy >> 1
    rx, ry = dx & 1, dy & 1
    return a * (a + rx) + b * (b + ry), rx + ry


def length(dx, dy):
    """Nearest integer to sqrt(4q+r) without materializing a 33-bit square."""
    q, r = split_square(dx, dy)
    half = isqrt(q, 16)
    # Determine the low bit by comparing the distance with 2*half+1.
    rest = q - half * half
    odd = (rest > half) | ((rest == half) & (r > 0))
    floor = 2 * half + odd.astype(jnp.int32)
    # sqrt(m) rounds up if m - floor² > floor, for integral m.
    remainder = 4 * rest + r - jnp.where(odd, 4 * half + 1, 0)
    return floor + (remainder > floor).astype(jnp.int32)


def displacement(dx, dy, limit, fine, fraction):
    distance = length(dx, dy)
    walking = (distance > limit) & (limit > 0)

    def component(diff, carry):
        desired = round_div(diff * limit * fraction, jnp.maximum(distance, 1)) + carry
        step = round_div(desired, fraction)
        finish = jnp.where(limit == 0, 0, diff)
        return jnp.where(walking, step, finish), jnp.where(walking, desired - step * fraction, 0)

    sx, cx = component(dx, fine.carry_x)
    sy, cy = component(dy, fine.carry_y)
    return sx, sy, fine._replace(carry_x=cx, carry_y=cy)


def separation(squared, gap):
    """Round max(0, gap - sqrt(squared)) / 2 exactly, ties to even."""
    root = isqrt(squared, 12)
    diff = jnp.maximum(0, gap - root)
    # For a non-square the value is strictly below the half-step boundary.
    return jnp.where(squared == root * root, round_div(diff, 2), diff // 2)


def flight(squared, stride, maximum):
    """First discrete arrival. Search positive steps with integer comparisons."""
    def refine(_, bounds):
        lo, hi = bounds
        mid = (lo + hi) // 2
        short = (mid * stride) ** 2 < squared
        return jnp.where(short, mid + 1, lo), jnp.where(short, hi, mid)

    first = jnp.ones_like(squared)
    return jax.lax.fori_loop(0, (maximum - 1).bit_length(), refine, (first, first * maximum))[0]
