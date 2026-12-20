"""A submitted policy is a bounded score function over visible deployment choices."""

import json
import math
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from engine import HEART, NAMES, SPIRE
from engine.compute import MAX_COST

EXAMPLES = Path(__file__).resolve().parents[1] / "examples"
PUBLIC = ("random", "rush", "warden", "house")
# Keep the feature ordering stable across datasets, inference and training.
FEATURES = (
    "deploy",
    "front",
    "left",
    "energy",
    "weak",
    "support",
    "threat",
    "rear_guard",
    "cost",
    "speed",
    "ranged",
    "armor",
    "siege",
    "splash_defense",
    "escort",
    *("card:" + name for name in NAMES[:HEART]),
)
# Weights multiply normalized features. Clip optimization to the same upload limits.
LIMIT = 100
ACTIONS = 17  # wait, then (4 slots x 2 lanes x 2 depths)


# Per candidate, condition the clean-action predictor on its visible features,
# the corrupted action, time, their interaction and a bias. Last row is the readout.
HIDDEN = 8
NETWORK_SHAPE = (len(FEATURES) + 5, HIDDEN)
PACKED_SIZE = 1 + math.prod(NETWORK_SHAPE)


def validate_policy(obj: dict) -> dict:
    """Strictly check parsed JSON before creating any arrays or starting a game."""

    def number(x):
        return type(x) in (float, int) and -LIMIT <= x <= LIMIT and math.isfinite(x)

    if type(obj) is not dict or type(obj.get("version")) is not int:
        raise ValueError("Expected a policy with an integer version")
    if obj["version"] == 2:
        if obj.keys() != {"version", "steps", "network"}:
            raise ValueError("Expected a v2 policy with version, steps and network")
        if type(obj["steps"]) is not int or not 2 <= obj["steps"] <= MAX_COST:
            raise ValueError(f"Diffusion steps must be an integer from 2 to {MAX_COST}")
        network = obj["network"]
        if (
            type(network) is not list
            or len(network) != NETWORK_SHAPE[0]
            or any(
                type(row) is not list or len(row) != HIDDEN or not all(map(number, row))
                for row in network
            )
        ):
            raise ValueError(
                f"Expected a {NETWORK_SHAPE} network of finite numbers between -100 and 100"
            )
        return obj
    if obj.keys() != {"version", "temperature", "weights"} or obj["version"] != 1:
        raise ValueError("Expected a v1 policy with version, weights and temperature")

    t, w = obj["temperature"], obj["weights"]
    if not number(t) or not (t == 0 or 0.01 <= t <= LIMIT):
        raise ValueError("Temperature must be 0 (greedy) or between 0.01 and 100")
    if type(w) is not dict or not w.keys() <= set(FEATURES):
        raise ValueError("Weights must be a JSON object keyed by feature names in training.policy.FEATURES")
    if not all(number(v) for v in w.values()):
        raise ValueError("Each weight must be a finite number between -100 and 100")
    return obj


def read_policy(name):
    path = EXAMPLES / f"{name}.json" if name in PUBLIC else Path(name)
    if path.suffix.lower() == ".onnx":
        from .onnx_policy import decode, profiles
        with path.open("rb") as stream:
            return decode(stream.read(1 + max(len(graph) for graph, _ in profiles())))
    return validate_policy(json.loads(path.read_text()))


def save_policy(path, policy):
    if path.suffix.lower() == ".onnx":
        from .onnx_policy import encode
        path.write_bytes(encode(policy))
    else:
        path.write_text(json.dumps(validate_policy(policy), indent=2) + "\n")


def examples():
    return {name: read_policy(name) for name in PUBLIC}


def policy_cost(policy):
    return validate_policy(policy).get("steps", 1)


def packed_cost(policy):
    return policy[..., 0].astype(jnp.int32)


def linear(weights, temperature):
    return (
        jnp.zeros(PACKED_SIZE).at[0].set(1).at[1].set(temperature).at[2 : 2 + len(FEATURES)].set(weights)
    )


def pack(policy):
    """First scalar is simulated cost. Keep all models stackable on device."""
    cost = policy_cost(policy)
    out = np.zeros(PACKED_SIZE, dtype=np.float32)
    out[0] = cost
    if cost == 1:
        out[1] = policy["temperature"]
        out[2 : 2 + len(FEATURES)] = [policy["weights"].get(k, 0) for k in FEATURES]
    else:
        out[1:] = np.ravel(policy["network"])
    return out


def export(weights, temperature):
    return validate_policy(
        {
            "version": 1,
            "temperature": float(temperature),
            "weights": dict(zip(FEATURES, map(float, weights), strict=True)),
        }
    )


def choices(obs, seat, p):
    """Return [choice,feature] scores' inputs, legal mask, and [slot,x,y] table."""
    i = jnp.arange(ACTIONS)
    slot, lane, front = (i - 1) // 4, (i - 1) // 2 % 2, (i - 1) % 2
    card = obs.hand[slot]
    x = jnp.where(lane == 0, p.bridge_x, p.width - p.bridge_x)
    bank = (p.height - p.river_width) // 2 if p.phases.size > 1 else (p.height - p.river_width) / 2
    y = jnp.where(front, bank, p.spire_y)
    if p.grid is not None:
        # The compact JSON policy scores four candidate cells per card. Spells
        # aim directly at the opposite bank or tower. All drops use local cells.
        x = jnp.where(lane == 0, x, x - 1)
        building = p.speed[card] == 0
        home = jnp.where(front, bank - 1, p.spire_y + 1)
        structure = jnp.where(front, bank - p.building_setback - 1, p.spire_y - p.building_setback - 1)
        target = jnp.where(front, p.height - bank, p.height - p.spire_y - 1)
        y = jnp.where(p.count[card] == 0, target, jnp.where(building, structure, home))
    else:
        y = jnp.where(seat == 0, y, p.height - y)
    actions = jnp.stack((slot, x, y), -1)
    legal = (i == 0) | obs.legal[slot]

    # Units only. Don't count towers or stale positions of dead units.
    alive = obs.hp[:, 3:] > 0
    right = obs.x[:, 3:] >= p.width / 2
    counts = jnp.stack([(alive & ~right).sum(1), (alive & right).sum(1)], 1)
    support, threat = jnp.minimum(counts[:, lane] / 3, 1)
    enemy_hp = obs.hp[1, lane + 1]
    weak = 1 - enemy_hp / p.hp[SPIRE]

    def relative(stat):
        return stat[card] / jnp.maximum(1, stat[:HEART].max())

    ranged = relative(p.reach)
    values = jnp.stack(
        (
            jnp.ones_like(i),
            front,
            1 - lane,
            jnp.full_like(i, obs.elixir / p.max_energy, dtype=jnp.float32),
            weak,
            support,
            threat,
            threat * (1 - front),
            relative(p.cost),
            relative(p.speed),
            ranged,
            relative(p.hp),
            p.siege[card],
            threat * relative(p.radius),
            ranged * support,
        ),
        axis=-1,
    )
    features = jnp.concatenate((values, jax.nn.one_hot(card, len(FEATURES) - values.shape[1])), -1)
    return features.at[0].set(0), legal, actions.astype(jnp.int32 if p.phases.size > 1 else jnp.float32)


def logits(weights, features, legal):
    return jnp.where(legal, features @ weights, -jnp.inf)


def decision_key(seed, turn, seat):
    """Independent policy randomness for each decision and seat."""
    stream = jax.random.fold_in(jax.random.key(seed), 2)
    return jax.random.fold_in(stream, 2 * turn + seat)


def denoise_logits(network, features, legal, noisy, time):
    """Predict the clean categorical action given a noisy action at normalized time t."""
    same = jax.nn.one_hot(noisy, ACTIONS)
    hints = jnp.stack((same, jnp.broadcast_to(time, same.shape), same * time, jnp.ones_like(same)), -1)
    hidden = jnp.tanh(jnp.concatenate((features, hints), -1) @ network[:-1])
    return logits(network[-1], hidden, legal)


def choose(key, policy, features, legal, ready=True):
    """Linear greedy/softmax policy or discrete diffusion with uniform corruption."""
    cost = packed_cost(policy)
    steps = jnp.where((cost > 1) & ready, cost, 0)
    initial = logits(policy[2 : 2 + len(FEATURES)], features, legal)
    noise = jax.random.gumbel(key, initial.shape)
    # Start diffusion at the uniform distribution over legal choices.
    action = jnp.argmax(
        jnp.where(cost == 1, initial + policy[1] * noise, jnp.where(legal, noise, -jnp.inf))
    )
    uniform = legal / legal.sum()

    def reverse(i, noisy):
        t = steps - i
        predict, sample = jax.random.split(jax.random.fold_in(key, t))
        scores = denoise_logits(policy[1:].reshape(NETWORK_SHAPE), features, legal, noisy, t / steps)
        clean = jax.random.categorical(predict, scores)
        # q(x_{t-1}|x_0) q(x_t|x_{t-1}); forward reset probability is 1/(K-t+1).
        prior = (steps - t + 1) * jax.nn.one_hot(clean, ACTIONS) + (t - 1) * uniform
        likelihood = (steps - t) * jax.nn.one_hot(noisy, ACTIONS) + uniform
        return jax.random.categorical(sample, jnp.log(prior * likelihood))

    proposed = jax.lax.fori_loop(0, steps, reverse, action)
    return jnp.where(ready, proposed, 0)
