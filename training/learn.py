"""Train on observations from exactly the same decisions the scoreboard runs."""

import jax
import jax.numpy as jnp
import numpy as np
import optax

from .policy import FEATURES, LIMIT, linear, logits, packed_cost
from .rollout import Episode, batch


def schedule(player, pool, first, games, offset=0):
    """Alternate seats for each opponent in turn, independent of batch boundaries."""
    ids = np.arange(offset, offset + games)
    return (
        np.asarray(first + ids, np.uint32),
        jnp.broadcast_to(player, (games, len(player))),
        pool[(ids // 2) % len(pool)],
        np.asarray(ids % 2, np.int32),
    )


def _logprob(weights, data):
    scores = logits(weights, data.features, data.legal)
    logp = jax.nn.log_softmax(scores)
    return jnp.take_along_axis(logp, data.action[..., None], axis=-1)[..., 0]


def _mean(data, values):
    return (values * data.valid).sum() / data.valid.sum()


def _apply(optimizer, params, state, grads):
    delta, state = optimizer.update(grads, state, params)
    params = optax.apply_updates(params, delta)
    return jax.tree.map(lambda w: jnp.clip(w, -LIMIT, LIMIT), params), state


def demonstrations(paths, *, choices_only=False):
    """Combine variable-length human and simulated games, excluding busy/padded steps."""
    if not isinstance(paths, (list, tuple)):
        paths = [paths]
    chunks = []
    for path in paths:
        with np.load(path, allow_pickle=False) as archive:
            if archive["names"].tolist() != list(FEATURES):
                raise ValueError(
                    "Dataset feature names changed. Regenerate with 'python -m training data'."
                )
            mask = archive["valid"].astype(bool)
            # Only a wait chosen over a legal deployment can teach a model to save energy.
            if choices_only:
                mask &= archive["legal"][..., 1:].any(axis=-1)
            chunks.append(Episode(*(archive[k][mask] for k in Episode._fields)))
    data = jax.tree.map(lambda *rows: jnp.asarray(np.concatenate(rows)), *chunks)
    if not data.valid.size:
        raise ValueError("No decisions in demonstration data")
    return data


def clone(path, epochs):
    """Fit a masked classifier to demonstration decisions."""
    data = demonstrations(path, choices_only=True)
    weights = jnp.zeros(len(FEATURES))
    optimizer = optax.adam(0.1)

    def loss(w, samples):
        return -_mean(samples, _logprob(w, samples))

    @jax.jit
    def fit(w, samples):
        def update(carry, _):
            params, state = carry
            grads = jax.grad(loss)(params, samples)
            return _apply(optimizer, params, state, grads), None

        return jax.lax.scan(update, (w, optimizer.init(w)), None, length=epochs)[0][0]

    trained = fit(weights, data)
    print(
        f"demonstration loss {float(loss(weights, data)):.4f} → {float(loss(trained, data)):.4f} "
        f"over {data.action.size} choices"
    )
    return trained


def _advantages(values, data, gamma=0.99, trace=0.95):
    """GAE with terminal filtering. Padded steps contribute neither values nor reward."""
    v = jnp.where(data.valid, values, 0)
    td = data.reward + gamma * jnp.pad(v[:, 1:], ((0, 0), (0, 1))) - v

    def accumulate(carry, delta):
        a = delta + gamma * trace * carry
        return a, a

    _, advantage = jax.lax.scan(accumulate, jnp.zeros_like(v[:, 0]), td.T, reverse=True)
    return advantage.T


def ppo(start, pool, params, first, games, updates):
    """Clipped PPO with a linear critic. Explore at unit temperature throughout."""
    optimizer = optax.adam(0.04)
    if int(packed_cost(start)) != 1:
        raise ValueError("Use refine for diffusion models")
    model = (jnp.asarray(start[2 : 2 + len(FEATURES)]), jnp.zeros(len(FEATURES)))
    state = optimizer.init(model)

    @jax.jit
    def fit(model, state, data):
        actor, critic = model
        # The critic sees only the same features as the actor.
        board = data.features.mean(axis=-2)
        old_logp = _logprob(actor, data)
        values = board @ critic
        advantage = _advantages(values, data)
        returns = values + advantage
        centered = advantage - _mean(data, advantage)
        normalized = centered / jnp.sqrt(_mean(data, centered**2) + 1e-8)

        def objective(candidate):
            w, v = candidate
            ratio = jnp.exp(_logprob(w, data) - old_logp)
            clipped = jnp.clip(ratio, 0.8, 1.2)
            surrogate = jnp.minimum(ratio * normalized, clipped * normalized)
            return _mean(data, 0.5 * (returns - board @ v) ** 2 - surrogate)

        def update(_, carry):
            params, state = carry
            return _apply(optimizer, params, state, jax.grad(objective)(params))

        return jax.lax.fori_loop(0, 4, update, (model, state))

    for i in range(updates):
        player = linear(model[0], 1.0)
        result, data = batch(*schedule(player, pool, first, games, i * games), params)
        model, state = fit(model, state, data)
        print(
            f"update {i + 1}/{updates}  wins {int((result == 1).sum())}/{games}  "
            f"mean return {float(data.reward.sum(1).mean()):+.3f}",
            flush=True,
        )
    return model[0]
