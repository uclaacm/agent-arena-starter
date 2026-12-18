"""Categorical action diffusion. Fit demonstrations, then refine on policy rollouts."""

import jax
import jax.numpy as jnp
import numpy as np
import optax

from .learn import _apply, demonstrations, schedule
from .policy import NETWORK_SHAPE, denoise_logits, packed_cost, validate_policy
from .rollout import batch


def export_diffusion(network, steps):
    return validate_policy({"version": 2, "steps": steps, "network": np.asarray(network).tolist()})


def corrupt(key, action, legal, steps):
    """At time t the forward chain has reset to a legal uniform choice with probability t/K."""
    kt, km, ku = jax.random.split(key, 3)
    t = jax.random.randint(kt, (), 1, steps + 1)
    reset = jax.random.uniform(km) < t / steps
    replacement = jax.random.categorical(ku, jnp.where(legal, 0.0, -jnp.inf))
    return jnp.where(reset, replacement, action), t / steps


def denoising_loss(network, data, key, steps, weights):
    def example(features, legal, action, rng):
        noisy, fraction = corrupt(rng, action, legal, steps)
        scores = denoise_logits(network, features, legal, noisy, fraction)
        return -jax.nn.log_softmax(scores)[action]

    losses = jax.vmap(example)(
        data.features, data.legal, data.action, jax.random.split(key, data.action.size)
    )
    # A forced wait has no action gradient.
    effective = weights * data.valid * data.legal[:, 1:].any(axis=-1)
    return (losses * effective).sum() / jnp.maximum(effective.sum(), 1.0)


def imitate(paths, steps, updates, seed):
    data = demonstrations(paths, choices_only=True)
    optimizer = optax.adam(0.025)
    initial, train, evaluate = jax.random.split(jax.random.key(seed), 3)
    network = jax.random.normal(initial, NETWORK_SHAPE) / jnp.sqrt(NETWORK_SHAPE[0])
    size = min(128, data.action.size)

    @jax.jit
    def fit(net, examples):
        def update(i, carry):
            params, state = carry
            select, noise = jax.random.split(jax.random.fold_in(train, i))
            indices = jax.random.randint(select, (size,), 0, examples.action.size)
            samples = jax.tree.map(lambda x: x[indices], examples)
            grad = jax.grad(denoising_loss)(params, samples, noise, steps, jnp.ones(size))
            return _apply(optimizer, params, state, grad)

        return jax.lax.fori_loop(0, updates, update, (net, optimizer.init(net)))[0]

    trained = fit(network, data)
    check = jax.jit(denoising_loss)
    before, after = [
        float(check(n, data, evaluate, steps, jnp.ones_like(data.reward))) for n in (network, trained)
    ]
    print(f"denoising loss {before:.4f} → {after:.4f} over {data.action.size} choices")
    return export_diffusion(trained, steps)


def refine(start, pool, params, first, games, updates):
    """Online reward-weighted regression over proposed actions in real delayed games."""
    steps = int(packed_cost(start))
    if steps == 1:
        raise ValueError("Expected a v2 diffusion policy. Use ppo for linear models.")
    optimizer = optax.adam(0.005)
    model = jnp.asarray(start[1:].reshape(NETWORK_SHAPE))
    state = optimizer.init(model)

    @jax.jit
    def fit(network, state, data, key):
        # Include damage and terminal reward incurred while the submitted action was in flight.
        returns = jnp.flip(jnp.cumsum(jnp.flip(data.reward, axis=1), axis=1), axis=1)
        weights = jnp.exp(returns).reshape(-1)
        decisions = jax.tree.map(lambda x: x.reshape((-1, *x.shape[2:])), data)
        grad = jax.grad(denoising_loss)(network, decisions, key, steps, weights)
        return _apply(optimizer, network, state, grad)

    for i in range(updates):
        player = jnp.append(jnp.float32(steps), model.ravel())
        result, data = batch(*schedule(player, pool, first, games, i * games), params)
        model, state = fit(model, state, data, jax.random.key(first + i))
        print(
            f"update {i + 1}/{updates}  wins {int((result == 1).sum())}/{games}  "
            f"mean return {float(data.reward.sum(1).mean()):+.3f}",
            flush=True,
        )
    return export_diffusion(model, steps)
