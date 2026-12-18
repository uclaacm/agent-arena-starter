"""Select a greedy CPU policy by playing both sides of each grid matchup."""

from math import sqrt

import numpy as np
import torch

from .grid import GridDuel, config, export, load_player
from .grid_player import Model


def _fitness(model, duels, seed):
    """Rank by match points first, then by total return including tower damage."""
    points = 0
    total = 0.0
    for duel in duels:
        obs, _ = duel.reset(seed=seed)
        while True:
            batch = {k: torch.tensor(np.asarray(v)[None]) for k, v in obs.items()}
            obs, reward, done, _, info = duel.step(model.choose(batch))
            total += reward
            if done:
                winner = info["winner"]
                points += 1 if winner == -1 else 2 if winner == duel.seat else 0
                break
    return points, total


def _mutate(parent, generator, scale):
    child = Model(config())
    if parent is not None:
        child.load_state_dict(parent.state_dict())
    for weights in child.parameters():
        weights.add_(torch.randn(weights.shape, generator=generator), alpha=scale)
    if parent is None:
        # Positive opening bias and energy weights avoid starting with idle bots.
        child.hand[:, :2].abs_()
    return child


@torch.no_grad()
def train(*, generations, population, seed, out, against="bridge", start=None):
    """Rescore the incumbent alongside its mutations on a new seed each generation."""
    if population < 2 or generations < 1 or not 0 <= seed <= 2**32 - generations:
        raise ValueError("Choose a population of at least two, positive generations and unsigned 32-bit seeds")
    torch.set_num_threads(1)
    rng = torch.Generator().manual_seed(seed)
    parent = None
    if start is not None:
        initial = load_player(start, seed)
        if not hasattr(initial, "model") or initial.model.steps:
            raise ValueError("Choose a non-diffusion checkpoint for evolution")
        # A PPO checkpoint can sample. Evolution scores and exports greedy actions.
        parent = Model(config())
        parent.load_state_dict(initial.model.state_dict())

    duels = [GridDuel(against, seat) for seat in (0, 1)]
    for generation in range(generations):
        scale = 1 / sqrt(generation + 1)
        best = None
        for i in range(population):
            candidate = parent if i == 0 and parent is not None else _mutate(parent, rng, scale)
            score = _fitness(candidate, duels, seed + generation)
            if best is None or score > best:
                champion, best = candidate, score
        parent = champion
        print(f"Generation {generation + 1}/{generations}, {best[0]}/4 points, return {best[1]:.4f}")
    return export(parent, out)
