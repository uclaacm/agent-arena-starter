"""Full-grid PPO. Only the actor ships with the player."""

from copy import deepcopy

import numpy as np
import torch
from torch.nn import functional as F

from engine import HEART, ROSTER, SPIRE
from orchestrator.timed_match import research_seed
from .grid import GridDuel, config, export, load_player
from .grid_player import Model


def _policy(model, seed):
    generator = torch.Generator().manual_seed(seed)

    def act(obs):
        batch = {k: torch.tensor(np.asarray(v)[None]) for k, v in obs.items()}
        return model.choose(batch, generator)

    return act


def _log_prob(model, batch, actions):
    """Score the same two draws as Model.choose. A wait has no cell draw."""
    logits, legal = model.options(batch)
    slots = (actions - 1) // len(model.cells)
    logp = logits.log_softmax(-1).gather(1, (slots + 1)[:, None])[:, 0]
    plays = torch.where(actions > 0)[0]
    if not len(plays):
        return logp
    selected = {k: v[plays] for k, v in batch.items()}
    cells = model.locations(selected, slots[plays], legal[plays], model.terrain(selected))
    targets = (actions[plays] - 1) % len(model.cells)
    conditional = cells.log_softmax(-1).gather(1, targets[:, None])[:, 0]
    return logp.index_add(0, plays, conditional)


def _advantages(rewards, values):
    """Generalized advantage estimates for a complete match, terminal value zero."""
    gamma, trace = 0.99, 0.95
    result = rewards + gamma * F.pad(values[1:], (0, 1)) - values
    for i in range(len(rewards) - 2, -1, -1):
        result[i] += gamma * trace * result[i + 1]
    return result


def _update(model, critic, optimizer, batch, actions, rewards):
    # The value function sees only the player's energy and both visible armies and towers.
    energy = batch["energy"] / (model.arena["energy"] * model.arena["cap"])
    towers = batch["towers"].sum(-1) / (ROSTER[HEART]["hp"] + 2 * ROSTER[SPIRE]["hp"])
    armies = (batch["units"][..., 1] > 0).float().mean(-1)
    features = torch.cat((torch.ones_like(energy[:, None]), energy[:, None], towers, armies), 1)

    # Forced waits still propagate delayed rewards but have no action gradient.
    choices = batch["action_mask"][:, 1:].bool().any(-1)
    decisions = {k: v[choices] for k, v in batch.items()}
    actions = actions[choices]
    with torch.no_grad():
        values = features @ critic
        advantages = _advantages(rewards, values)
        returns = advantages + values
        if len(actions):
            old = _log_prob(model, decisions, actions)
            weights = advantages[choices]
            if len(weights) > 1:
                weights = (weights - weights.mean()) / weights.std(unbiased=False).clamp_min(1e-8)

    for _ in range(4):
        loss = 0.5 * F.mse_loss(features @ critic, returns)
        if len(actions):
            ratio = (_log_prob(model, decisions, actions) - old).exp()
            clipped = ratio.clamp(0.8, 1.2)
            loss = loss - torch.minimum(ratio * weights, clipped * weights).mean()
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_([*model.parameters(), critic], 1.0, error_if_nonfinite=True)
        optimizer.step()


def train(*, games, seed, out, against="self", start=None):
    """Alternate seats against the previous actor, a named bot or a checkpoint."""
    if games < 1 or not 0 <= seed <= 2**32 - games:
        raise ValueError("Choose a positive game count and valid unsigned 32-bit seeds")
    pool = against if isinstance(against, (list, tuple)) else (against,)
    if not pool or (isinstance(against, (list, tuple)) and games % (2 * len(pool))):
        raise ValueError("Choose a nonempty pool and --games equal to a multiple of twice its size")
    torch.set_num_threads(1)
    model = Model({**config(), "sample": True})
    if start is not None:
        player = load_player(start, seed)
        if not hasattr(player, "model") or player.model.steps:
            raise ValueError("Start PPO from a grid clone or another non-diffusion checkpoint")
        model.load_state_dict(player.model.state_dict())

    critic = torch.nn.Parameter(torch.zeros(6))
    optimizer = torch.optim.Adam([*model.parameters(), critic], lr=0.04)
    rival = deepcopy(model).requires_grad_(False) if "self" in pool else None
    for game in range(games):
        current, seat = seed + game, game % 2
        actor = _policy(model, research_seed(current, seat))
        source = pool[(game // 2) % len(pool)]
        opponent = _policy(rival, research_seed(current, 1 - seat)) if source == "self" else source
        env = GridDuel(opponent, seat)
        obs, _ = env.reset(seed=current)
        history, actions, rewards = [], [], []
        while True:
            history.append(obs)
            actions.append(actor(obs))
            obs, gain, done, _, _ = env.step(actions[-1])
            rewards.append(gain)
            if done:
                break

        # Preserve this game's behavior policy as the next opponent before optimizing.
        if rival is not None:
            rival.load_state_dict(model.state_dict())
        batch = {k: torch.from_numpy(np.stack([row[k] for row in history])) for k in history[0]}
        _update(model, critic, optimizer, batch, torch.tensor(actions), torch.tensor(rewards))
        print(f"Game {game+1}/{games}, seat {seat}, return {sum(rewards):.4f}, "
              f"{len(actions)} prompts, {sum(a > 0 for a in actions)} deployments")
    return export(model, out)
