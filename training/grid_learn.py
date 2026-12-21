"""Teach an exportable PyTorch grid agent by watching moves or playing matches.

Clone and diffusion read complete demonstration files. PPO alternates seats
against a practice bot or a frozen copy of the previous player. Every method
advances memory even on forced waits and resets it when the game ends.
"""

import json
from copy import deepcopy
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from engine import HEART, ROSTER, SLOTS, SPIRE, grid

from .decision import POLL, Seat
from .grid import EXAMPLES, FORMAT, RULES, GridDuel, demonstrations
from .grid_model import GridPlayer
from .grid_net import GridNet, SpatialPolicy
from .grid_observation import ENTITIES, GLOBAL, SHAPES, from_recording, inputs
from .grid_ppo import _advantages
from .policy import is_onnx_opponent, read_policy


def _tensors(observation):
    return tuple(torch.tensor(observation[name]) for name in SHAPES)


def _windows(model, batch, done, length=16):
    """Truncate the gradient every few prompts but carry state until game end."""
    memory = torch.zeros(model.memory_size)
    for start in range(0, len(done), length):
        window = slice(start, min(start + length, len(done)))
        outputs = []
        for t in range(window.start, window.stop):
            scores, memory = model.scores(*(column[t] for column in batch), memory)
            outputs.append(scores)
            if done[t]:
                memory = torch.zeros_like(memory)
        memory = memory.detach()
        yield window, torch.stack(outputs)


def choice_logits(scores, legal):
    """Choose whether to play, then where. More legal tiles should not suppress wait.

    Compare the best legal play to wait, as the deployed greedy policy does.
    Split the probability of playing among legal placements by softmax.
    """
    plays = scores[..., 1:].masked_fill(~legal[..., 1:], -torch.inf)
    possible = legal[..., 1:].any(-1, keepdim=True)
    safe = torch.where(possible, plays, 0.0)
    correction = safe.amax(-1, keepdim=True) - safe.logsumexp(-1, keepdim=True)
    return torch.cat((scores[..., :1], plays + correction), -1)


def _noise(actions, legal, steps):
    """At step t of K, replace a teacher's move with a legal draw with chance t/K."""
    fraction = torch.randint(1, steps + 1, actions.shape) / steps
    random = torch.multinomial(legal.float(), 1).squeeze(1)
    noisy = torch.where(torch.rand_like(fraction) < fraction, random, actions)
    return F.one_hot(noisy, legal.shape[1]).float(), fraction[:, None]


def _step(optimizer, loss):
    optimizer.zero_grad()
    loss.backward()
    parameters = [p for group in optimizer.param_groups for p in group["params"]]
    nn.utils.clip_grad_norm_(parameters, 1.0, error_if_nonfinite=True)
    optimizer.step()


def synthetic_games():
    """Read the bundled recordings in the same order as the benchmark."""
    with ZipFile(EXAMPLES / "synthetic.zip") as bundle:
        manifest = json.loads(bundle.read("synthetic/manifest.json"))
        if manifest["rules"] != RULES or manifest["format"] != FORMAT:
            raise ValueError("The training pack and simulator use different rules")
        for row in sorted(manifest["games"], key=lambda item: item["name"]):
            payload = bundle.read("synthetic/" + row["name"])
            if sha256(payload).hexdigest() != row["sha256"]:
                raise ValueError("Training recording differs from the manifest")
            yield BytesIO(payload)


def _imitate(model, optimizer, data, epochs):
    if isinstance(data, (str, Path)):
        data = [data]
    elif data is not None:
        data = list(data)
    for epoch in range(epochs):
        total, count = 0.0, 0
        for path in synthetic_games() if data is None else data:
            # One match at a time bounds the expanded board tensor in memory.
            if isinstance(path, BytesIO):
                path.seek(0)
            rows = demonstrations([path])
            batch = _tensors(from_recording(rows))
            labels = torch.tensor(rows.action, dtype=torch.long)
            # Forced waits advance memory but provide no choice to imitate.
            choices = batch[-1][:, 1:].any(-1)
            for window, scores in _windows(model, batch, rows.done):
                usable = choices[window]
                if not usable.any():
                    continue
                legal = batch[-1][window][usable]
                actions = labels[window][usable]
                scores = scores[usable]
                if model.steps:
                    noisy, fraction = _noise(actions, legal, model.steps)
                    scores = model.denoise(scores, noisy, fraction)
                loss = F.cross_entropy(choice_logits(scores, legal), actions)
                _step(optimizer, loss)
                total += loss.item() * len(actions)
                count += len(actions)
        if count == 0:
            raise ValueError("The recordings must include at least one playable turn")
        print(
            f"Epoch {epoch + 1}/{epochs}, {count} choices, "
            f"mean loss {total / count:.4f}"
        )


@torch.no_grad()
def _rollout(model, rival, seed, seat, latency_ms):
    """Keep pre-action player observations and behavior probabilities for PPO."""
    memory = torch.zeros(model.memory_size)
    elapsed = 0
    if isinstance(rival, GridNet):
        opponent_memory = torch.zeros(rival.memory_size)
        rival_elapsed = 0

        def opponent(_):
            nonlocal opponent_memory, rival_elapsed
            other = _tensors(inputs(env.state, 1 - seat, env.params, rival_elapsed))
            rival_elapsed = POLL
            scores, opponent_memory = rival(*other, opponent_memory)
            return int(scores.masked_fill(~other[-1], -torch.inf).argmax())
    elif is_onnx_opponent(rival):
        rival_seat = None

        def opponent(_):
            nonlocal rival_seat
            if rival_seat is None:
                rival_seat = Seat(GridPlayer(read_policy(rival)), 1 - seat, env.params)
            rival_seat.prompt(env.state)
            slot, x, y = rival_seat.deliver(int(env.state.tick))
            return 0 if slot < 0 else int(grid.index(slot, x, y))
    else:
        opponent = rival
    env = GridDuel(opponent, seat)
    env.reset(seed=seed)
    observations, actions, log_probs, rewards = [], [], [], []
    while True:
        observation = _tensors(inputs(env.state, seat, env.params, elapsed))
        scores, memory = model(*observation, memory)
        distribution = torch.distributions.Categorical(
            logits=choice_logits(scores, observation[-1])
        )
        action = distribution.sample()
        observations.append(observation)
        actions.append(action)
        log_probs.append(distribution.log_prob(action))
        _, reward, done, truncated, info = env.step(
            int(action), inference_ns=latency_ms * 1_000_000
        )
        rewards.append(reward)
        elapsed = info["elapsed_ticks"]
        if done or truncated:
            break
    batch = tuple(torch.stack(values) for values in zip(*observations))
    return (
        batch,
        torch.stack(actions),
        torch.stack(log_probs),
        torch.tensor(rewards, dtype=torch.float32),
    )


def _critic_inputs(batch):
    # A training-only baseline uses tower health, army size and our energy.
    _, entities, _, summary, _ = batch
    sides = entities.reshape(len(entities), 2, SLOTS, -1)
    total_hp = ROSTER[HEART]["hp"] + 2 * ROSTER[SPIRE]["hp"]
    towers = sides[:, :, :3, ENTITIES.index("hp")].sum(-1) / total_hp
    army = sides[:, :, 3:, ENTITIES.index("alive")].mean(-1)
    energy = summary[:, GLOBAL.index("energy")] / summary[:, GLOBAL.index("max_energy")]
    return torch.cat((energy[:, None], towers, army), dim=-1)


def _ppo(model, critic, optimizer, epochs, games, seed, against, latency_ms):
    rival = (
        deepcopy(model).requires_grad_(False).eval() if against == "self" else against
    )
    for game in range(games):
        seat = game % 2
        batch, actions, old, rewards = _rollout(
            model, rival, seed + game, seat, latency_ms
        )
        if against == "self":
            # Freeze the behavior policy before the next round of updates.
            rival.load_state_dict(model.state_dict())
        features = _critic_inputs(batch)
        choices = batch[-1][:, 1:].any(-1)
        with torch.no_grad():
            values = critic(features).squeeze(-1)
            advantages = _advantages(rewards, values)
            returns = advantages + values
            if choices.sum() > 1:
                selected = advantages[choices]
                advantages = (advantages - selected.mean()) / selected.std(
                    unbiased=False
                ).clamp_min(1e-8)

        done = np.zeros(len(actions), bool)
        done[-1] = True
        for _ in range(epochs):
            for window, scores in _windows(model, batch, done):
                estimate = critic(features[window]).squeeze(-1)
                loss = 0.5 * F.mse_loss(estimate, returns[window])
                usable = choices[window]
                if usable.any():
                    logits = choice_logits(scores, batch[-1][window])
                    log_prob = (
                        logits.log_softmax(-1)
                        .gather(1, actions[window, None])
                        .squeeze(-1)
                    )
                    ratio = (log_prob[usable] - old[window][usable]).exp()
                    weight = advantages[window][usable]
                    loss = (
                        loss
                        - torch.minimum(
                            ratio * weight, ratio.clamp(0.8, 1.2) * weight
                        ).mean()
                    )
                _step(optimizer, loss)
        print(
            f"Game {game + 1}/{games}, seat {seat}, return {float(rewards.sum()):.4f}, "
            f"{len(actions)} prompts, {int((actions > 0).sum())} deployments"
        )


def train(
    method,
    *,
    epochs=3,
    games=2,
    seed=73,
    against="adaptive",
    data=None,
    steps=2,
    latency_ms=0,
    initial=None,
):
    """Return an exportable GridNet. Use clone, diffusion or ppo.

    For clone and diffusion, data is one or more grid NPZ paths. For PPO use
    against="self", an Arena ONNX file or a GridDuel opponent. Epochs counts
    passes over each game for PPO and over the complete demonstrations for
    supervised learning. Pass an imitation model as initial to fine-tune it
    with PPO while leaving the original available for comparison.
    """
    if (
        type(latency_ms) is not int
        or latency_ms < 0
        or (latency_ms and method != "ppo")
    ):
        raise ValueError(
            "Use a nonnegative training latency in milliseconds for PPO only"
        )
    if method not in ("clone", "diffusion", "ppo"):
        raise ValueError("Choose clone, diffusion or ppo")
    if type(epochs) is not int or epochs < 1 or type(games) is not int or games < 1:
        raise ValueError("Use positive integer epochs and games")
    if type(seed) is not int or not 0 <= seed <= 2**32 - games:
        raise ValueError("Choose valid unsigned 32-bit game seeds")
    if method == "diffusion" and (type(steps) is not int or steps < 2):
        raise ValueError("Use at least two denoising steps")
    if method == "ppo" and data is not None:
        raise ValueError(
            "PPO uses live games. Choose clone or diffusion to learn from recordings."
        )
    if initial is not None and (
        method != "ppo" or not isinstance(initial, SpatialPolicy) or initial.steps
    ):
        raise ValueError("PPO can start from a trained clone policy")
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(seed)
        model = (
            deepcopy(initial).train()
            if initial is not None
            else SpatialPolicy(steps=steps if method == "diffusion" else 0)
        )
        # HP channels contain thousands of points. A small update can move a
        # tile score by more than an entire energy unit, so use a smaller rate.
        groups = [
            {"params": [model.query, model.key], "lr": 0.003},
            {"params": [model.card, model.position], "lr": 0.00003},
            {"params": [model.reserve, model.history, model.evidence], "lr": 0.01},
        ]
        if method == "ppo":
            critic = nn.Linear(5, 1)
            groups.append({"params": critic.parameters(), "lr": 0.01})
            _ppo(
                model,
                critic,
                torch.optim.Adam(groups),
                epochs,
                games,
                seed,
                against,
                latency_ms,
            )
        else:
            _imitate(model, torch.optim.Adam(groups), data, epochs)
        return model.eval()
