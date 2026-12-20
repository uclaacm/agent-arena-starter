"""A small CPU policy with separate hand and cell choices. Also exported as agent.py."""

import json
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from arena import Agent, deploy, wait


class Model(nn.Module):
    """One pair of linear scorers per card. Wait always has logit zero."""

    def __init__(self, arena):
        super().__init__()
        self.arena = arena
        cards = len(arena["names"])
        self.hand = nn.Parameter(torch.zeros(cards, 4))
        self.position = nn.Parameter(torch.zeros(cards, 8))
        self.sample = arena.get("sample", False)
        if type(self.sample) is not bool:
            raise ValueError("Expected a Boolean sampling flag")
        self.steps = arena.get("steps", 0)
        if type(self.steps) is not int or self.steps < 0:
            raise ValueError("Invalid diffusion step count")
        if self.steps:
            # Noise-conditioned evidence for wait, same slot, same cell, and nearby cells.
            self.evidence = nn.Parameter(torch.zeros(2, 4))
        width, height = arena["width"], arena["height"]
        i = torch.arange(width * height)
        self.cells = torch.stack((i % width, i // width), dim=-1).float() + 0.5

    def hints(self, noisy, time, plays=None):
        """The terminal state is pure noise, so it carries no evidence."""
        signal = 1 - time
        gain = torch.stack((signal, signal.square()), dim=1) @ self.evidence
        slot = (noisy - 1) // len(self.cells)
        cell = (noisy - 1) % len(self.cells)
        card_bias = ((slot[:, None] == torch.arange(4)) * gain[:, 1:2]
                     - (slot[:, None] < 0) * gain[:, :1])
        # Card evidence is needed for all decisions. Only deployments have
        # a supervised spatial target, so omit all wait rows before expansion.
        if plays is not None:
            slot, cell, gain = slot[plays], cell[plays], gain[plays]
        distance = (self.cells - self.cells[cell, None, :]).abs().sum(-1)
        cell_bias = gain[:, 2:3] * (distance == 0) + gain[:, 3:4] / (1 + distance)
        return slot, card_bias, cell_bias

    def context(self, batch):
        legal = batch["action_mask"][:, 1:].bool().reshape(len(batch["hand"]), 4, -1)
        ready = legal.any(-1)
        bodies = batch["units"]
        alive = bodies[..., 1] > 0
        energy = batch["energy"] / (self.arena["cap"] * self.arena["energy"])
        pressure = alive[:, 1] & (bodies[:, 1, :, 3] <= self.arena["units"] * self.arena["height"] / 2)
        status = torch.stack((torch.ones_like(energy), energy, pressure.any(1), alive[:, 0].any(1)), 1)
        return batch["hand"].long(), status, ready, legal

    def options(self, batch, hints=None):
        hand, status, ready, legal = self.context(batch)
        return self.scores(hand, status, ready, hints), legal

    def scores(self, hand, status, ready, hints=None):
        logits = (self.hand[hand] * status[:, None, :]).sum(-1)
        if hints is not None:
            logits = logits + hints[1]
        return F.pad(logits.masked_fill(~ready, -torch.inf), (1, 0))

    def terrain(self, batch):
        """Tile features in the player's frame, invariant to empty troop slots."""
        a = self.arena
        cells = self.cells
        x, y = cells.T
        right = x >= a["width"] / 2
        lane_x = torch.where(right, a["width"] - a["bridge"], a["bridge"])
        dx = (x - lane_x).abs()
        enemy = batch["towers"][:, 1, 1:][:, right.long()]
        weakness = torch.where(enemy > 0, 1 - enemy / a["spire_hp"], 0)
        troops = batch["units"]
        pos = troops[..., 2:4] / a["units"]
        distance = torch.cdist(cells, pos, compute_mode="donot_use_mm_for_euclid_dist")
        nearby = (1 + distance.masked_fill(troops[:, :, None, :, 1] == 0, torch.inf)).reciprocal()
        own, threat = nearby.amax(-1).unbind(1)
        static = torch.stack((x / a["width"], y / a["height"], dx / a["width"],
                              (y - a["spire_y"]).abs() / a["height"],
                              (a["height"] - a["spire_y"] - y).abs() / a["height"]), -1)
        return torch.cat((static.expand(len(troops), -1, -1),
                          torch.stack((weakness, own, threat), -1)), -1)

    def locations(self, batch, slots, legal, terrain, hints=None):
        i = torch.arange(len(slots))
        cards = batch["hand"][i, slots].long()
        scores = (terrain * self.position[cards, None, :]).sum(-1)
        if hints is not None:
            scores = scores + (slots == hints[0])[:, None] * hints[2]
        return scores.masked_fill(~legal[i, slots], -torch.inf)

    def fit(self, data, actions, epochs, generator=None):
        """Train the second head on deployments only. Include voluntary waits in the first."""
        plays = actions > 0
        choice = (actions - 1) // len(self.cells) + 1
        # Give voluntary waits and deployments equal aggregate weight. Otherwise a
        # frequent wait can dominate the loss and produce a permanently idle player.
        weights = torch.ones(5)
        weights[0] = plays.sum() / (~plays).sum().clamp_min(1)
        slots = choice[plays] - 1
        target = (actions[plays] - 1) % len(self.cells)
        selected = {k: v[plays] for k, v in data.items()}
        # Keep the large per-unit distance tensor local to each chunk.
        terrain = torch.cat([self.terrain({k: v[start:start+32] for k, v in selected.items()})
                             for start in range(0, len(slots), 32)])
        optimizer = torch.optim.Adam(self.parameters(), lr=0.1)

        hand, status, ready, legal = self.context(data)
        mask = legal[plays]
        if self.steps:
            noise = data["action_mask"].float()

        def loss(hints=None):
            cards = self.scores(hand, status, ready, hints)
            cells = self.locations(selected, slots, mask, terrain, hints)
            return F.cross_entropy(cards, choice, weight=weights) + F.cross_entropy(cells, target)

        initial = loss().item()
        for _ in range(epochs):
            optimizer.zero_grad()
            hints = None
            if self.steps:
                # q(x_t | x_0) keeps the demonstrated action with probability 1-t/T.
                t = torch.randint(1, self.steps + 1, actions.shape, generator=generator)
                uniform = torch.multinomial(noise, 1, generator=generator)[:, 0]
                replace = torch.rand(actions.shape, generator=generator) < t / self.steps
                hints = self.hints(torch.where(replace, uniform, actions), t / self.steps, plays)
            loss(hints).backward()
            optimizer.step()
        return initial, loss().item()

    def denoise(self, batch, generator):
        """Sample one reverse trajectory, tracking its parameter-dependent log probability."""
        if not self.steps:
            raise ValueError("Choose a diffusion player")
        mask = batch["action_mask"].float()
        count = int(mask.sum())
        if count == 1:
            return 0, None  # Forced wait has no policy gradient.
        terrain = self.terrain(batch)
        total = 0

        def uniform():
            return torch.multinomial(mask, 1, generator=generator)[:, 0]

        def draw(logits):
            probs = logits.log_softmax(-1)
            action = torch.multinomial(probs.detach().exp(), 1, generator=generator)
            return action[:, 0], probs.gather(1, action).squeeze()

        hand, status, ready, legal = self.context(batch)
        noisy = uniform()
        for step in range(self.steps, 0, -1):
            hints = self.hints(noisy, torch.tensor([step / self.steps]))
            cards = self.scores(hand, status, ready, hints)
            pick, logp = draw(cards)
            total = total + logp
            clean = pick
            if pick.item():
                scores = self.locations(batch, pick - 1, legal, terrain, hints)
                cell, logp = draw(scores)
                clean = 1 + (pick - 1) * len(self.cells) + cell
                total = total + logp
            if step == 1:
                return clean.item(), total

            # Exact q(x_{t-1} | x_t, predicted x_0) for uniform legal replacement.
            # Its two components are a point at the current token and q_{t-1}.
            prior_noise = (step - 1) / self.steps
            beta = 1 / (self.steps - step + 1)
            prior = (1 - prior_noise) * int(noisy.item() == clean.item()) + prior_noise / count
            hold = (1 - beta) * prior
            if torch.rand((), generator=generator) >= hold / (hold + beta / count):
                noisy = uniform() if torch.rand((), generator=generator) < prior_noise else clean

    @torch.inference_mode()
    def choose(self, batch, generator=None):
        if self.steps:
            return self.denoise(batch, generator)[0]
        def pick(logits):
            if self.sample:
                return torch.multinomial(logits.softmax(-1), 1, generator=generator)[:, 0]
            return logits.argmax(-1)

        logits, legal = self.options(batch)
        slot = pick(logits) - 1
        if slot.item() < 0:
            return 0
        cell = pick(self.locations(batch, slot, legal, self.terrain(batch)))
        return int(1 + slot.item() * len(self.cells) + cell.item())


class Player(Agent):
    checkpoint = None

    def reset(self, seed):
        if self.checkpoint is None:
            self.load(Path(__file__).parent)
        else:
            self.restore(*self.checkpoint)
        self.seed(seed)

    def seed(self, seed):
        self.generator = torch.Generator().manual_seed(seed)

    def load(self, folder):
        self.restore(json.loads((folder / "arena.json").read_text()),
                     json.loads((folder / "policy.json").read_text()))

    def restore(self, arena, weights):
        self.seed(0)
        self.arena = arena
        self.model = Model(self.arena)
        self.model.load_state_dict({k: torch.tensor(v) for k, v in weights.items()})
        if not all(torch.isfinite(w).all() for w in self.model.parameters()):
            raise ValueError("Expected finite grid weights")

    def inputs(self, state):
        a = self.arena
        if state["grid"].get("rules") != a["rules"]:
            raise ValueError("Train and play under the same grid rules")
        names = a["names"]
        units = torch.zeros((1, 2, a["slots"], 4), dtype=torch.int32)
        for i, key in enumerate(("own_troops", "enemy_troops")):
            for j, row in enumerate(state[key]):
                units[0, i, j] = torch.tensor([
                    names.index(row["card"]), row["hp"], round(row["x"] * a["units"]),
                    round(row["y"] * a["units"]),
                ])
        towers = [[state["towers"][side][k] for k in ("king", "left", "right")]
                  for side in ("own", "enemy")]
        return dict(hand=torch.tensor([[names.index(name) for name in state["hand"]]]),
                    energy=torch.tensor([round(state["elixir"] * a["energy"])]),
                    towers=torch.tensor([towers]), units=units,
                    action_mask=torch.tensor([state["legal_cells"]]))

    def act(self, state):
        width = self.arena["width"]
        action = self.model.choose(self.inputs(state), self.generator)
        if action == 0:
            return wait()
        slot, cell = divmod(action - 1, len(self.model.cells))
        return deploy(slot, cell % width, cell // width)
