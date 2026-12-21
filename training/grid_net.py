"""Editable PyTorch example. Every card scores every tile, including spells."""

import torch
from torch import nn

from engine import grid


class GridNet(nn.Module):
    memory_size = 4

    def __init__(self, *, steps=0, reserve=4.0, depth=0.06, lane=0.02):
        super().__init__()
        self.steps = steps
        self.card = nn.Parameter(
            torch.tensor(
                [0.0, -0.13, 0.0, 0.0003, 0.05, 0.04, 0.002, 0.12, 0.0, 0.2, 0.05, 0.03]
            )
        )
        self.position = nn.Parameter(
            torch.tensor(
                [-0.4, 0.5, 0.0, 0.0, 0.1, 0.1, -0.002, 0.002, 0.0, 0.0, lane, depth]
            )
        )
        self.reserve = nn.Parameter(torch.tensor(float(reserve)))
        self.history = nn.Parameter(torch.tensor([0.08, 0.06, 0.0, 0.0]))
        # Evidence for the exact action, other tiles of that card, and other
        # cards at that tile. The effect fades as corruption increases.
        self.evidence = nn.Parameter(torch.tensor([[0.1, 0.1], [0.2, 0.1], [0.1, 0.1]]))
        self.register_buffer("sides", torch.where(torch.arange(20) < 10, -1.0, 1.0))

    def scores(self, board, entities, hand, globals, legal, memory):
        # Four persistent values track lane pressure, energy, and the previous order.
        enemies = board[..., 1, :, :]
        left = enemies[..., :10].sum((-2, -1))
        right = enemies[..., 10:].sum((-2, -1))
        fresh = torch.stack((left, right, globals[..., 2], globals[..., 8]), -1)
        updated = 0.8 * memory + 0.2 * fresh
        preference = (updated[..., 1] - updated[..., 0]) * self.history[0]
        tile = (board.transpose(-3, -1) @ self.position).transpose(-2, -1)
        tile = tile + preference[..., None, None] * self.sides
        energy = globals[..., 2] - self.reserve + self.history[1] * updated[..., 2]
        cards = (hand @ self.card) + energy[..., None]
        field = cards[..., :, None, None] + tile[..., None, :, :]
        wait = energy[..., None] * 0.0
        return torch.cat((wait, field.flatten(-3)), -1), updated

    def denoise(self, logits, noisy, fraction):
        field = noisy[..., 1:].reshape(-1, 4, grid.CELLS)
        # Start from a noisy action during training and a distribution in a match.
        # A rank change can come from a different action sharing a slot or tile.
        gain = self.evidence[:, 0] + fraction * self.evidence[:, 1]
        gain = gain.reshape(-1, 3, 1)
        slot = field.sum(-1, keepdim=True) * gain[:, 1:2, :]
        tile = field.sum(-2, keepdim=True) * gain[:, 2:3, :]
        shared = (slot + tile).flatten(1)
        if noisy.ndim == 1:
            shared = shared.squeeze(0)
        bonus = torch.cat((noisy[..., :1] * 0, shared), -1)
        exact = gain[:, 0, :] if noisy.ndim == 2 else gain[0, 0]
        return logits + (1 - fraction) * (bonus + noisy * exact)

    def forward(self, board, entities, hand, globals, legal, memory):
        logits, updated = self.scores(board, entities, hand, globals, legal, memory)
        scores = logits
        # At full noise the evidence is zero, so the board supplies round one.
        for i in range(1, self.steps):
            noisy = torch.softmax(torch.where(legal, scores, -1e6), -1)
            scores = self.denoise(logits, noisy, (self.steps - i) / self.steps)
        return scores, updated


class SpatialPolicy(GridNet):
    """Learn which kinds of tiles suit each card while retaining the beginner prior."""

    def __init__(self, *, steps=0):
        super().__init__(steps=steps)
        from .grid_observation import BOARD, HAND, _STATS

        # Scale by roster maxima so that hit points do not dominate binary features.
        stats = torch.as_tensor(_STATS, dtype=torch.float32).amax(0).clamp_min(1)
        tile_scale = torch.ones(len(BOARD))
        for i, key in enumerate(BOARD):
            if key.endswith("_hp"):
                tile_scale[i] = stats[HAND.index("hp")]
        tile_scale[BOARD.index("x")] = grid.WIDTH
        tile_scale[BOARD.index("y")] = grid.HEIGHT
        self.register_buffer("card_scale", stats)
        self.register_buffer("tile_scale", tile_scale[:, None, None])
        # The residual starts at zero. Before training it matches GridNet exactly.
        self.query = nn.Parameter(torch.zeros(len(HAND), 8))
        self.key = nn.Parameter(torch.empty(len(BOARD), 8))
        nn.init.xavier_uniform_(self.key)

    def scores(self, board, entities, hand, globals, legal, memory):
        prior, updated = super().scores(board, entities, hand, globals, legal, memory)
        cards = (hand / self.card_scale) @ self.query
        tiles = (board / self.tile_scale).flatten(-2)
        features = torch.tanh(self.key.T @ tiles)
        interaction = (cards @ features).flatten(-2)
        return torch.cat((prior[..., :1], prior[..., 1:] + interaction), -1), updated
