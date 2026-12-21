"""Run uv run model.py, then change how long your player remembers each lane."""

import torch

from arena import export_onnx
from training.grid_net import GridNet


class LaneTracker(GridNet):
    """Keep two extra values for the largest recent enemy push on each side."""

    memory_size = 6

    def forward(self, board, entities, hand, globals, legal, memory):
        scores, history = super().forward(
            board, entities, hand, globals, legal, memory[:4]
        )
        enemies = board[1]
        count = torch.stack((enemies[:, :10].sum(), enemies[:, 10:].sum()))
        pressure = torch.relu(count - memory[4:] * 0.85) + memory[4:] * 0.85
        # A right-side push makes slots in the right half of the field more attractive.
        tilt = (pressure[1] - pressure[0]) * 0.35
        field = scores[1:].reshape(4, 32, 20) + self.sides * tilt
        # Consider a defensive adjustment only when there is a recent threat.
        # In the Arena judge this scalar gate skips the unused scoring path.
        defensive = torch.cat((scores[:1], field.flatten()))
        choose_defense = pressure.sum() > 0.5
        logits = torch.where(choose_defense, defensive, scores)
        return logits, torch.cat((history, pressure))


if __name__ == "__main__":
    print(export_onnx(LaneTracker(), "logs/tracker.onnx"))
