"""Run uv run distill.py inside the starter. Replace Teacher to try your own model."""

import argparse
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from arena import DATA
from engine.compute import MAX_COST
from training.diffusion import export_diffusion
from training.entry import compact
from training.policy import FEATURES, HIDDEN, export, save_policy


class Teacher(nn.Module):
    """Score each candidate using its features and the other legal choices."""

    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(2 * len(FEATURES), 32), nn.Tanh(), nn.Linear(32, 1)
        )

    def forward(self, features, legal):
        # [decisions, candidates, features] -> [decisions, candidates]
        count = legal.sum(1, keepdim=True).unsqueeze(-1)
        context = (features * legal.unsqueeze(-1)).sum(1, keepdim=True) / count
        inputs = torch.cat((features, context.expand_as(features)), dim=-1)
        return self.net(inputs).squeeze(-1)


def split_examples():
    """Keep both sides of each opening seed together. Exclude forced waits."""
    with np.load(DATA / "demo.npz", allow_pickle=False) as demo:
        if demo["names"].tolist() != list(FEATURES):
            raise ValueError("The demonstration features differ from the installed SDK")
        seeds = np.unique(demo["seed"])
        held_out = np.isin(demo["seed"], seeds[-max(1, len(seeds) // 4):])
        keep = demo["valid"] & demo["legal"][..., 1:].any(-1)

        def subset(games):
            select = keep & games[:, None]
            if not select.any():
                raise ValueError("Need decisions in both training and held-out games")
            x = torch.tensor(demo["features"][select], dtype=torch.float32)
            legal = torch.tensor(demo["legal"][select], dtype=torch.bool)
            actions = torch.tensor(demo["action"][select], dtype=torch.long)
            return x, legal, actions

        return subset(~held_out), subset(held_out)


def masked(scores, legal):
    if scores.shape != legal.shape or not scores.is_floating_point():
        raise ValueError("Return one floating-point score per candidate, including wait")
    if not torch.isfinite(scores[legal]).all():
        raise ValueError("Each legal move needs a finite score")
    # A finite mask avoids multiplying zero by -infinity in soft-label cross-entropy.
    return scores.masked_fill(~legal, torch.finfo(scores.dtype).min)


def fit_teacher(train, epochs=30):
    x, legal, actions = train
    if epochs < 1:
        raise ValueError("Use at least one training epoch")
    teacher = Teacher()
    optimizer = torch.optim.Adam(teacher.parameters(), lr=0.025)
    for _ in range(epochs):
        loss = F.cross_entropy(masked(teacher(x, legal), legal), actions)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    return teacher


class Denoiser(nn.Module):
    """The exact Arena denoising layer layout, trainable directly in PyTorch."""

    def __init__(self):
        super().__init__()
        self.hidden = nn.Linear(len(FEATURES) + 3, HIDDEN)
        self.out = nn.Linear(HIDDEN, 1, bias=False)

    def forward(self, x, same, time):
        hints = torch.stack((same, time.expand_as(same), same * time), dim=-1)
        hidden = torch.tanh(self.hidden(torch.cat((x, hints), dim=-1)))
        return self.out(hidden).squeeze(-1)

    @torch.no_grad()
    def policy(self, steps):
        # Arena appends a constant 1 after the three hints, so bias is a row.
        matrix = torch.cat((self.hidden.weight.T, self.hidden.bias[None], self.out.weight))
        return export_diffusion(matrix.cpu().numpy(), steps)


def corrupt(targets, legal, time):
    """Sample a noisy move, then compute the clean distribution given that move."""
    uniform = legal.float() / legal.sum(-1, keepdim=True)
    mixture = (1 - time) * targets + time * uniform
    noisy = torch.multinomial(mixture, 1)
    same = torch.zeros_like(targets).scatter_(1, noisy, 1)
    # With probability time the move was replaced uniformly. Otherwise it survived.
    posterior = targets * ((1 - time) * same + time * uniform)
    return same, posterior / posterior.sum(-1, keepdim=True)


def distill(teacher, train, test, *, steps=1, epochs=100):
    """Use all teacher probabilities. Only the smaller student enters the arena."""
    if epochs < 1 or type(steps) is not int or not 1 <= steps <= MAX_COST:
        raise ValueError(f"Use positive epochs and 1 to {MAX_COST} decision intervals")
    x, legal, _ = train
    teacher.eval()
    with torch.no_grad():
        targets = masked(teacher(x, legal), legal).float().softmax(-1)
    if steps == 1:
        model = nn.Linear(len(FEATURES), 1, bias=False)
        nn.init.zeros_(model.weight)
    else:
        model = Denoiser()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.1 if steps == 1 else 0.025)
    for _ in range(epochs):
        if steps == 1:
            scores, labels = model(x).squeeze(-1), targets
        else:
            time = torch.randint(1, steps + 1, (len(x), 1)) / steps
            same, labels = corrupt(targets, legal, time)
            scores = model(x, same, time)
        loss = F.cross_entropy(masked(scores, legal), labels)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

    with torch.no_grad():
        x, legal, actions = test
        original = masked(teacher(x, legal), legal).argmax(-1)
        if steps == 1:
            scores = model(x).squeeze(-1)
            policy = export(model.weight[0].detach().numpy(), temperature=0)
        else:
            print("Measuring the first fully noisy prediction. Evaluate games for final actions.")
            time = torch.ones(len(x), 1)
            same, _ = corrupt(legal.float() / legal.sum(-1, keepdim=True), legal, time)
            scores = model(x, same, time)
            policy = model.policy(steps)
        student = masked(scores, legal).argmax(-1)
        for label, a, b in [
            ("Student vs teacher", student, original),
            ("Teacher vs demonstrations", original, actions),
            ("Student vs demonstrations", student, actions),
        ]:
            print(f"{label} on held-out decisions: {int((a == b).sum())}/{len(b)}")
    return policy


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--steps", type=int, choices=range(1, MAX_COST + 1), default=1,
                     help="1 for linear, 2 or more for diffusion. Each step costs a decision interval.")
    cli.add_argument("--seed", type=int, default=73)
    args = cli.parse_args()
    torch.manual_seed(args.seed)
    torch.set_num_threads(1)
    train, test = split_examples()
    teacher = fit_teacher(train)
    policy = distill(teacher, train, test, steps=args.steps)
    out = Path(f"logs/distilled-{args.steps}.onnx")
    out.parent.mkdir(exist_ok=True)
    save_policy(out, policy)
    print("Ready to submit", out, len(compact(out)), "bytes")
    print(f"Play both seats with uv run evaluate.py --player {out} --against adaptive --pairs 1")
