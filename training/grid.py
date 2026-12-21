"""Collect full-cell demonstrations, play a Gymnasium duel or fit a CPU PyTorch player."""

import argparse
from io import BytesIO
import json
from pathlib import Path
from shutil import copyfile
from typing import NamedTuple

import gymnasium as gym
import jax
import jax.numpy as jnp
import numpy as np

from engine import ARENA, HEART, NAMES, ROSTER, SLOTS, SPIRE, grid, load_params, reset
from engine.grid import FORMAT, RULES
from engine.model import ENERGY_SCALE, FINE_UNITS
from examples.python.adaptive.agent import Player as Adaptive
from examples.python.bridge.agent import Player as Bridge
from examples.python.random.agent import Player as RandomPlayer
from orchestrator.timed_match import observation, research_seed
from orchestrator.latency import schedule

from .rollout import reward
from .decision import boundary, POLL
from .grid_observation import Tracking, tracking

PLAYERS = {"adaptive": Adaptive, "bridge": Bridge, "random": RandomPlayer}
REFERENCES = ("student", "selfplay")
WEIGHTS = ("clone", "diffusion", "refined", "ppo", "evolution")
ROOT = Path(__file__).resolve().parents[1]
EXAMPLES = ROOT / "examples" / "grid"
BASELINES = {
    **{name: ROOT / "examples" / "python" / name for name in PLAYERS},
    **{name: EXAMPLES / name for name in WEIGHTS},
    **{name: ROOT / "reference" / name for name in REFERENCES},
}


def load_player(source, seed):
    """Load known SDK implementations only. Local checkpoint folders are data."""
    if source in PLAYERS:
        player = PLAYERS[source]()
        player.reset(seed)
        return player
    folder = BASELINES.get(source, Path(source))
    if not all((folder / f).is_file() for f in ("arena.json", "policy.json")):
        raise ValueError("Choose a named grid baseline or a checkpoint folder with arena.json and policy.json")
    import torch
    from .grid_player import Player

    torch.set_num_threads(1)
    player = Player()
    player.load(folder)
    if player.arena["rules"] != RULES:
        raise ValueError("Checkpoint and arena use different grid rules")
    player.seed(seed)
    return player


class View(NamedTuple):
    tick: jax.Array
    energy: jax.Array
    hand: jax.Array
    next_card: jax.Array
    towers: jax.Array
    units: jax.Array
    action_mask: jax.Array


class Sample(NamedTuple):
    view: View
    action: jax.Array
    accepted: jax.Array
    reward: jax.Array
    elapsed_ticks: jax.Array
    done: jax.Array
    tracking: Tracking


def view(state, seat, params):
    """Visible integers only. Rows are own then enemy. No opponent hand or energy."""
    sides = jnp.array([seat, 1 - seat])
    hp = state.hp[sides, 3:]
    y = state.y[sides, 3:]
    y = jnp.where(seat == 0, y, grid.HEIGHT * FINE_UNITS - y)
    units = jnp.stack((state.card[sides, 3:], hp, state.x[sides, 3:], y), axis=-1)
    # A retired entity must leave no positional or identity data behind.
    units = jnp.where((hp > 0)[..., None], units, 0)
    return View(state.tick, state.elixir[seat], state.deck[seat, :4], state.deck[seat, 4],
                state.hp[sides, :3], units, grid.mask(state, seat, params))


def record(state, after, seat, params, action):
    """Join the decision-time observation to its subsequent receipt and reward."""
    return Sample(view(state, seat, params), jnp.int32(action), after.accepted[seat],
                  reward(state, after, seat, params), after.tick - state.tick, after.done,
                  tracking(state, seat))


def dataset(samples, *, seed, seat, winner, source="human"):
    """One match, no padding or object arrays. Save only the recording player's view."""
    if not samples or not samples[-1].done:
        raise ValueError("Finish the match before exporting it")
    if source not in ("human", "synthetic") or seat not in (0, 1) or winner not in (-1, 0, 1):
        raise ValueError("Expected a source, seat and final match winner")
    rows = jax.tree.map(lambda *values: np.stack(values), *samples)
    fields = rows._asdict()
    fields.update(fields.pop("view")._asdict())
    fields.update(fields.pop("tracking")._asdict())
    out = BytesIO()
    np.savez_compressed(
        out, **fields, format=FORMAT, rules=RULES, source=source, seed=np.uint32(seed), seat=seat,
        result=0 if winner == -1 else 1 if winner == seat else -1, cards=NAMES,
        units_per_tile=FINE_UNITS, units_per_energy=ENERGY_SCALE,
    )
    return out.getvalue()


def _read_tracking(data, length):
    """The original two synthetic starter games predate combat metadata."""
    keys = set(Tracking._fields)
    shape = (length, 2, SLOTS)
    if keys.isdisjoint(data.files) and data.get("source") == "synthetic":
        return Tracking(*(np.full(shape, -1 if name == "target_row" else 0, np.int32)
                          for name in Tracking._fields))
    if not keys.issubset(data.files):
        raise ValueError("Incomplete recording. Include all four combat tracking arrays")
    combat = Tracking(*(data[field] for field in Tracking._fields))
    if any(col.shape != shape or col.dtype != np.int32 for col in combat):
        raise ValueError("Expected an integer tracking row for every seat and slot")
    target = combat.target_row
    enemy = np.array([1, 0])[None, :, None]
    if (np.any((target != -1) & (target // SLOTS != enemy))
            or np.any(combat.spawn_id < 0) or np.any(combat.cooldown_substeps < 0)
            or np.any(combat.deploy_ticks < 0)):
        raise ValueError("Invalid target row, spawn ID or timer in recording")
    return combat


def demonstrations(paths):
    """Read complete games. Validate targets before using them as indices."""
    chunks = []
    for path in paths:
        with np.load(path, allow_pickle=False) as data:
            if data.get("format") != FORMAT or data.get("rules") != RULES:
                raise ValueError(f"{path}: incompatible grid recordings. Regenerate with "
                                 "'python -m training.grid demo --out logs/demo.npz'.")
            actions = data["action"]
            if actions.ndim != 1 or not actions.size:
                raise ValueError(f"{path}: invalid grid observations or action labels")
            rows = Sample(View(*(data[field] for field in View._fields)), actions,
                          data["accepted"], data["reward"], data["elapsed_ticks"], data["done"],
                          _read_tracking(data, len(actions)))
            if (actions.dtype.kind not in "iu"
                    or np.any((actions < 0) | (actions >= grid.ACTIONS))
                    or any(column.shape != (len(actions), *shape)
                           for column, shape in zip(rows.view, SHAPES.values(), strict=True))
                    or any(field.shape != actions.shape for field in rows[2:-1])
                    or rows.view.action_mask.dtype != bool
                    or not rows.view.action_mask[:, 0].all()
                    or not rows.view.action_mask[np.arange(len(actions)), actions].all()
                    or not rows.done[-1] or rows.done[:-1].any()
                    or np.any((rows.view.hand < 0) | (rows.view.hand >= HEART))):
                raise ValueError(f"{path}: invalid grid observations or action labels")
            chunks.append(rows)
    if not chunks:
        raise ValueError("Choose at least one recording")
    return jax.tree.map(lambda *values: np.concatenate(values), *chunks)


SHAPES = dict(tick=(), energy=(), hand=(4,), next_card=(), towers=(2, 3),
              units=(2, ARENA["troop_slots"], 4), action_mask=(grid.ACTIONS,))

_reset = jax.jit(reset)
_view = jax.jit(view)


@jax.jit
def _turn(state, ids, seat, params, thinking):
    busy = jnp.zeros(2, jnp.int32).at[seat].set(thinking)
    return boundary(state, grid.order(ids, seat), busy, params)


_record = jax.jit(record)


def reference(player, state, seat, params):
    """Run one of the shipped SDK agents on its own local view."""
    action = player.act(observation(state, seat, params, None))
    if action["action"] == "wait":
        return 0
    return int(grid.index(action["slot"], action["x"], action["y"]))


class GridDuel(gym.Env):
    """One policy against a named bot or callable taking the same masked observation."""

    def __init__(self, opponent="bridge", seat=0):
        if seat not in (0, 1) or not (callable(opponent) or isinstance(opponent, (str, Path))):
            raise ValueError("Choose seat 0 or 1 and a reference bot, checkpoint or policy callable")
        self.seat = seat
        self.source = opponent
        self.opponent = opponent
        self.params = load_params(combat="grid")
        self.action_space = gym.spaces.Discrete(grid.ACTIONS)
        self.observation_space = gym.spaces.Dict({
            k: (gym.spaces.MultiBinary(grid.ACTIONS) if k == "action_mask"
                else gym.spaces.Box(0, np.iinfo(np.int32).max, shape=shape, dtype=np.int32))
            for k, shape in SHAPES.items()
        })
        self.state = None

    def _observe(self, seat):
        obs = jax.device_get(_view(self.state, seat, self.params))._asdict()
        obs["action_mask"] = obs["action_mask"].astype(np.int8)
        return obs

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self.match_seed = int(self.np_random.integers(2**32)) if seed is None else seed
        if not 0 <= self.match_seed < 2**32:
            raise ValueError("Use an unsigned 32-bit seed")
        if not callable(self.source):
            self.opponent = load_player(self.source, research_seed(self.match_seed, 1 - self.seat))
        self.state = _reset(jax.random.key(np.uint32(self.match_seed)), self.params)
        self.last = None
        return self._observe(self.seat), {}

    def step(self, action, *, inference_ns=0):
        """Train through a chosen reaction delay. The rival still sees each bucket."""
        if self.state is None or self.state.done:
            raise RuntimeError("Call reset() before the next game")
        if not self.action_space.contains(action):
            raise ValueError("Expected a full-grid action ID")
        other = 1 - self.seat
        before = self.state
        due = schedule(int(before.tick), inference_ns).next_prompt
        while not self.state.done:
            reply = (self.opponent(self._observe(other)) if callable(self.opponent)
                     else reference(self.opponent, self.state, other, self.params))
            if not self.action_space.contains(reply):
                raise ValueError("Expected one full-grid action ID per seat")
            thinking = int(self.state.tick) + POLL < due
            actions = [0, 0]
            actions[self.seat] = 0 if thinking else action
            actions[other] = reply
            self.state = _turn(self.state, np.asarray(actions, np.int32), self.seat,
                               self.params, np.int32(thinking))
            if not thinking:
                break
        self.last = _record(before, self.state, self.seat, self.params, np.int32(action))
        info = dict(accepted=bool(self.last.accepted), winner=int(self.state.winner),
                    elapsed_ticks=int(self.last.elapsed_ticks))
        return self._observe(self.seat), float(self.last.reward), bool(self.state.done), False, info


def synthetic(seed, seat, teacher, opponent):
    env = GridDuel(opponent, seat)
    env.reset(seed=seed)
    player = load_player(teacher, research_seed(seed, seat))
    samples = []
    while not env.state.done:
        action = reference(player, env.state, seat, env.params)
        env.step(action)
        samples.append(jax.device_get(env.last))
    return dataset(samples, seed=seed, seat=seat, winner=int(env.state.winner), source="synthetic")


def config():
    return dict(width=grid.WIDTH, height=grid.HEIGHT, units=FINE_UNITS,
                energy=ENERGY_SCALE, cap=ARENA["max_energy"], bridge=ARENA["bridge_x"],
                spire_y=ARENA["spire_y"], spire_hp=ROSTER[SPIRE]["hp"],
                names=NAMES[:HEART], slots=ARENA["troop_slots"], rules=RULES)


def mirror_lanes(rows: Sample) -> Sample:
    """Reflect supervised examples across the river crossings, preserving seat and hand."""
    view = rows.view
    units = view.units.copy()
    alive = units[..., 1] > 0
    units[..., 2][alive] = grid.WIDTH * FINE_UNITS - units[..., 2][alive]
    mask = view.action_mask.copy()
    cells = view.action_mask[:, 1:].reshape(len(mask), 4, grid.HEIGHT, grid.WIDTH)
    mask[:, 1:] = cells[..., ::-1].reshape(len(mask), -1)
    mirrored = view._replace(towers=view.towers[..., [0, 2, 1]], units=units, action_mask=mask)
    actions = rows.action.astype(np.int64)
    deploy = actions > 0
    actions[deploy] += grid.WIDTH - 1 - 2 * ((actions[deploy] - 1) % grid.WIDTH)
    # Spire identities and references use the local slot order. Troop slots stay fixed.
    order = np.arange(SLOTS)
    order[1:3] = (2, 1)
    combat = Tracking(*(field[..., order] for field in rows.tracking))
    target = combat.target_row
    spawn = combat.spawn_id.copy()
    spawn[..., 1] -= spawn[..., 1] != 0
    spawn[..., 2] += spawn[..., 2] != 0
    combat = combat._replace(spawn_id=spawn, target_row=target + (target % SLOTS == 1) - (target % SLOTS == 2))
    return rows._replace(view=mirrored, action=actions.astype(rows.action.dtype), tracking=combat)


def clone(paths, epochs, out, *, steps=None, seed=33, mirror=False):
    """Import PyTorch only in the optional training path."""
    import torch
    from .grid_player import Model

    if epochs < 1:
        raise ValueError("Choose at least one epoch")
    data = demonstrations(paths)
    if mirror:
        data = jax.tree.map(lambda a, b: np.concatenate((a, b)), data, mirror_lanes(data))
    # A forced wait teaches nothing. Exclude failed proposals from imitation too.
    keep = data.view.action_mask[:, 1:].any(1) & ((data.action == 0) | data.accepted)
    if not np.any(keep & (data.action > 0)):
        raise ValueError("Record a match containing a successful deployment")
    torch.set_num_threads(1)
    inputs = {name: torch.from_numpy(value[keep]) for name, value in data.view._asdict().items()}
    actions = torch.from_numpy(data.action[keep].astype(np.int64))
    arena = config()
    if steps is not None:
        if type(steps) is not int or steps < 1:
            raise ValueError("Choose at least one diffusion step")
        arena["steps"] = steps
    model = Model(arena)
    if not 0 <= seed < 2**32:
        raise ValueError("Use an unsigned 32-bit seed")
    generator = torch.Generator().manual_seed(seed)
    initial, final = model.fit(inputs, actions, epochs, generator)
    print(f"Unconditioned loss {initial:.4f} → {final:.4f} for {len(actions)} choices")
    return export(model, out)


def export(model, out):
    payload = {key: value.tolist() for key, value in model.state_dict().items()}
    weights = json.dumps(payload, allow_nan=False, separators=(",", ":"))
    out.mkdir(parents=True, exist_ok=False)
    copyfile(Path(__file__).with_name("grid_player.py"), out / "agent.py")
    (out / "arena.json").write_text(json.dumps(model.arena))
    (out / "policy.json").write_text(weights)
    return model


def refine(folder, opponent, seed, games, out):
    """On-policy REINFORCE with undiscounted returns for every reverse trajectory."""
    import torch
    from .grid_player import Player

    if games < 1 or not 0 <= seed <= 2**32 - games:
        raise ValueError("Choose a positive game count and valid unsigned 32-bit seeds")
    torch.set_num_threads(1)
    player = Player()
    player.load(folder)
    model = player.model
    if not model.steps or model.arena["rules"] != RULES:
        raise ValueError("Choose a diffusion player trained with these grid rules")
    params = tuple(model.parameters())
    optimizer = torch.optim.Adam(params, lr=0.01)
    for game in range(games):
        seat = game % 2
        env = GridDuel(opponent, seat)
        obs, _ = env.reset(seed=seed + game)
        player.seed(research_seed(seed + game, seat))
        history = []
        while True:
            batch = {k: torch.tensor(np.asarray(v)[None]) for k, v in obs.items()}
            action, logp = model.denoise(batch, player.generator)
            # Store only the score gradient. A five-minute match need not retain
            # an entire autograd graph per frame. No parameters change mid-match.
            score = None if logp is None else torch.autograd.grad(logp, params, allow_unused=True)
            obs, gain, done, _, _ = env.step(action)
            history.append((score, gain))
            if done:
                break
        optimizer.zero_grad()
        remaining = 0.0
        for score, gain in reversed(history):
            remaining += gain
            if score is not None:
                for param, derivative in zip(params, score, strict=True):
                    if derivative is not None:
                        if param.grad is None:
                            param.grad = torch.zeros_like(param)
                        param.grad.add_(derivative, alpha=-remaining / len(history))
        norm = torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True)
        optimizer.step()
        print(f"Game {game+1}/{games}, seat {seat}, return {remaining:.4f}, "
              f"{len(history)} prompts, gradient norm {norm.item():.5f}")
    return export(model, out)


def evaluate(folder, opponent, seed, pairs):
    """Replay the JSON weights using the bundled SDK code, without importing entrants."""
    if pairs < 1 or not 0 <= seed <= 2**32 - pairs:
        raise ValueError("Choose at least one pair and valid unsigned seeds")
    results = dict(wins=0, draws=0, losses=0, deployments=0, rejected=0, prompts=0)
    for seat in (0, 1):
        duel = GridDuel(opponent, seat)
        for current in range(seed, seed + pairs):
            duel.reset(seed=current)
            player = load_player(folder, research_seed(current, seat))
            while not duel.state.done:
                action = reference(player, duel.state, seat, duel.params)
                _, _, _, _, info = duel.step(action)
                results["prompts"] += 1
                if action:
                    results["deployments" if info["accepted"] else "rejected"] += 1
            winner = int(duel.state.winner)
            results["draws" if winner < 0 else "wins" if winner == seat else "losses"] += 1
    return results


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    commands = cli.add_subparsers(required=True, dest="command")
    demo = commands.add_parser("demo", help="Record a synthetic match")
    demo.add_argument("--seed", type=int, default=33)
    demo.add_argument("--seat", type=int, choices=(0, 1), default=0)
    demo.add_argument("--teacher", default="adaptive", help="Name or checkpoint directory")
    demo.add_argument("--against", default="bridge", help="Name or checkpoint directory")
    demo.add_argument("--out", type=Path, required=True)
    for name in ("clone", "diffusion"):
        fit = commands.add_parser(name, help=f"Fit a PyTorch {name} player from recordings")
        fit.add_argument("files", nargs="+", type=Path)
        fit.add_argument("--mirror", action="store_true", help="Also train on lane reflections")
        fit.add_argument("--epochs", type=int, default=50)
        fit.add_argument("--out", type=Path, required=True)
        if name == "diffusion":
            fit.add_argument("--steps", type=int, default=4)
            fit.add_argument("--seed", type=int, default=33)
    tune = commands.add_parser("refine", help="Fine-tune the denoiser in live simulator episodes")
    tune.add_argument("folder", type=Path)
    tune.add_argument("--seed", type=int, default=41)
    tune.add_argument("--games", type=int, default=2)
    tune.add_argument("--against", default="bridge")
    tune.add_argument("--out", type=Path, required=True)
    for method, default in (("ppo", "self"), ("evolve", "bridge")):
        fit = commands.add_parser(method, help="Train PPO with self-play" if method == "ppo"
                                  else "Select policies by paired match results")
        fit.add_argument("--against", default=default, help="Opponent name or checkpoint folder")
        fit.add_argument("--seed", type=int, default=73)
        fit.add_argument("--start", help="Name or folder of a non-diffusion model")
        fit.add_argument("--out", type=Path, required=True)
        if method == "ppo":
            fit.add_argument("--games", type=int, default=2)
        else:
            fit.add_argument("--generations", type=int, default=2)
            fit.add_argument("--population", type=int, default=4)
    play = commands.add_parser("selfplay", help="Collect synthetic NPZ games against a second copy")
    play.add_argument("player")
    play.add_argument("--seed", type=int, default=101)
    play.add_argument("--games", type=int, default=2)
    play.add_argument("--out", type=Path, required=True)
    score = commands.add_parser("eval", help="Play both seats with names or checkpoint folders")
    score.add_argument("folder")
    score.add_argument("--seed", type=int, default=5000)
    score.add_argument("--pairs", type=int, default=1)
    score.add_argument("--against", default="adaptive")
    args = cli.parse_args()
    try:
        if args.command == "demo":
            raw = synthetic(args.seed, args.seat, args.teacher, args.against)
            args.out.parent.mkdir(parents=True, exist_ok=True)
            args.out.write_bytes(raw)
            print(f"Saved {len(raw)} bytes in {args.out}")
        elif args.command == "selfplay":
            if args.games < 1 or not 0 <= args.seed <= 2**32 - args.games:
                raise ValueError("Choose a positive game count and unsigned seeds")
            args.out.mkdir(parents=True, exist_ok=False)
            for i in range(args.games):
                raw = synthetic(args.seed + i, i % 2, args.player, args.player)
                path = args.out / f"seed-{args.seed+i}-seat-{i%2}.npz"
                path.write_bytes(raw)
                print(f"Saved {path}")
        elif args.command == "ppo":
            from .grid_ppo import train
            train(games=args.games, seed=args.seed, out=args.out, against=args.against, start=args.start)
        elif args.command == "evolve":
            from .grid_evolution import train
            train(generations=args.generations, population=args.population, seed=args.seed,
                  out=args.out, against=args.against, start=args.start)
        elif args.command == "eval":
            print(json.dumps(evaluate(args.folder, args.against, args.seed, args.pairs)))
        elif args.command == "refine":
            refine(args.folder, args.against, args.seed, args.games, args.out)
        elif args.command == "diffusion":
            clone(args.files, args.epochs, args.out, steps=args.steps, seed=args.seed, mirror=args.mirror)
        else:
            clone(args.files, args.epochs, args.out, mirror=args.mirror)
    except (ValueError, OSError, ImportError) as error:
        cli.error(str(error))


if __name__ == "__main__":
    main()
