"""Accelerated and wall-clock matches for trusted Python players."""

import argparse
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import ExitStack
from dataclasses import asdict
from hashlib import sha256
import json
from pathlib import Path
import secrets
import time

import jax
import numpy as np

from engine import ARENA, NAMES, ROSTER, load_params, observe, reset
from engine import grid
from engine.compute import WAIT
from engine.model import COMBAT_MODES
from engine.timed import start, advance
from .container_agent import ContainerAgent, ContainerAgentError
from .formats import compact_snapshot
from .latency import SECOND_NS, latency_summary, schedule
from .match_log import host_snapshot
from .settings import SETTINGS
from .state_projection import encode_observation


_step = jax.jit(advance)
_reset = jax.jit(reset)
POLL = SETTINGS.poll_every_n_ticks
_UNANSWERED = object()
GRID = dict(max_x=ARENA["width"], max_y=(ARENA["height"] - ARENA["river_width"]) // 2,
            bridge_x=ARENA["bridge_x"], height=ARENA["height"], spire_y=ARENA["spire_y"])


CELL_GRID = dict(GRID, width=grid.WIDTH, max_x=grid.WIDTH - 1, max_y=grid.HEIGHT - 1,
                 home_y=grid.HOME - 1, version=grid.VERSION, rules=grid.RULES, building_setback=ARENA["building_setback"])


@jax.jit
def _project(board, seat, params):
    """Bring the masked view and its full-cell legality to the host together."""
    cells = grid.mask(board, seat, params) if params.grid is not None else None
    return observe(board, seat, params), cells


def observation(board, seat, params, receipt):
    """Both seats see their own side at y=0. X is unchanged across the river."""
    obs, legal = jax.device_get(_project(board, seat, params))
    view = dict(request_id=int(obs.tick) // POLL, **encode_observation(obs))
    # Public stats stay the same regardless of the decks chosen or draw order.
    view.update(cards={row["name"]: row.copy() for row in ROSTER if row["cost"]},
                max_energy=ARENA["max_energy"], grid=GRID.copy(),
                ticks_per_second=SETTINGS.ticks_per_second,
                prompt_ticks=POLL, remaining_ticks=SETTINGS.max_ticks - view["tick"],
                previous=receipt)
    if legal is not None:
        view.update(grid=CELL_GRID.copy(), legal_cells=legal.tolist(),
                    legal=legal[1:].reshape(4, grid.CELLS).any(axis=1).tolist())
    if seat:
        for unit in view["own_troops"] + view["enemy_troops"]:
            unit["y"] = GRID["height"] - unit["y"]
    return view


def order(action, seat, cells=False):
    bounds = CELL_GRID if cells else GRID
    if action == {"action": "wait"}:
        return WAIT
    if not isinstance(action, dict) or set(action) != {"action", "slot", "x", "y"}:
        raise ValueError("Expected wait() or deploy(slot, x, y)")
    slot, x, y = action["slot"], action["x"], action["y"]
    if (action["action"] != "deploy" or any(type(v) is not int for v in (slot, x, y))
            or not 0 <= slot < 4 or not 0 <= x <= bounds["max_x"] or not 0 <= y <= bounds["max_y"]):
        raise ValueError("Invalid card slot or grid cell")
    return slot, x, GRID["height"] - y if seat and not cells else y


class SeatFailure(ValueError):
    def __init__(self, seat, code):
        self.seat = seat
        self.code = code
        super().__init__(f"Seat {seat} failed: {code}")


def _dispatch(worker, data):
    action = worker.act(data)
    return action, worker.elapsed_ns, time.monotonic_ns()


def _frame(board):
    frame = host_snapshot(board)
    for player in frame["players"]:
        for field in ("compute_budget", "compute_busy", "compute_spent"):
            del player[field]
    return compact_snapshot(frame)


def research_seed(seed, seat):
    """Independent reproducible agent RNG streams for the local fixed clock."""
    digest = sha256(f"aaa-research:{seed}:{seat}".encode()).digest()
    return int.from_bytes(digest[:4], "big")


def play(players, seed, *, intervals=None, frames=None, live=False, combat="instant",
         fixed_latency_ms=None):
    """Buffer replies until arrival. Live seats run independently across polls.

    Accelerated simulations measure only the transport round trip. In live
    mode wall time slots include dispatch overhead and frames are emitted
    on the shared clock, even while a seat is still computing.
    """
    if len(players) != 2:
        raise ValueError("Two seats required")
    with ThreadPoolExecutor(max_workers=2) as pool:
        def prompt(seat, tick, board, params, receipt):
            view = observation(board, seat, params, receipt)
            return pool.submit(_dispatch, players[seat], view)

        return _run(prompt, seed, intervals=intervals, frames=frames, live=live, combat=combat,
                    fixed_latency_ms=fixed_latency_ms)


def _run(prompt, seed, *, intervals, frames, combat, fixed_latency_ms, live=False):
    if fixed_latency_ms is not None:
        if live or len(fixed_latency_ms) != 2 or any(
                type(ms) is not int or ms < 0 for ms in fixed_latency_ms):
            raise ValueError("Fixed latency needs two nonnegative durations and a non-live match")
    params = load_params(combat=combat)
    # Keep simulation and projection on the same device buffers. The host
    # copy is shared by scheduling, state verification and spectator output.
    timed = start(_reset(jax.random.key(seed), params))
    board = jax.device_get(timed.board)
    action_dtype = np.int32 if board.fine is not None else np.float32
    if live:
        # Keep JIT compilation off the arena clock.
        jax.block_until_ready(_step(timed, np.asarray([WAIT, WAIT], action_dtype),
                                     np.ones(2, np.int32), params))
        observation(timed.board, 0, params, None)
    if frames is not None:
        frames.append(_frame(board))
    pending = [None, None]
    inflight = {}
    unanswered = []
    receipts = [None, None]
    events = []
    digest = sha256()
    start_ns = time.monotonic_ns()

    def deadline(tick):
        return start_ns + tick * SECOND_NS // SETTINGS.ticks_per_second

    step = 0
    while not board.done and (intervals is None or step < intervals):
        tick = int(board.tick)
        for i in range(2):
            if pending[i] is None and i not in inflight:
                inflight[i] = tick, prompt(i, tick, timed.board, params, receipts[i])
        if live:
            remaining = deadline(tick + POLL) - time.monotonic_ns()
            if remaining > 0:
                time.sleep(remaining / SECOND_NS)
        for i in tuple(inflight):
            sent, future = inflight[i]
            if live and not future.done():
                continue
            del inflight[i]
            try:
                action, elapsed, received = future.result()
            except ContainerAgentError as exc:
                raise SeatFailure(i, exc.code) from exc
            if action is _UNANSWERED:
                # Replaying an outstanding call at the final broadcast frame.
                # Keep this seat busy without fabricating a latency or an order.
                unanswered.append(dict(seat=i, tick=sent))
                pending[i] = dict(arrival=SETTINGS.max_ticks + 1)
                continue
            try:
                slot, _, _ = order(action, i, params.grid is not None)
            except ValueError as exc:
                raise SeatFailure(i, "invalid_action") from exc
            if live:
                # A reply observed after its interval closed cannot alter
                # a frame already on air, even on a thread scheduling race.
                elapsed = max(elapsed, received - deadline(sent),
                              deadline(tick) - deadline(sent) + 1)
            if fixed_latency_ms is not None:
                elapsed = fixed_latency_ms[i] * (SECOND_NS // 1000)
            timing = schedule(sent, elapsed)
            row = dict(seat=i, tick=sent, elapsed_ns=elapsed, action=action,
                       card=NAMES[board.deck[i, slot]] if slot >= 0 else None,
                       arrival=timing.arrival, next_prompt=timing.next_prompt,
                       status="expired")
            events.append(row)
            pending[i] = row

        orders, offsets = [WAIT, WAIT], [1, 1]
        for i, row in enumerate(pending):
            if row is None:
                continue
            if row["arrival"] > tick + POLL:
                continue
            slot, x, y = order(row["action"], i, params.grid is not None)
            offsets[i] = row["arrival"] - tick
            if slot >= 0 and NAMES[board.deck[i, slot]] == row["card"]:
                orders[i] = slot, x, y
        timed = _step(timed, np.asarray(orders, action_dtype), np.asarray(offsets, np.int32), params)
        host = jax.device_get(timed)
        for array in jax.tree.leaves(host):
            # Feed contiguous bytes directly, including the grid impact ledger.
            digest.update(np.ascontiguousarray(array))
        board = host.board
        if frames is not None:
            frames.append(_frame(board))
        for i, row in enumerate(pending):
            if row is None or row["arrival"] > int(board.tick) or (board.done and row["arrival"] == int(board.tick)):
                continue
            status = "wait" if row["card"] is None else "applied" if board.accepted[i] else "illegal"
            row["status"] = status
            receipts[i] = dict(status=status, arrival=row["arrival"], elapsed_ns=row["elapsed_ns"])
            pending[i] = None
        step += 1
    # Live workers can finish out of order or still be thinking when play stops.
    # Store prompts in dispatch order so accelerated replay is independent of that race.
    events.sort(key=lambda row: (row["tick"], row["seat"]))
    unanswered.extend(dict(seat=i, tick=prompt[0]) for i, prompt in inflight.items())
    result = dict(format="aaa-timed-v1", seed=seed, settings=asdict(SETTINGS), events=events,
                  ticks=int(board.tick), done=bool(board.done),
                  winner=int(board.winner), state_sha256=digest.hexdigest())
    if unanswered:
        result["unanswered"] = sorted(unanswered, key=lambda row: row["seat"])
    if params.grid is not None:
        result["grid_rules"] = grid.RULES
    if combat != "instant":
        result["combat"] = combat
    if fixed_latency_ms is not None:
        result["fixed_latency_ms"] = list(fixed_latency_ms)
    return result


def replay(trace, *, frames=None):
    """Rebuild a private match trace without Docker or another model call."""
    if trace.get("format") != "aaa-timed-v1" or trace.get("settings") != asdict(SETTINGS):
        raise ValueError("Incompatible timed replay")
    if trace.get("combat") == "grid" and trace.get("grid_rules") != grid.RULES:
        raise ValueError("Restore the recorded grid rules before replay")
    replies = {(row["seat"], row["tick"]): (row["action"], row["elapsed_ns"], None)
               for row in trace["events"]}
    for row in trace.get("unanswered", []):
        replies[row["seat"], row["tick"]] = (_UNANSWERED, None, None)

    def prompt(seat, tick, board, params, receipt):
        # Reuse the same arrival scheduler and action validation without
        # reconstructing a policy view, legal mask or inference thread.
        if (seat, tick) not in replies:
            raise ValueError("Trace does not match the expected prompt")
        result = Future()
        result.set_result(replies.pop((seat, tick)))
        return result

    result = _run(prompt, trace["seed"], intervals=-(-trace["ticks"] // POLL), frames=frames,
                  combat=trace.get("combat", "instant"), fixed_latency_ms=trace.get("fixed_latency_ms"))
    if result != trace:
        raise ValueError("Timed replay diverged from the recorded decisions or board states")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("agents", nargs="*", type=Path)
    parser.add_argument("--seed", type=int, default=27)
    parser.add_argument("--combat", choices=COMBAT_MODES)
    parser.add_argument("--fixed-latency-ms", nargs=2, type=int, metavar=("BLUE", "RED"),
                        help="Research only. Fix each seat's latency and derive agent seeds from --seed.")
    parser.add_argument("--image", default="aaa-timed:local")
    parser.add_argument("--trace", type=Path)
    parser.add_argument("--verify", type=Path)
    parser.add_argument("--frames", type=Path, help="Also write local viewer JSONL")
    args = parser.parse_args()
    frames = [] if args.frames else None
    if args.frames and (args.frames.exists() or args.frames == args.trace):
        parser.error("Choose a new, distinct file for --frames")
    if args.verify:
        if args.agents or args.trace or args.combat or args.fixed_latency_ms:
            parser.error("--verify takes only a saved trace")
        result = replay(json.loads(args.verify.read_text()), frames=frames)
    else:
        if len(args.agents) != 2 or not args.trace:
            parser.error("Provide two trusted agent directories and --trace FILE")
        if args.fixed_latency_ms and min(args.fixed_latency_ms) < 0:
            parser.error("Latencies must be nonnegative")
        seeds = [research_seed(args.seed, i) if args.fixed_latency_ms else secrets.randbits(32)
                 for i in range(2)]
        with ExitStack() as stack:
            players = [stack.enter_context(ContainerAgent(folder, seed=seed, image=args.image))
                       for folder, seed in zip(args.agents, seeds, strict=True)]
            result = play(players, args.seed, frames=frames, combat=args.combat or "instant",
                          fixed_latency_ms=args.fixed_latency_ms)
        args.trace.parent.mkdir(parents=True, exist_ok=True)
        with args.trace.open("x") as out:
            json.dump(result, out, allow_nan=False)
    if args.frames:
        args.frames.parent.mkdir(parents=True, exist_ok=True)
        with args.frames.open("x") as out:
            for frame in frames:
                out.write(json.dumps(frame, separators=(",", ":"), allow_nan=False) + "\n")
    print(json.dumps({key: result[key] for key in ("ticks", "winner", "state_sha256")}
                     | {"prompts": len(result["events"]), "seats": latency_summary(result)}))


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, ContainerAgentError) as exc:
        raise SystemExit(str(exc)) from None
