"""Integer timing contract shared by measured games and trace playback."""

from typing import NamedTuple

from .settings import SETTINGS, MatchSettings

SECOND_NS = 1_000_000_000


def latency_summary(trace):
    """Report integer, nearest-rank latency and opportunities lost per seat."""
    poll = trace["settings"]["poll_every_n_ticks"]
    opportunities = (trace["ticks"] + poll - 1) // poll
    summaries = []
    for seat in (0, 1):
        rows = [r for r in trace["events"] if r["seat"] == seat]
        unfinished = sum(r["seat"] == seat for r in trace.get("unanswered", ()))
        latencies = sorted(r["elapsed_ns"] for r in rows)

        def percentile(rank):
            return latencies[(len(rows) * rank - 1) // 100] if rows else None

        summaries.append(dict(seat=seat, opportunities=opportunities, replies=len(rows),
                              unanswered=unfinished, skipped=opportunities - len(rows) - unfinished,
                              latency_ns=dict(p50=percentile(50), p95=percentile(95), p99=percentile(99)),
                              **{key: sum(r["status"] == key for r in rows)
                                 for key in ("applied", "wait", "illegal", "expired")}))
    return summaries


class Timing(NamedTuple):
    arrival: int
    next_prompt: int


def schedule(prompt: int, elapsed_ns: int, settings: MatchSettings = SETTINGS) -> Timing:
    """First future physics tick at or after receipt, then first available poll."""
    poll = settings.poll_every_n_ticks
    if type(prompt) is not int or prompt < 0 or prompt % poll:
        raise ValueError("Expected a prompt tick on the decision grid")
    if type(elapsed_ns) is not int or elapsed_ns < 0:
        raise ValueError("Expected a nonnegative integer duration in nanoseconds")
    delay = max(1, -(-(elapsed_ns * settings.ticks_per_second) // SECOND_NS))
    arrival = prompt + delay
    return Timing(arrival, -(-arrival // poll) * poll)
