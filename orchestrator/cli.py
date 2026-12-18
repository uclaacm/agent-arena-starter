import argparse
import json
import shlex
import sys
from pathlib import Path

from orchestrator.match import run_match
from orchestrator.settings import SETTINGS


def main() -> None:
    parser = argparse.ArgumentParser(description="Run one battle between two agent subprocesses.")
    parser.add_argument("--agent-a", required=True, help="Command to launch agent A, e.g. 'python3 agents/baseline_random/agent.py'")
    parser.add_argument("--agent-b", required=True, help="Command to launch agent B")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--deadline-seconds", type=float, default=SETTINGS.deadline_seconds)
    parser.add_argument("--max-ticks", type=int, default=SETTINGS.max_ticks)
    parser.add_argument("--log-path", type=Path, default=None, help="If set, write the spectator replay here (agent-arena/replay)")
    parser.add_argument("--decisions-path", type=Path, default=None,
                        help="If set, write what each player saw and did at every decision here (agent-arena/decisions)")
    args = parser.parse_args()

    try:
        result = run_match(
            agent_a_command=shlex.split(args.agent_a),
            agent_b_command=shlex.split(args.agent_b),
            seed=args.seed,
            deadline_seconds=args.deadline_seconds,
            max_ticks=args.max_ticks,
            log_path=args.log_path,
            decisions_path=args.decisions_path,
        )
    except OSError as exc:
        print(f"Could not start agent command: {exc}", file=sys.stderr)
        sys.exit(1)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
