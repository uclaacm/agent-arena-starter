"""Docker transport for trusted local pilot agents on a POSIX host.

Build with docker build -f docker/timed.Dockerfile -t aaa-timed:local .
Supply a dedicated, readable agent directory containing only the pilot's code
and weights. The pilot image is stdlib-only. It does not meter background
work between calls or provide an isolation boundary for public uploads.
"""

import json
import math
import os
from pathlib import Path
import select
import subprocess
import time
from threading import Lock
from uuid import uuid4

SDK = Path(__file__).with_name("agent_sdk.py").resolve()
MAX_REPLY_BYTES = 64 * 1024
DOCKER_TIMEOUT_SECONDS = 10


class JudgeError(RuntimeError):
    """A host fault cannot be attributed to a player or converted to a forfeit."""


class ContainerAgentError(RuntimeError):
    def __init__(self, code, message):
        self.code = code
        super().__init__(f"{code}: {message}")


def _object(pairs):
    message = dict(pairs)
    if len(message) != len(pairs):
        raise ValueError("Duplicate reply field")
    return message


def _reject_number(value):
    raise ValueError("Only integer fields are allowed")


class ContainerAgent:
    """One disposable container per seat. Only one request may be in flight."""

    def __init__(self, agent_dir, *, seed=0, image="aaa-timed:local", memory_mb=512,
                 cpus=1, startup_seconds=10.0, timeout_seconds=5.0):
        folder = Path(agent_dir).resolve()
        if not (folder / "agent.py").is_file():
            raise ValueError("agent_dir must contain agent.py")
        if any("," in str(path) for path in (folder, SDK)) or image.startswith("-"):
            raise ValueError("Unsupported Docker bind path or image name")
        if type(seed) is not int or type(memory_mb) is not int or memory_mb <= 0:
            raise ValueError("Expected an integer seed and positive integer memory_mb")
        if not all(math.isfinite(v) and v > 0 for v in (cpus, startup_seconds, timeout_seconds)):
            raise ValueError("CPU and timeout limits must be positive and finite")
        self.startup_seconds = startup_seconds
        self.timeout_seconds = timeout_seconds
        self.elapsed_ns = 0
        self._busy = Lock()
        self._proc = None
        self._created = False
        self._name = "aaa-seat-" + uuid4().hex
        self._create = [
            "docker", "create", "-i", "--pull=never", "--name", self._name,
            "--network=none", "--read-only", "--cap-drop=ALL", "--ipc=none",
            "--no-healthcheck", "--ulimit=core=0:0", "--label=aaa.role=pilot-seat",
            "--security-opt=no-new-privileges", "--user=10001:10001",
            "--pids-limit=64", "--log-driver=none", f"--cpus={cpus}",
            f"--memory={memory_mb}m", f"--memory-swap={memory_mb}m",
            "--mount", f"type=bind,source={folder},target=/agent,readonly",
            "--mount", f"type=bind,source={SDK},target=/sdk/agent_sdk.py,readonly",
            image, "agent", str(seed),
        ]

    def __enter__(self):
        with self._busy:
            return self._start()

    def _start(self):
        if self._created:
            raise RuntimeError("Agent is already running")
        try:
            subprocess.run(self._create, check=True, capture_output=True,
                           timeout=DOCKER_TIMEOUT_SECONDS)
        except subprocess.TimeoutExpired as exc:
            # The daemon may have created the named container before the CLI timed out.
            self._created = True
            self._close()
            raise ContainerAgentError("startup", "Docker create timed out") from exc
        except (OSError, subprocess.SubprocessError) as exc:
            raise ContainerAgentError("startup", "Check Docker, pilot image and mounts") from exc
        self._created = True
        try:
            self._proc = subprocess.Popen(
                ["docker", "start", "-ai", self._name], stdin=subprocess.PIPE,
                stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, bufsize=0,
            )
            os.set_blocking(self._proc.stdin.fileno(), False)
            signal = self._request(b"", self.startup_seconds)
            if set(signal) != {"ready"} or signal["ready"] is not True:
                raise ContainerAgentError("protocol", "Expected ready signal")
        except BaseException:
            self._close()
            raise
        return self

    def act(self, state: dict) -> dict:
        if not self._busy.acquire(blocking=False):
            raise RuntimeError("A request is already in flight")
        try:
            payload = (json.dumps(state, separators=(",", ":"), allow_nan=False) + "\n").encode()
            try:
                return self._request(payload, self.timeout_seconds)
            except BaseException:
                # A late response can never be paired with the next observation.
                self._close()
                raise
        finally:
            self._busy.release()

    def _terminated(self):
        # A closed Docker attach stream alone is not evidence of a player crash.
        try:
            status = subprocess.run(
                ["docker", "inspect", "--type", "container", "--format",
                 "{{.State.Status}} {{.State.OOMKilled}}", self._name],
                check=True, capture_output=True, timeout=DOCKER_TIMEOUT_SECONDS,
            ).stdout.strip()
        except (OSError, subprocess.SubprocessError) as exc:
            raise JudgeError("Docker could not confirm the seat exit") from exc
        if status == b"exited true":
            return ContainerAgentError("oom", "Agent exceeded its memory limit")
        if status != b"exited false":
            raise JudgeError("Lost Docker attachment without a confirmed seat exit")
        return ContainerAgentError("crash", "Worker exited without a complete reply")

    def _request(self, payload, seconds):
        if self._proc is None:
            raise RuntimeError("Use ContainerAgent as a context manager")
        source = self._proc.stdout.fileno()
        sink = self._proc.stdin.fileno()
        pending = memoryview(payload)
        # A busy host may have pipe descriptors above select()'s FD_SETSIZE.
        poller = select.poll()
        poller.register(source, select.POLLIN)
        if pending:
            poller.register(sink, select.POLLOUT)
        reply = bytearray()
        start = time.monotonic_ns()
        deadline = start + int(seconds * 1_000_000_000)
        while True:
            remaining = deadline - time.monotonic_ns()
            if remaining <= 0:
                code = "timeout" if payload else "startup_timeout"
                raise ContainerAgentError(code, "No complete reply before deadline")
            # poll uses whole milliseconds. The receipt check below remains in ns.
            ready = dict(poller.poll((remaining + 999_999) // 1_000_000))
            if source in ready:
                block = os.read(source, MAX_REPLY_BYTES + 1 - len(reply))
                if not block:
                    raise self._terminated()
                reply.extend(block)
                if pending or len(reply) > MAX_REPLY_BYTES:
                    raise ContainerAgentError("protocol", "Unexpected or oversized reply")
                if b"\n" in block:
                    break
            if sink in ready:
                try:
                    pending = pending[os.write(sink, pending):]
                    if not pending:
                        poller.unregister(sink)
                except BrokenPipeError:
                    raise self._terminated() from None

        received = time.monotonic_ns()
        if received > deadline:
            code = "timeout" if payload else "startup_timeout"
            raise ContainerAgentError(code, "Reply after deadline")
        if payload:
            self.elapsed_ns = received - start
        try:
            message = json.loads(reply.decode("utf-8"), object_pairs_hook=_object,
                                 parse_constant=_reject_number, parse_float=_reject_number)
        except (ValueError, UnicodeError, RecursionError) as exc:
            raise ContainerAgentError("protocol", "Invalid JSON reply") from exc
        if not isinstance(message, dict) or reply.count(b"\n") != 1 or not reply.endswith(b"\n"):
            raise ContainerAgentError("protocol", "Expected exactly one JSON object line")
        return message

    def close(self):
        with self._busy:
            self._close()

    def _close(self):
        if not self._created:
            return
        proc, self._proc = self._proc, None
        if proc is not None:
            proc.stdin.close()
        try:
            subprocess.run(["docker", "rm", "--force", self._name], check=True,
                           capture_output=True, timeout=DOCKER_TIMEOUT_SECONDS)
            self._created = False
        except (OSError, subprocess.SubprocessError) as exc:
            raise JudgeError(f"Check Docker cleanup for {self._name}") from exc
        finally:
            if proc is not None:
                proc.stdout.close()
                if proc.poll() is None:
                    proc.kill()
                proc.wait(timeout=DOCKER_TIMEOUT_SECONDS)

    def __exit__(self, exc_type, exc, tb):
        self.close()
