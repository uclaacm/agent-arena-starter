"""Public decision API. Importing an Agent never loads JAX or PyTorch."""
from pathlib import Path

from orchestrator.agent_sdk import Agent, deploy, nearest, push, wait

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "examples"

__all__ = ["Agent", "deploy", "nearest", "push", "wait", "ROOT", "DATA"]
