"""Public decision API. Importing an Agent never loads JAX or PyTorch."""
from pathlib import Path

from orchestrator.agent_sdk import Agent, deploy, nearest, push, wait

from .submission import ModelReport, check_onnx, export_onnx, preflight_onnx

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "examples"

__all__ = ["Agent", "deploy", "nearest", "push", "wait", "ROOT", "DATA",
           "ModelReport", "check_onnx", "export_onnx", "preflight_onnx"]
