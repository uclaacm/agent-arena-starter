"""Participant kit and in-process competition runner."""

from .policy import examples, validate_policy
from .rollout import play_match

__all__ = ["examples", "play_match", "validate_policy"]
