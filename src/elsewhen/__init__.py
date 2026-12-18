"""Explore the futures a model could have taken."""

__version__ = "0.1.0"

from .catalog import (
    case_from_pair,
    cases,
    compare,
    evidence,
    find_twins,
    inspect_case,
    load_case,
    render,
    summary,
    validate_case,
    verify,
)
from .core import Draws, Experiment, Pair, Run, routing_example, routing_step, verify_pair
from .protocol import Reader

__all__ = [
    "Draws",
    "Experiment",
    "Pair",
    "Run",
    "Reader",
    "case_from_pair",
    "cases",
    "compare",
    "evidence",
    "find_twins",
    "inspect_case",
    "load_case",
    "render",
    "routing_example",
    "routing_step",
    "summary",
    "validate_case",
    "verify",
    "verify_pair",
]
