"""Replay and audit LLM watermark experiments."""

from .atlas import (
    atlas_curve,
    expand_atlas,
    load_atlas,
    make_atlas,
    verify_atlas,
    load_bank,
    with_paths,
    render_bank,
)
from .atlas import window_bounds
from .transport import transport_bounds, verify_transport_bounds
from .coupling import joint_draw
from .integrated import integrated
from .agent import StudyReader
from .brief import verify_brief
from .influence import influence
from .witness import witnesses
from .core import Plan, Trace, capture, repeat_mask, run
from .demo import demo
from .policy import audit_policy, rank_threshold
from .risk import audit_scores
from .viewer import render_html

from .race import Policy, race
from .time import TimeMachine, build_atlas, disagreement, inspect_step, load_tape, replay, save_tape
from .studio import load_example, render_debugger

from .arena import Arena, inspect_arena, paired_summary, load_arena, save_arena, verify_arena
from .pulse import intervene, load_pulse, pulse_summary, save_pulse, verify_pulse
from .arena_web import render_arena, serve_arena
from .pulse_web import render_pulse
from .study import run_study, verify_study, load_study, save_study
from .curves import curves
from .detection import detection_limit, attribution_limit
from .forensics import information_profile, update_registry
from .frontier import solve_frontier, bellman_frontier
from .evidence import selection_race, selection_power, render_evidence
from .dual import DualTrace
from .trajmark import TrajMark
from . import zkbind, dispute
from .provenance import load_provenance, render_provenance
from .paired_agents import paired_agents
from .qwen_web import render_qwen
from .qwen_tools import QwenReader
from .sensitivity import sensitivity
from .study_web import render_study
from .models import HFEngine
from .algorithms import Step, KGW, Unigram, Gamma, Plain, load_plugin, _BUILTINS, builtins
from .extra import SWEET, Delta, DiPmark, SynthID, registry as _extra_methods

# Preserve the exact file hash of algorithms.py used to verify existing v0.6
# Arena recordings. Register the new classes from their own fingerprinted module.
_BUILTINS.update({slug: type(impl) for slug, impl in _extra_methods().items()})

__version__ = "0.9.0"
__all__ = [
    "DualTrace",
    "TrajMark",
    "zkbind",
    "dispute",
    "load_provenance",
    "render_provenance",
    "paired_agents",
    "atlas_curve",
    "expand_atlas",
    "load_atlas",
    "make_atlas",
    "verify_atlas",
    "load_bank",
    "with_paths",
    "render_bank",
    "joint_draw",
    "integrated",
    "window_bounds",
    "transport_bounds",
    "verify_transport_bounds",
    "StudyReader",
    "verify_brief",
    "influence",
    "witnesses",
    "Arena",
    "run_study",
    "verify_study",
    "load_study",
    "save_study",
    "curves",
    "render_qwen",
    "QwenReader",
    "information_profile",
    "update_registry",
    "solve_frontier",
    "bellman_frontier",
    "selection_race",
    "selection_power",
    "render_evidence",
    "detection_limit",
    "attribution_limit",
    "sensitivity",
    "render_study",
    "intervene",
    "load_pulse",
    "pulse_summary",
    "save_pulse",
    "verify_pulse",
    "render_pulse",
    "inspect_arena",
    "paired_summary",
    "load_arena",
    "save_arena",
    "verify_arena",
    "render_arena",
    "serve_arena",
    "Step",
    "builtins",
    "SWEET",
    "Delta",
    "DiPmark",
    "SynthID",
    "HFEngine",
    "KGW",
    "Unigram",
    "Gamma",
    "Plain",
    "load_plugin",
    "Policy",
    "TimeMachine",
    "race",
    "inspect_step",
    "disagreement",
    "build_atlas",
    "load_example",
    "load_tape",
    "save_tape",
    "replay",
    "render_debugger",
    "Plan",
    "Trace",
    "audit_policy",
    "audit_scores",
    "capture",
    "demo",
    "repeat_mask",
    "run",
    "render_html",
    "rank_threshold",
]
