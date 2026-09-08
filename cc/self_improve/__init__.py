"""Self-improvement dry-run pipeline."""

from cc.self_improve.models import EvalSignal, PatchSuggestion, SelfImproveRun
from cc.self_improve.signals import collect_eval_signals, collect_pytest_signals
from cc.self_improve.suggest import generate_patch_suggestions

__all__ = [
    "EvalSignal",
    "PatchSuggestion",
    "SelfImproveRun",
    "collect_eval_signals",
    "collect_pytest_signals",
    "generate_patch_suggestions",
]
