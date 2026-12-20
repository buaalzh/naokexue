"""Evaluation utilities."""

from src.evaluators.analysis import build_dynamics_payload, summarize_activity
from src.evaluators.metrics import confusion_matrix, sparsity_from_spikes
from src.evaluators.robustness import apply_perturbation, perturb_model_weights

__all__ = [
    "summarize_activity",
    "build_dynamics_payload",
    "confusion_matrix",
    "sparsity_from_spikes",
    "apply_perturbation",
    "perturb_model_weights",
]
