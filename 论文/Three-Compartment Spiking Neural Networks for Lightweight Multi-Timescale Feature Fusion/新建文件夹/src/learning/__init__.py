"""Learning rules and modulators."""

from src.learning.eligibility import EligibilityTraceModule
from src.learning.modulators import ApicalFeedbackProjector
from src.learning.plasticity_rules import ThreeFactorPlasticityRule, get_feedforward_weight

__all__ = [
    "EligibilityTraceModule",
    "ApicalFeedbackProjector",
    "ThreeFactorPlasticityRule",
    "get_feedforward_weight",
]
