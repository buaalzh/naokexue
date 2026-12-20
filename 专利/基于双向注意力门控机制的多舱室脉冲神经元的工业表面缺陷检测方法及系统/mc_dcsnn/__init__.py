"""Multi-compartment dense convolutional spiking neural network."""

from .config import ModelConfig
from .model import MCDCSNN, MultiCompartmentNode

__all__ = ["ModelConfig", "MCDCSNN", "MultiCompartmentNode"]
