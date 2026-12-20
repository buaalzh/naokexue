from __future__ import annotations

from src.models.networks.deep_cnn_snn import DeepCNNSNN
from src.models.networks.mlp_snn import MLPSNN
from src.models.networks.temporal_snn import TemporalSNN


def build_model(model_cfg: dict, data_info: dict):
    family = model_cfg["family"].lower()
    if family == "mlp_snn":
        return MLPSNN(model_cfg=model_cfg, data_info=data_info)
    if family == "deep_cnn_snn":
        return DeepCNNSNN(model_cfg=model_cfg, data_info=data_info)
    if family == "temporal_snn":
        return TemporalSNN(model_cfg=model_cfg, data_info=data_info)
    raise ValueError(f"Unsupported model family: {family}")
