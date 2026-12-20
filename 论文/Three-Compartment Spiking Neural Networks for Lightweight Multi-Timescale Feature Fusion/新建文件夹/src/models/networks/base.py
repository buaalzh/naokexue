from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any

from torch import nn

from src.learning import ApicalFeedbackProjector, EligibilityTraceModule
from src.models.neurons import (
    SingleCompartmentLIFLayer,
    ThreeCompartmentSpikingLayer,
    TwoCompartmentSpikingLayer,
)
from src.models.readouts import RateReadout, VoltageReadout


def build_neuron_layer(
    compartment_type: str,
    input_dim: int,
    hidden_dim: int,
    model_cfg: dict[str, Any],
) -> nn.Module:
    common_kwargs = dict(
        input_dim=input_dim,
        hidden_dim=hidden_dim,
        threshold=float(model_cfg.get("threshold", 1.0)),
        detach_reset=bool(model_cfg.get("detach_reset", True)),
        recurrent=bool(model_cfg.get("recurrent", False)),
        use_adaptation=bool(model_cfg.get("use_adaptation", True)),
    )
    compartment_type = compartment_type.lower()
    if compartment_type == "single":
        for key in ("lambda_mem", "lambda_adp", "beta_adp"):
            if key in model_cfg:
                common_kwargs[key] = model_cfg[key]
        return SingleCompartmentLIFLayer(**common_kwargs)
    if compartment_type == "two":
        for key in ("lambda_b", "lambda_s", "lambda_adp", "beta_adp", "g_b"):
            if key in model_cfg:
                common_kwargs[key] = model_cfg[key]
        return TwoCompartmentSpikingLayer(**common_kwargs)
    if compartment_type == "three":
        for key in ("lambda_b", "lambda_a", "lambda_s", "lambda_adp", "beta_adp", "g_b", "g_a"):
            if key in model_cfg:
                common_kwargs[key] = model_cfg[key]
        return ThreeCompartmentSpikingLayer(**common_kwargs)
    raise ValueError(f"Unsupported compartment type: {compartment_type}")


class BaseCompartmentalNetwork(nn.Module, ABC):
    def __init__(self, model_cfg: dict[str, Any], data_info: dict[str, Any]) -> None:
        super().__init__()
        self.model_cfg = model_cfg
        self.data_info = data_info
        self.hidden_dims = list(model_cfg["hidden_dims"])
        self.num_classes = int(model_cfg.get("num_classes", data_info["num_classes"]))
        self.compartment_type = str(model_cfg.get("compartment_type", "three"))
        self.readout_mode = str(model_cfg.get("readout_mode", "rate"))
        self.feedback_mode = str(model_cfg.get("feedback_mode", "fixed"))
        self.layers = nn.ModuleList()
        dropout_rate = float(model_cfg.get("dropout_rate", 0.0))
        if dropout_rate > 0.0:
            self.dropouts = nn.ModuleList([
                nn.Dropout(p=dropout_rate) for _ in range(len(self.hidden_dims))
            ])
        else:
            self.dropouts = None
        self.eligibility_modules = nn.ModuleList()
        self.encoder_output_dim: int | None = None
        self._build_core()
        assert self.encoder_output_dim is not None
        input_dim = self.encoder_output_dim
        for hidden_dim in self.hidden_dims:
            layer = build_neuron_layer(self.compartment_type, input_dim, hidden_dim, model_cfg)
            self.layers.append(layer)
            eligibility_kwargs: dict[str, Any] = {
                "input_dim": input_dim,
                "hidden_dim": hidden_dim,
                "mode": str(model_cfg.get("local_rule_mode", "full")),
                "threshold": float(model_cfg.get("threshold", 1.0)),
            }
            if "eligibility_lambda_e" in model_cfg:
                eligibility_kwargs["lambda_e"] = float(model_cfg["eligibility_lambda_e"])
            if "eligibility_lambda_c" in model_cfg:
                eligibility_kwargs["lambda_c"] = float(model_cfg["eligibility_lambda_c"])
            if "eligibility_alpha_z" in model_cfg:
                eligibility_kwargs["alpha_z"] = float(model_cfg["eligibility_alpha_z"])
            if "eligibility_alpha_a" in model_cfg:
                eligibility_kwargs["alpha_a"] = float(model_cfg["eligibility_alpha_a"])
            if "eligibility_gate_weights" in model_cfg:
                eligibility_kwargs["gate_weights"] = tuple(model_cfg["eligibility_gate_weights"])
            self.eligibility_modules.append(
                EligibilityTraceModule(**eligibility_kwargs)
            )
            input_dim = hidden_dim

        if self.readout_mode == "rate":
            self.readout = RateReadout(input_dim=input_dim, num_classes=self.num_classes)
        elif self.readout_mode == "voltage":
            self.readout = VoltageReadout(input_dim=input_dim, num_classes=self.num_classes)
        else:
            raise ValueError(f"Unsupported readout mode: {self.readout_mode}")

        self.feedback_projector = ApicalFeedbackProjector(
            output_dim=self.num_classes,
            hidden_dims=self.hidden_dims,
            mode=self.feedback_mode,
            scale=float(model_cfg.get("feedback_scale", 1.0)),
        )

    @abstractmethod
    def _build_core(self) -> None:
        ...

    @abstractmethod
    def encode_inputs(self, inputs):
        ...

    def reset_state(self) -> None:
        for layer in self.layers:
            layer.reset_state()

    def detach_state(self) -> None:
        for layer in self.layers:
            layer.detach_state()

    def forward_features(
        self,
        inputs,
        modulatory: list | None = None,
        record: bool = False,
    ):
        encoded = self.encode_inputs(inputs)
        sequence = encoded
        layer_caches = []
        for layer_index, layer in enumerate(self.layers):
            layer_mod = None if modulatory is None else modulatory[layer_index]
            sequence, cache = layer(sequence, modulatory=layer_mod, batch_first=False, record=record)
            if self.dropouts is not None and layer_index < len(self.dropouts):
                sequence = self.dropouts[layer_index](sequence)
            layer_caches.append(cache)
        return sequence, {"encoded": encoded, "layer_caches": layer_caches}

    def readout_logits(self, feature_seq, aux: dict | None = None):
        state_seq = None
        if aux and aux["layer_caches"]:
            state_seq = aux["layer_caches"][-1].get("soma")
        return self.readout(feature_seq, state_seq=state_seq)

    def forward(
        self,
        inputs,
        modulatory: list | None = None,
        record: bool = False,
    ):
        features, aux = self.forward_features(inputs=inputs, modulatory=modulatory, record=record)
        logits = self.readout_logits(features, aux=aux)
        aux["features"] = features
        return logits, aux

    def project_apical_feedback(self, output_error, time_steps: int):
        return self.feedback_projector.project(output_error, time_steps=time_steps)

    def hidden_layers(self):
        return list(self.layers)
