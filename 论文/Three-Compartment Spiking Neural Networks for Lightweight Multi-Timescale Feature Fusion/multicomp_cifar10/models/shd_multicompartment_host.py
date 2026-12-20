import torch
import torch.nn as nn
import torch.nn.functional as F

from .compartment import FullMultiCompartmentNeuron
from .surrogate import spike_fn


class SHDMultiCompartmentHost(nn.Module):
    """Lightweight SHD host: native spike input, fast/slow temporal paths, recurrent multi-compartment core."""

    def __init__(self, config):
        super().__init__()
        self.config = config
        self.device = config.device

        self.input_channels = int(config.input_channels)
        self.feature_dim = int(config.feature_dim)
        self.hidden_dim = int(config.hidden_dim)
        self.n_output = int(config.n_output)
        self.T = int(config.T)
        self.input_frontend_type = str(getattr(config, "input_frontend_type", "identity")).lower()
        self.debug_linear_probe_on_input = bool(getattr(config, "debug_linear_probe_on_input", False))
        self.debug_linear_probe_on_hidden_input = bool(getattr(config, "debug_linear_probe_on_hidden_input", False))
        self.debug_probe_true_compartment_state = bool(getattr(config, "debug_probe_true_compartment_state", False))
        self.probe_state_mode = str(getattr(config, "probe_state_mode", "all")).lower()
        self.normalize_compartment_probe_features = bool(
            getattr(config, "normalize_compartment_probe_features", False)
        )
        debug_mode_count = sum(
            int(flag)
            for flag in (
                self.debug_linear_probe_on_input,
                self.debug_linear_probe_on_hidden_input,
                self.debug_probe_true_compartment_state,
            )
        )
        if debug_mode_count > 1:
            raise ValueError("Only one debug probe mode can be enabled at a time.")
        self.debug_branch_name = "main"
        self.debug_hidden_probe_path = None
        self.debug_compartment_probe_sources = []

        self.slow_alpha = float(getattr(config, "slow_alpha", 0.15))
        self.shd_fast_input_scale = float(getattr(config, "shd_fast_input_scale", 1.0))
        self.shd_slow_input_scale = float(getattr(config, "shd_slow_input_scale", 1.0))
        self.input_norm_type = str(getattr(config, "input_norm_type", "none")).lower()
        self.disable_recurrence_for_debug = bool(getattr(config, "disable_recurrence_for_debug", False))
        self.readout_mode = str(getattr(config, "readout_mode", "hybrid")).lower()
        self.hybrid_spike_weight = float(getattr(config, "hybrid_spike_weight", 0.30))
        self.compartment_fusion_state_mode = str(
            getattr(config, "compartment_fusion_state_mode", "all")
        ).lower()
        self.normalize_compartment_fusion_features = bool(
            getattr(config, "normalize_compartment_fusion_features", False)
        )

        if self.input_frontend_type == "identity":
            if self.feature_dim != self.input_channels:
                raise ValueError(
                    "SHD identity input frontend requires feature_dim == input_channels. "
                    f"Got feature_dim={self.feature_dim}, input_channels={self.input_channels}."
                )
            self.input_proj = None
        elif self.input_frontend_type == "linear":
            self.input_proj = nn.Linear(self.input_channels, self.feature_dim, bias=False)
        else:
            raise ValueError(
                f"Unsupported input_frontend_type={self.input_frontend_type}. "
                "Expected `identity` or `linear`."
            )
        if self.input_norm_type == "none":
            self.input_norm = nn.Identity()
        elif self.input_norm_type == "layernorm":
            self.input_norm = nn.LayerNorm(self.feature_dim)
        else:
            raise ValueError(
                f"Unsupported input_norm_type={self.input_norm_type}. "
                "Expected `none` or `layernorm`."
            )
        self.input_dropout = nn.Dropout(p=float(getattr(config, "input_dropout", 0.0)))

        self.W_in_fast = nn.Parameter(torch.randn(self.feature_dim, self.hidden_dim, device=self.device) * 0.05)
        self.W_in_slow = nn.Parameter(torch.randn(self.feature_dim, self.hidden_dim, device=self.device) * 0.05)
        self.W_rec = nn.Parameter(torch.randn(self.hidden_dim, self.hidden_dim, device=self.device) * 0.01)
        self.W_out = nn.Parameter(torch.randn(self.hidden_dim, self.n_output, device=self.device) * 0.05)
        self.b_out = nn.Parameter(torch.zeros(self.n_output, device=self.device))
        self.debug_input_probe = None
        self.debug_hidden_probe = None
        self.debug_compartment_probe = None
        self.compartment_fusion_state_sources = []
        self.compartment_fusion_head = None
        if self.debug_linear_probe_on_input:
            self.debug_branch_name = "debug_linear_probe_on_input"
            self.debug_input_probe = nn.Linear(self.input_channels, self.n_output)
        if self.debug_linear_probe_on_hidden_input:
            self.debug_branch_name = "debug_linear_probe_on_hidden_input"
            self.debug_hidden_probe_path = "fast_input -> I_fast and slow_state -> I_slow -> hidden_probe_mean"
            self.debug_hidden_probe = nn.Linear(self.hidden_dim, self.n_output)
        if self.debug_probe_true_compartment_state:
            self.debug_branch_name = "debug_probe_true_compartment_state"
            self.debug_compartment_probe_sources = self._resolve_compartment_state_sources(self.probe_state_mode)
            self.debug_compartment_probe = nn.Linear(
                len(self.debug_compartment_probe_sources) * self.hidden_dim,
                self.n_output,
            )
        if self.readout_mode == "compartment_fusion":
            self.compartment_fusion_state_sources = self._resolve_compartment_state_sources(
                self.compartment_fusion_state_mode
            )
            fusion_dim = len(self.compartment_fusion_state_sources) * self.hidden_dim
            self.compartment_fusion_head = nn.Linear(fusion_dim, self.n_output)
        self._init_parameters()

        self.neurons = FullMultiCompartmentNeuron(
            self.hidden_dim,
            dt=float(config.dt),
            device=self.device,
            max_sub_dt=float(getattr(config, "compartment_max_sub_dt", 1.0)),
            use_nmda=bool(getattr(config, "use_lightweight_nmda", True)),
            nmda_tau=float(getattr(config, "nmda_tau", 120.0)),
            nmda_alpha=float(getattr(config, "nmda_alpha", 0.2)),
            nmda_init_g=float(getattr(config, "nmda_init_g", 0.35)),
            nmda_ca_coupling=float(getattr(config, "nmda_ca_coupling", 3e-6)),
        )

        self.tau_out = float(getattr(config, "tau_out", 20.0))
        self.out_v_th = float(getattr(config, "out_v_th", 0.4))
        self.V_out = None

    def _init_parameters(self):
        if self.input_proj is not None:
            nn.init.xavier_uniform_(self.input_proj.weight)
        nn.init.xavier_uniform_(self.W_in_fast)
        nn.init.xavier_uniform_(self.W_in_slow)
        nn.init.xavier_uniform_(self.W_rec)
        self.W_rec.data.mul_(0.25)
        nn.init.xavier_uniform_(self.W_out)
        nn.init.zeros_(self.b_out)
        if self.debug_input_probe is not None:
            nn.init.xavier_uniform_(self.debug_input_probe.weight)
            nn.init.zeros_(self.debug_input_probe.bias)
        if self.debug_hidden_probe is not None:
            nn.init.xavier_uniform_(self.debug_hidden_probe.weight)
            nn.init.zeros_(self.debug_hidden_probe.bias)
        if self.debug_compartment_probe is not None:
            nn.init.xavier_uniform_(self.debug_compartment_probe.weight)
            nn.init.zeros_(self.debug_compartment_probe.bias)
        if self.compartment_fusion_head is not None:
            nn.init.xavier_uniform_(self.compartment_fusion_head.weight)
            nn.init.zeros_(self.compartment_fusion_head.bias)

    @staticmethod
    def _resolve_compartment_state_sources(mode: str) -> list[str]:
        mapping = {
            "all": ["V_soma_mean", "V_dist_mean", "Ca_dist_local_mean", "spike_count"],
            "v_soma_only": ["V_soma_mean"],
            "v_dist_only": ["V_dist_mean"],
            "ca_only": ["Ca_dist_local_mean"],
            "spike_count_only": ["spike_count"],
        }
        if mode not in mapping:
            raise ValueError(
                f"Unsupported state_mode={mode}. Expected one of: {', '.join(sorted(mapping))}."
            )
        return mapping[mode]

    def reset_state(self, batch_size: int):
        self.neurons.reset(batch_size)
        self.V_out = torch.zeros(batch_size, self.n_output, device=self.device)

    def _prepare_forward_state(self, batch_size: int):
        self.neurons.reset(batch_size)
        self.V_out = torch.zeros(batch_size, self.n_output, device=self.device)

    def _project_input(self, x_t: torch.Tensor) -> torch.Tensor:
        if self.input_frontend_type == "identity":
            feat = x_t
        else:
            feat = self.input_proj(x_t)
        feat = self.input_norm(feat)
        return self.input_dropout(feat)

    @staticmethod
    def _init_running_stats():
        return {"sum": 0.0, "sum_sq": 0.0, "count": 0, "max_abs": 0.0}

    @staticmethod
    def _update_running_stats(stats: dict, tensor: torch.Tensor):
        x = tensor.detach()
        stats["sum"] += float(x.sum().item())
        stats["sum_sq"] += float((x * x).sum().item())
        stats["count"] += int(x.numel())
        stats["max_abs"] = max(float(stats["max_abs"]), float(x.abs().max().item()))

    @staticmethod
    def _finalize_running_stats(stats: dict) -> dict[str, float]:
        count = max(int(stats["count"]), 1)
        mean = float(stats["sum"]) / float(count)
        mean_sq = float(stats["sum_sq"]) / float(count)
        var = max(mean_sq - mean * mean, 0.0)
        return {"mean": mean, "std": var ** 0.5, "max_abs": float(stats["max_abs"])}

    @staticmethod
    def _normalize_probe_features(x: torch.Tensor) -> torch.Tensor:
        mean = x.mean(dim=0, keepdim=True)
        std = x.std(dim=0, keepdim=True, unbiased=False)
        return (x - mean) / (std + 1e-5)

    def _build_compartment_feature_map(
        self,
        soma_accum: torch.Tensor,
        dist_accum: torch.Tensor,
        ca_accum: torch.Tensor,
        hidden_spk_sum: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        return {
            "V_soma_mean": soma_accum / float(self.T),
            "V_dist_mean": dist_accum / float(self.T),
            "Ca_dist_local_mean": ca_accum / float(self.T),
            "spike_count": hidden_spk_sum,
        }

    @staticmethod
    def _tensor_stats(x: torch.Tensor) -> dict[str, float]:
        return {
            "mean": float(x.mean().item()),
            "std": float(x.std(unbiased=False).item()),
            "max_abs": float(x.abs().max().item()),
        }

    def forward(self, spikes: torch.Tensor):
        spikes = spikes.to(self.device)
        if spikes.ndim != 3:
            raise ValueError(f"Expected SHD input with shape [B, T, C], got {tuple(spikes.shape)}.")

        B, T_in, C_in = spikes.shape
        if T_in != self.T:
            raise ValueError(f"Expected T={self.T}, got input T={T_in}.")
        if C_in != self.input_channels:
            raise ValueError(f"Expected input_channels={self.input_channels}, got C={C_in}.")

        if self.debug_linear_probe_on_input:
            x_mean = spikes.mean(dim=1)
            logits = self.debug_input_probe(x_mean)
            aux = {
                "spk_count": torch.zeros(B, self.n_output, device=self.device),
                "hidden_rate": torch.zeros(B, self.hidden_dim, device=self.device),
                "v_out_final": torch.zeros(B, self.n_output, device=self.device),
                "v_out_mean": torch.zeros(B, self.n_output, device=self.device),
                "nmda_mean": torch.tensor(0.0, device=self.device),
                "fast_input_mean": x_mean.mean().detach(),
                "slow_state_mean": x_mean.mean().detach(),
            }
            return logits, aux

        self._prepare_forward_state(B)

        last_spike = torch.zeros(B, self.hidden_dim, device=self.device)
        slow_state = torch.zeros(B, self.feature_dim, device=self.device)
        spk_count = torch.zeros(B, self.n_output, device=self.device)
        hidden_spk_sum = torch.zeros(B, self.hidden_dim, device=self.device)
        v_accum = torch.zeros(B, self.n_output, device=self.device)
        hidden_probe_accum = torch.zeros(B, self.hidden_dim, device=self.device)
        soma_accum = torch.zeros(B, self.hidden_dim, device=self.device)
        dist_accum = torch.zeros(B, self.hidden_dim, device=self.device)
        ca_accum = torch.zeros(B, self.hidden_dim, device=self.device)
        collect_state_stats = bool(self.debug_probe_true_compartment_state)
        state_stats = {
            "I_fast": self._init_running_stats(),
            "I_slow": self._init_running_stats(),
            "V_soma": self._init_running_stats(),
            "V_dist": self._init_running_stats(),
            "Ca_dist_local": self._init_running_stats(),
        } if collect_state_stats else None
        nmda_sum = 0.0
        fast_input_sum = torch.zeros((), device=self.device)
        slow_input_sum = torch.zeros((), device=self.device)

        for t in range(self.T):
            x_t = spikes[:, t, :]
            fast_input = self._project_input(x_t)
            slow_state = slow_state + self.slow_alpha * (fast_input - slow_state)

            I_fast = F.linear(fast_input, self.W_in_fast.t()) * self.shd_fast_input_scale
            I_slow = F.linear(slow_state, self.W_in_slow.t()) * self.shd_slow_input_scale
            if self.debug_linear_probe_on_hidden_input:
                hidden_probe_accum = hidden_probe_accum + 0.5 * (I_fast + I_slow)
            if self.disable_recurrence_for_debug:
                I_rec = torch.zeros_like(I_fast)
            else:
                I_rec = F.linear(last_spike, self.W_rec.t())
            nmda_drive = torch.sigmoid(I_slow)

            spike, _, _, _, extra = self.neurons(
                I_ext_soma=I_fast + I_rec,
                I_ext_prox=torch.zeros_like(I_fast),
                I_ext_dist=I_slow,
                nmda_drive=nmda_drive,
                return_currents=True,
            )
            last_spike = spike
            hidden_spk_sum = hidden_spk_sum + spike
            soma_accum = soma_accum + self.neurons.V_soma
            dist_accum = dist_accum + self.neurons.V_dist
            ca_accum = ca_accum + self.neurons.Ca_dist_local
            if collect_state_stats:
                self._update_running_stats(state_stats["I_fast"], I_fast)
                self._update_running_stats(state_stats["I_slow"], I_slow)
                self._update_running_stats(state_stats["V_soma"], self.neurons.V_soma)
                self._update_running_stats(state_stats["V_dist"], self.neurons.V_dist)
                self._update_running_stats(state_stats["Ca_dist_local"], self.neurons.Ca_dist_local)
            nmda_sum = nmda_sum + float(extra["I_NMDA_mean"].detach())
            fast_input_sum = fast_input_sum + fast_input.mean().detach()
            slow_input_sum = slow_input_sum + slow_state.mean().detach()

            I_out = F.linear(spike, self.W_out.t())
            dV = (-self.V_out + I_out) / self.tau_out
            self.V_out = self.V_out + dV * float(self.config.dt)
            v_accum = v_accum + self.V_out
            spk_out = spike_fn(self.V_out - self.out_v_th)
            self.V_out = self.V_out - spk_out
            spk_count = spk_count + spk_out

        if self.debug_linear_probe_on_hidden_input:
            hidden_probe_mean = hidden_probe_accum / float(self.T)
            logits = self.debug_hidden_probe(hidden_probe_mean)
            aux = {
                "spk_count": torch.zeros(B, self.n_output, device=self.device),
                "hidden_rate": torch.zeros(B, self.hidden_dim, device=self.device),
                "v_out_final": torch.zeros(B, self.n_output, device=self.device),
                "v_out_mean": torch.zeros(B, self.n_output, device=self.device),
                "nmda_mean": torch.tensor(0.0, device=self.device),
                "fast_input_mean": fast_input_sum / float(self.T),
                "slow_state_mean": slow_input_sum / float(self.T),
            }
            return logits, aux

        if self.debug_probe_true_compartment_state:
            probe_feature_map = self._build_compartment_feature_map(
                soma_accum=soma_accum,
                dist_accum=dist_accum,
                ca_accum=ca_accum,
                hidden_spk_sum=hidden_spk_sum,
            )
            compartment_probe_feature = torch.cat(
                [probe_feature_map[name] for name in self.debug_compartment_probe_sources],
                dim=1,
            )
            if self.normalize_compartment_probe_features:
                compartment_probe_feature = self._normalize_probe_features(compartment_probe_feature)
            finalized_state_stats = {
                name: self._finalize_running_stats(stats)
                for name, stats in state_stats.items()
            }
            finalized_state_stats["spike_count"] = {
                "mean": float(hidden_spk_sum.mean().item()),
                "std": float(hidden_spk_sum.std(unbiased=False).item()),
                "max_abs": float(hidden_spk_sum.abs().max().item()),
            }
            logits = self.debug_compartment_probe(compartment_probe_feature)
            aux = {
                "spk_count": torch.zeros(B, self.n_output, device=self.device),
                "hidden_rate": hidden_spk_sum / float(self.T),
                "v_out_final": torch.zeros(B, self.n_output, device=self.device),
                "v_out_mean": torch.zeros(B, self.n_output, device=self.device),
                "nmda_mean": torch.tensor(nmda_sum / max(self.T, 1), device=self.device),
                "fast_input_mean": fast_input_sum / float(self.T),
                "slow_state_mean": slow_input_sum / float(self.T),
                "probe_state_sources": list(self.debug_compartment_probe_sources),
                "normalize_compartment_probe_features": bool(self.normalize_compartment_probe_features),
                "probe_state_stats": {
                    name: probe_feature_map[name].detach()
                    for name in self.debug_compartment_probe_sources
                },
                "state_stats": finalized_state_stats,
            }
            return logits, aux

        rate_spk = spk_count / float(self.T)
        # `voltage` uses the final-step output membrane voltage.
        final_v = self.V_out
        # `voltage_sum` uses the cumulative output membrane voltage over time.
        rate_v = v_accum / float(self.T)
        fusion_feature_stats = None
        a = float(min(max(self.hybrid_spike_weight, 0.0), 1.0))
        if self.readout_mode == "spike":
            logits = rate_spk + self.b_out.unsqueeze(0)
        elif self.readout_mode == "voltage":
            logits = final_v + self.b_out.unsqueeze(0)
        elif self.readout_mode == "voltage_sum":
            logits = rate_v + self.b_out.unsqueeze(0)
        elif self.readout_mode == "compartment_fusion":
            # `compartment_fusion` reads out from fused true compartment states over time.
            fusion_feature_map = self._build_compartment_feature_map(
                soma_accum=soma_accum,
                dist_accum=dist_accum,
                ca_accum=ca_accum,
                hidden_spk_sum=hidden_spk_sum,
            )
            fusion_feature = torch.cat(
                [fusion_feature_map[name] for name in self.compartment_fusion_state_sources],
                dim=1,
            )
            if self.normalize_compartment_fusion_features:
                # Keep the formal fusion readout aligned with the debug probe path that
                # proved these true compartment features are linearly separable.
                fusion_feature = self._normalize_probe_features(fusion_feature)
            fusion_feature_stats = self._tensor_stats(fusion_feature.detach())
            logits = self.compartment_fusion_head(fusion_feature)
        else:
            logits = (1.0 - a) * rate_v + a * rate_spk + self.b_out.unsqueeze(0)

        aux = {
            "spk_count": spk_count,
            "hidden_rate": hidden_spk_sum / float(self.T),
            "v_out_final": final_v,
            "v_out_mean": rate_v,
            "nmda_mean": torch.tensor(nmda_sum / max(self.T, 1), device=self.device),
            "fast_input_mean": fast_input_sum / float(self.T),
            "slow_state_mean": slow_input_sum / float(self.T),
        }
        if fusion_feature_stats is not None:
            aux["fusion_feature_stats"] = fusion_feature_stats
        return logits, aux
