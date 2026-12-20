from __future__ import annotations

import json
from typing import Any

import torch
from torch import nn
from torch.nn.utils import clip_grad_norm_
from torch.optim.lr_scheduler import CosineAnnealingLR, LinearLR, SequentialLR, StepLR

from src.datasets import build_dataloaders
from src.evaluators import build_dynamics_payload, confusion_matrix, summarize_activity
from src.learning import ThreeFactorPlasticityRule
from src.models.networks import build_model
from src.utils.checkpoint import load_checkpoint, save_checkpoint
from src.utils.logging import MetricLogger, setup_logger
from src.utils.paths import create_run_dir
from src.utils.seed import set_seed
from src.utils.stats import accuracy_from_logits, one_hot
from src.visualization import plot_dynamics_artifact, plot_training_curves


class ExperimentRunner:
    def __init__(self, config: dict[str, Any], seed: int) -> None:
        self.config = config
        self.seed = seed
        self.dataset_cfg = config["dataset"]
        self.model_cfg = config["model"]
        self.training_cfg = config["training"]
        self.experiment_cfg = config["experiment"]
        self.analysis_cfg = config.get("analysis", {})

        set_seed(seed)
        self.device = self._resolve_device(self.training_cfg.get("device", "cuda"))
        self.dataset_cfg.setdefault("seed", seed)
        self.dataset_cfg.setdefault("split_seed", seed)
        self.bundle = build_dataloaders(self.dataset_cfg)

        if "input_dim" not in self.model_cfg and "input_dim" in self.bundle.info:
            self.model_cfg["input_dim"] = self.bundle.info["input_dim"]
        if "num_classes" not in self.model_cfg:
            self.model_cfg["num_classes"] = self.bundle.info["num_classes"]
        self.model_cfg["local_rule_mode"] = self.training_cfg.get("local_rule_mode", "full")
        self.model_cfg["feedback_mode"] = self.training_cfg.get(
            "feedback_mode",
            self.model_cfg.get("feedback_mode", "fixed"),
        )

        self.model = build_model(self.model_cfg, self.bundle.info).to(self.device)
        self.criterion = nn.CrossEntropyLoss(
            label_smoothing=float(self.training_cfg.get("label_smoothing", 0.0))
        )
        self.local_rule = ThreeFactorPlasticityRule(
            local_lr=float(self.training_cfg.get("local_lr", 0.01)),
            weight_decay=float(self.training_cfg.get("local_weight_decay", 0.0)),
            clip_update=float(self.training_cfg.get("clip_local_update", 0.1)),
        )
        self.run_dir = create_run_dir(self.experiment_cfg["name"], seed=seed)
        self.logger = setup_logger(self.run_dir / "train.log")
        self.metric_logger = MetricLogger(self.run_dir / "metrics.csv")
        self.best_val_accuracy = -1.0
        self.best_val_epoch = 0
        self.best_val_metrics: dict[str, Any] | None = None
        self.best_accuracy = -1.0
        self.mode = str(self.training_cfg["mode"])
        self.run_peak_memory_mb = 0.0
        self._configure_trainable_params()
        self.optimizer = self._build_optimizer()
        self.scheduler = self._build_scheduler()
        self.use_amp = bool(self.training_cfg.get("amp", False)) and self.device.type == "cuda"
        self.scaler = torch.amp.GradScaler("cuda", enabled=self.use_amp)

        if bool(self.bundle.info.get("fallback_used", False)):
            self.logger.warning(
                "SYNTHETIC FALLBACK USED: this run must not be reported as a real-dataset result. info=%s",
                self.bundle.info,
            )
        self.logger.info(
            "dataset_split train=%s val=%s test=%s val_split=%s split_seed=%s checkpoint_selection=best_val_accuracy",
            self.bundle.info.get("train_size"),
            self.bundle.info.get("val_size"),
            self.bundle.info.get("test_size"),
            self.bundle.info.get("val_split"),
            self.bundle.info.get("split_seed"),
        )
        if self.mode == "surrogate_baseline":
            self.logger.info("local_learning_modules_status=present_but_not_executed mode=surrogate_baseline")

        with (self.run_dir / "config_snapshot.json").open("w", encoding="utf-8") as handle:
            json.dump(self.config, handle, indent=2, ensure_ascii=False)

    @staticmethod
    def _resolve_device(requested: str) -> torch.device:
        requested = requested.lower()
        if requested == "cuda" and torch.cuda.is_available():
            return torch.device("cuda")
        return torch.device("cpu")

    def _configure_trainable_params(self) -> None:
        if self.mode == "surrogate_baseline":
            for parameter in self.model.parameters():
                parameter.requires_grad_(True)
            return

        if self.mode == "apical_three_factor":
            for layer in self.model.hidden_layers():
                for parameter in layer.parameters():
                    parameter.requires_grad_(False)
            for parameter in self.model.readout.parameters():
                parameter.requires_grad_(True)
            if hasattr(self.model, "stem"):
                for parameter in self.model.stem.parameters():
                    parameter.requires_grad_(bool(self.training_cfg.get("train_stem_with_grad_in_local_mode", True)))
            for parameter in self.model.feedback_projector.parameters():
                parameter.requires_grad_(bool(self.training_cfg.get("train_feedback", False)))
            return

        if self.mode == "hybrid":
            for parameter in self.model.parameters():
                parameter.requires_grad_(True)
            return

        raise ValueError(f"Unsupported training mode: {self.mode}")

    def _build_optimizer(self) -> torch.optim.Optimizer:
        params = [param for param in self.model.parameters() if param.requires_grad]
        optimizer_name = str(self.training_cfg.get("optimizer", "adam")).lower()
        lr = float(self.training_cfg.get("lr", 1e-3))
        weight_decay = float(self.training_cfg.get("weight_decay", 0.0))
        if optimizer_name == "sgd":
            return torch.optim.SGD(params, lr=lr, momentum=0.9, weight_decay=weight_decay)
        if optimizer_name == "adamw":
            return torch.optim.AdamW(params, lr=lr, weight_decay=weight_decay)
        return torch.optim.Adam(params, lr=lr, weight_decay=weight_decay)

    def _build_scheduler(self):
        scheduler_name = str(self.training_cfg.get("scheduler", "none")).lower()
        if scheduler_name in {"none", ""}:
            return None
        epochs = int(self.training_cfg["epochs"])
        warmup_epochs = int(self.training_cfg.get("warmup_epochs", 0))
        if scheduler_name == "cosine":
            cosine_epochs = max(epochs - warmup_epochs, 1)
            cosine = CosineAnnealingLR(
                self.optimizer,
                T_max=cosine_epochs,
                eta_min=float(self.training_cfg.get("lr", 1e-3)) * float(self.training_cfg.get("min_lr_ratio", 0.05)),
            )
            if warmup_epochs > 0:
                warmup = LinearLR(
                    self.optimizer,
                    start_factor=float(self.training_cfg.get("warmup_start_factor", 0.1)),
                    end_factor=1.0,
                    total_iters=warmup_epochs,
                )
                return SequentialLR(self.optimizer, schedulers=[warmup, cosine], milestones=[warmup_epochs])
            return cosine
        if scheduler_name == "step":
            return StepLR(
                self.optimizer,
                step_size=int(self.training_cfg.get("step_size", max(epochs // 3, 1))),
                gamma=float(self.training_cfg.get("step_gamma", 0.5)),
            )
        raise ValueError(f"Unsupported scheduler: {scheduler_name}")

    def _prepare_inputs(self, inputs: torch.Tensor) -> torch.Tensor:
        inputs = inputs.to(self.device)
        if inputs.ndim >= 3:
            inputs = inputs.transpose(0, 1)
        return inputs.float()

    def _prepare_targets(self, targets: torch.Tensor) -> torch.Tensor:
        return targets.to(self.device).long()

    def _compute_output_error(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        probabilities = torch.softmax(logits.detach(), dim=-1)
        return probabilities - one_hot(targets, logits.shape[-1])

    def _apply_local_updates(
        self,
        aux: dict[str, Any],
        modulatory,
        capture_trace: bool = False,
    ) -> tuple[dict[str, float], dict[str, torch.Tensor] | None]:
        if self.training_cfg.get("local_rule_mode", "full") == "none":
            return {"eligibility_norm": 0.0, "local_update_norm": 0.0}, None

        update_norms = []
        eligibility_norms = []
        trace_payload = None
        update_scale = float(self.training_cfg.get("local_update_scale", 1.0))
        layer_start = int(self.training_cfg.get("local_update_layer_start", 0))
        for layer_index, (layer, elig_module, cache, modulation) in enumerate(
            zip(
                self.model.hidden_layers(),
                self.model.eligibility_modules,
                aux["layer_caches"],
                modulatory,
            )
        ):
            if layer_index < layer_start:
                continue
            if not cache:
                continue
            traces = elig_module.compute_update(
                pre_seq=cache["pre"],
                soma_seq=cache["soma"],
                spike_seq=cache["spike"],
                basal_seq=cache["basal"],
                apical_seq=cache["apical"],
                modulatory_seq=modulation,
                capture_trace=capture_trace and trace_payload is None,
            )
            update_norms.append(self.local_rule.apply(layer, traces["update"] * update_scale))
            eligibility_norms.append(float(traces["eligibility_norm"].item()))
            if capture_trace and trace_payload is None and "eligibility_trace" in traces:
                trace_payload = {
                    "calcium_trace": traces["calcium_trace"],
                    "eligibility_trace": traces["eligibility_trace"],
                }
        return {
            "eligibility_norm": sum(eligibility_norms) / max(len(eligibility_norms), 1),
            "local_update_norm": sum(update_norms) / max(len(update_norms), 1),
        }, trace_payload

    def _step_batch(
        self,
        inputs: torch.Tensor,
        targets: torch.Tensor,
        train: bool,
        save_dynamics: bool = False,
        epoch: int = 0,
    ) -> tuple[dict[str, float], dict[str, Any], torch.Tensor, torch.Tensor, list[torch.Tensor] | None]:
        self.model.reset_state()
        if train:
            self.optimizer.zero_grad()

        record_free_phase = save_dynamics or self.mode == "surrogate_baseline"
        with torch.autocast(device_type=self.device.type, enabled=self.use_amp):
            logits, aux = self.model(inputs, record=record_free_phase)
            loss = self.criterion(logits, targets)
        local_stats = {"eligibility_norm": 0.0, "local_update_norm": 0.0, "grad_norm": 0.0, "grad_skipped": 0.0}
        modulatory = None

        if train:
            if self.use_amp:
                self.scaler.scale(loss).backward()
            else:
                loss.backward()
            grad_clip = float(self.training_cfg.get("grad_clip", 0.0))
            params_with_grad = [param for param in self.model.parameters() if param.requires_grad and param.grad is not None]
            if self.use_amp:
                self.scaler.unscale_(self.optimizer)
            finite_grads = True
            if params_with_grad:
                if grad_clip > 0:
                    grad_norm = clip_grad_norm_(params_with_grad, max_norm=grad_clip)
                else:
                    grad_norm = torch.linalg.vector_norm(torch.stack([param.grad.detach().norm() for param in params_with_grad]))
                local_stats["grad_norm"] = float(grad_norm.item())
                finite_grads = bool(torch.isfinite(grad_norm))
            if not finite_grads:
                for param in params_with_grad:
                    param.grad = None
                local_stats["grad_skipped"] = 1.0
                if self.use_amp:
                    self.scaler.update()
            else:
                if self.use_amp:
                    self.scaler.step(self.optimizer)
                    self.scaler.update()
                else:
                    self.optimizer.step()

            local_update_start_epoch = int(self.training_cfg.get("local_update_start_epoch", 1))
            if self.mode in {"apical_three_factor", "hybrid"} and epoch >= local_update_start_epoch and finite_grads:
                with torch.no_grad():
                    output_error = self._compute_output_error(logits, targets)
                    modulatory = self.model.project_apical_feedback(output_error, time_steps=inputs.shape[0])
                    self.model.reset_state()
                    _, teach_aux = self.model(inputs, modulatory=modulatory, record=True)
                    local_update_stats, trace_payload = self._apply_local_updates(
                        teach_aux,
                        modulatory,
                        capture_trace=save_dynamics,
                    )
                    local_stats.update(local_update_stats)
                    if trace_payload is not None:
                        teach_aux["trace_analysis"] = trace_payload
                    aux = teach_aux
        elif self.mode in {"apical_three_factor", "hybrid"}:
            with torch.no_grad():
                output_error = self._compute_output_error(logits, targets)
                modulatory = self.model.project_apical_feedback(output_error, time_steps=inputs.shape[0])
                self.model.reset_state()
                _, teach_aux = self.model(inputs, modulatory=modulatory, record=True)
                aux = teach_aux

        activity = summarize_activity(aux=aux, modulatory=modulatory, logits=logits, targets=targets)
        metrics = {
            "loss": float(loss.item()),
            "accuracy": accuracy_from_logits(logits, targets),
            **activity,
            **local_stats,
        }
        return metrics, aux, logits, targets, modulatory

    def _loader_for_split(self, split: str):
        split = split.lower()
        if split == "train":
            return self.bundle.train_loader
        if split == "val":
            return self.bundle.val_loader
        if split == "test":
            return self.bundle.test_loader
        raise ValueError(f"Unsupported split: {split}")

    def _run_epoch(self, epoch: int, split: str) -> tuple[dict[str, Any], dict[str, Any] | None]:
        split = split.lower()
        train = split == "train"
        loader = self._loader_for_split(split)
        self.model.train(train)
        enable_batch_logging = bool(self.training_cfg.get("enable_batch_logging", False))
        if self.device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(self.device)

        collected = []
        cached_artifact = None
        all_preds = []
        all_targets = []

        for batch_idx, (inputs, targets) in enumerate(loader):
            inputs_t = self._prepare_inputs(inputs)
            targets_t = self._prepare_targets(targets)
            save_dynamics = batch_idx == 0 and split == "val" and int(self.analysis_cfg.get("save_dynamics_examples", 0)) > 0
            metrics, aux, logits, targets_local, modulatory = self._step_batch(
                inputs=inputs_t,
                targets=targets_t,
                train=train,
                save_dynamics=save_dynamics,
                epoch=epoch,
            )
            collected.append(metrics)
            all_preds.append(logits.argmax(dim=-1).detach().cpu())
            all_targets.append(targets_local.detach().cpu())

            if save_dynamics:
                cached_artifact = build_dynamics_payload(
                    aux=aux,
                    modulatory=modulatory,
                    targets=targets_local,
                    num_examples=int(self.analysis_cfg.get("save_dynamics_examples", 1)),
                )

            if (
                train
                and enable_batch_logging
                and batch_idx % int(self.training_cfg.get("log_interval", 20)) == 0
            ):
                self.logger.info(
                    "epoch=%s batch=%s loss=%.4f acc=%.4f spike_rate=%.4f local=%.4f",
                    epoch,
                    batch_idx,
                    metrics["loss"],
                    metrics["accuracy"],
                    metrics["spike_rate"],
                    metrics["local_update_norm"],
                )

        averaged = {
            key: float(sum(item[key] for item in collected) / max(len(collected), 1))
            for key in collected[0].keys()
        }
        memory_mb = 0.0
        if self.device.type == "cuda":
            memory_mb = float(torch.cuda.max_memory_allocated(self.device) / (1024 ** 2))
            self.run_peak_memory_mb = max(self.run_peak_memory_mb, memory_mb)
        averaged["max_memory_mb"] = memory_mb
        preds = torch.cat(all_preds)
        targets = torch.cat(all_targets)
        averaged["confusion_matrix_sum"] = confusion_matrix(preds, targets, self.bundle.info["num_classes"])
        return averaged, cached_artifact

    def run(self) -> dict[str, Any]:
        epochs = int(self.training_cfg["epochs"])
        best_payload = None
        final_val_metrics = None
        for epoch in range(1, epochs + 1):
            train_metrics, _ = self._run_epoch(epoch=epoch, split="train")
            val_metrics, dynamics_artifact = self._run_epoch(epoch=epoch, split="val")
            final_val_metrics = val_metrics

            for split_name, metrics in (("train", train_metrics), ("val", val_metrics)):
                row = {
                    "epoch": epoch,
                    "split": split_name,
                    **{key: value for key, value in metrics.items() if key != "confusion_matrix_sum"},
                }
                self.metric_logger.write(row)

            self.logger.info(
                "epoch=%s lr=%.6f train_acc=%.4f val_acc=%.4f val_loss=%.4f train_grad=%.4f peak_mem_mb=%.1f",
                epoch,
                self.optimizer.param_groups[0]["lr"],
                train_metrics["accuracy"],
                val_metrics["accuracy"],
                val_metrics["loss"],
                train_metrics.get("grad_norm", 0.0),
                max(train_metrics.get("max_memory_mb", 0.0), val_metrics.get("max_memory_mb", 0.0)),
            )

            checkpoint_payload = {
                "epoch": epoch,
                "model_state": self.model.state_dict(),
                "optimizer_state": self.optimizer.state_dict(),
                "best_selection_split": "val",
                "val_accuracy": val_metrics["accuracy"],
                "config": self.config,
            }
            save_checkpoint(self.run_dir / "checkpoints" / "last.pt", checkpoint_payload)
            if val_metrics["accuracy"] > self.best_val_accuracy:
                self.best_val_accuracy = val_metrics["accuracy"]
                self.best_val_epoch = epoch
                self.best_val_metrics = val_metrics
                self.best_accuracy = self.best_val_accuracy
                best_payload = checkpoint_payload
                save_checkpoint(self.run_dir / "checkpoints" / "best.pt", checkpoint_payload)
                if dynamics_artifact is not None:
                    torch.save(dynamics_artifact, self.run_dir / "artifacts" / "dynamics.pt")
                    plot_dynamics_artifact(
                        self.run_dir / "artifacts" / "dynamics.pt",
                        self.run_dir / "figures" / "dynamics.png",
                    )
                torch.save(val_metrics["confusion_matrix_sum"], self.run_dir / "artifacts" / "val_confusion_matrix.pt")
            if self.scheduler is not None:
                self.scheduler.step()

        if final_val_metrics is None:
            final_val_metrics = {}
        final_test_metrics, _ = self._run_epoch(epoch=epochs, split="test")
        self.metric_logger.write(
            {
                "epoch": epochs,
                "split": "test_final",
                **{key: value for key, value in final_test_metrics.items() if key != "confusion_matrix_sum"},
            }
        )

        if best_payload is None:
            best_payload = load_checkpoint(self.run_dir / "checkpoints" / "last.pt", map_location=self.device)
        else:
            best_payload = load_checkpoint(self.run_dir / "checkpoints" / "best.pt", map_location=self.device)
        self.model.load_state_dict(best_payload["model_state"])
        test_at_best_metrics, _ = self._run_epoch(epoch=int(best_payload["epoch"]), split="test")
        self.metric_logger.write(
            {
                "epoch": int(best_payload["epoch"]),
                "split": "test_at_best_val",
                **{key: value for key, value in test_at_best_metrics.items() if key != "confusion_matrix_sum"},
            }
        )
        torch.save(
            test_at_best_metrics["confusion_matrix_sum"],
            self.run_dir / "artifacts" / "test_confusion_matrix_at_best_val.pt",
        )
        self.logger.info(
            "final_test_acc=%.4f best_val_epoch=%s best_val_acc=%.4f test_acc_at_best_val=%.4f",
            final_test_metrics["accuracy"],
            int(best_payload["epoch"]),
            self.best_val_accuracy,
            test_at_best_metrics["accuracy"],
        )

        plot_training_curves(self.run_dir / "metrics.csv", self.run_dir / "figures" / "training_curves.png")
        summary = {
            "experiment": self.experiment_cfg["name"],
            "seed": self.seed,
            "device": str(self.device),
            "dataset": self.dataset_cfg["name"],
            "model_family": self.model_cfg["family"],
            "compartment_type": self.model_cfg.get("compartment_type", "three"),
            "training_mode": self.mode,
            "best_accuracy": self.best_val_accuracy,
            "best_val_accuracy": self.best_val_accuracy,
            "best_val_epoch": int(best_payload["epoch"]),
            "test_accuracy_at_best_val": test_at_best_metrics["accuracy"],
            "final_val_accuracy": final_val_metrics.get("accuracy"),
            "final_test_accuracy": final_test_metrics["accuracy"],
            "best_val_spike_rate": None if self.best_val_metrics is None else self.best_val_metrics.get("spike_rate"),
            "best_val_energy_proxy": None if self.best_val_metrics is None else self.best_val_metrics.get("energy_proxy"),
            "test_spike_rate_at_best_val": test_at_best_metrics["spike_rate"],
            "test_energy_proxy_at_best_val": test_at_best_metrics["energy_proxy"],
            "final_test_spike_rate": final_test_metrics["spike_rate"],
            "final_test_energy_proxy": final_test_metrics["energy_proxy"],
            "train_size": self.bundle.info.get("train_size"),
            "val_size": self.bundle.info.get("val_size"),
            "test_size": self.bundle.info.get("test_size"),
            "val_split": self.bundle.info.get("val_split"),
            "split_seed": self.bundle.info.get("split_seed"),
            "fallback_used": bool(self.bundle.info.get("fallback_used", False)),
            "time_normalization": self.bundle.info.get("time_normalization"),
            "time_scale": self.bundle.info.get("time_scale"),
            "peak_memory_mb": self.run_peak_memory_mb,
        }
        with (self.run_dir / "summary.json").open("w", encoding="utf-8") as handle:
            json.dump(summary, handle, indent=2, ensure_ascii=False)
        print(f"Parameter dtype: {next(self.model.parameters()).dtype}")
        return summary
