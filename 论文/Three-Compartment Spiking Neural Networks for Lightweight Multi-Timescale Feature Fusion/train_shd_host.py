import argparse
from collections import Counter
from datetime import datetime
import json
import os

import torch
import torch.nn as nn
from tqdm import tqdm

from multicomp_cifar10.configs import SHDMultiCompartmentConfig
from multicomp_cifar10.datasets import build_shd_loaders
from multicomp_cifar10.models import SHDMultiCompartmentHost
from multicomp_cifar10.utils import set_seed


def load_json_if_exists(path):
    if not os.path.exists(path):
        return None
    try:
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    except (OSError, json.JSONDecodeError) as exc:
        print(f"Warning: failed to read JSON from {path}: {exc}")
        return None


def save_json_atomic(path, obj):
    tmp_path = f"{path}.tmp"
    with open(tmp_path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)
    os.replace(tmp_path, path)


def mean_or_none(values):
    if not values:
        return None
    return float(sum(values) / len(values))


def parse_optional_float(value):
    if value is None:
        return None
    text = str(value).strip().lower()
    if text in {"none", "null"}:
        return None
    return float(value)


def format_count_summary(counter: Counter) -> str:
    if not counter:
        return "empty"
    return ", ".join(f"{key}:{counter[key]}" for key in sorted(counter))


def summarize_dataset_targets(dataset):
    counts = Counter()
    for _, target in dataset:
        counts[int(target)] += 1
    return counts


@torch.no_grad()
def evaluate(model, loader, device, return_pred_hist: bool = False):
    prev_training = model.training
    model.eval()
    correct = 0
    total = 0
    rate_list = []
    loss_list = []
    pred_hist = Counter()
    criterion = nn.CrossEntropyLoss()

    for spikes, targets in loader:
        spikes = spikes.to(device)
        targets = targets.to(device)
        logits, aux = model(spikes)
        loss = criterion(logits, targets)
        pred = logits.argmax(dim=1)
        correct += pred.eq(targets).sum().item()
        total += targets.size(0)
        loss_list.append(loss.item())
        pred_hist.update(int(x) for x in pred.detach().cpu().tolist())
        if isinstance(aux, dict) and "hidden_rate" in aux:
            rate_list.append(float(aux["hidden_rate"].mean().item()))

    acc = 100.0 * correct / max(total, 1)
    mean_rate = mean_or_none(rate_list) or 0.0
    mean_loss = mean_or_none(loss_list) or 0.0
    if prev_training:
        model.train()
    if return_pred_hist:
        return acc, mean_rate, mean_loss, pred_hist
    return acc, mean_rate, mean_loss


def save_checkpoint(path, epoch, model, optimizer, scheduler, best_val_acc, cfg):
    torch.save(
        {
            "epoch": int(epoch),
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict() if scheduler is not None else None,
            "best_val_acc": float(best_val_acc),
            "config": cfg.to_dict(),
        },
        path,
    )


def build_eval_loader_from_dataset(dataset, cfg):
    return torch.utils.data.DataLoader(
        dataset,
        batch_size=int(cfg.batch_size),
        shuffle=False,
        num_workers=int(cfg.num_workers),
        pin_memory=bool(str(cfg.device).startswith("cuda")),
        persistent_workers=bool(int(cfg.num_workers) > 0),
    )


def build_parser():
    cfg_defaults = SHDMultiCompartmentConfig()
    parser = argparse.ArgumentParser(description="Train the SHD multi-compartment host.")
    parser.add_argument("--data_root", type=str, default=cfg_defaults.data_root)
    parser.add_argument("--save_dir", type=str, default=cfg_defaults.save_dir)
    parser.add_argument("--epochs", type=int, default=cfg_defaults.epochs)
    parser.add_argument("--batch_size", type=int, default=cfg_defaults.batch_size)
    parser.add_argument("--T", type=int, default=cfg_defaults.T)
    parser.add_argument("--feature_dim", type=int, default=cfg_defaults.feature_dim)
    parser.add_argument("--hidden_dim", type=int, default=cfg_defaults.hidden_dim)
    parser.add_argument("--lr", type=float, default=cfg_defaults.lr)
    parser.add_argument("--weight_decay", type=float, default=cfg_defaults.weight_decay)
    parser.add_argument("--num_workers", type=int, default=cfg_defaults.num_workers)
    parser.add_argument("--seed", type=int, default=cfg_defaults.seed)
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--amp", action="store_true")
    parser.add_argument("--dt", type=float, default=cfg_defaults.dt)
    parser.add_argument("--input_channels", type=int, default=cfg_defaults.input_channels)
    parser.add_argument("--num_classes", type=int, default=cfg_defaults.num_classes)
    parser.add_argument("--val_split", type=float, default=cfg_defaults.val_split)
    parser.add_argument("--spike_encoding", type=str, choices=("binary", "count"), default=cfg_defaults.spike_encoding)
    parser.add_argument(
        "--sample_duration_ms",
        type=parse_optional_float,
        default=cfg_defaults.sample_duration_ms,
        help="Use a float for fixed-duration binning, or `none` for adaptive per-sample normalization.",
    )
    parser.add_argument("--input_frontend_type", type=str, choices=("identity", "linear"), default=cfg_defaults.input_frontend_type)
    parser.add_argument("--input_dropout", type=float, default=cfg_defaults.input_dropout)
    parser.add_argument("--input_norm_type", type=str, choices=("none", "layernorm"), default=cfg_defaults.input_norm_type)
    parser.add_argument("--label_smoothing", type=float, default=cfg_defaults.label_smoothing)
    parser.add_argument("--slow_alpha", type=float, default=cfg_defaults.slow_alpha)
    parser.add_argument("--tau_out", type=float, default=cfg_defaults.tau_out)
    parser.add_argument("--out_v_th", type=float, default=cfg_defaults.out_v_th)
    parser.add_argument(
        "--readout_mode",
        type=str,
        choices=("hybrid", "spike", "voltage", "voltage_sum", "compartment_fusion"),
        default=cfg_defaults.readout_mode,
    )
    parser.add_argument("--hybrid_spike_weight", type=float, default=cfg_defaults.hybrid_spike_weight)
    parser.add_argument(
        "--compartment_fusion_state_mode",
        type=str,
        choices=("all", "v_soma_only", "v_dist_only", "ca_only", "spike_count_only"),
        default=cfg_defaults.compartment_fusion_state_mode,
    )
    parser.add_argument(
        "--normalize_compartment_fusion_features",
        dest="normalize_compartment_fusion_features",
        action="store_true",
    )
    parser.add_argument(
        "--no_normalize_compartment_fusion_features",
        dest="normalize_compartment_fusion_features",
        action="store_false",
    )
    parser.add_argument("--train_subset_size", type=int, default=cfg_defaults.train_subset_size)
    parser.add_argument("--val_subset_size", type=int, default=cfg_defaults.val_subset_size)
    parser.add_argument("--test_subset_size", type=int, default=cfg_defaults.test_subset_size)
    parser.add_argument("--nmda_tau", type=float, default=cfg_defaults.nmda_tau)
    parser.add_argument("--nmda_alpha", type=float, default=cfg_defaults.nmda_alpha)
    parser.add_argument("--nmda_init_g", type=float, default=cfg_defaults.nmda_init_g)
    parser.add_argument("--nmda_ca_coupling", type=float, default=cfg_defaults.nmda_ca_coupling)
    parser.add_argument("--compartment_max_sub_dt", type=float, default=cfg_defaults.compartment_max_sub_dt)
    parser.add_argument("--grad_clip", type=float, default=cfg_defaults.grad_clip)
    parser.add_argument("--shd_fast_input_scale", type=float, default=cfg_defaults.shd_fast_input_scale)
    parser.add_argument("--shd_slow_input_scale", type=float, default=cfg_defaults.shd_slow_input_scale)
    parser.add_argument("--disable_recurrence_for_debug", action="store_true")
    parser.add_argument("--debug_linear_probe_on_input", action="store_true")
    parser.add_argument("--debug_linear_probe_on_hidden_input", action="store_true")
    parser.add_argument("--debug_probe_true_compartment_state", action="store_true")
    parser.add_argument(
        "--probe_state_mode",
        type=str,
        choices=("all", "v_soma_only", "v_dist_only", "ca_only", "spike_count_only"),
        default=cfg_defaults.probe_state_mode,
    )
    parser.add_argument("--normalize_compartment_probe_features", action="store_true")
    parser.set_defaults(
        normalize_compartment_fusion_features=cfg_defaults.normalize_compartment_fusion_features,
    )
    return parser


def config_from_args(args):
    cfg = SHDMultiCompartmentConfig()
    cfg.data_root = args.data_root
    cfg.save_dir = args.save_dir
    cfg.epochs = int(args.epochs)
    cfg.batch_size = int(args.batch_size)
    cfg.T = int(args.T)
    cfg.feature_dim = int(args.feature_dim)
    cfg.hidden_dim = int(args.hidden_dim)
    cfg.lr = float(args.lr)
    cfg.weight_decay = float(args.weight_decay)
    cfg.num_workers = int(args.num_workers)
    cfg.seed = int(args.seed)
    cfg.dt = float(args.dt)
    cfg.input_channels = int(args.input_channels)
    cfg.num_classes = int(args.num_classes)
    cfg.n_output = int(args.num_classes)
    cfg.val_split = float(args.val_split)
    cfg.spike_encoding = str(args.spike_encoding)
    cfg.sample_duration_ms = None if args.sample_duration_ms is None else float(args.sample_duration_ms)
    cfg.input_frontend_type = str(args.input_frontend_type)
    cfg.input_dropout = float(args.input_dropout)
    cfg.input_norm_type = str(args.input_norm_type)
    cfg.label_smoothing = float(args.label_smoothing)
    cfg.slow_alpha = float(args.slow_alpha)
    cfg.tau_out = float(args.tau_out)
    cfg.out_v_th = float(args.out_v_th)
    cfg.readout_mode = str(args.readout_mode)
    cfg.hybrid_spike_weight = float(args.hybrid_spike_weight)
    cfg.compartment_fusion_state_mode = str(args.compartment_fusion_state_mode)
    cfg.normalize_compartment_fusion_features = bool(args.normalize_compartment_fusion_features)
    cfg.train_subset_size = args.train_subset_size
    cfg.val_subset_size = args.val_subset_size
    cfg.test_subset_size = args.test_subset_size
    cfg.nmda_tau = float(args.nmda_tau)
    cfg.nmda_alpha = float(args.nmda_alpha)
    cfg.nmda_init_g = float(args.nmda_init_g)
    cfg.nmda_ca_coupling = float(args.nmda_ca_coupling)
    cfg.compartment_max_sub_dt = float(args.compartment_max_sub_dt)
    cfg.grad_clip = float(args.grad_clip)
    cfg.shd_fast_input_scale = float(args.shd_fast_input_scale)
    cfg.shd_slow_input_scale = float(args.shd_slow_input_scale)
    cfg.disable_recurrence_for_debug = bool(args.disable_recurrence_for_debug)
    cfg.debug_linear_probe_on_input = bool(args.debug_linear_probe_on_input)
    cfg.debug_linear_probe_on_hidden_input = bool(args.debug_linear_probe_on_hidden_input)
    cfg.debug_probe_true_compartment_state = bool(args.debug_probe_true_compartment_state)
    cfg.probe_state_mode = str(args.probe_state_mode)
    cfg.normalize_compartment_probe_features = bool(args.normalize_compartment_probe_features)
    if sum(
        int(flag)
        for flag in (
            cfg.debug_linear_probe_on_input,
            cfg.debug_linear_probe_on_hidden_input,
            cfg.debug_probe_true_compartment_state,
        )
    ) > 1:
        raise ValueError(
            "Only one of --debug_linear_probe_on_input, --debug_linear_probe_on_hidden_input, "
            "or --debug_probe_true_compartment_state can be enabled."
        )
    if args.device is not None:
        cfg.device = args.device
    return cfg


def get_grad_norm(parameter):
    if parameter is None or parameter.grad is None:
        return None
    return float(parameter.grad.detach().norm().item())


def print_first_batch_target_diagnostics(targets, train_dataset=None, tiny_subset_probe: bool = False):
    target_list = [int(x) for x in targets.detach().cpu().tolist()]
    target_counter = Counter(target_list)
    print(f"[Diag] first_batch targets={target_list}")
    print(f"[Diag] first_batch unique_targets={sorted(target_counter)} | counts={format_count_summary(target_counter)}")
    if tiny_subset_probe and train_dataset is not None:
        subset_counter = summarize_dataset_targets(train_dataset)
        print(f"[Diag] tiny_subset train_label_hist={format_count_summary(subset_counter)}")


def print_first_batch_logit_diagnostics(logits, pred):
    pred_unique = sorted(set(int(x) for x in pred.detach().cpu().tolist()))
    print(
        f"[Diag] first_batch logits mean={float(logits.mean().item()):.6f} "
        f"std={float(logits.std().item()):.6f} max_abs={float(logits.abs().max().item()):.6f} "
        f"| pred_unique={pred_unique}"
    )


def print_fusion_feature_stats(aux):
    stats = aux.get("fusion_feature_stats")
    if not isinstance(stats, dict):
        return
    print(
        f"[Diag] fusion_feature mean={float(stats['mean']):.6f} "
        f"std={float(stats['std']):.6f} max_abs={float(stats['max_abs']):.6f}"
    )


def print_probe_state_stats(aux):
    state_stats = aux.get("probe_state_stats")
    if not isinstance(state_stats, dict):
        return
    for name, tensor in state_stats.items():
        print(
            f"[Diag] {name} mean={float(tensor.mean().item()):.6f} "
            f"std={float(tensor.std().item()):.6f} max_abs={float(tensor.abs().max().item()):.6f}"
        )


def print_core_state_stats(aux):
    state_stats = aux.get("state_stats")
    if not isinstance(state_stats, dict):
        return
    for name in ("I_fast", "I_slow", "V_soma", "V_dist", "Ca_dist_local", "spike_count"):
        stats = state_stats.get(name)
        if not isinstance(stats, dict):
            continue
        print(
            f"[Diag] {name} mean={float(stats['mean']):.6f} "
            f"std={float(stats['std']):.6f} max_abs={float(stats['max_abs']):.6f}"
        )


def get_expected_grad_param_names(model):
    if getattr(model, "debug_linear_probe_on_input", False):
        return [
            "debug_input_probe.weight",
            "debug_input_probe.bias",
        ]
    if getattr(model, "debug_linear_probe_on_hidden_input", False):
        return [
            "W_in_fast",
            "W_in_slow",
            "debug_hidden_probe.weight",
            "debug_hidden_probe.bias",
        ]
    if getattr(model, "debug_probe_true_compartment_state", False):
        expected = [
            "W_in_fast",
            "W_in_slow",
            "debug_compartment_probe.weight",
            "debug_compartment_probe.bias",
        ]
        if getattr(model, "input_proj", None) is not None:
            expected.append("input_proj.weight")
        return expected
    if getattr(model, "readout_mode", "") == "compartment_fusion":
        expected = [
            "W_in_fast",
            "W_in_slow",
            "compartment_fusion_head.weight",
            "compartment_fusion_head.bias",
        ]
        if getattr(model, "input_proj", None) is not None:
            expected.append("input_proj.weight")
        return expected
    expected = [
        "W_in_fast",
        "W_in_slow",
        "W_out",
    ]
    if getattr(model, "input_proj", None) is not None:
        expected.append("input_proj.weight")
    return expected


def print_grad_norm_diagnostics(model):
    grad_items = {
        "W_in_fast": get_grad_norm(getattr(model, "W_in_fast", None)),
        "W_in_slow": get_grad_norm(getattr(model, "W_in_slow", None)),
        "W_out": get_grad_norm(getattr(model, "W_out", None)),
        "debug_input_probe.weight": None,
        "debug_input_probe.bias": None,
        "debug_hidden_probe.weight": None,
        "debug_hidden_probe.bias": None,
        "debug_compartment_probe.weight": None,
        "debug_compartment_probe.bias": None,
        "compartment_fusion_head.weight": None,
        "compartment_fusion_head.bias": None,
    }
    input_proj = getattr(model, "input_proj", None)
    if input_proj is not None and hasattr(input_proj, "weight"):
        grad_items["input_proj.weight"] = get_grad_norm(input_proj.weight)
    debug_input_probe = getattr(model, "debug_input_probe", None)
    if debug_input_probe is not None:
        grad_items["debug_input_probe.weight"] = get_grad_norm(debug_input_probe.weight)
        grad_items["debug_input_probe.bias"] = get_grad_norm(debug_input_probe.bias)
    debug_hidden_probe = getattr(model, "debug_hidden_probe", None)
    if debug_hidden_probe is not None:
        grad_items["debug_hidden_probe.weight"] = get_grad_norm(debug_hidden_probe.weight)
        grad_items["debug_hidden_probe.bias"] = get_grad_norm(debug_hidden_probe.bias)
    debug_compartment_probe = getattr(model, "debug_compartment_probe", None)
    if debug_compartment_probe is not None:
        grad_items["debug_compartment_probe.weight"] = get_grad_norm(debug_compartment_probe.weight)
        grad_items["debug_compartment_probe.bias"] = get_grad_norm(debug_compartment_probe.bias)
    compartment_fusion_head = getattr(model, "compartment_fusion_head", None)
    if compartment_fusion_head is not None:
        grad_items["compartment_fusion_head.weight"] = get_grad_norm(compartment_fusion_head.weight)
        grad_items["compartment_fusion_head.bias"] = get_grad_norm(compartment_fusion_head.bias)
    expected_names = get_expected_grad_param_names(model)
    actual_names = [name for name, norm in grad_items.items() if norm is not None]
    branch_name = getattr(model, "debug_branch_name", "main")
    print(f"[GradDiag] branch={branch_name}")
    print(f"[GradDiag] expected_grad_params={', '.join(expected_names)}")
    print(f"[GradDiag] actual_grad_params={', '.join(actual_names) if actual_names else 'none'}")
    for name, norm in grad_items.items():
        if norm is None:
            if name in expected_names:
                print(f"[GradDiag] {name}=None")
                print(f"Warning: missing gradient for expected parameter {name} on this batch.")
        else:
            print(f"[GradDiag] {name}={norm:.6e}")
            if norm < 1e-8:
                print(f"Warning: near-zero gradient detected for {name}.")


def main():
    parser = build_parser()
    args = parser.parse_args()
    cfg = config_from_args(args)

    os.makedirs(cfg.save_dir, exist_ok=True)
    cfg_path = os.path.join(cfg.save_dir, "config.json")
    history_path = os.path.join(cfg.save_dir, "history.json")
    best_ckpt_path = os.path.join(cfg.save_dir, "best_host.pt")
    last_ckpt_path = os.path.join(cfg.save_dir, "last.pt")
    resume_meta_path = os.path.join(cfg.save_dir, "resume_meta.json")

    set_seed(cfg.seed)
    save_json_atomic(cfg_path, cfg.to_dict())

    print(
        "[SHD] recommended first-pass defaults: fixed duration, count encoding, "
        "compartment fusion readout, no input normalization, and conservative SHD input scaling."
    )

    loaders = build_shd_loaders(cfg)
    print(
        f"[Data] train={loaders.train_size} val={loaders.val_size} test={loaders.test_size} "
        f"| encoding={cfg.spike_encoding} | T={cfg.T} | C={cfg.input_channels}"
    )
    print(
        f"[SHD] input_frontend_type={cfg.input_frontend_type} | feature_dim={cfg.feature_dim} "
        f"| input_channels={cfg.input_channels}"
    )
    print(
        f"[SHD] input_norm_type={cfg.input_norm_type} | readout_mode={cfg.readout_mode} "
        f"| sample_duration_ms={cfg.sample_duration_ms}"
    )
    print(
        f"[SHD] compartment_fusion_state_mode={cfg.compartment_fusion_state_mode} "
        f"| normalize_compartment_fusion_features={cfg.normalize_compartment_fusion_features}"
    )
    print(
        f"[SHD] shd_fast_input_scale={cfg.shd_fast_input_scale} "
        f"| shd_slow_input_scale={cfg.shd_slow_input_scale}"
    )
    print(f"[SHD] disable_recurrence_for_debug={cfg.disable_recurrence_for_debug}")
    if cfg.train_subset_size is not None or cfg.val_subset_size is not None or cfg.test_subset_size is not None:
        print(
            f"[SHD] subset_sizes train={cfg.train_subset_size} val={cfg.val_subset_size} test={cfg.test_subset_size}"
        )
    tiny_subset_probe = bool(cfg.train_subset_size is not None and int(cfg.train_subset_size) <= 512)
    if tiny_subset_probe:
        print("[SHD] tiny-subset overfit probe mode is active.")
    if int(cfg.hidden_dim) > 256:
        print("[SHD] hint: for first-pass SHD learnability debugging, try hidden_dim=256.")
    if cfg.debug_linear_probe_on_input:
        print("[SHD] debug_linear_probe_on_input=True")
    if cfg.debug_linear_probe_on_hidden_input:
        print("[SHD] debug_linear_probe_on_hidden_input=True")
    if cfg.debug_probe_true_compartment_state:
        print("[SHD] debug_probe_true_compartment_state=True")
        print(f"[SHD] probe_state_mode={cfg.probe_state_mode}")
        print(
            f"[SHD] normalize_compartment_probe_features={cfg.normalize_compartment_probe_features}"
        )
        print(
            "[SHD] true-compartment probe tip: try shd_fast_input_scale/shd_slow_input_scale in "
            "{0.1, 0.25, 0.5, 1.0} and normalize_compartment_probe_features=True."
        )

    model = SHDMultiCompartmentHost(cfg).to(cfg.device)
    if getattr(model, "debug_linear_probe_on_hidden_input", False):
        print(f"[SHD] hidden_probe_path={model.debug_hidden_probe_path}")
    if getattr(model, "debug_probe_true_compartment_state", False):
        print(f"[SHD] probe_state_sources={','.join(model.debug_compartment_probe_sources)}")
    if getattr(model, "readout_mode", "") == "compartment_fusion":
        print(f"[SHD] compartment_fusion_state_sources={','.join(model.compartment_fusion_state_sources)}")

    criterion = nn.CrossEntropyLoss(label_smoothing=cfg.label_smoothing)
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=cfg.epochs)
    train_eval_loader = build_eval_loader_from_dataset(loaders.train_loader.dataset, cfg)

    device_type = "cuda" if str(cfg.device).startswith("cuda") else "cpu"
    use_amp = bool(args.amp and device_type == "cuda")
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    start_epoch = 0
    best_val_acc = -1.0
    history = []
    if args.resume and os.path.exists(last_ckpt_path):
        loaded_history = load_json_if_exists(history_path)
        if isinstance(loaded_history, list):
            history = loaded_history
        ckpt = torch.load(last_ckpt_path, map_location=cfg.device)
        model.load_state_dict(ckpt["model"])
        optimizer.load_state_dict(ckpt["optimizer"])
        if ckpt.get("scheduler") is not None:
            scheduler.load_state_dict(ckpt["scheduler"])
        start_epoch = int(ckpt["epoch"])
        best_val_acc = float(ckpt.get("best_val_acc", -1.0))
        resume_meta = {
            "resumed_from_ckpt": os.path.abspath(last_ckpt_path),
            "resumed_from_epoch": start_epoch,
            "previous_best_val_acc": best_val_acc,
            "timestamp": datetime.now().isoformat(timespec="seconds"),
        }
        save_json_atomic(resume_meta_path, resume_meta)
        print(f"Resumed from epoch={start_epoch}")
    elif args.resume:
        print(f"Warning: resume requested but checkpoint not found at {last_ckpt_path}; starting a fresh run.")

    for epoch in range(start_epoch, cfg.epochs):
        model.train()

        correct = 0
        total = 0
        loss_meter = 0.0
        rate_meter = 0.0

        pbar = tqdm(loaders.train_loader, desc=f"Epoch {epoch + 1}/{cfg.epochs}")
        for batch_idx, (spikes, targets) in enumerate(pbar):
            spikes = spikes.to(cfg.device)
            targets = targets.to(cfg.device)

            optimizer.zero_grad(set_to_none=True)

            with torch.amp.autocast(device_type=device_type, enabled=use_amp):
                logits, aux = model(spikes)
                loss = criterion(logits, targets)

            if use_amp:
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
                scaler.step(optimizer)
                scaler.update()
            else:
                loss.backward()
                if epoch == start_epoch and batch_idx < 3:
                    print_grad_norm_diagnostics(model)
                torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
                optimizer.step()

            if use_amp and epoch == start_epoch and batch_idx < 3:
                print_grad_norm_diagnostics(model)

            pred = logits.argmax(dim=1)
            if epoch == start_epoch and batch_idx == 0:
                print_first_batch_target_diagnostics(
                    targets,
                    train_dataset=loaders.train_loader.dataset,
                    tiny_subset_probe=tiny_subset_probe,
                )
                print_first_batch_logit_diagnostics(logits, pred)
                if cfg.readout_mode == "compartment_fusion":
                    print_fusion_feature_stats(aux)
                if cfg.debug_probe_true_compartment_state:
                    print_probe_state_stats(aux)
                    print_core_state_stats(aux)
            correct += pred.eq(targets).sum().item()
            total += targets.size(0)
            loss_meter += loss.item() * targets.size(0)
            rate_meter += aux["hidden_rate"].mean().item() * targets.size(0)

            pbar.set_postfix(
                {
                    "loss": f"{loss_meter / max(total, 1):.4f}",
                    "acc": f"{100.0 * correct / max(total, 1):.2f}%",
                    "rate": f"{rate_meter / max(total, 1):.4f}",
                    "lr": f"{optimizer.param_groups[0]['lr']:.2e}",
                }
            )

        scheduler.step()
        train_eval_acc = None
        train_eval_rate = None
        train_eval_loss = None
        train_pred_hist = None
        if tiny_subset_probe:
            train_eval_acc, train_eval_rate, train_eval_loss, train_pred_hist = evaluate(
                model,
                train_eval_loader,
                cfg.device,
                return_pred_hist=True,
            )
        val_acc, val_rate, val_loss = evaluate(model, loaders.val_loader, cfg.device)
        test_acc, test_rate, test_loss = evaluate(model, loaders.test_loader, cfg.device)

        history.append(
            {
                "epoch": epoch + 1,
                "train_acc": 100.0 * correct / max(total, 1),
                "train_loss": loss_meter / max(total, 1),
                "train_rate": rate_meter / max(total, 1),
                "train_eval_acc": train_eval_acc,
                "train_eval_loss": train_eval_loss,
                "train_eval_rate": train_eval_rate,
                "val_acc": val_acc,
                "val_loss": val_loss,
                "val_rate": val_rate,
                "test_acc": test_acc,
                "test_loss": test_loss,
                "test_rate": test_rate,
            }
        )
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            save_checkpoint(best_ckpt_path, epoch + 1, model, optimizer, scheduler, best_val_acc, cfg)
        save_json_atomic(history_path, history)
        save_checkpoint(last_ckpt_path, epoch + 1, model, optimizer, scheduler, best_val_acc, cfg)

        print(
            f"[Epoch {epoch + 1:03d}] train_acc={100.0 * correct / max(total, 1):.2f}% | "
            f"val_acc={val_acc:.2f}% | "
            f"test_acc={test_acc:.2f}% | "
            f"hidden_rate={test_rate:.4f} | "
            f"train_loss={loss_meter / max(total, 1):.4f} | "
            f"val_loss={val_loss:.4f} | "
            f"test_loss={test_loss:.4f} | "
            f"best_val={best_val_acc:.2f}%"
        )
        if tiny_subset_probe and train_eval_acc is not None:
            print(
                f"[Epoch {epoch + 1:03d}] train_eval_acc={train_eval_acc:.2f}% "
                f"| train_eval_loss={train_eval_loss:.4f} | train_eval_rate={train_eval_rate:.4f}"
            )
            print(f"[Epoch {epoch + 1:03d}] train_pred_hist={format_count_summary(train_pred_hist)}")

    print(f"\nSaved best checkpoint to: {best_ckpt_path}")
    print(f"Saved last checkpoint to: {last_ckpt_path}")


if __name__ == "__main__":
    main()
