"""联合损失、批次训练和逐样本统计。"""

import math

import torch
import torch.nn.functional as F


def joint_loss(scores, targets, stats, cfg):
    if cfg.task == "mse_onehot":
        labels = F.one_hot(targets, scores.shape[-1]).to(scores.dtype)
        task = F.mse_loss(scores, labels)
    elif cfg.task == "cross_entropy":
        task = F.cross_entropy(scores, targets)
    elif cfg.task == "regression":
        if targets.shape != scores.shape:
            raise ValueError("回归标签与网络输出的形状应一致")
        task = F.mse_loss(scores, targets.to(scores.dtype))
    else:
        raise ValueError(f"未知任务类型: {cfg.task}")

    loss = task
    if cfg.variant == "gated":
        loss = loss + cfg.lambda_energy * stats["activity"] + cfg.lambda_deficit * stats["deficit"]
    return loss, task


def event_rates(stats):
    """用累计量计算比率。幅值衰减与事件数量变化分别统计。"""
    n = stats["neurons"]
    candidates = stats["candidates"]
    return {
        "candidate_rate": candidates / n,
        "output_rate": stats["output_count"] / n,
        "modulated_fraction": stats["modulated_count"] / candidates if candidates else 0.0,
        "attenuation": 1 - stats["output_mass"] / candidates if candidates else 0.0,
    }


def run_epoch(model, loader, device, optimizer=None, scaler=None):
    training = optimizer is not None
    model.train(training)
    totals = {}
    size = 0
    amp = scaler is not None and scaler.is_enabled()
    with torch.set_grad_enabled(training):
        for x, targets in loader:
            x = x.to(device, non_blocking=True)
            targets = targets.to(device, non_blocking=True)
            if training:
                optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, enabled=amp):
                scores, stats = model(x)
                loss, task = joint_loss(scores, targets, stats, model.cfg)
            if not torch.isfinite(loss):
                raise FloatingPointError("联合损失不是有限值")
            if training:
                if amp:
                    scaler.scale(loss).backward()
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    loss.backward()
                    optimizer.step()

            batch = x.shape[0]
            size += batch
            stats.update(loss=loss, task_loss=task)
            if model.cfg.task != "regression":
                stats["accuracy_pct"] = (scores.argmax(1) == targets).float().mean() * 100
            for key, tensor in stats.items():
                value = tensor.detach().double()
                if key == "atp_min":
                    totals[key] = torch.minimum(totals.get(key, value), value)
                else:
                    totals[key] = totals.get(key, 0) + value * batch

    if not size:
        raise ValueError("没有可处理的批次，请检查数据量与批次大小")
    result = {k: v.item() / (1 if k == "atp_min" else size) for k, v in totals.items()}
    if not all(math.isfinite(v) for v in result.values()):
        raise FloatingPointError("活动统计含非有限值")
    return {**result, **event_rates(result), "samples": size}


@torch.inference_mode()
def predict(model, image):
    model.eval()
    scores, stats = model(image.unsqueeze(0).to(next(model.parameters()).device))
    values = {key: tensor.item() for key, tensor in stats.items()}
    return {"class_id": scores[0].argmax().item(), "scores": scores[0].tolist(),
            "stats": {**values, **event_rates(values)}}
