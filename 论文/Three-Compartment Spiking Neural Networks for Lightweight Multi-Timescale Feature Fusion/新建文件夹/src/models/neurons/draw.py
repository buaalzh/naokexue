import sys
import os

current_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.dirname(os.path.dirname(os.path.dirname(current_dir)))
sys.path.insert(0, project_root)

import json
import torch
import matplotlib.pyplot as plt
import numpy as np

plt.rcParams['font.family'] = 'Times New Roman'
plt.rcParams.update({'font.size': 16})

from src.datasets import build_dataloaders
from src.models.networks import build_model

# 1. 加载 config
config_path = "C:/Postgraduate/TC-SNN_lightweight/multicomp_cifar10_pkg-2/新建文件夹/results/shd_three_surrogate_timestep128_cleanval_ls001_e80_2_seed0_20260428_135614/config_snapshot.json"

with open(config_path, "r") as f:
    config = json.load(f)

dataset_cfg = config["dataset"]
model_cfg = config["model"]
training_cfg = config["training"]

# 2. 构建数据加载器
bundle = build_dataloaders(dataset_cfg)
test_loader = bundle.test_loader

# 3. 构建模型
model_cfg["input_dim"] = bundle.info["input_dim"]
model_cfg["num_classes"] = bundle.info["num_classes"]
model_cfg["local_rule_mode"] = training_cfg.get("local_rule_mode", "full")
model_cfg["feedback_mode"] = training_cfg.get("feedback_mode", model_cfg.get("feedback_mode", "fixed"))

model = build_model(model_cfg, bundle.info)

# 4. 加载权重
checkpoint_path = "C:/Postgraduate/TC-SNN_lightweight/multicomp_cifar10_pkg-2/新建文件夹/results/shd_three_surrogate_timestep128_cleanval_ls001_e80_2_seed0_20260428_135614/checkpoints/best.pt"
checkpoint = torch.load(checkpoint_path, map_location="cpu")
if "model_state" in checkpoint:
    model.load_state_dict(checkpoint["model_state"])
else:
    model.load_state_dict(checkpoint)

model.eval()
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model.to(device)

# 5. 寻找第一个正确和第一个错误样本
modulatory = None
first_correct_input = None
first_wrong_input = None
first_correct_target = None
first_wrong_target = None
first_correct_pred = None
first_wrong_pred = None

with torch.no_grad():
    for inputs, targets in test_loader:
        inputs = inputs.transpose(0, 1).to(device)  # [T, B, D]
        targets = targets.to(device)
        logits, _ = model(inputs, record=False)
        preds = logits.argmax(dim=-1)

        for b in range(inputs.shape[1]):
            input_sample = inputs[:, b:b+1, :]
            target = targets[b].item()
            pred = preds[b].item()
            if pred == target:
                if first_correct_input is None:
                    first_correct_input = input_sample
                    first_correct_target = target
                    first_correct_pred = pred
            else:
                if first_wrong_input is None:
                    first_wrong_input = input_sample
                    first_wrong_target = target
                    first_wrong_pred = pred
        if first_correct_input is not None and first_wrong_input is not None:
            break

print(f"Correct sample: target={first_correct_target}, pred={first_correct_pred}")
print(f"Wrong sample:   target={first_wrong_target}, pred={first_wrong_pred}")

# 6. 定义提取 traces 的函数
def get_traces(model, input_tensor, layer_idx=0, neuron_idx=34):
    with torch.no_grad():
        _, cache = model(input_tensor, modulatory=None, record=True)
    layer_caches = cache['layer_caches']
    layer_cache = layer_caches[layer_idx]
    basal = layer_cache['basal'][:, 0, neuron_idx].cpu().numpy()
    apical = layer_cache['apical'][:, 0, neuron_idx].cpu().numpy()
    return basal, apical

# 7. 提取 neuron 34 和 neuron 0 的 basal/apical
neuron_indices = [0, 34]
traces = {}
for ni in neuron_indices:
    basal_c, apical_c = get_traces(model, first_correct_input, layer_idx=0, neuron_idx=ni)
    basal_w, apical_w = get_traces(model, first_wrong_input, layer_idx=0, neuron_idx=ni)
    traces[ni] = {'correct': (basal_c, apical_c), 'wrong': (basal_w, apical_w)}

# 8. 绘制 2x2 子图
fig, axes = plt.subplots(2, 2, figsize=(12, 8), sharex=True, sharey='row')

# 第一行：neuron 0，第二行：neuron 34
for row, ni in enumerate(neuron_indices):
    basal_c, apical_c = traces[ni]['correct']
    basal_w, apical_w = traces[ni]['wrong']
    
    # 正确样本子图（左列）
    ax_correct = axes[row, 0]
    ax_correct.plot(basal_c, label='Basal (fast)', linewidth=1.5)
    ax_correct.plot(apical_c, label='Apical (slow)', linewidth=1.5)
    ax_correct.set_title(f'Neuron {ni} - Correct Sample')
    ax_correct.legend()
    ax_correct.grid(True, alpha=0.3)
    
    # 错误样本子图（右列）
    ax_wrong = axes[row, 1]
    ax_wrong.plot(basal_w, label='Basal (fast)', linewidth=1.5)
    ax_wrong.plot(apical_w, label='Apical (slow)', linewidth=1.5)
    ax_wrong.set_title(f'Neuron {ni} - Wrong Sample')
    ax_wrong.legend()
    ax_wrong.grid(True, alpha=0.3)

# 添加全局横坐标标签
fig.text(0.5, 0.04, 'Time step', ha='center', fontsize=16)
fig.text(0.04, 0.5, 'Potential', va='center', rotation='vertical', fontsize=16)
plt.tight_layout(rect=[0.05, 0.05, 0.95, 0.95])
plt.savefig('two_neurons_correct_vs_wrong.pdf', dpi=900)
plt.show()