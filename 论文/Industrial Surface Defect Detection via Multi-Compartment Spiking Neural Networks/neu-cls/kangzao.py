# ==========================================
# 抗噪性对比实验
# 对比：消融1（单舱室PLIF）vs 消融3（完整MC-Node）
# 噪声类型：高斯噪声 + 椒盐噪声
# ==========================================

import os
import random
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader, Subset
from torchvision import transforms
from PIL import Image
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
import matplotlib.pyplot as plt
import matplotlib
from spikingjelly.activation_based import neuron, functional, surrogate, layer, base

matplotlib.rcParams['font.family'] = 'DejaVu Sans'

# ------------------------------------------
# 0. 基础配置（与训练脚本完全一致）
# ------------------------------------------
def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

set_seed(42)

DEVICE       = torch.device("cuda" if torch.cuda.is_available() else "cpu")
DATASET_PATH = '/root/autodl-tmp/X-DDD'
NUM_CLASSES  = 7
BATCH_SIZE   = 32
NUM_STEPS    = 10
ic, g, b     = 16, 16, 5

# 已训练好的权重路径
CKPT_ABLATION1 = 'xsdd_xiaorong1.pth'   # 单舱室PLIF
CKPT_ABLATION3 = 'xsdd_xiaorong3.pth'   # 完整MC-Node

# 噪声强度设置
GAUSSIAN_SIGMAS    = [0.0, 0.05, 0.1, 0.2, 0.3, 0.5, 0.8, 1.0]
SALTPEPPER_PROBS   = [0.0, 0.01, 0.02, 0.05, 0.1, 0.15, 0.2, 0.3]

# ------------------------------------------
# 1. 数据集（与训练脚本完全一致）
# ------------------------------------------
class XSDDDataset(Dataset):
    def __init__(self, root_dir, transform=None):
        self.root_dir = root_dir
        self.transform = transform
        self.samples = []
        self.classes = sorted([
            d for d in os.listdir(root_dir)
            if os.path.isdir(os.path.join(root_dir, d))
        ])
        self.class_to_idx = {c: i for i, c in enumerate(self.classes)}
        for cls_name in self.classes:
            imgs_dir = os.path.join(self.root_dir, cls_name)
            for f in os.listdir(imgs_dir):
                if f.lower().endswith(('.jpg', '.png', '.jpeg')):
                    self.samples.append((os.path.join(imgs_dir, f), cls_name))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        img_path, label_str = self.samples[idx]
        image = Image.open(img_path).convert('L')
        if self.transform:
            image = self.transform(image)
        return image, self.class_to_idx[label_str]


class MapDataset(Dataset):
    def __init__(self, dataset, transform):
        self.dataset = dataset
        self.transform = transform

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, idx):
        image, label = self.dataset[idx]
        if self.transform:
            image = self.transform(image)
        return image, label


# 基础测试变换（无噪声）
base_test_transform = transforms.Compose([
    transforms.Resize((64, 64)),
    transforms.Grayscale(num_output_channels=1),
    transforms.ToTensor(),
    transforms.Normalize((0.5,), (0.5,))
])

# ------------------------------------------
# 2. 噪声变换工具
# ------------------------------------------
class AddGaussianNoise:
    """在归一化后的张量上加高斯噪声，再clip到[-1,1]"""
    def __init__(self, sigma):
        self.sigma = sigma

    def __call__(self, tensor):
        if self.sigma == 0.0:
            return tensor
        noise = torch.randn_like(tensor) * self.sigma
        return torch.clamp(tensor + noise, -1.0, 1.0)


class AddSaltPepperNoise:
    """椒盐噪声：随机将像素置为极值"""
    def __init__(self, prob):
        self.prob = prob

    def __call__(self, tensor):
        if self.prob == 0.0:
            return tensor
        noisy = tensor.clone()
        mask_salt   = torch.rand_like(tensor) < (self.prob / 2)
        mask_pepper = torch.rand_like(tensor) < (self.prob / 2)
        noisy[mask_salt]   =  1.0
        noisy[mask_pepper] = -1.0
        return noisy


def make_noisy_transform(noise_type, noise_level):
    """根据噪声类型和强度构建测试变换"""
    base = [
        transforms.Resize((64, 64)),
        transforms.Grayscale(num_output_channels=1),
        transforms.ToTensor(),
        transforms.Normalize((0.5,), (0.5,))
    ]
    if noise_type == 'gaussian':
        base.append(AddGaussianNoise(noise_level))
    elif noise_type == 'saltpepper':
        base.append(AddSaltPepperNoise(noise_level))
    return transforms.Compose(base)


# ------------------------------------------
# 3. 模型定义（完全复制训练脚本）
# ------------------------------------------

# ---- 消融1：单舱室PLIF ----
class SpikeDenseLayer_Baseline(nn.Module):
    def __init__(self, in_c, gr, surr):
        super().__init__()
        self.conv = nn.Sequential(
            layer.Conv2d(in_c, gr, kernel_size=3, padding=1, bias=False),
            layer.BatchNorm2d(gr)
        )
        self.lif_node = neuron.ParametricLIFNode(
            init_tau=2.0, surrogate_function=surr
        )

    def forward(self, x):
        out = self.lif_node(self.conv(x))
        return torch.cat([x, out], 2)


class Ablation1_DCSNN(nn.Module):
    def __init__(self, surr, num_classes=7):
        super().__init__()
        self.enc = nn.Sequential(
            nn.Conv2d(1, ic, 3, padding=1, bias=False),
            nn.BatchNorm2d(ic),
            nn.MaxPool2d(2)
        )
        self.spk_enc = neuron.IFNode(surrogate_function=surr)
        self.dense_layers = nn.ModuleList([
            SpikeDenseLayer_Baseline(ic + i * g, g, surr) for i in range(b)
        ])
        in_t = ic + b * g
        self.trans = nn.Sequential(
            layer.BatchNorm2d(in_t),
            neuron.IFNode(surrogate_function=surr),
            layer.Conv2d(in_t, in_t // 2, 1, bias=False),
            layer.AvgPool2d(2)
        )
        self.clf = nn.Sequential(
            layer.AdaptiveAvgPool2d((1, 1)),
            layer.Flatten(),
            layer.Dropout(0.5),
            layer.Linear(in_t // 2, num_classes),
            neuron.LIFNode(surrogate_function=surr, tau=2.0)
        )

    def forward(self, x):
        x = self.spk_enc(
            self.enc(x).unsqueeze(0).repeat(NUM_STEPS, 1, 1, 1, 1)
        )
        for lyr in self.dense_layers:
            x = lyr(x)
        return self.clf(self.trans(x))


# ---- 消融3：完整MC-Node ----
class TrueMultiCompartmentNode(base.MemoryModule):
    def __init__(self, surr_func):
        super().__init__()
        self.v_threshold = 1.5
        self.alpha = nn.Parameter(torch.tensor(1.0))
        self.surrogate_function = surr_func
        self.v_basal = self.v_apical = self.v_soma = 0.0
        self.w_b = nn.Parameter(torch.tensor(0.0))
        self.w_a = nn.Parameter(torch.tensor(0.0))
        self.w_s = nn.Parameter(torch.tensor(0.0))

    def reset(self):
        self.v_basal = self.v_apical = self.v_soma = 0.0

    def forward(self, x_b, x_a):
        T = x_b.shape[0]
        spike_seq = []
        if isinstance(self.v_basal, float):
            self.v_basal  = torch.zeros_like(x_b[0])
            self.v_apical = torch.zeros_like(x_a[0])
            self.v_soma   = torch.zeros_like(x_b[0])
        decay_b = torch.sigmoid(self.w_b)
        decay_a = torch.sigmoid(self.w_a)
        decay_s = torch.sigmoid(self.w_s)
        for t in range(T):
            self.v_basal  = self.v_basal  * decay_b + x_b[t]
            self.v_apical = self.v_apical * decay_a + x_a[t]
            gate = 2.0 * torch.sigmoid(self.alpha * self.v_apical)
            self.v_soma = self.v_soma * decay_s + self.v_basal * gate
            spike = self.surrogate_function(self.v_soma - self.v_threshold)
            self.v_soma = self.v_soma * (1.0 - spike.detach())
            spike_seq.append(spike)
        return torch.stack(spike_seq, 0)


class SpikeDenseLayer_Full(nn.Module):
    def __init__(self, in_c, gr, surr):
        super().__init__()
        self.conv_b = nn.Sequential(
            layer.Conv2d(in_c, gr, 3, padding=1, bias=False),
            layer.BatchNorm2d(gr)
        )
        self.conv_a = nn.Sequential(
            layer.Conv2d(in_c, gr, 1, bias=False),
            layer.BatchNorm2d(gr)
        )
        self.mc_node = TrueMultiCompartmentNode(surr)

    def forward(self, x):
        basal  = self.conv_b(x)
        apical = self.conv_a(x)
        out = self.mc_node(basal, apical)
        return torch.cat([x, out], 2)


class Ablation3_MCDCSNN(nn.Module):
    def __init__(self, surr, num_classes=7):
        super().__init__()
        self.enc = nn.Sequential(
            nn.Conv2d(1, ic, 3, padding=1, bias=False),
            nn.BatchNorm2d(ic),
            nn.MaxPool2d(2)
        )
        self.spk_enc = neuron.IFNode(surrogate_function=surr)
        self.dense_layers = nn.ModuleList([
            SpikeDenseLayer_Full(ic + i * g, g, surr) for i in range(b)
        ])
        in_t = ic + b * g
        self.trans = nn.Sequential(
            layer.BatchNorm2d(in_t),
            neuron.IFNode(surrogate_function=surr),
            layer.Conv2d(in_t, in_t // 2, 1, bias=False),
            layer.AvgPool2d(2)
        )
        self.clf = nn.Sequential(
            layer.AdaptiveAvgPool2d((1, 1)),
            layer.Flatten(),
            layer.Dropout(0.5),
            layer.Linear(in_t // 2, num_classes),
            neuron.LIFNode(surrogate_function=surr, tau=2.0)
        )

    def forward(self, x):
        x = self.spk_enc(
            self.enc(x).unsqueeze(0).repeat(NUM_STEPS, 1, 1, 1, 1)
        )
        for lyr in self.dense_layers:
            x = lyr(x)
        return self.clf(self.trans(x))


# ------------------------------------------
# 4. 核心评估函数
# ------------------------------------------
@torch.no_grad()
def evaluate_with_noise(model, test_dataset_raw, noise_type, noise_level):
    """对给定噪声强度下的测试集评估模型精度"""
    noisy_transform = make_noisy_transform(noise_type, noise_level)
    noisy_dataset   = MapDataset(test_dataset_raw, noisy_transform)
    loader = DataLoader(
        noisy_dataset, batch_size=BATCH_SIZE,
        shuffle=False, num_workers=2
    )

    model.eval()
    all_preds, all_targets = [], []
    for data, targets in loader:
        data, targets = data.to(DEVICE), targets.to(DEVICE)
        out  = model(data).sum(0)
        pred = out.argmax(dim=1)
        all_preds.extend(pred.cpu().numpy())
        all_targets.extend(targets.cpu().numpy())
        functional.reset_net(model)

    return accuracy_score(all_targets, all_preds) * 100.0


# ------------------------------------------
# 5. 主程序
# ------------------------------------------
if __name__ == '__main__':
    # ---- 5.1 准备测试集（与训练脚本完全相同的划分）----
    full_dataset_raw = XSDDDataset(root_dir=DATASET_PATH, transform=None)
    targets_all = [
        full_dataset_raw.class_to_idx[label]
        for _, label in full_dataset_raw.samples
    ]
    indices = list(range(len(full_dataset_raw)))
    _, test_indices = train_test_split(
        indices, test_size=0.2, stratify=targets_all, random_state=42
    )
    test_dataset_raw = Subset(full_dataset_raw, test_indices)
    print(f"测试集大小: {len(test_dataset_raw)} 张图像")

    # ---- 5.2 加载两个模型 ----
    surr = surrogate.Sigmoid()

    model1 = Ablation1_DCSNN(surr, NUM_CLASSES).to(DEVICE)
    functional.set_step_mode(model1, 'm')
    model1.load_state_dict(torch.load(CKPT_ABLATION1, map_location=DEVICE))
    model1.eval()
    print(f"消融1（单舱室PLIF）已加载: {CKPT_ABLATION1}")

    surr3  = surrogate.Sigmoid()
    model3 = Ablation3_MCDCSNN(surr3, NUM_CLASSES).to(DEVICE)
    functional.set_step_mode(model3, 'm')
    model3.load_state_dict(torch.load(CKPT_ABLATION3, map_location=DEVICE))
    model3.eval()
    print(f"消融3（MC-Node完整体）已加载: {CKPT_ABLATION3}")

    # ---- 5.3 高斯噪声实验 ----
    print("\n[高斯噪声实验] 开始...")
    acc1_gaussian, acc3_gaussian = [], []
    for sigma in GAUSSIAN_SIGMAS:
        a1 = evaluate_with_noise(model1, test_dataset_raw, 'gaussian', sigma)
        a3 = evaluate_with_noise(model3, test_dataset_raw, 'gaussian', sigma)
        acc1_gaussian.append(a1)
        acc3_gaussian.append(a3)
        print(f"  σ={sigma:.2f} | 单舱室PLIF: {a1:.2f}%  MC-Node: {a3:.2f}%")

    # ---- 5.4 椒盐噪声实验 ----
    print("\n[椒盐噪声实验] 开始...")
    acc1_sp, acc3_sp = [], []
    for prob in SALTPEPPER_PROBS:
        a1 = evaluate_with_noise(model1, test_dataset_raw, 'saltpepper', prob)
        a3 = evaluate_with_noise(model3, test_dataset_raw, 'saltpepper', prob)
        acc1_sp.append(a1)
        acc3_sp.append(a3)
        print(f"  p={prob:.2f} | 单舱室PLIF: {a1:.2f}%  MC-Node: {a3:.2f}%")

    # ---- 5.5 计算精度保持率 ----
    # 精度保持率 = Acc(noise) / Acc(clean)，消除基线精度差异
    base1_g = acc1_gaussian[0]
    base3_g = acc3_gaussian[0]
    base1_s = acc1_sp[0]
    base3_s = acc3_sp[0]

    retain1_gaussian = [a / base1_g * 100 for a in acc1_gaussian]
    retain3_gaussian = [a / base3_g * 100 for a in acc3_gaussian]
    retain1_sp       = [a / base1_s * 100 for a in acc1_sp]
    retain3_sp       = [a / base3_s * 100 for a in acc3_sp]

    # ---- 5.6 绘图 ----
    fig, axes = plt.subplots(2, 2, figsize=(13, 10))
    fig.suptitle('Robustness Comparison: Single-Compartment PLIF vs MC-Node\n(X-SDD Dataset)',
                 fontsize=14, fontweight='bold', y=1.01)

    COLOR1 = '#E07B54'   # 消融1 橙红
    COLOR3 = '#4A90C4'   # 消融3 蓝

    # --- 图1：高斯噪声 绝对精度 ---
    ax = axes[0, 0]
    ax.plot(GAUSSIAN_SIGMAS, acc1_gaussian, 'o-', color=COLOR1,
            linewidth=2, markersize=6, label='Single-Compartment PLIF (Ablation 1)')
    ax.plot(GAUSSIAN_SIGMAS, acc3_gaussian, 's-', color=COLOR3,
            linewidth=2, markersize=6, label='MC-Node (Ablation 3, Ours)')
    ax.fill_between(GAUSSIAN_SIGMAS, acc1_gaussian, acc3_gaussian,
                    alpha=0.12, color=COLOR3)
    ax.set_xlabel('Gaussian Noise Std Dev (σ)', fontsize=11)
    ax.set_ylabel('Test Accuracy (%)', fontsize=11)
    ax.set_title('(a) Gaussian Noise — Accuracy', fontsize=12)
    ax.legend(fontsize=9)
    ax.grid(True, linestyle='--', alpha=0.5)
    ax.set_xlim(left=0)

    # --- 图2：椒盐噪声 绝对精度 ---
    ax = axes[0, 1]
    ax.plot(SALTPEPPER_PROBS, acc1_sp, 'o-', color=COLOR1,
            linewidth=2, markersize=6, label='Single-Compartment PLIF (Ablation 1)')
    ax.plot(SALTPEPPER_PROBS, acc3_sp, 's-', color=COLOR3,
            linewidth=2, markersize=6, label='MC-Node (Ablation 3, Ours)')
    ax.fill_between(SALTPEPPER_PROBS, acc1_sp, acc3_sp,
                    alpha=0.12, color=COLOR3)
    ax.set_xlabel('Salt-and-Pepper Noise Ratio (p)', fontsize=11)
    ax.set_ylabel('Test Accuracy (%)', fontsize=11)
    ax.set_title('(b) Salt-and-Pepper Noise — Accuracy', fontsize=12)
    ax.legend(fontsize=9)
    ax.grid(True, linestyle='--', alpha=0.5)
    ax.set_xlim(left=0)

    # --- 图3：高斯噪声 精度保持率 ---
    ax = axes[1, 0]
    ax.plot(GAUSSIAN_SIGMAS, retain1_gaussian, 'o-', color=COLOR1,
            linewidth=2, markersize=6, label='Single-Compartment PLIF (Ablation 1)')
    ax.plot(GAUSSIAN_SIGMAS, retain3_gaussian, 's-', color=COLOR3,
            linewidth=2, markersize=6, label='MC-Node (Ablation 3, Ours)')
    ax.axhline(y=100, color='gray', linestyle=':', linewidth=1, alpha=0.7)
    ax.fill_between(GAUSSIAN_SIGMAS, retain1_gaussian, retain3_gaussian,
                    alpha=0.12, color=COLOR3)
    ax.set_xlabel('Gaussian Noise Std Dev (σ)', fontsize=11)
    ax.set_ylabel('Accuracy Retention Rate (%)', fontsize=11)
    ax.set_title('(c) Gaussian Noise — Retention Rate', fontsize=12)
    ax.legend(fontsize=9)
    ax.grid(True, linestyle='--', alpha=0.5)
    ax.set_xlim(left=0)

    # --- 图4：椒盐噪声 精度保持率 ---
    ax = axes[1, 1]
    ax.plot(SALTPEPPER_PROBS, retain1_sp, 'o-', color=COLOR1,
            linewidth=2, markersize=6, label='Single-Compartment PLIF (Ablation 1)')
    ax.plot(SALTPEPPER_PROBS, retain3_sp, 's-', color=COLOR3,
            linewidth=2, markersize=6, label='MC-Node (Ablation 3, Ours)')
    ax.axhline(y=100, color='gray', linestyle=':', linewidth=1, alpha=0.7)
    ax.fill_between(SALTPEPPER_PROBS, retain1_sp, retain3_sp,
                    alpha=0.12, color=COLOR3)
    ax.set_xlabel('Salt-and-Pepper Noise Ratio (p)', fontsize=11)
    ax.set_ylabel('Accuracy Retention Rate (%)', fontsize=11)
    ax.set_title('(d) Salt-and-Pepper Noise — Retention Rate', fontsize=12)
    ax.legend(fontsize=9)
    ax.grid(True, linestyle='--', alpha=0.5)
    ax.set_xlim(left=0)

    plt.tight_layout()
    plt.savefig('robustness_comparison.png', dpi=200, bbox_inches='tight')
    print("\n图像已保存至 robustness_comparison.png")

    # ---- 5.7 数值汇总 ----
    print("\n" + "=" * 65)
    print(f"{'高斯噪声实验汇总':^65}")
    print("=" * 65)
    print(f"{'σ':>6} | {'PLIF Acc':>10} | {'MC-Node Acc':>12} | "
          f"{'PLIF Ret%':>10} | {'MC Ret%':>8}")
    print("-" * 65)
    for i, sigma in enumerate(GAUSSIAN_SIGMAS):
        print(f"{sigma:>6.2f} | {acc1_gaussian[i]:>10.2f} | "
              f"{acc3_gaussian[i]:>12.2f} | "
              f"{retain1_gaussian[i]:>10.2f} | {retain3_gaussian[i]:>8.2f}")

    print("\n" + "=" * 65)
    print(f"{'椒盐噪声实验汇总':^65}")
    print("=" * 65)
    print(f"{'p':>6} | {'PLIF Acc':>10} | {'MC-Node Acc':>12} | "
          f"{'PLIF Ret%':>10} | {'MC Ret%':>8}")
    print("-" * 65)
    for i, prob in enumerate(SALTPEPPER_PROBS):
        print(f"{prob:>6.2f} | {acc1_sp[i]:>10.2f} | "
              f"{acc3_sp[i]:>12.2f} | "
              f"{retain1_sp[i]:>10.2f} | {retain3_sp[i]:>8.2f}")

    # ---- 5.8 平均精度衰减（排除σ/p=0的基准点）----
    avg_drop1_g = acc1_gaussian[0] - np.mean(acc1_gaussian[1:])
    avg_drop3_g = acc3_gaussian[0] - np.mean(acc3_gaussian[1:])
    avg_drop1_s = acc1_sp[0]       - np.mean(acc1_sp[1:])
    avg_drop3_s = acc3_sp[0]       - np.mean(acc3_sp[1:])

    print("\n" + "=" * 65)
    print("平均精度衰减（基准精度 - 噪声下平均精度，越小越鲁棒）")
    print("=" * 65)
    print(f"  高斯噪声 | 单舱室PLIF: {avg_drop1_g:.2f}%  |  MC-Node: {avg_drop3_g:.2f}%")
    print(f"  椒盐噪声 | 单舱室PLIF: {avg_drop1_s:.2f}%  |  MC-Node: {avg_drop3_s:.2f}%")
    print("=" * 65)