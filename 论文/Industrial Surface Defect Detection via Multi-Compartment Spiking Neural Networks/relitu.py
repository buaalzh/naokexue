# ==========================================
# 门控因子 G 空间分布热力图可视化
# 验证：高门控响应区域与缺陷位置的空间对应关系
# 支撑：SNR增益命题中的“对比度自适应调节”假设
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
import matplotlib
import matplotlib.pyplot as plt
import matplotlib.cm as cm
from spikingjelly.activation_based import neuron, functional, surrogate, layer, base
import cv2

# 使用英文字体防止服务器缺少中文字体报错
matplotlib.rcParams['font.family'] = 'DejaVu Sans'

# ------------------------------------------
# 0. 配置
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
DATASET_PATH = '/root/autodl-tmp/X-DDD' # 请确保这里的路径正确 (X-DDD 或 X-SDD)
NUM_CLASSES  = 7
NUM_STEPS    = 10
ic, g, b     = 16, 16, 5
CKPT         = 'xsdd_xiaorong3.pth'

# 🌟 改动：每类取 1 张样本图，总共 7 张，正好铺满 7 列
SAMPLES_PER_CLASS = 1

# ------------------------------------------
# 1. 数据集
# ------------------------------------------
class XSDDDataset(Dataset):
    def __init__(self, root_dir, transform=None):
        self.root_dir  = root_dir
        self.transform = transform
        self.samples   = []
        self.classes   = sorted([
            d for d in os.listdir(root_dir)
            if os.path.isdir(os.path.join(root_dir, d))
        ])
        self.class_to_idx = {c: i for i, c in enumerate(self.classes)}
        self.idx_to_class = {i: c for c, i in self.class_to_idx.items()}
        for cls_name in self.classes:
            imgs_dir = os.path.join(self.root_dir, cls_name)
            for f in os.listdir(imgs_dir):
                if f.lower().endswith(('.jpg', '.png', '.jpeg')):
                    self.samples.append((os.path.join(imgs_dir, f), cls_name))

    def __len__(self):  return len(self.samples)

    def __getitem__(self, idx):
        img_path, label_str = self.samples[idx]
        image = Image.open(img_path).convert('L')
        if self.transform:
            image = self.transform(image)
        return image, self.class_to_idx[label_str], img_path


# ------------------------------------------
# 2. 带门控记录的 MC-Node（修改版）
# ------------------------------------------
class MCNode_WithGateRecord(base.MemoryModule):
    def __init__(self, surr_func):
        super().__init__()
        self.v_threshold        = 1.5
        self.alpha              = nn.Parameter(torch.tensor(1.0))
        self.surrogate_function = surr_func
        self.v_basal = self.v_apical = self.v_soma = 0.0
        self.w_b = nn.Parameter(torch.tensor(0.0))
        self.w_a = nn.Parameter(torch.tensor(0.0))
        self.w_s = nn.Parameter(torch.tensor(0.0))
        self.gate_history = []

    def reset(self):
        self.v_basal = self.v_apical = self.v_soma = 0.0
        self.gate_history = []

    def forward(self, x_b, x_a):
        T = x_b.shape[0]
        spike_seq = []
        self.gate_history = []          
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
            self.gate_history.append(gate.detach().cpu())   
            self.v_soma = self.v_soma * decay_s + self.v_basal * gate
            spike = self.surrogate_function(self.v_soma - self.v_threshold)
            self.v_soma = self.v_soma * (1.0 - spike.detach())
            spike_seq.append(spike)
        return torch.stack(spike_seq, 0)


class DenseLayer_Full(nn.Module):
    def __init__(self, in_c, gr, surr):
        super().__init__()
        self.conv_b  = nn.Sequential(
            layer.Conv2d(in_c, gr, 3, padding=1, bias=False),
            layer.BatchNorm2d(gr)
        )
        self.conv_a  = nn.Sequential(
            layer.Conv2d(in_c, gr, 1, bias=False),
            layer.BatchNorm2d(gr)
        )
        self.mc_node = MCNode_WithGateRecord(surr)

    def forward(self, x):
        return torch.cat([x, self.mc_node(self.conv_b(x), self.conv_a(x))], 2)


class MC_DCSNN_Vis(nn.Module):
    def __init__(self, surr, num_classes=7):
        super().__init__()
        self.enc = nn.Sequential(
            nn.Conv2d(1, ic, 3, padding=1, bias=False),
            nn.BatchNorm2d(ic), nn.MaxPool2d(2)
        )
        self.spk_enc      = neuron.IFNode(surrogate_function=surr)
        self.dense_layers = nn.ModuleList([
            DenseLayer_Full(ic + i * g, g, surr) for i in range(b)
        ])
        in_t = ic + b * g
        self.trans = nn.Sequential(
            layer.BatchNorm2d(in_t),
            neuron.IFNode(surrogate_function=surr),
            layer.Conv2d(in_t, in_t // 2, 1, bias=False),
            layer.AvgPool2d(2)
        )
        self.clf = nn.Sequential(
            layer.AdaptiveAvgPool2d((1, 1)), layer.Flatten(),
            layer.Dropout(0.5),
            layer.Linear(in_t // 2, num_classes),
            neuron.LIFNode(surrogate_function=surr, tau=2.0)
        )

    def forward(self, x):
        x = self.spk_enc(self.enc(x).unsqueeze(0).repeat(NUM_STEPS, 1, 1, 1, 1))
        for lyr in self.dense_layers:
            x = lyr(x)
        return self.clf(self.trans(x))

    def get_gate_maps(self, layer_idx=0):
        mc = self.dense_layers[layer_idx].mc_node
        if not mc.gate_history:
            return None
        gates = torch.stack(mc.gate_history, dim=0)  
        gate_map = gates.mean(dim=0).mean(dim=1)      
        return gate_map


# ------------------------------------------
# 3. 可视化工具函数
# ------------------------------------------
def tensor_to_gray_np(tensor_1chw):
    img = tensor_1chw.squeeze().numpy()
    img = (img * 0.5 + 0.5)          
    img = np.clip(img, 0, 1)
    return (img * 255).astype(np.uint8)

def gate_to_heatmap_np(gate_hw):
    g = gate_hw.numpy()
    g_min, g_max = g.min(), g.max()
    if g_max - g_min > 1e-6:
        g = (g - g_min) / (g_max - g_min)
    else:
        g = np.zeros_like(g)
    heatmap = cm.jet(g)[:, :, :3]    
    return (heatmap * 255).astype(np.uint8)

def overlay_heatmap(gray_hw, heatmap_rgb, alpha=0.5):
    H, W = gray_hw.shape
    gray_rgb = cv2.cvtColor(gray_hw, cv2.COLOR_GRAY2RGB)
    heat_resized = cv2.resize(heatmap_rgb, (W, H), interpolation=cv2.INTER_LINEAR)
    overlay = (alpha * heat_resized + (1 - alpha) * gray_rgb).astype(np.uint8)
    return overlay


# ------------------------------------------
# 4. 主程序
# ------------------------------------------
if __name__ == '__main__':

    raw_transform = transforms.Compose([
        transforms.Resize((64, 64)),
        transforms.Grayscale(num_output_channels=1),
        transforms.ToTensor(),
        transforms.Normalize((0.5,), (0.5,))
    ])
    full_dataset = XSDDDataset(root_dir=DATASET_PATH, transform=raw_transform)
    all_targets  = [full_dataset.class_to_idx[lbl] for _, lbl in full_dataset.samples]
    indices      = list(range(len(full_dataset)))

    _, test_idx = train_test_split(
        indices, test_size=0.2, stratify=all_targets, random_state=42
    )

    class_to_test_idx = {c: [] for c in range(NUM_CLASSES)}
    for idx in test_idx:
        class_to_test_idx[all_targets[idx]].append(idx)

    selected_indices = []
    for cls_id in range(NUM_CLASSES):
        pool = class_to_test_idx[cls_id]
        n    = min(SAMPLES_PER_CLASS, len(pool))
        selected_indices.extend(random.sample(pool, n))

    print(f"共选取 {len(selected_indices)} 张样本图（{NUM_CLASSES} 类 × 1 张）")

    surr  = surrogate.Sigmoid()
    model = MC_DCSNN_Vis(surr, NUM_CLASSES).to(DEVICE)
    functional.set_step_mode(model, 'm')
    model.load_state_dict(torch.load(CKPT, map_location=DEVICE), strict=False)
    model.eval()
    print(f"模型已加载: {CKPT}")

    VIS_LAYER_IDX = 2

    results = []
    for idx in selected_indices:
        img_tensor, label, img_path = full_dataset[idx]
        cls_name = full_dataset.idx_to_class[label]

        img_input = img_tensor.unsqueeze(0).to(DEVICE)   

        with torch.no_grad():
            out = model(img_input).sum(0)
            pred = out.argmax(1).item()

        gate_map = model.get_gate_maps(layer_idx=VIS_LAYER_IDX)  
        functional.reset_net(model)

        results.append({
            'img_tensor': img_tensor,
            'gate_map'  : gate_map[0],    
            'label'     : label,
            'pred'      : pred,
            'cls_name'  : cls_name,
            'pred_name' : full_dataset.idx_to_class[pred],
        })

    # ==========================================
    # 🌟 4.4 绘制 3 行 7 列全新布局热力图
    # ==========================================
    # ==========================================
    # 🌟 4.4 绘制 3 行 7 列全新布局热力图 (防重叠修复版)
    # ==========================================
   # ==========================================
    # 🌟 4.4 绘制 3 行 7 列全新布局热力图 (超大字号+防重叠终极版)
    # ==========================================
    import textwrap  

    n_cols = NUM_CLASSES # 7列
    n_rows = 3           # 3行：原图、热力图、叠加图

    # 1. 扩大整体画布尺寸 (宽24, 高12左右)，保证高分辨率下字体清晰
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(3.5 * n_cols, 4.0 * n_rows), squeeze=False)

    # 2. 提升主标题位置 (y=0.98)，并大幅增大字号 (24)
    fig.suptitle(
        f'Adaptive Contrast Modulation via Gate Factor G (MC-DB Layer {VIS_LAYER_IDX + 1})\n'
        f'Demonstration across 7 Defect Classes in X-SDD Dataset',
        fontsize=24, fontweight='bold', y=0.98
    )

    row_titles = ['Original Image', f'Gate Map G\n(Layer {VIS_LAYER_IDX+1})', 'Overlay Map\n(α=0.5)']

    for col, res in enumerate(results):
        gray_np    = tensor_to_gray_np(res['img_tensor'])
        heatmap_np = gate_to_heatmap_np(res['gate_map'])

        H, W = gray_np.shape
        heatmap_np = cv2.resize(heatmap_np, (W, H), interpolation=cv2.INTER_LINEAR)
        overlay_np = overlay_heatmap(gray_np, heatmap_np, alpha=0.5)

        correct = (res['label'] == res['pred'])
        color   = 'forestgreen' if correct else 'crimson'
        
        # 3. 稍微放宽换行限制 (width=18)，减少文本行数
        gt_name_wrapped = '\n'.join(textwrap.wrap(res['cls_name'], width=18))
        pred_name_wrapped = '\n'.join(textwrap.wrap(res['pred_name'], width=18))
        title_text = f"GT: {gt_name_wrapped}\nPred: {pred_name_wrapped} {'✓' if correct else '✗'}"

        axes[0][col].imshow(gray_np, cmap='gray', vmin=0, vmax=255)
        # 4. 大幅增大绿色标签字号 (16)，并增加与图片的间距 (pad=15)
        axes[0][col].set_title(title_text, fontsize=16, color=color, fontweight='bold', pad=15)

        axes[1][col].imshow(heatmap_np)
        axes[2][col].imshow(overlay_np)

        for row in range(3):
            axes[row][col].set_xticks([])
            axes[row][col].set_yticks([])
            for spine in axes[row][col].spines.values():
                spine.set_visible(False)

    for row in range(3):
        # 5. 增大左侧行标题字号 (18)，并稍微往左移一点 (-0.18) 防止贴得太紧
        axes[row][0].text(-0.18, 0.5, row_titles[row], transform=axes[row][0].transAxes,
                          fontsize=18, fontweight='bold', va='center', ha='center', rotation=90)

    # 6. 增大底部颜色条的字号和刻度大小
    sm = plt.cm.ScalarMappable(cmap='jet', norm=plt.Normalize(vmin=0, vmax=2))
    sm.set_array([])
    cbar_ax = fig.add_axes([0.3, 0.05, 0.4, 0.02]) 
    cbar = fig.colorbar(sm, cax=cbar_ax, orientation='horizontal')
    cbar.set_label('Gate Modulation Value G (0 = Suppress, 2 = Amplify)', fontsize=16, fontweight='bold')
    cbar.ax.tick_params(labelsize=14) 
    cbar.set_ticks([0, 1, 2])
    cbar.set_ticklabels(['0 (Inhibition)', '1 (Neutral)', '2 (Excitation)'])

    # 7. 最核心的一步：把 top 压低到 0.75，给顶部的主标题和多行绿色文字留出巨大的空白地带，绝对不会再重叠
    plt.subplots_adjust(top=0.75, bottom=0.15, left=0.08, right=0.98, hspace=0.15, wspace=0.1)
    
    out_path = f'gate_heatmap_layer{VIS_LAYER_IDX+1}_grid.png'
    plt.savefig(out_path, dpi=300, bbox_inches='tight')
    print(f"\n✅ 高清排版热力图已成功保存至: {out_path}")

    # ==========================================
    # 4.5 补充：输出门控值统计
    # ==========================================
    print("\n" + "=" * 55)
    print(f"门控值统计（MC-DB Layer {VIS_LAYER_IDX + 1}）")
    print("=" * 55)
    all_gates = torch.stack([r['gate_map'] for r in results]) 
    print(f"  全局均值:   {all_gates.mean():.4f}  （理论中值=1.0）")
    print(f"  全局标准差: {all_gates.std():.4f}")
    print(f"  最小值:     {all_gates.min():.4f}")
    print(f"  最大值:     {all_gates.max():.4f}")
    print(f"  G>1 比例:   {(all_gates > 1.0).float().mean()*100:.1f}%")
    print(f"  G<1 比例:   {(all_gates < 1.0).float().mean()*100:.1f}%")
    print("=" * 55)