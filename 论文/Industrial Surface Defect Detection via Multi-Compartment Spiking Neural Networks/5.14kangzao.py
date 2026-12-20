# ==========================================
# MC-DCSNN 抗微小噪声鲁棒性测试 (Micro-Perturbation)
# 靶点：消融0 (Baseline_DCSNN) vs 消融3 (MC_DCSNN)
# ==========================================
import os
import random
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader, Subset
from torchvision import transforms
from PIL import Image
from tqdm import tqdm
from sklearn.model_selection import train_test_split
from spikingjelly.activation_based import neuron, functional, surrogate, layer, base
import matplotlib.pyplot as plt

# ==========================================
# 0. 全局配置与种子对齐 (极其重要)
# ==========================================
def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

set_seed(42)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
DATASET_PATH = '/root/autodl-tmp/X-DDD'  # 数据集路径
BASELINE_WEIGHT = 'xsdd_xiaorong0.pth'   # 消融0的权重
MC_NODE_WEIGHT = 'xsdd_xiaorong3.pth'    # 消融3的权重
NUM_CLASSES = 7
num_steps = 10
ic, g, b = 16, 16, 5

# ==========================================
# 1. 数据集加载 (完全复刻训练时的划分逻辑)
# ==========================================
test_transform = transforms.Compose([
    transforms.Resize((64, 64)), 
    transforms.Grayscale(num_output_channels=1),
    transforms.ToTensor(),
    transforms.Normalize((0.5,), (0.5,))    
])

class XSDDDataset(Dataset):
    def __init__(self, root_dir, transform=None):
        self.root_dir = root_dir
        self.samples = []
        self.classes = sorted([d for d in os.listdir(root_dir) if os.path.isdir(os.path.join(root_dir, d))])
        self.class_to_idx = {cls_name: i for i, cls_name in enumerate(self.classes)}
        for cls_name in self.classes:
            imgs_dir = os.path.join(self.root_dir, cls_name)
            for file in os.listdir(imgs_dir):
                if file.lower().endswith(('.jpg', '.png', '.jpeg')):
                    self.samples.append((os.path.join(imgs_dir, file), cls_name))
    def __len__(self): return len(self.samples)
    def __getitem__(self, idx):
        img_path, label_str = self.samples[idx]
        image = Image.open(img_path).convert('L')
        return image, self.class_to_idx[label_str]

class MapDataset(Dataset):
    def __init__(self, dataset, transform):
        self.dataset = dataset
        self.transform = transform
    def __len__(self): return len(self.dataset)
    def __getitem__(self, idx):
        image, label = self.dataset[idx]
        if self.transform: image = self.transform(image)
        return image, label

# 严格按原来逻辑提取测试集
full_dataset_raw = XSDDDataset(root_dir=DATASET_PATH, transform=None)
targets = [full_dataset_raw.class_to_idx[label] for _, label in full_dataset_raw.samples]
indices = list(range(len(full_dataset_raw)))

_, test_indices = train_test_split(indices, test_size=0.2, stratify=targets, random_state=42)
test_dataset_raw = Subset(full_dataset_raw, test_indices)
test_dataset = MapDataset(test_dataset_raw, test_transform)

test_loader = DataLoader(test_dataset, batch_size=32, shuffle=False, num_workers=2)

# ==========================================
# 2. 模型重定义 (隔离类名，防止冲突)
# ==========================================
# --------- [基线模型: 消融0] ---------
class SpikeDenseLayer_Baseline(nn.Module):
    def __init__(self, in_c, gr, surr):
        super().__init__()
        self.conv = nn.Sequential(
            layer.Conv2d(in_c, gr, kernel_size=3, padding=1, bias=False),
            layer.BatchNorm2d(gr)
        )
        self.lif_node = neuron.LIFNode(surrogate_function=surr, tau=2.0)
    def forward(self, x):
        out = self.lif_node(self.conv(x))
        return torch.cat([x, out], 2)

class Baseline_DCSNN(nn.Module):
    def __init__(self, surr, num_classes=7):
        super().__init__()
        self.enc = nn.Sequential(nn.Conv2d(1, ic, 3, padding=1, bias=False), nn.BatchNorm2d(ic),nn.MaxPool2d(2))
        self.spk_enc = neuron.IFNode(surrogate_function=surr)
        self.dense_layers = nn.ModuleList([SpikeDenseLayer_Baseline(ic + i*g, g, surr) for i in range(b)])
        in_t = ic + b * g
        self.trans = nn.Sequential(layer.BatchNorm2d(in_t), neuron.IFNode(surrogate_function=surr),
                                  layer.Conv2d(in_t, in_t//2, 1, bias=False), layer.AvgPool2d(2))
        self.clf = nn.Sequential(layer.AdaptiveAvgPool2d((1, 1)), layer.Flatten(), layer.Dropout(0.5),
                                layer.Linear(in_t//2, num_classes), 
                                neuron.LIFNode(surrogate_function=surr, tau=2.0))
    def forward(self, x):
        x = self.spk_enc(self.enc(x).unsqueeze(0).repeat(num_steps, 1, 1, 1, 1))
        for layer_m in self.dense_layers: x = layer_m(x)
        return self.clf(self.trans(x))

# --------- [改进模型: 消融3] ---------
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
            self.v_basal = torch.zeros_like(x_b[0])
            self.v_apical = torch.zeros_like(x_a[0])
            self.v_soma = torch.zeros_like(x_b[0])
        decay_b = torch.sigmoid(self.w_b)
        decay_a = torch.sigmoid(self.w_a)
        decay_s = torch.sigmoid(self.w_s)
        for t in range(T):
            self.v_basal = self.v_basal * decay_b + x_b[t]
            self.v_apical = self.v_apical * decay_a + x_a[t]
            self.v_soma = self.v_soma * decay_s + (self.v_basal * (2.0 * torch.sigmoid(self.alpha * self.v_apical)))
            spike = self.surrogate_function(self.v_soma - self.v_threshold)
            self.v_soma = self.v_soma * (1.0 - spike.detach())
            spike_seq.append(spike)
        return torch.stack(spike_seq, 0)

class SpikeDenseLayer_Full(nn.Module):
    def __init__(self, in_c, gr, surr):
        super().__init__()
        self.conv_b = nn.Sequential(layer.Conv2d(in_c, gr, 3, padding=1, bias=False), layer.BatchNorm2d(gr))
        self.conv_a = nn.Sequential(layer.Conv2d(in_c, gr, 1, bias=False), layer.BatchNorm2d(gr))
        self.mc_node = TrueMultiCompartmentNode(surr)
    def forward(self, x):
        return torch.cat([x, self.mc_node(self.conv_b(x), self.conv_a(x))], 2)

class MC_DCSNN(nn.Module):
    def __init__(self, surr, num_classes=7):
        super().__init__()
        self.enc = nn.Sequential(nn.Conv2d(1, ic, 3, padding=1, bias=False), nn.BatchNorm2d(ic),nn.MaxPool2d(2))
        self.spk_enc = neuron.IFNode(surrogate_function=surr)
        self.dense_layers = nn.ModuleList([SpikeDenseLayer_Full(ic + i*g, g, surr) for i in range(b)])
        in_t = ic + b * g
        self.trans = nn.Sequential(layer.BatchNorm2d(in_t), neuron.IFNode(surrogate_function=surr),
                                  layer.Conv2d(in_t, in_t//2, 1, bias=False), layer.AvgPool2d(2))
        self.clf = nn.Sequential(layer.AdaptiveAvgPool2d((1, 1)), layer.Flatten(), layer.Dropout(0.5),
                                layer.Linear(in_t//2, num_classes), 
                                neuron.LIFNode(surrogate_function=surr, tau=2.0))
    def forward(self, x):
        x = self.spk_enc(self.enc(x).unsqueeze(0).repeat(num_steps, 1, 1, 1, 1))
        for layer_m in self.dense_layers: x = layer_m(x)
        return self.clf(self.trans(x))

# ==========================================
# 3. 噪声注入与测试函数
# ==========================================
def add_salt_and_pepper_noise(tensor, prob):
    # prob 是噪点比例，例如 0.01, 0.02, 0.03
    if prob == 0.0: return tensor
    noisy_tensor = tensor.clone()
    # 生成随机矩阵
    rand = torch.rand_like(tensor)
    # 变黑点 (椒)
    noisy_tensor[rand < (prob / 2)] = -1.0
    # 变白点 (盐)
    noisy_tensor[rand > (1 - prob / 2)] = 1.0
    return noisy_tensor

def evaluate_noise(model, loader, std_level, desc="Model"):
    model.eval()
    correct = 0
    total = 0
    loop = tqdm(loader, desc=f"Testing {desc} (Std: {std_level:.3f})", leave=False)
    
    with torch.no_grad():
        for data, targets in loop:
            data, targets = data.to(device), targets.to(device)
            noisy_data = add_salt_and_pepper_noise(data, std_level)
            out = model(noisy_data).sum(0)
            _, predicted = out.max(1)
            total += targets.size(0)
            correct += (predicted == targets).sum().item()
            functional.reset_net(model) # SNN灵魂：重置状态！
            
    return 100. * correct / total

# ==========================================
# 4. 执行测试与制图
# ==========================================
if __name__ == '__main__':
    print(f"正在加载模型至: {device}...")
    surr = surrogate.Sigmoid()
    
    # 加载基线
    model_base = Baseline_DCSNN(surr, NUM_CLASSES).to(device)
    model_base.load_state_dict(torch.load(BASELINE_WEIGHT, map_location=device), strict=False)
    functional.set_step_mode(model_base, 'm')
    
    # 加载MC-Node
    model_mc = MC_DCSNN(surr, NUM_CLASSES).to(device)
    model_mc.load_state_dict(torch.load(MC_NODE_WEIGHT, map_location=device), strict=False)
    functional.set_step_mode(model_mc, 'm')

    # 设定微小工业物理噪声梯度 (椒盐噪声的比例 probability)
    noise_probs = [0.000, 0.005, 0.010, 0.015, 0.020, 0.025]
    
    accs_base = []
    accs_mc = []

    print("\n" + "="*50)
    print(" 开始抗噪性评估实验 (椒盐噪声 Salt & Pepper)")
    print("="*50)
    
    for prob in noise_probs:
        acc_b = evaluate_noise(model_base, test_loader, prob, "Baseline")
        acc_m = evaluate_noise(model_mc, test_loader, prob, "MC-Node")
        accs_base.append(acc_b)
        accs_mc.append(acc_m)
        print(f"Noise Prob: {prob:.3f} | Baseline: {acc_b:5.2f}% | MC-Node (Ours): {acc_m:5.2f}%")

    # ----- 绘制学术级折线图 -----
    plt.figure(figsize=(8, 6))
    plt.plot(noise_probs, accs_base, marker='o', linestyle='--', color='royalblue', 
             linewidth=2.5, markersize=8, label='Baseline (LIF)')
    plt.plot(noise_probs, accs_mc, marker='s', linestyle='-', color='crimson', 
             linewidth=2.5, markersize=8, label='MC-DCSNN (Ours)')
    
    # 坐标轴修改为椒盐噪声的标签
    plt.xlabel('Salt and Pepper Noise Probability (p)', fontsize=14, fontweight='bold')
    plt.ylabel('Test Accuracy (%)', fontsize=14, fontweight='bold')
    plt.title('Robustness Comparison under Micro-Perturbations', fontsize=16, fontweight='bold')
    
    plt.xticks(noise_probs, fontsize=12)
    plt.yticks(fontsize=12)
    plt.legend(fontsize=14, loc='lower left')
    plt.grid(True, linestyle=':', alpha=0.7)
    plt.tight_layout()
    
    # 保存文件名也改为 salt_pepper
    filename = 'robustness_salt_pepper.png'
    plt.savefig(filename, dpi=300)
    print(f"\n🎉 实验完成！抗噪性对比图已保存至: {filename}")